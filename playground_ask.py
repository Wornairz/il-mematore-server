"""Ask for a meme in plain words, with photos, as in a chat: a real model picks the template and calls the server.

The model can be of any provider, reached with an API key, or run on this computer. It can also be Claude Code
(`claude -p`), if it is installed, with the account it is signed in to. All use the same MCP server and instructions.
"""
import asyncio
import base64
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SYSTEM = """\
You make memes for the user with the il-mematore tools. Answer in the language they write in, in one or
two short sentences. Do what they ask without asking for confirmation; if they leave the words to you, write them.
"""
# What the server needs from the environment of the page.
PASSED = ("MEME_DATASET_DIR", "MEMATORE_EMBEDDINGS", "FASTEMBED_CACHE_PATH")

# Pydantic AI: no banner in the terminal, no daily check for updates.
os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")
os.environ.setdefault("PYDANTIC_AI_NO_VERSION_CHECK", "1")


class AskError(RuntimeError):
    pass


def claude_code_available():
    return shutil.which("claude") is not None


def _command(model):
    server = {"command": sys.executable, "args": ["-m", "mematore.server"],
              "env": {"PYTHONPATH": str(ROOT), **{k: os.environ[k] for k in PASSED if k in os.environ}}}
    return ["claude", "-p", *(["--model", model] if model else []),
            "--input-format", "stream-json", "--output-format", "stream-json", "--verbose",
            # Only our server: none of the user's tools, settings or other connectors.
            "--mcp-config", json.dumps({"mcpServers": {"il-mematore": server}}), "--strict-mcp-config",
            "--tools", "", "--allowedTools", "mcp__il-mematore", "--setting-sources", "",
            "--disable-slash-commands", "--no-session-persistence", "--system-prompt", SYSTEM]


def _attach(request, photos, folder):
    """The user's words with where the server can find the photos, and a small JPEG of each for the model to see."""
    seen, where = [], []
    for n, picture in enumerate(photos, 1):
        path = Path(folder) / f"photo{n}.png"
        picture.save(path)
        small = picture.convert("RGB")
        small.thumbnail((800, 800))
        jpeg = io.BytesIO()
        small.save(jpeg, "JPEG")
        seen.append(jpeg.getvalue())
        where.append(f"photo {n}: {path}")
    return request + ("\n\n(Attached, saved on this computer. " + "; ".join(where) + ")" if where else ""), seen


def _message(text, seen):
    content = [{"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                            "data": base64.b64encode(jpeg).decode()}} for jpeg in seen]
    content.append({"type": "text", "text": text})
    return json.dumps({"type": "user", "message": {"role": "user", "content": content}}) + "\n"


def read_events(lines):
    """From the output of claude: the last meme made (or None), what the model said, and the calls it made."""
    meme, answer, calls = None, "", []
    for line in lines:
        try:
            event = json.loads(line)
        except ValueError:
            continue
        content = event.get("message", {}).get("content")
        for block in content if isinstance(content, list) else []:
            if block.get("type") == "tool_use":
                calls.append((block["name"].removeprefix("mcp__il-mematore__"), block["input"]))
            elif block.get("type") == "tool_result" and isinstance(block.get("content"), list):
                for part in block["content"]:
                    if part.get("type") == "image":
                        meme = base64.b64decode(part["source"]["data"])
        if event.get("type") == "result":
            answer = event.get("result") or ""
            if event.get("is_error"):
                raise AskError(answer or event.get("subtype", "the model stopped with an error"))
    return meme, answer, calls


def ask_claude_code(request, photos=(), model="", timeout=300):
    """`photos` are PIL images. Returns (meme as JPEG or None, the model's answer, its tool calls)."""
    with tempfile.TemporaryDirectory(prefix="mematore-") as folder:
        try:
            done = subprocess.run(_command(model), input=_message(*_attach(request, photos, folder)),
                                  capture_output=True, text=True, timeout=timeout, cwd=folder)
        except subprocess.TimeoutExpired as e:
            raise AskError(f"the model did not finish in {timeout} seconds") from e
    meme, answer, calls = read_events(done.stdout.splitlines())
    if done.returncode and not (meme or answer):
        raise AskError(done.stderr.strip()[-600:] or f"claude exited with {done.returncode}")
    return meme, answer, calls


def ask_provider(request, photos=(), model="", key="", base_url="", timeout=300):
    """Like ask_claude_code, with any model: `model` is "provider:model", as Pydantic AI names them."""
    from pydantic_ai.exceptions import AgentRunError, ModelAuthenticationError

    async def go(folder):
        async with _model(model, key, base_url) as ready:
            return await asyncio.wait_for(_run(ready, *_attach(request, photos, folder)), timeout)
    try:
        with tempfile.TemporaryDirectory(prefix="mematore-") as folder:
            return asyncio.run(go(folder))
    except ModelAuthenticationError as e:
        raise AskError("the API key was refused: check that it is right, active, and of that provider") from e
    except AgentRunError as e:
        raise AskError(str(e)) from e
    except TimeoutError as e:
        raise AskError(f"the model did not finish in {timeout} seconds") from e


def _model(name, key, base_url):
    from pydantic_ai.exceptions import UserError
    from pydantic_ai.models import infer_model
    from pydantic_ai.providers import infer_provider_class

    given = {k: v for k, v in (("api_key", key), ("base_url", base_url)) if v}
    if ":" not in name:
        raise AskError('write the model as "provider:model"')
    try:
        return infer_model(name, provider_factory=lambda provider: infer_provider_class(provider)(**given))
    except UserError as e:
        if not key:
            raise AskError("this provider needs an API key, or the base URL if it runs on your computer") from e
        raise AskError(str(e)) from e
    except TypeError as e:
        raise AskError("this provider does not take " + " and ".join(given)) from e
    except (ImportError, ValueError) as e:   # its package is not installed, or there is no such provider
        raise AskError(str(e)) from e


async def _run(model, text, seen):
    """One request to the model, with the server running in this process."""
    from pydantic_ai import Agent, BinaryContent
    from pydantic_ai.mcp import MCPToolset
    from pydantic_ai.messages import ToolCallPart, ToolReturnPart
    from pydantic_ai.usage import UsageLimits

    from mematore import server

    agent = Agent(model, instructions=SYSTEM, toolsets=[MCPToolset(server.mcp, include_instructions=True)], retries=3,
                  model_settings={"max_tokens": 8000})
    result = await agent.run([*(BinaryContent(jpeg, media_type="image/jpeg") for jpeg in seen), text],
                             usage_limits=UsageLimits(request_limit=12))
    meme, calls = None, []
    for message in result.all_messages():
        for part in message.parts:
            if isinstance(part, ToolCallPart):
                calls.append((part.tool_name, part.args_as_dict()))
            elif isinstance(part, ToolReturnPart) and part.tool_name == "render_meme":
                for item in part.content if isinstance(part.content, list) else [part.content]:
                    if isinstance(item, BinaryContent):
                        meme = item.data
    return meme, result.output, calls
