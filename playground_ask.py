"""Ask for a meme in plain words, with photos, as in a chat: a real model picks the template and calls the server.

The model is Claude Code run headless (`claude -p`), so it needs no API key: it uses the account Claude Code is
signed in to. It reaches the same MCP server, with the same instructions, that Claude Desktop uses.
"""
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
You make memes for the user with the il-mematore tools. They write in Italian: answer in Italian, in one or two short
sentences. Do what they ask without asking for confirmation; if they leave the words to you, write them.
"""
# What the server needs from the environment of the page.
PASSED = ("MEME_DATASET_DIR", "MEMATORE_EMBEDDINGS", "FASTEMBED_CACHE_PATH")


class AskError(RuntimeError):
    pass


def available():
    return shutil.which("claude") is not None


def _command(folder):
    server = {"command": sys.executable, "args": ["-m", "mematore.server"],
              "env": {"PYTHONPATH": str(ROOT), **{k: os.environ[k] for k in PASSED if k in os.environ}}}
    return ["claude", "-p", "--model", os.environ.get("MEMATORE_MODEL", "sonnet"),
            "--input-format", "stream-json", "--output-format", "stream-json", "--verbose",
            # Only our server: none of the user's tools, settings or other connectors.
            "--mcp-config", json.dumps({"mcpServers": {"il-mematore": server}}), "--strict-mcp-config",
            "--tools", "", "--allowedTools", "mcp__il-mematore", "--setting-sources", "",
            "--disable-slash-commands", "--no-session-persistence", "--system-prompt", SYSTEM]


def _message(request, photos, folder):
    """The user's turn: the photos to look at, and where the server can find them."""
    content, where = [], []
    for n, picture in enumerate(photos, 1):
        path = Path(folder) / f"photo{n}.png"
        picture.save(path)
        small = picture.convert("RGB")
        small.thumbnail((800, 800))
        jpeg = io.BytesIO()
        small.save(jpeg, "JPEG")
        content.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                                    "data": base64.b64encode(jpeg.getvalue()).decode()}})
        where.append(f"photo {n}: {path}")
    text = request + ("\n\n(Attached, saved on this computer. " + "; ".join(where) + ")" if where else "")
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


def ask(request, photos=(), timeout=300):
    """`photos` are PIL images. Returns (meme as JPEG or None, the model's answer, its tool calls)."""
    with tempfile.TemporaryDirectory(prefix="mematore-") as folder:
        try:
            done = subprocess.run(_command(folder), input=_message(request, photos, folder), capture_output=True,
                                  text=True, timeout=timeout, cwd=folder)
        except subprocess.TimeoutExpired as e:
            raise AskError(f"the model did not finish in {timeout} seconds") from e
    meme, answer, calls = read_events(done.stdout.splitlines())
    if done.returncode and not (meme or answer):
        raise AskError(done.stderr.strip()[-600:] or f"claude exited with {done.returncode}")
    return meme, answer, calls
