"""The MCP server: exposes the search (mematore.rag) and the drawing (mematore.render) as tools.

    python -m mematore.server                 # stdio: the client starts it
    python -m mematore.server --http          # http://127.0.0.1:8000/mcp

When the HTTP server is reachable from the internet, set PUBLIC_URL to its address (https://...): it is then
accepted as a host, and clients can upload the user's photos to it.

No LLM in here: understanding the request and choosing among the candidates is up to whoever connects.
"""
import argparse
import os
import sys
import threading
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal
from urllib.parse import quote, urlsplit

from mcp.server import MCPServer
from mcp.server.apps import Apps
from mcp.server.mcpserver import Image
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.transport_security import TransportSecuritySettings
from mcp.types import ToolAnnotations
from pydantic import BaseModel, ConfigDict, Field
from starlette.requests import Request
from starlette.responses import PlainTextResponse

from . import uploads
from .catalog import load_templates
from .pictures import MAX_BYTES, load_picture
from .rag import DEFAULT_MODEL, Index
from .render import RenderError, blank, capacities, cutout, render

INSTRUCTIONS = """\
Il Mematore finds meme templates, writes texts on them and adds the user's own pictures.

Finding: people name a meme, describe its picture, or describe the situation they want a meme for.
search_memes returns the closest templates, which may all be wrong: judge them by what they show and what they are
for. Give it both the user's own words and a faithful English translation: names and catchphrases are found by the
former, the rest by the latter. Give it their language too: some memes only work in one language, and are left out for
who writes in another. If none convinces you, search again with different words. If the meme they want is not there,
say so instead of passing off another one. If the request is vague, propose up to 3 memes rather than asking.

Making: pick the template, put each text in the role it belongs to and call render_meme. Keep the user's words; if a
text does not fit, shorten it and say so. If they leave the texts to you, write them short.

Own pictures: decide from the request where each one goes, the user will not tell you in these words.
- In place of a character ("put my friend's face on him", "make him Drake") or as the object in the scene: the
  template's "pictures" places, passed as images in the order of those roles. search_memes with with_pictures=true
  returns only templates that have them.
- As someone or something facing or reacting to what the template shows ("Gordon Ramsay insulting Sasuke", with a
  template that only has Sasuke): pass it as extra_picture, which works on any template and shows it as a
  second panel. Choose its position from how the scene reads: right or left when the two face each other or one
  acts on the other (on the side the template opens to), below when it is the answer, the result or the "after",
  above when it comes first.
A line said about the whole scene usually goes in caption, above the image, and works on any template too.
A picture is a file path or file name on the user's computer, a web address or a data URI.

Photos attached to the chat:
- If you can fill the "attachments" argument with them, do that.
- Otherwise, if you have the new_upload_link tool and can run code: get a link, upload the attached file to it from
  your code sandbox (attachments may be in /mnt/user-data/uploads), and pass the returned "upload:..." id as
  the picture. If the sandbox cannot reach the address, tell the user to turn on network access for code execution
  and allow that domain.
- Otherwise say you cannot pass the attachment, and ask for a link or the name of a file on their computer.
"""

# Where the images of the dataset are published, for clients that show a picture from its address.
IMAGES_URL = os.environ.get("MEME_IMAGES_URL", "https://wornairz.github.io/meme-dataset/images/")

_lock = threading.Lock()


@lru_cache(maxsize=1)
def _templates():
    return {t.slug: t for t in load_templates()}


@lru_cache(maxsize=1)
def _load_index():
    return Index(list(_templates().values()), os.environ.get("EMBEDDING_MODEL", DEFAULT_MODEL))


def _index():
    with _lock:
        return _load_index()


def _template(slug):
    if slug not in _templates():
        raise ToolError(f"There is no template '{slug}'. Use a slug returned by search_memes.")
    return _templates()[slug]


# Over HTTP the caller is not on this computer: it must not name files on it.
_local_files = True


def _summary(t):
    out = {"slug": t.slug, "name": t.name, "description": t.description, "usage": t.usage,
           "image_url": IMAGES_URL + quote(t.image.name)}
    if t.language:
        out["language"] = t.language
    if t.pictures:
        out["pictures"] = [p.role for p in t.pictures]
    return out


class Attachment(BaseModel):
    """A file the user attached to the chat, in the shape of openai/fileParams."""
    model_config = ConfigDict(extra="forbid")
    download_url: str
    file_id: str
    mime_type: str = ""
    file_name: str = ""


ATTACHMENTS = Field(description="Photos the user attached in chat, filled by the client. Refer to them as "
                                '"attachment:1", "attachment:2". Leave empty if your client does not fill it')
# Tells the apps that support it which argument takes the files of the chat.
FILE_PARAMS = {"openai/fileParams": ["attachments"]}


def _picture(source, attachments):
    number = source.strip().removeprefix("attachment:")
    if number != source.strip():
        if not (number.isdigit() and 0 < int(number) <= len(attachments)):
            raise ToolError(f"There is no {source.strip()}: {len(attachments)} files were attached")
        source = attachments[int(number) - 1].download_url
        # What the client attached is an address: never a file of this computer.
        return load_picture(source, local_files=False)
    return load_picture(source, _local_files)


def _pictures(sources, attachments=()):
    return [_picture(s, attachments) if s.strip() else None for s in sources or []]


READ_ONLY = ToolAnnotations(read_only_hint=True, open_world_hint=False)

# Chat apps keep the pictures returned by a tool folded away: this view shows the finished meme in the chat.
VIEWER = "ui://il-mematore/meme.html"
apps = Apps()
apps.add_html_resource(VIEWER, Path(__file__).with_name("viewer.html").read_text(encoding="utf-8"))


@apps.tool(resource_uri=VIEWER, annotations=READ_ONLY, structured_output=False, meta=FILE_PARAMS)
def render_meme(
    slug: Annotated[str, Field(description="The template, as returned by search_memes")],
    layout: Annotated[Literal["ttbt", "boxes"] | None,
                      Field(description="One of the layouts of that template. Leave out to write no text on it")] = None,
    texts: Annotated[list[str], Field(description='One text per role of the layout, in the same order. "" leaves one empty')] = [],
    images: Annotated[list[str], Field(description="The user's own pictures, one per role in the template's "
                                       '"pictures", in order: file path or name, web address, data URI, '
                                       '"upload:..." or "attachment:N". "" leaves that place as it is')] = [],
    extra_picture: Annotated[str, Field(description="A user's picture to show as a second panel next to the "
                                                    "template, background included: same forms as images")] = "",
    position: Annotated[Literal["right", "left", "above", "below"],
                        Field(description="Where extra_picture goes, seen from the template")] = "right",
    caption: Annotated[str, Field(description="A line on a white band above the whole meme, in normal case")] = "",
    attachments: Annotated[list[Attachment], ATTACHMENTS] = [],
) -> list:
    """Make the meme: texts on a template, the user's pictures in it or next to it, a caption above. Returns it.
    Do not describe the result: it is shown."""
    try:
        template = _template(slug)
        if attachments and not images and not extra_picture:   # not said where: inside if there is room
            if template.pictures:
                images = [f"attachment:{n}" for n in range(1, len(attachments) + 1)]
            else:
                extra_picture = "attachment:1"
        result = render(template, layout, texts, _pictures(images, attachments),
                        _picture(extra_picture, attachments) if extra_picture.strip() else None, position, caption)
        return [Image(data=result, format="jpeg")]
    except RenderError as e:
        raise ToolError(str(e)) from e


mcp = MCPServer("il-mematore", title="Il Mematore", instructions=INSTRUCTIONS, extensions=[apps])


@mcp.tool(annotations=READ_ONLY)
def search_memes(
    query: Annotated[str, Field(description="The request in the user's own words and language, as they wrote it", min_length=1)],
    english: Annotated[str, Field(description="The same request translated into English, or the same text if it is "
                                              "already in English", min_length=1)],
    language: Annotated[str, Field(description="Two-letter code of the language the user writes in, such as it or pt. "
                                               "If they ask for a meme of another country, the code of its language")],
    n: Annotated[int, Field(description="How many candidates to return", ge=1, le=20)] = 10,
    with_pictures: Annotated[bool, Field(description="Only templates where the user's picture can go inside")] = False,
) -> list[dict]:
    """Search the meme templates by meaning. Returns the closest ones, best first, with the texts each one takes."""
    found = [t for t, _ in _index().search(query, english, len(_templates()) if with_pictures else n, language)]
    if with_pictures:
        found = [t for t in found if t.pictures][:n]
    return [{**_summary(t), "layouts": t.roles()} for t in found]


@mcp.tool(annotations=READ_ONLY, structured_output=False)
def get_template(slug: Annotated[str, Field(description="A slug returned by search_memes")]) -> list:
    """Show one template: its picture and, for each layout, the texts it takes, in order, and how long they can be."""
    t = _template(slug)
    layouts = {name: [{"role": r, "max_chars": c} for r, c in zip(roles, capacities(t, name))]
               for name, roles in t.roles().items()}
    return [{**_summary(t), "aliases": t.aliases, "layouts": layouts}, Image(data=blank(t), format="jpeg")]


def _public_url():
    return os.environ.get("PUBLIC_URL", "").rstrip("/")


def new_upload_link(
    count: Annotated[int, Field(description="How many photos to upload", ge=1, le=4)] = 1,
) -> list[dict]:
    """For photos the user attached to the chat: get one-time links to upload them to, from your code sandbox.
    Then pass each "picture" id to render_meme. Links and photos are forgotten after 30 minutes."""
    out = []
    for _ in range(count):
        token = uploads.new_link()
        url = f"{_public_url()}/upload/{token}"
        out.append({"picture": f"upload:{token}", "upload_url": url,
                    "command": f"curl -sS --fail-with-body -T <path of the attached file> {url}"})
    return out


@mcp.custom_route("/upload/{token}", methods=["PUT"])
async def receive_upload(request: Request):
    token = request.path_params["token"]
    if not uploads.awaited(token):
        return PlainTextResponse("unknown, expired or already used link", 404)
    data = bytearray()
    async for chunk in request.stream():
        data += chunk
        if len(data) > MAX_BYTES:
            return PlainTextResponse("the picture is bigger than 20 MB", 413)
    if not data or not uploads.put(token, data):
        return PlainTextResponse("nothing received", 400)
    return PlainTextResponse("ok")


def _serve_http(host, port):
    security = None
    if _public_url():
        public = urlsplit(_public_url())
        mcp.add_tool(new_upload_link, annotations=ToolAnnotations(open_world_hint=False), meta=None)
        security = TransportSecuritySettings(
            allowed_hosts=[public.netloc, "127.0.0.1:*", "localhost:*"],
            allowed_origins=[f"{public.scheme}://{public.netloc}", "http://127.0.0.1:*", "http://localhost:*"])
    # Plain JSON answers, no event stream: some proxies and tunnels do not carry one.
    mcp.run(transport="streamable-http", host=host, port=port, stateless_http=True, json_response=True,
            transport_security=security)


def _warm_up():
    _index()
    for name in cutout.MODELS:
        try:
            cutout.model_path(name)
        except Exception as e:   # offline: the download is tried again when a picture needs it
            print(f"il-mematore: could not download {name}: {e}", file=sys.stderr)


def main():
    ap = argparse.ArgumentParser(prog="python -m mematore.server")
    ap.add_argument("--http", action="store_true", help="serve over HTTP instead of stdio")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    _templates()  # fail now, not at the first request, if the dataset is missing
    # The models take a while to load or download: start now, without making the client wait to connect.
    threading.Thread(target=_warm_up, daemon=True).start()
    global _local_files
    _local_files = not a.http
    if a.http:
        _serve_http(a.host, a.port)
    else:
        mcp.run()


if __name__ == "__main__":
    main()
