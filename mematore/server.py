"""The MCP server: exposes the search (mematore.rag) and the drawing (mematore.render) as tools.

    python -m mematore.server                 # stdio: the client starts it
    python -m mematore.server --http          # http://127.0.0.1:8000/mcp

No LLM in here: understanding the request and choosing among the candidates is up to whoever connects.
"""
import argparse
import os
import sys
import threading
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal
from urllib.parse import quote

from mcp.server import MCPServer
from mcp.server.apps import Apps
from mcp.server.mcpserver import Image
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import BaseModel, Field

from .catalog import load_templates
from .pictures import load_picture
from .rag import DEFAULT_MODEL, Index
from .render import RenderError, blank, capacities, compose, cutout, meme, render

INSTRUCTIONS = """\
Il Mematore finds meme templates, writes texts on them and adds the user's own pictures.

Finding: people name a meme, describe its picture, or describe the situation they want a meme for.
search_memes returns the closest templates, which may all be wrong: judge them by what they show and what they are
for. If none convinces you, search again with different words, in English too. If the meme they want is not there,
say so instead of passing off another one. If the request is vague, propose up to 3 memes rather than asking.

Making: pick the template, put each text in the role it belongs to and call render_meme. Keep the user's words; if a
text does not fit, shorten it and say so. If they leave the texts to you, write them short.

Own pictures: there are two ways, and they can be combined.
- Inside a template ("put my friend's face on him"): only templates that list "pictures" allow it; search with
  with_pictures=true to get only those. Pass the pictures to render_meme in the order of those roles. If the meme
  they want has none, say so and offer to put the picture beside it.
- Beside a meme or other pictures, with an optional caption above: make_collage.
A picture is a file path or file name on the user's computer, a web address or a data URI. You cannot pass an image
attached to the chat to these tools: ask the user for the file's name or path (or a link).
"""

# Where the images of the dataset are published, for clients that show a picture from its address.
IMAGES_URL = os.environ.get("MEME_IMAGES_URL", "https://wornairz.github.io/meme-dataset/images/")

_lock = threading.Lock()


@lru_cache(maxsize=1)
def _templates():
    return {t.slug: t for t in load_templates()}


@lru_cache(maxsize=1)
def _load_index():
    return Index(list(_templates().values()), os.environ.get("MEMATORE_EMBEDDINGS", DEFAULT_MODEL))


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
    if t.pictures:
        out["pictures"] = [p.role for p in t.pictures]
    return out


def _pictures(sources):
    return [load_picture(s, _local_files) if s.strip() else None for s in sources or []]


READ_ONLY = ToolAnnotations(read_only_hint=True, open_world_hint=False)

# Chat apps keep the pictures returned by a tool folded away: this view shows the finished meme in the chat.
VIEWER = "ui://il-mematore/meme.html"
apps = Apps()
apps.add_html_resource(VIEWER, Path(__file__).with_name("viewer.html").read_text(encoding="utf-8"))


@apps.tool(resource_uri=VIEWER, annotations=READ_ONLY, structured_output=False)
def render_meme(
    slug: Annotated[str, Field(description="The template, as returned by search_memes")],
    layout: Annotated[Literal["ttbt", "boxes"], Field(description="One of the layouts of that template")],
    texts: Annotated[list[str], Field(description='One text per role of the layout, in the same order. "" leaves one empty')],
    images: Annotated[list[str], Field(description="The user's own pictures, one per role in the template's "
                                       '"pictures", in order: file path or name, web address or data URI. '
                                       '"" leaves that place as it is')] = [],
) -> list:
    """Make the meme: write the texts on a template, optionally with the user's pictures in it, and return it.
    Do not describe the result: it is shown."""
    try:
        return [Image(data=render(_template(slug), layout, texts, _pictures(images)), format="jpeg")]
    except RenderError as e:
        raise ToolError(str(e)) from e


class Panel(BaseModel):
    """One piece of a collage: either a picture of the user (image) or a meme template (slug)."""
    image: str = Field("", description="A picture of the user: file path or name, web address or data URI")
    slug: str = Field("", description="A meme template, as returned by search_memes")
    layout: Literal["ttbt", "boxes", ""] = Field("", description="For a template with texts: one of its layouts")
    texts: list[str] = Field([], description="The texts of that layout, in order")
    images: list[str] = Field([], description="Pictures to put inside the template, as in render_meme")


def _panel(p):
    if bool(p.image.strip()) == bool(p.slug.strip()):
        raise ToolError("Each panel needs either image or slug, not both.")
    if p.slug:
        return meme(_template(p.slug), p.layout or None, p.texts, _pictures(p.images))
    if p.texts or p.layout or p.images:
        raise ToolError("layout, texts and images go only with a slug. For words over a picture use the caption.")
    return load_picture(p.image, _local_files)


@apps.tool(resource_uri=VIEWER, annotations=READ_ONLY, structured_output=False)
def make_collage(
    panels: Annotated[list[Panel], Field(description="The pieces, from left to right or top to bottom",
                                         min_length=1, max_length=4)],
    caption: Annotated[str, Field(description="Text on a white band above everything, as in a social media post")] = "",
    direction: Annotated[Literal["row", "column"], Field(description="Side by side, or stacked")] = "row",
) -> list:
    """Put memes and the user's pictures next to each other, with an optional caption above, and return the result.
    Do not describe it: it is shown."""
    try:
        return [Image(data=compose([_panel(p) for p in panels], caption, direction), format="jpeg")]
    except RenderError as e:
        raise ToolError(str(e)) from e


mcp = MCPServer("il-mematore", title="Il Mematore", instructions=INSTRUCTIONS, extensions=[apps])


@mcp.tool(annotations=READ_ONLY)
def search_memes(
    query: Annotated[str, Field(description="What the meme shows or when it is used, in any language", min_length=1)],
    n: Annotated[int, Field(description="How many candidates to return", ge=1, le=20)] = 10,
    with_pictures: Annotated[bool, Field(description="Only templates where the user's picture can go inside")] = False,
) -> list[dict]:
    """Search the meme templates by meaning. Returns the closest ones, best first, with the texts each one takes."""
    found = [t for t, _ in _index().search(query, len(_templates()) if with_pictures else n)]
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
        mcp.run(transport="streamable-http", host=a.host, port=a.port, stateless_http=True)
    else:
        mcp.run()


if __name__ == "__main__":
    main()
