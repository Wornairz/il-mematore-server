"""Read the picture a user wants in a meme: a file on this computer, a web address, a data URI or an upload."""
import base64
import io
import ipaddress
import os
import socket
from pathlib import Path
from urllib.parse import urljoin, urlsplit

import httpx
from pi_heif import register_heif_opener
from PIL import Image, ImageOps

from . import uploads
from .render import MAX_SIDE, RenderError

MAX_BYTES = 20 * 1024 * 1024
register_heif_opener()   # HEIC, the format of iPhone photos


def photo_dirs():
    """Where a file given by name alone is looked for."""
    custom = os.environ.get("MEME_PHOTOS_DIR")
    return [Path(custom)] if custom else [Path.home() / d for d in ("Downloads", "Desktop", "Pictures")]


def load_picture(source, local_files=True):
    """The picture as an RGBA image, upright and no bigger than a meme."""
    source = source.strip()
    if source.startswith("data:"):
        data = _from_data_uri(source)
    elif source.startswith("upload:"):
        data = uploads.get(source.removeprefix("upload:"))
        if data is None:
            raise RenderError(f"nothing was uploaded as '{source}', or it expired: ask for a new link")
    elif source.lower().startswith(("http://", "https://")):
        data = _download(source)
    elif local_files:
        data = _read(source)
    else:
        raise RenderError("this server takes pictures only as web addresses or data URIs, not as file paths")
    return read_picture(data, source[:80])


def read_picture(data, name="the file"):
    """Like load_picture, for a picture already in memory."""
    try:
        with Image.open(io.BytesIO(data)) as im:
            im.thumbnail((MAX_SIDE, MAX_SIDE))   # before anything else: big photos take a lot of memory
            return ImageOps.exif_transpose(im).convert("RGBA")
    except (OSError, ValueError, Image.DecompressionBombError) as e:
        raise RenderError(f"'{name}' is not a picture I can read: use JPG, PNG, WebP, HEIC or GIF") from e


def _from_data_uri(uri):
    head, _, body = uri.partition(",")
    if not head.endswith(";base64") or len(body) > MAX_BYTES * 4 // 3:
        raise RenderError("a data URI must be base64 and at most 20 MB")
    try:
        return base64.b64decode(body, validate=True)
    except ValueError as e:
        raise RenderError("the data URI is not valid base64") from e


def _read(name):
    path = Path(name.removeprefix("file://")).expanduser()
    if not path.is_absolute():
        path = next((d / path for d in photo_dirs() if (d / path).is_file()), path)
    try:
        if not path.is_file():
            raise RenderError(f"there is no file '{name}'. Give the full path, or the name of a file in: "
                              + ", ".join(map(str, photo_dirs())))
        if path.stat().st_size > MAX_BYTES:
            raise RenderError(f"'{name}' is bigger than 20 MB")
        return path.read_bytes()
    except OSError as e:
        raise RenderError(f"cannot read '{name}': {e.strerror}") from e


def _public(url):
    """Refuse addresses of this computer or of its network: the server must not be a way in."""
    host = urlsplit(url).hostname
    try:
        addresses = {info[4][0] for info in socket.getaddrinfo(host, None)}
    except (OSError, UnicodeError) as e:
        raise RenderError(f"cannot find the site '{host}'") from e
    if not all(ipaddress.ip_address(a.split("%")[0]).is_global for a in addresses):
        raise RenderError(f"'{host}' is not a public address")


def _download(url):
    try:
        with httpx.Client(timeout=20, headers={"User-Agent": "il-mematore"}) as client:
            for _ in range(5):
                _public(url)
                with client.stream("GET", url) as response:
                    if response.is_redirect:
                        url = urljoin(url, response.headers["location"])
                        continue
                    response.raise_for_status()
                    data = bytearray()
                    for chunk in response.iter_bytes():
                        data += chunk
                        if len(data) > MAX_BYTES:
                            raise RenderError("the picture at that address is bigger than 20 MB")
                    return bytes(data)
        raise RenderError("that address redirects too many times")
    except httpx.HTTPError as e:
        raise RenderError(f"cannot download the picture: {e}") from e
