import base64
import io

import pytest
from PIL import Image

from mematore import pictures
from mematore.pictures import load_picture
from mematore.render import RenderError, cutout, render


def png(size=(100, 100), color="red"):
    out = io.BytesIO()
    Image.new("RGBA", size, color).save(out, "PNG")
    return out.getvalue()


def opened(result):
    return Image.open(io.BytesIO(result)).convert("RGB")


def red(im, x, y):
    r, g, b = im.getpixel((round(x * im.width), round(y * im.height)))
    return r > 180 and g < 80 and b < 80


@pytest.fixture
def no_models(monkeypatch):
    """The sticker is the picture itself: the models are not needed to check where it goes."""
    monkeypatch.setattr(cutout, "cut_head", lambda im: (im, None))
    monkeypatch.setattr(cutout, "cut_subject", lambda im: im)


def test_a_picture_fills_every_box_of_its_character(templates, no_models):
    dog, photo = templates[1], load_picture("data:image/png;base64," + base64.b64encode(png()).decode())
    im = opened(render(dog, "boxes", ["", ""], [photo]))
    assert red(im, 0.15, 0.6) and red(im, 0.35, 0.6) and not red(im, 0.8, 0.3)


def test_an_object_stands_on_the_bottom_of_its_box(templates, no_models):
    photo = Image.new("RGBA", (100, 100), "red")
    im = opened(render(templates[1], "boxes", ["", ""], [None, photo]))
    assert red(im, 0.8, 0.47) and not red(im, 0.8, 0.12) and not red(im, 0.15, 0.6)


def test_pictures_only_where_the_template_has_room(templates, no_models):
    photo = Image.new("RGBA", (10, 10), "red")
    with pytest.raises(RenderError, match="can only go next to it"):
        render(templates[0], "ttbt", ["a", "b"], [photo])
    with pytest.raises(RenderError, match="takes 2 pictures, got 3. In order: the dog; the bone"):
        render(templates[1], "boxes", ["", ""], [photo] * 3)


def test_any_template_takes_a_picture_next_to_it_and_a_caption(templates):
    cat, wide = templates[0], Image.new("RGBA", (900, 300), "red")
    alone = opened(render(cat, "ttbt", ["hello", ""]))
    right, left = opened(render(cat, extra=wide)), opened(render(cat, extra=wide, position="left"))
    assert right.width == left.width and right.width > 1.9 * alone.width * right.height / alone.height
    assert red(right, 0.75, 0.5) and not red(right, 0.25, 0.5) and red(left, 0.25, 0.5)
    above, below = opened(render(cat, extra=wide, position="above")), opened(render(cat, extra=wide, position="below"))
    assert red(above, 0.5, 0.25) and not red(above, 0.5, 0.75) and red(below, 0.5, 0.75) and not red(below, 0.5, 0.25)
    captioned = opened(render(cat, extra=wide, caption="Quando è così… “davvero”"))
    assert captioned.width == right.width and captioned.height > right.height
    assert max(right.size) <= 1600
    with pytest.raises(RenderError, match="cannot draw"):
        render(cat, caption="😂")
    with pytest.raises(RenderError, match="nothing to add"):
        render(cat)


def test_a_file_is_found_by_path_or_by_name_and_phone_photos_are_upright(tmp_path, monkeypatch):
    exif = Image.Exif()
    exif[0x0112] = 6   # the camera was held upright, the pixels are on their side
    Image.new("RGB", (400, 200)).save(tmp_path / "me.jpg", exif=exif)
    monkeypatch.setenv("MEME_PHOTOS_DIR", str(tmp_path))
    assert load_picture("me.jpg").size == load_picture(str(tmp_path / "me.jpg")).size == (200, 400)


@pytest.mark.parametrize("source, message", [
    ("nope.jpg", "there is no file"),
    ("data:image/png;base64,@@@", "not valid base64"),
    ("data:text/plain;base64," + base64.b64encode(b"hello").decode(), "not a picture"),
    ("http://127.0.0.1/me.png", "not a public address"),
    ("http://169.254.169.254/latest", "not a public address"),
])
def test_what_cannot_be_read_explains_why(source, message, tmp_path, monkeypatch):
    monkeypatch.setenv("MEME_PHOTOS_DIR", str(tmp_path))
    with pytest.raises(RenderError, match=message):
        load_picture(source)


def test_a_redirect_cannot_lead_to_a_private_address(monkeypatch):
    import httpx
    real = httpx.Client
    reply = lambda request: httpx.Response(302, headers={"location": "http://127.0.0.1/secret"})
    monkeypatch.setattr(pictures.httpx, "Client", lambda **kw: real(transport=httpx.MockTransport(reply), **kw))
    monkeypatch.setattr(pictures.socket, "getaddrinfo",
                        lambda host, port: [(0, 0, 0, "", ("127.0.0.1" if host == "127.0.0.1" else "93.184.216.34", 0))])
    with pytest.raises(RenderError, match="not a public address"):
        load_picture("https://example.com/a.png")


def test_a_sticker_keeps_its_own_transparency(monkeypatch):
    im = Image.new("RGBA", (100, 100), (0, 0, 0, 0))
    im.paste((255, 0, 0, 255), (20, 30, 60, 90))
    monkeypatch.setattr(cutout, "subject_mask", lambda _: pytest.fail("no need to remove the background"))
    assert cutout.cut_subject(im).size == (40, 60)


def test_the_page_reads_the_meme_and_the_calls_from_the_models_output():
    import json

    import playground_ask

    def message(kind, *content):
        return json.dumps({"type": kind, "message": {"content": list(content)}})

    image = {"type": "image", "source": {"type": "base64", "data": base64.b64encode(b"jpeg").decode()}}
    lines = ["not json",
             message("assistant", {"type": "tool_use", "name": "mcp__il-mematore__render_meme", "input": {"slug": "x"}}),
             message("user", {"type": "tool_result", "content": [image]}),
             json.dumps({"type": "result", "result": "Done."})]
    assert playground_ask.read_events(lines) == (b"jpeg", "Done.", [("render_meme", {"slug": "x"})])
    with pytest.raises(playground_ask.AskError, match="no credit"):
        playground_ask.read_events([json.dumps({"type": "result", "is_error": True, "result": "no credit"})])
