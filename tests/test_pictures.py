import base64
import io

import pytest
from PIL import Image

from mematore import pictures
from mematore.pictures import load_picture
from mematore.render import RenderError, compose, cutout, render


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
    with pytest.raises(RenderError, match="no place for a picture"):
        render(templates[0], "ttbt", ["a", "b"], [photo])
    with pytest.raises(RenderError, match="takes 2 pictures, got 3. In order: the dog; the bone"):
        render(templates[1], "boxes", ["", ""], [photo] * 3)


def test_collage_puts_panels_side_by_side_or_stacked_with_a_caption():
    a, b = Image.new("RGBA", (300, 300), "red"), Image.new("RGBA", (600, 300), "blue")
    row, column = opened(compose([a, b])), opened(compose([a, b], direction="column"))
    assert row.width > 2.9 * row.height and column.height > 1.4 * column.width
    captioned = opened(compose([a, b], "Quando è così… “davvero”"))
    assert captioned.width == row.width and captioned.height > row.height
    assert max(opened(compose([a] * 4, direction="row")).size) <= 1600
    with pytest.raises(RenderError, match="cannot draw"):
        compose([a], "😂")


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
