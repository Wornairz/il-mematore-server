import io

import numpy as np
import pytest
from PIL import Image, ImageChops, ImageDraw

from mematore.render import CLASSIC, PLAIN, RenderError, _base, _fit_caption, _style, blank, capacities, meme, render


def picture(result):
    return Image.open(io.BytesIO(result)).convert("RGB")


def test_small_images_are_enlarged_and_text_is_drawn_where_it_belongs(templates):
    cat, _ = templates
    im, empty = picture(render(cat, "ttbt", ["hello", ""])), picture(blank(cat))
    assert im.size == empty.size == (800, 533)
    half = (0, 266, 800, 533)
    assert im.crop((0, 0, 800, 266)).tobytes() != empty.crop((0, 0, 800, 266)).tobytes()
    assert im.crop(half).tobytes() == empty.crop(half).tobytes()


def test_black_text_on_a_white_area(templates):
    colors = {c for _, c in picture(render(templates[1], "boxes", ["hello", ""])).convert("L").getcolors()}
    assert min(colors) < 20


def test_a_text_up_to_the_declared_capacity_fits_and_a_longer_one_explains(templates):
    dog = templates[1]
    room = capacities(dog, "boxes")
    assert room[0] > room[1]
    render(dog, "boxes", [("others " * 200)[:room[0] - 10], ""])
    with pytest.raises(RenderError, match=r"text 2 \(the tag\) does not fit.*about \d+ fit"):
        render(dog, "boxes", ["ok", "this text really does not fit"])


@pytest.mark.parametrize("layout, texts, message", [
    ("ttbt", ["a", "b"], "no 'ttbt' layout, only: boxes"),
    ("boxes", ["a"], "takes 2 texts, got 1. In order: the sign; the tag"),
    ("boxes", ["", " "], "empty"),
    ("boxes", ["hello 😂", ""], "cannot draw: 😂"),
])
def test_errors_say_how_to_fix_the_call(templates, layout, texts, message):
    with pytest.raises(RenderError, match=message):
        render(templates[1], layout, texts)


def caption(text, template, faces=()):
    return _fit_caption(text, template.slots("ttbt")[0], (592, 800), CLASSIC, faces)


def test_a_top_text_is_big_and_never_leaves_a_word_alone(templates):
    px, lines = caption("WHEN YOU FIND OUT THAT THE MEETING COULD HAVE BEEN AN EMAIL", templates[0])
    assert px > 0.06 * 592 and len(lines) == 2
    assert min(map(len, lines)) > 0.7 * max(map(len, lines))
    assert caption("ONE\nTWO THREE FOUR", templates[0])[1] == ["ONE", "TWO THREE FOUR"]


def test_a_top_text_gets_smaller_rather_than_cover_a_face(templates):
    text = "WHEN THE TEACHER SAYS THE EXAM IS EASY"
    px, lines = caption(text, templates[0])
    smaller, one = caption(text, templates[0], faces=[(246, 70, 100, 120)])
    assert len(lines) == 2 and len(one) == 1 and smaller < px


def test_top_and_bottom_have_similar_sizes(templates, monkeypatch):
    sizes = []
    monkeypatch.setattr("mematore.render._write", lambda image, slot, px, lines, style: sizes.append(px))
    render(templates[0], "ttbt", ["me", "me too, but with a much longer explanation that goes on and on for three lines"])
    assert max(sizes) <= 1.36 * min(sizes)


def test_waiting_skeleton_captions_stay_in_the_preview_bands(templates, tmp_path):
    template = templates[0]
    template.image = tmp_path / "portrait.png"
    Image.new("RGB", (298, 403), "navy").save(template.image)
    texts = ["Io che aspetto che la dieta faccia effetto", "Dopo due giorni"]
    result = meme(template, "ttbt", texts).convert("RGB")
    ink = ImageChops.difference(result, _base(template).convert("RGB"))
    w, h = result.size
    band = round(h * 0.16)
    assert ink.crop((0, 0, w, band)).getbbox()
    assert ink.crop((0, h - band, w, h)).getbbox()
    assert ink.crop((0, band, w, h - band)).getbbox() is None


@pytest.mark.parametrize("template_index", [0, 1])
def test_accented_lines_stay_inside_a_tight_box(templates, template_index):
    template = templates[template_index]
    template.layout = {"boxes": [{"role": "the label", "x": 0.1, "y": 0.2, "w": 0.15, "h": 0.12}]}
    result = meme(template, "boxes", ["JE SUIS LÀ\nAPRÈS ÇA"]).convert("RGB")
    ink = ImageChops.difference(result, _base(template).convert("RGB"))
    left, top, right, bottom = ink.getbbox()
    assert 80 <= left < right <= 200
    assert 107 <= top < bottom <= 170


def test_classic_text_on_pictures_and_plain_text_on_blank_space(templates):
    cat, dog = templates
    assert _style(_base(cat), cat.slots("ttbt")[0]) is CLASSIC
    assert _style(_base(dog), dog.slots("boxes")[0]) is PLAIN
    assert CLASSIC.upper and not PLAIN.upper


def test_text_in_a_tilted_box_is_tilted(templates):
    dog = templates[1]
    box = {"role": "the sheet", "x": 0.1, "y": 0.1, "w": 0.6, "h": 0.6}
    heights = {}
    for angle in (0, 20, -20):
        dog.layout = {"boxes": [{**box, "angle": angle}]}
        ink = np.asarray(picture(render(dog, "boxes", ["a long straight line"])).convert("L")) < 100
        rows, cols = np.nonzero(ink)
        left, right = cols < np.median(cols), cols > np.median(cols)
        heights[angle] = rows[left].mean() - rows[right].mean()   # how much higher the right end is
    assert abs(heights[0]) < 10 < heights[20] and heights[-20] < -10


def test_a_longer_text_is_smaller_even_with_room_to_spare(templates, monkeypatch):
    sizes = []
    monkeypatch.setattr("mematore.render._write", lambda image, slot, px, lines, style: sizes.append(px))
    dog = templates[1]
    dog.layout = {"boxes": [{"role": "the wall", "x": 0, "y": 0, "w": 1, "h": 1}]}
    for text in ("short", "a text of some forty characters, or so..", "a much longer text " * 6):
        render(dog, "boxes", [text])
    assert sizes == sorted(sizes, reverse=True) and len(set(sizes)) == 3


def test_a_dark_corner_does_not_turn_a_sheet_into_a_picture(templates):
    dog = templates[1]
    base = _base(dog)
    slot = dog.slots("boxes")[0]
    ImageDraw.Draw(base).rectangle((slot.x * base.width, slot.y * base.height,
                                    (slot.x + slot.w / 5) * base.width, (slot.y + slot.h / 2) * base.height), "black")
    assert _style(base, slot) is PLAIN
