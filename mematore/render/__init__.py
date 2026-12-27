"""Draw on a template: texts and the user's pictures. No search, no LLM."""
import io
import math
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageStat

from . import cutout

FONT = str(Path(__file__).with_name("fonts") / "Anton-Regular.ttf")
CAPTION_FONT = str(Path(__file__).with_name("fonts") / "Inter-Regular.otf")
MIN_SIDE, MAX_SIDE = 800, 1600   # the longer side of the result
MIN_FONT, MAX_FONT = 0.022, 0.11  # font size, as a fraction of the longer / shorter side
GAP = 10              # white space between the template and the picture beside it
CAPTION_CHARS = 200   # about four lines


class RenderError(ValueError):
    """The texts cannot be drawn as asked. The message says how to fix them."""


@lru_cache(maxsize=256)
def _font(size, path=FONT):
    return ImageFont.truetype(path, size)


def _size(template):
    with Image.open(template.image) as im:
        w, h = im.size
    longer = max(w, h)
    k = min(max(longer, MIN_SIDE), MAX_SIDE) / longer
    return round(w * k), round(h * k)


def _wrap(text, font, width):
    """Lines that fit the width, or None if a single word is too wide."""
    lines = []
    for paragraph in text.split("\n"):
        line = ""
        for word in paragraph.split():
            if font.getlength(word) > width:
                return None
            longer = f"{line} {word}".strip()
            if font.getlength(longer) <= width:
                line = longer
            else:
                lines.append(line)
                line = word
        lines.append(line)
    return lines


def _line_height(size):
    return round(size * 1.18)


def _stroke(size):
    return max(1, round(size / 14))


def _font_range(size):
    W, H = size
    lo = max(10, round(max(W, H) * MIN_FONT))
    return lo, max(lo, round(min(W, H) * MAX_FONT))


def _lines_at(text, slot, size, px):
    """The lines of the text at that font size, or None if they don't fit in the slot."""
    pad = 2 * _stroke(px)
    lines = _wrap(text, _font(px), slot.w * size[0] - pad)
    return lines if lines and len(lines) * _line_height(px) <= slot.h * size[1] - pad else None


def _fit(text, slot, size):
    """The font size and the lines to use in the slot, or None if not even the smallest font fits."""
    lo, hi = _font_range(size)
    best = next(((px, lines) for px in range(hi, lo - 1, -1) if (lines := _lines_at(text, slot, size, px))), None)
    if best and slot.valign != "middle" and len(best[1]) > 1:
        # Captions sit where faces often are: a slightly smaller font that saves a line covers less.
        for px in range(best[0] - 1, max(lo, round(best[0] * 0.7)) - 1, -1):
            lines = _lines_at(text, slot, size, px)
            if lines and len(lines) < len(best[1]):
                best = px, lines
                break
    return best and (best[0], _balance(text, best[1], _font(best[0])))


def _balance(text, lines, font):
    """Break the text in the same number of lines, but of similar width: no single word left at the end."""
    if len(lines) < 2 or "\n" in text:
        return lines
    lo, hi = max(font.getlength(w) for w in text.split()), max(font.getlength(x) for x in lines)
    while hi - lo > 2:
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if len(_wrap(text, font, mid)) <= len(lines) else (mid, hi)
    return _wrap(text, font, hi)


def capacity(slot, size):
    """Roughly how many characters fit in the slot, at the smallest font."""
    words = ("PAROLA COME TANTE ALTRE " * 40).split()
    smallest = _font_range(size)[0]
    lo, hi = 0, len(words)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        lo, hi = (mid, hi) if _lines_at(" ".join(words[:mid]), slot, size, smallest) else (lo, mid - 1)
    return len(" ".join(words[:lo]))


def capacities(template, layout):
    size = _size(template)
    return [capacity(s, size) for s in template.slots(layout)]


@lru_cache(maxsize=1024)
def _drawable(ch, path=FONT):
    f = _font(40, path)
    return ch.isspace() or bytes(f.getmask(ch)) != bytes(f.getmask("\uffff"))


def _colors(base, box):
    """Black on a flat light area, otherwise white with a black outline."""
    grey = ImageStat.Stat(base.convert("L").crop(box))
    return ("black", None) if grey.mean[0] > 200 and grey.stddev[0] < 30 else ("white", "black")


def _overlay(base, slots, texts):
    W, H = base.size
    layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    problems = []
    for n, (slot, text) in enumerate(zip(slots, texts), 1):
        text = text.strip().upper()
        if not text:
            continue
        bad = sorted({c for c in text if not _drawable(c)})
        if bad:
            problems.append(f"text {n} has characters the font cannot draw: {' '.join(bad)}")
            continue
        fit = _fit(text, slot, base.size)
        if not fit:
            problems.append(f"text {n} ({slot.role}) does not fit: it has {len(text)} characters, "
                            f"about {capacity(slot, base.size)} fit, and very long words may not")
            continue
        px, lines = fit
        x, y, w, h = slot.x * W, slot.y * H, slot.w * W, slot.h * H
        fill, outline = _colors(base, (int(x), int(y), max(int(x) + 1, int(x + w)), max(int(y) + 1, int(y + h))))
        lh = _line_height(px)
        free = h - lh * len(lines)
        cy = y + {"top": 0, "middle": free / 2, "bottom": free}[slot.valign] + lh / 2
        for line in lines:
            draw.text((x + w / 2, cy), line, font=_font(px), fill=fill, anchor="mm",
                      stroke_width=_stroke(px) if outline else 0, stroke_fill=outline)
            cy += lh
    if problems:
        raise RenderError("; ".join(problems))
    return layer


def render(template, layout=None, texts=(), pictures=(), beside=None, side="right", caption=""):
    """Returns the meme as JPEG bytes. `texts` follows template.slots(layout); "" leaves a slot empty.

    `pictures` follows template.pictures: an RGBA image to paste in that place, or None to leave it as it is.
    Any template can also take `beside`, an image shown as a second panel on that `side`, and a `caption` above."""
    return _jpeg(meme(template, layout, texts, pictures, beside, side, caption))


def meme(template, layout=None, texts=(), pictures=(), beside=None, side="right", caption=""):
    """Like render, but returns the image."""
    try:
        slots = template.slots(layout) if layout else []
    except ValueError as e:
        raise RenderError(str(e)) from e
    if layout and len(texts) != len(slots):
        raise RenderError(f"{layout} takes {len(slots)} texts, got {len(texts)}. In order: "
                          + "; ".join(s.role for s in slots))
    if texts and not layout:
        raise RenderError("say which layout the texts are for: " + " or ".join(template.layout))
    if pictures and not template.pictures:
        raise RenderError(f"{template.slug} has no place inside it for a picture: put the picture beside it")
    if len(pictures) > len(template.pictures):
        raise RenderError(f"{template.slug} takes {len(template.pictures)} pictures, got {len(pictures)}. In order: "
                          + "; ".join(p.role for p in template.pictures))
    if not (any(t.strip() for t in texts) or any(pictures) or beside or caption.strip()):
        raise RenderError("nothing to add: all the texts are empty and there is no picture or caption")
    image = _base(template)
    for place, picture in zip(template.pictures, pictures):
        if picture:
            sticker, face = _sticker(picture, place.kind)
            for box in place.boxes:
                _paste(image, place.kind, box, sticker, face)
    image = Image.alpha_composite(image, _overlay(image, slots, texts))
    if beside:
        image = _join(image, _panel(beside, image.width, image.height), side)
    image = _captioned(image, caption)
    if max(image.size) > MAX_SIDE:
        k = MAX_SIDE / max(image.size)
        image = image.resize((int(image.width * k), int(image.height * k)), Image.LANCZOS)
    return image


def blank(template):
    """The template with no texts, in the same size and format as a finished meme."""
    return _jpeg(_base(template))


def _base(template):
    """The template image ready to be drawn on. Only the first frame of GIFs."""
    with Image.open(template.image) as im:
        size = _size(template)
        return Image.alpha_composite(Image.new("RGBA", size, "white"), im.convert("RGBA").resize(size, Image.LANCZOS))


def _jpeg(image):
    """JPEG, not too big: some MCP clients refuse results over 1 MB."""
    out = io.BytesIO()
    image.convert("RGB").save(out, "JPEG", quality=88)
    return out.getvalue()


def _sticker(picture, kind):
    """The picture cut out, and where the face is in it (only for a face put on a face)."""
    return cutout.cut_head(picture) if kind == "face" else (cutout.cut_subject(picture), None)


def _paste(base, kind, box, sticker, face):
    """Put the sticker in a box: a face covers the face of the template, an object stands inside the box."""
    x, y, w, h = box.x * base.width, box.y * base.height, box.w * base.width, box.h * base.height
    if kind == "object":
        k = min(w / sticker.width, h / sticker.height)
        anchor = sticker.width * k / 2, sticker.height * k   # it stands on the bottom of its box
        target = x + w / 2, y + h
    else:
        if face:
            fx, fy, fw, fh = face
            k = 1.1 * max(w / fw, h / fh)
            anchor = (fx + fw / 2) * k, (fy + fh / 2) * k
        else:   # an animal or a drawing: the whole subject, a bit bigger than the face it covers
            k = 1.3 * (w * h / (sticker.width * sticker.height)) ** 0.5
            anchor = sticker.width * k / 2, sticker.height * k / 2
        target = x + w / 2, y + h / 2
    size = max(1, round(sticker.width * k)), max(1, round(sticker.height * k))
    sticker = sticker.resize(size, Image.LANCZOS)
    if box.angle:
        turned = sticker.rotate(box.angle, Image.BICUBIC, expand=True)
        # Keep the anchor on its target after turning the sticker around its center.
        a = math.radians(box.angle)
        dx, dy = anchor[0] - size[0] / 2, anchor[1] - size[1] / 2
        anchor = (turned.width / 2 + dx * math.cos(a) + dy * math.sin(a),
                  turned.height / 2 - dx * math.sin(a) + dy * math.cos(a))
        sticker = turned
    layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
    layer.paste(sticker, (round(target[0] - anchor[0]), round(target[1] - anchor[1])))
    base.alpha_composite(layer)


def _panel(picture, width, height):
    """The picture filling a panel of that size: what does not fit is cut off, keeping the face if there is one."""
    width, height = round(width), round(height)
    picture = picture.convert("RGBA")
    k = max(width / picture.width, height / picture.height)
    scaled = picture.resize((max(width, round(picture.width * k)), max(height, round(picture.height * k))),
                            Image.LANCZOS)
    cx, cy = scaled.width / 2, scaled.height / 2
    if scaled.size != (width, height) and (found := cutout.find_face(scaled)):
        x, y, w, h = found[0]
        cx, cy = x + w / 2, y + h / 2
    left = round(min(max(cx - width / 2, 0), scaled.width - width))
    top = round(min(max(cy - height / 2, 0), scaled.height - height))
    return Image.alpha_composite(Image.new("RGBA", (width, height), "white"),
                                 scaled.crop((left, top, left + width, top + height)))


def _join(image, panel, side):
    canvas = Image.new("RGBA", (image.width + GAP + panel.width, image.height), "white")
    first, second = (panel, image) if side == "left" else (image, panel)
    canvas.alpha_composite(first, (0, 0))
    canvas.alpha_composite(second, (first.width + GAP, 0))
    return canvas


def _captioned(image, text):
    """The image with the text on a white band above it, as in a social media post."""
    text = text.strip()
    if not text:
        return image
    bad = sorted({c for c in text if not c.isspace() and not _drawable(c, CAPTION_FONT)})
    if bad:
        raise RenderError(f"the caption has characters the font cannot draw: {' '.join(bad)}")
    px = max(22, round(image.width * 0.042))
    lines = _wrap(text, _font(px, CAPTION_FONT), image.width - 4 * GAP)
    if not lines or len(lines) > 8:
        raise RenderError(f"the caption is too long (about {CAPTION_CHARS} characters fit), "
                          "or has a word too long for the width")
    header = len(lines) * _line_height(px) + 2 * GAP
    canvas = Image.new("RGBA", (image.width, image.height + header), "white")
    canvas.alpha_composite(image, (0, header))
    draw = ImageDraw.Draw(canvas)
    for n, line in enumerate(lines):
        draw.text((2 * GAP, GAP + n * _line_height(px)), line, font=_font(px, CAPTION_FONT), fill="black")
    return canvas
