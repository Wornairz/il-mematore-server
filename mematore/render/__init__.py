"""Draw on a template: texts and the user's pictures. No search, no LLM."""
import io
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageStat

from . import cutout

FONTS = Path(__file__).with_name("fonts")
MIN_SIDE, MAX_SIDE = 800, 1600   # the longer side of the result
MIN_FONT, MAX_FONT = 0.022, 0.11  # font size, as a fraction of the longer / shorter side
LONG_TEXT = 20          # characters: the longer a text is than this, the smaller it is, even if there is room
TTBT_MAX_FONT = 0.14   # top and bottom texts can be bigger when they fit
TTBT_RATIO = 1.35       # how much bigger than the other one of the two can be
GAP = 10              # white space between the template and the picture next to it
CAPTION_FONT = 0.045  # as a fraction of the width
CAPTION_CHARS = 200   # about four lines


class RenderError(ValueError):
    """The texts cannot be drawn as asked. The message says how to fix them."""


def _font_file(names, bundled):
    """The font of this computer if it has it, otherwise a free lookalike: Impact and Arial cannot be redistributed."""
    for name in names:
        try:
            return ImageFont.truetype(name, 10).path
        except OSError:
            pass
    return str(FONTS / bundled)


@dataclass(frozen=True)
class Style:
    font: str
    upper: bool
    fill: str
    outline: bool   # black, with a soft shadow
    leading: float  # from one line to the next, as a fraction of the font size


# On a picture: the classic white Impact. On blank space, inside or above the picture: plain black Arial.
CLASSIC = Style(_font_file(("Impact.ttf", "impact.ttf"), "Anton-Regular.ttf"), True, "white", True, 1.12)
PLAIN = Style(_font_file(("Arial.ttf", "arial.ttf"), "LiberationSans-Regular.ttf"), False, "black", False, 1.18)


@lru_cache(maxsize=512)
def _font(size, path):
    return ImageFont.truetype(path, size)


def _size(template):
    with Image.open(template.image) as im:
        w, h = im.size
    longer = max(w, h)
    k = min(max(longer, MIN_SIDE), MAX_SIDE) / longer
    return round(w * k), round(h * k)


def _wrap(text, measure, width):
    """Lines that fit the width, or None if a single word is too wide."""
    lines = []
    for paragraph in text.split("\n"):
        line = ""
        for word in paragraph.split():
            if measure(word) > width:
                return None
            longer = f"{line} {word}".strip()
            if measure(longer) <= width:
                line = longer
            else:
                lines.append(line)
                line = word
        lines.append(line)
    return lines


def _line_height(px, style):
    return round(px * style.leading)


def _stroke(px, style):
    return max(1, round(px / 13)) if style.outline else 0


def _smallest(size):
    return max(10, round(max(size) * MIN_FONT))


def _shadow_offset(px):
    return max(1, round(px / 25))


def _padding(slot, px, style):
    """Clearance for pixel rounding, rotation and the shadow's blur and offset."""
    margin = 3 if slot.angle else 1
    if not style.outline:
        return margin, margin
    blur = 3 * math.ceil(px / 12)  # GaussianBlur is three fractional box-blur passes.
    return margin + blur, margin + blur + _shadow_offset(px)


def _ink_box(lines, font, stroke, step):
    """Text bounds, including the outline, relative to the first centered baseline."""
    boxes = []
    for n, line in enumerate(lines):
        if line:
            x0, y0, x1, y1 = font.getbbox(line, anchor="ms", stroke_width=stroke)
            boxes.append((x0, y0 + n * step, x1, y1 + n * step))
    left, top, right, bottom = zip(*boxes)
    return min(left), min(top), max(right), max(bottom)


def _text_origin(slot, size, bounds, padding):
    """The horizontal center and the first baseline used to draw the measured text."""
    _, top, _, bottom = bounds
    pad_top, pad_bottom = padding
    y = slot.y * size[1] + pad_top
    free = slot.h * size[1] - (bottom - top) - pad_top - pad_bottom
    baseline = y - top + {"top": 0, "middle": free / 2, "bottom": free}[slot.valign]
    return (slot.x + slot.w / 2) * size[0], baseline


def _lines_at(text, slot, size, px, style):
    """The lines of the text at that font size, or None if they don't fit in the slot."""
    font, stroke, step = _font(px, style.font), _stroke(px, style), _line_height(px, style)
    pad_top, pad_bottom = _padding(slot, px, style)
    width = slot.w * size[0] - 2 * pad_top
    height = slot.h * size[1] - pad_top - pad_bottom
    if width <= 0 or height <= 0:
        return None

    @lru_cache(maxsize=None)
    def measure(line):
        left, _, right, _ = font.getbbox(line, anchor="ms", stroke_width=stroke)
        return 2 * max(-left, right)

    lines = _wrap(text, measure, width)
    if lines:
        balanced = _balance(text, lines, measure)
        for candidate in (balanced, lines):
            _, top, _, bottom = _ink_box(candidate, font, stroke, step)
            if bottom - top <= height:
                return candidate


def _fit(text, slot, size, style):
    """The biggest font size, and the lines, to use in the slot. None if not even the smallest font fits."""
    lo = _smallest(size)
    top = min(size) * MAX_FONT * min(1, LONG_TEXT / max(len(text), 1)) ** 0.4
    for px in range(max(lo, round(top)), lo - 1, -1):
        if lines := _lines_at(text, slot, size, px, style):
            return px, lines


def _fit_caption(text, slot, size, style, faces, limit=MAX_SIDE):
    """Like _fit for a top or bottom text: big, but covering little of the picture and as little as it can of faces."""
    short, best = min(size), None
    lo = _smallest(size)
    for px in range(min(limit, max(lo, round(short * TTBT_MAX_FONT))), lo - 1, -1):
        if best and px / short <= best[0]:
            break
        lines = _lines_at(text, slot, size, px, style)
        if not lines:
            continue
        bounds = _ink_box(lines, _font(px, style.font), _stroke(px, style), _line_height(px, style))
        left, top, right, bottom = bounds
        w, h = right - left, bottom - top
        x, y = _text_origin(slot, size, bounds, _padding(slot, px, style))
        x, y = x + left, y + top
        score = px / short - 0.15 * h / short - 0.15 * sum(_covered(f, (x, y, w, h)) for f in faces)
        if not best or score > best[0]:
            best = score, px, lines
    return best[1:] if best else None


def _covered(face, box):
    """How much of the face is under the box, from 0 to 1."""
    (fx, fy, fw, fh), (x, y, w, h) = face, box
    return (max(0, min(fx + fw, x + w) - max(fx, x)) * max(0, min(fy + fh, y + h) - max(fy, y))) / (fw * fh)


def _faces(image):
    """The faces worth keeping visible, if the detector is available: it only makes the result nicer."""
    try:
        return [f for f in cutout.find_faces(image) if f[2] > 0.06 * min(image.size)]
    except Exception:   # the model could not be downloaded
        return []


def _balance(text, lines, measure):
    """Break the text in the same number of lines, but of similar width: no single word left at the end."""
    if len(lines) < 2 or "\n" in text:
        return lines
    lo, hi = max(measure(w) for w in text.split()), max(measure(x) for x in lines)
    while hi - lo > 2:
        mid = (lo + hi) / 2
        candidate = _wrap(text, measure, mid)
        if candidate and len(candidate) <= len(lines):
            hi, lines = mid, candidate
        else:
            lo = mid
    return lines


def _capacity(slot, size, style):
    """Roughly how many characters fit in the slot, at the smallest font."""
    words = ("A WORD LIKE MANY OTHERS " * 50 if style.upper else "a word like many others " * 50).split()
    lo, hi = 0, len(words)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        lo, hi = (mid, hi) if _lines_at(" ".join(words[:mid]), slot, size, _smallest(size), style) else (lo, mid - 1)
    return len(" ".join(words[:lo]))


def capacities(template, layout):
    base = _base(template)
    return [_capacity(s, base.size, _style(base, s)) for s in template.slots(layout)]


@lru_cache(maxsize=1024)
def _drawable(ch, path):
    f = _font(40, path)
    return ch.isspace() or bytes(f.getmask(ch)) != bytes(f.getmask("\uffff"))


def _undrawable(text, style):
    return " ".join(sorted({c for c in text if not _drawable(c, style.font)}))


def _style(base, slot):
    """Plain text on a light area, such as a sign, a sheet, a speech bubble or an empty panel. Top and bottom texts
    are always classic."""
    if slot.valign != "middle":
        return CLASSIC
    x, y = int(slot.x * base.width), int(slot.y * base.height)
    box = x, y, max(x + 1, int((slot.x + slot.w) * base.width)), max(y + 1, int((slot.y + slot.h) * base.height))
    if slot.angle:   # turn the picture the other way, so that the area under the box is straight
        base = base.rotate(-slot.angle, Image.BICUBIC, center=_center(slot, base.size))
    grey = ImageStat.Stat(base.convert("L").crop(box))
    light = sum(grey.h[201:]) / sum(grey.h)   # an outline or a button in a corner does not make a sheet a picture
    mean = grey.mean[0]
    return PLAIN if (mean > 210 and light > 0.85) or (mean > 200 and grey.stddev[0] < 30) else CLASSIC


def _center(slot, size):
    return (slot.x + slot.w / 2) * size[0], (slot.y + slot.h / 2) * size[1]


def _write(image, slot, px, lines, style):
    """Draw the lines centered in the slot, or against its top or bottom edge, tilted as the slot is."""
    font, stroke, step = _font(px, style.font), _stroke(px, style), _line_height(px, style)
    bounds = _ink_box(lines, font, stroke, step)
    x, baseline = _text_origin(slot, image.size, bounds, _padding(slot, px, style))
    layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    for n, line in enumerate(lines):
        draw.text((x, baseline + n * step), line, font=font, fill=style.fill, anchor="ms",
                  stroke_width=stroke, stroke_fill="black" if stroke else None)
    if style.outline:
        shadow = Image.new("RGBA", image.size, (0, 0, 0, 0))
        shadow.putalpha(layer.getchannel("A").point(lambda a: a * 0.7))
        shadow = shadow.filter(ImageFilter.GaussianBlur(px / 12))
        shaded = Image.new("RGBA", image.size)
        shaded.alpha_composite(shadow, (0, _shadow_offset(px)))
        shaded.alpha_composite(layer)
        layer = shaded
    if slot.angle:
        layer = layer.rotate(slot.angle, Image.BICUBIC, center=_center(slot, image.size))
    image.alpha_composite(layer)


def _write_all(image, slots, texts):
    problems, todo = [], []
    faces = None
    for n, (slot, text) in enumerate(zip(slots, texts), 1):
        style = _style(image, slot)
        text = text.strip().upper() if style.upper else text.strip()
        if not text:
            continue
        if bad := _undrawable(text, style):
            problems.append(f"text {n} has characters the font cannot draw: {bad}")
            continue
        if slot.valign == "middle":
            fit = _fit(text, slot, image.size, style)
        else:
            if faces is None:
                faces = _faces(image)
            fit = _fit_caption(text, slot, image.size, style, faces)
        if fit:
            todo.append((slot, text, style, fit))
        else:
            problems.append(f"text {n} ({slot.role}) does not fit: it has {len(text)} characters, "
                            f"about {_capacity(slot, image.size, style)} fit, and very long words may not")
    if problems:
        raise RenderError("; ".join(problems))
    caption_sizes = [fit[0] for slot, _, _, fit in todo if slot.valign != "middle"]
    limit = round(min(caption_sizes) * TTBT_RATIO) if caption_sizes else MAX_SIDE
    for slot, text, style, fit in todo:
        if slot.valign != "middle" and fit[0] > limit:
            fit = _fit_caption(text, slot, image.size, style, faces, limit) or fit
        _write(image, slot, *fit, style)


def render(template, layout=None, texts=(), pictures=(), extra=None, position="right", caption=""):
    """Returns the meme as JPEG bytes. `texts` follows template.slots(layout); "" leaves a slot empty.

    `pictures` follows template.pictures: an RGBA image to paste in that place, or None to leave it as it is.
    Any template can also take an `extra` image, shown next to it on the `position` side ("right", "left",
    "above" or "below"), and a `caption` above everything."""
    return _jpeg(meme(template, layout, texts, pictures, extra, position, caption))


def meme(template, layout=None, texts=(), pictures=(), extra=None, position="right", caption=""):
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
        raise RenderError(f"{template.slug} has no place inside it for a picture: it can only go next to it")
    if len(pictures) > len(template.pictures):
        raise RenderError(f"{template.slug} takes {len(template.pictures)} pictures, got {len(pictures)}. In order: "
                          + "; ".join(p.role for p in template.pictures))
    if not (any(t.strip() for t in texts) or any(pictures) or extra or caption.strip()):
        raise RenderError("nothing to add: all the texts are empty and there is no picture or caption")
    image = _base(template)
    for place, picture in zip(template.pictures, pictures):
        if picture:
            sticker, face = _sticker(picture, place.kind)
            for box in place.boxes:
                _paste(image, place.kind, box, sticker, face)
    _write_all(image, slots, texts)
    if extra:
        image = _join(image, _panel(extra, *image.size), position)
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


def _join(image, panel, position):
    """The two images, of the same size, side by side or one above the other."""
    w, h = image.size
    across = position in ("left", "right")
    canvas = Image.new("RGBA", (2 * w + GAP, h) if across else (w, 2 * h + GAP), "white")
    first, second = (panel, image) if position in ("left", "above") else (image, panel)
    canvas.paste(first, (0, 0))
    canvas.paste(second, (w + GAP, 0) if across else (0, h + GAP))
    return canvas


def _captioned(image, text):
    """The image with the text on a white band above it, as in a social media post."""
    text = text.strip()
    if not text:
        return image
    if bad := _undrawable(text, PLAIN):
        raise RenderError(f"the caption has characters the font cannot draw: {bad}")
    px = max(22, round(image.width * CAPTION_FONT))
    font, step, margin = _font(px, PLAIN.font), _line_height(px, PLAIN), round(px / 2)
    lines = _wrap(text, font.getlength, image.width - 2 * margin)
    if not lines or len(lines) > 8:
        raise RenderError(f"the caption is too long (about {CAPTION_CHARS} characters fit), "
                          "or has a word too long for the width")
    header = len(lines) * step + margin
    canvas = Image.new("RGBA", (image.width, image.height + header), "white")
    canvas.paste(image, (0, header))
    draw = ImageDraw.Draw(canvas)
    for n, line in enumerate(lines):
        draw.text((margin, margin // 2 + n * step), line, font=font, fill="black")
    return canvas
