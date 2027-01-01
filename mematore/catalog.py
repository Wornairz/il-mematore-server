"""Load the meme templates from a local checkout of the meme-dataset repo."""
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_DIR = Path(__file__).resolve().parent.parent.parent / "meme-dataset"

# The 16% bands shown in the dataset preview: (x, y, w, h) as fractions of the image.
TTBT_AREAS = {"top": (0, 0, 1, 0.16), "bottom": (0, 0.84, 1, 0.16)}


@dataclass(frozen=True)
class Slot:
    """A place of the image where one text goes."""
    role: str
    x: float
    y: float
    w: float
    h: float
    valign: str = "middle"
    angle: float = 0   # degrees, counterclockwise, around the center: how tilted the surface under the text is


@dataclass(frozen=True)
class Box:
    x: float
    y: float
    w: float
    h: float
    angle: float = 0   # degrees, counterclockwise: how tilted the head is


@dataclass(frozen=True)
class Picture:
    """A picture of the user that can go in the template: over a character's face, or as an object in an empty
    spot. A character shown in several panels has one box for each."""
    role: str
    kind: str   # "face" or "object"
    boxes: tuple


@dataclass
class Template:
    slug: str
    name: str
    aliases: list
    description: str
    usage: str
    image: Path
    layout: dict
    pictures: list = field(default_factory=list)
    language: str = ""   # two-letter code, only for a meme that works in no other language

    def text(self) -> str:
        """The text that gets embedded: everything that says what the meme is and when to use it."""
        parts = [self.name]
        if self.aliases:
            parts.append("Also known as: " + ", ".join(self.aliases) + ".")
        parts += [self.description, self.usage]
        return " ".join(parts)

    def slots(self, layout: str) -> list:
        """The texts a layout ("ttbt" or "boxes") takes, in the order they must be given."""
        if layout not in self.layout:
            raise ValueError(f"{self.slug} has no '{layout}' layout, only: {', '.join(self.layout)}")
        if layout == "ttbt":
            return [Slot(f"{pos}: {self.layout['ttbt'][pos]}", *TTBT_AREAS[pos], valign=pos)
                    for pos in ("top", "bottom") if pos in self.layout["ttbt"]]
        return [Slot(b["role"], b["x"], b["y"], b["w"], b["h"], angle=b.get("angle", 0)) for b in self.layout["boxes"]]

    def roles(self) -> dict:
        return {name: [s.role for s in self.slots(name)] for name in self.layout}


def dataset_dir() -> Path:
    return Path(os.environ.get("MEME_DATASET_DIR", DEFAULT_DIR))


def load_templates(root=None):
    root = Path(root) if root else dataset_dir()
    out = []
    for f in sorted((root / "templates").glob("*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        out.append(Template(
            slug=f.stem,
            name=d["name"],
            aliases=d.get("aliases", []),
            description=d["description"],
            usage=d["usage"],
            image=root / d["image"]["file"],
            layout=d["layout"],
            pictures=[Picture(p["role"], p["kind"], tuple(Box(**b) for b in p["boxes"])) for p in d.get("pictures", [])],
            language=d.get("language", ""),
        ))
    if not out:
        raise FileNotFoundError(f"No templates in {root}: clone meme-dataset there or set MEME_DATASET_DIR")
    return out
