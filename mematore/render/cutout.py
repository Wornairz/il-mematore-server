"""Turn a user's picture into a sticker: remove the background and, for faces, keep only the head.

Two small models run locally, downloaded at first use. It is a cut and paste, on purpose: nothing is blended or
repainted to make the result look real.
"""
import hashlib
import math
import os
import threading
from functools import lru_cache
from pathlib import Path

import cv2
import httpx
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

MODELS_DIR = Path(__file__).resolve().parents[2] / ".cache" / "models"

# name -> (address, sha256)
MODELS = {
    # ISNet, general use (Apache 2.0), as published by rembg.
    "isnet-general-use.onnx": (
        "https://github.com/danielgatis/rembg/releases/download/v0.0.0/isnet-general-use.onnx",
        "60920e99c45464f2ba57bee2ad08c919a52bbf852739e96947fbb4358c0d964a"),
    # YuNet face detector (MIT), from the OpenCV model zoo.
    "face_detection_yunet_2023mar.onnx": (
        "https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx",
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"),
}

_lock = threading.Lock()


def model_path(name):
    """Where the model is, downloading it the first time."""
    path = MODELS_DIR / name
    with _lock:
        if path.exists():
            return str(path)
        url, digest = MODELS[name]
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(f"{name}.{os.getpid()}.part")
        found = hashlib.sha256()
        with httpx.stream("GET", url, follow_redirects=True, timeout=60) as response:
            response.raise_for_status()
            with partial.open("wb") as f:
                for chunk in response.iter_bytes():
                    found.update(chunk)
                    f.write(chunk)
        if found.hexdigest() != digest:
            partial.unlink()
            raise RuntimeError(f"{url} is not the expected model")
        partial.replace(path)
    return str(path)


@lru_cache(maxsize=1)
def _segmenter():
    import onnxruntime
    return onnxruntime.InferenceSession(model_path("isnet-general-use.onnx"), providers=["CPUExecutionProvider"])


def subject_mask(im):
    """How much each pixel belongs to the subject of the picture, as a grey image."""
    session = _segmenter()
    pixels = np.asarray(im.convert("RGB").resize((1024, 1024), Image.LANCZOS), np.float32)
    pixels = pixels / max(pixels.max(), 1) - 0.5
    out = session.run(None, {session.get_inputs()[0].name: pixels.transpose(2, 0, 1)[None]})[0][0, 0]
    out = (out - out.min()) / max(out.max() - out.min(), 1e-6)
    out = np.clip((out - 0.1) / 0.8, 0, 1)   # drop the faint haze around the subject
    return Image.fromarray((out * 255).astype(np.uint8)).resize(im.size, Image.LANCZOS)


def _detect(im):
    """What the detector says about each face, in pixels: x, y, w, h, then x and y of the two eyes and more."""
    k = min(1, 640 / max(im.size))
    small = im.convert("RGB").resize((max(1, round(im.width * k)), max(1, round(im.height * k))), Image.LANCZOS)
    detector = cv2.FaceDetectorYN.create(model_path("face_detection_yunet_2023mar.onnx"), "", small.size, 0.7)
    faces = detector.detect(np.asarray(small)[:, :, ::-1].copy())[1]
    return [] if faces is None else [[float(v) / k for v in face[:14]] for face in faces]


def find_faces(im):
    """Every face, as (x, y, w, h) in pixels from forehead to chin."""
    return [tuple(face[:4]) for face in _detect(im)]


def find_face(im):
    """The biggest face, or None: (x, y, w, h), and how many degrees the eyes are tilted clockwise."""
    faces = _detect(im)
    if not faces:
        return None
    face = max(faces, key=lambda f: f[2] * f[3])
    x, y, w, h = face[:4]
    dx, dy = face[6] - face[4], face[7] - face[5]   # from one eye to the other
    tilt = math.degrees(math.atan2(dy, dx)) if dx > 0.2 * face[2] else 0   # unreliable in profile
    return (x, y, w, h), tilt if abs(tilt) < 45 else 0


def _already_cut(im):
    """A sticker with its own transparency needs no background removal."""
    return np.mean(np.asarray(im.getchannel("A")) < 128) > 0.05


def _apply(im, mask):
    """The picture, visible only where both it and the mask are."""
    out = im.copy()
    out.putalpha(Image.fromarray(np.minimum(np.asarray(im.getchannel("A")), np.asarray(mask))))
    return out


def _trim(im):
    box = im.getchannel("A").point(lambda a: 255 if a > 24 else 0).getbbox()
    return im.crop(box) if box else im


def cut_subject(im):
    """The subject alone, cropped to its edges."""
    return _trim(im if _already_cut(im) else _apply(im, subject_mask(im)))


def cut_head(im):
    """The head alone and where the face is inside it, or the whole subject and None if no face is found."""
    found = find_face(im)
    if not found:
        return cut_subject(im), None
    (x, y, w, h), tilt = found
    if abs(tilt) > 5:   # straighten the head: the template says how much to tilt it
        im = im.rotate(tilt, Image.BICUBIC, center=(x + w / 2, y + h / 2))
    left, top = max(0, round(x - 0.5 * w)), max(0, round(y - 0.7 * h))
    crop = im.crop((left, top, min(im.width, round(x + 1.5 * w)), min(im.height, round(y + 1.25 * h))))
    if not _already_cut(crop):
        crop = _apply(crop, subject_mask(crop))
    # Keep a wide dome above the middle of the face (hair) and a narrow oval below it, down to the chin:
    # no neck, no shoulders, no square corners of background.
    cx, cy = x + w / 2 - left, y + h / 2 - top
    oval = Image.new("L", crop.size, 0)
    draw = ImageDraw.Draw(oval)
    draw.pieslice((cx - w, cy - 1.25 * h, cx + w, cy + 1.25 * h), 180, 360, fill=255)
    draw.pieslice((cx - 0.68 * w, cy - 0.6 * h, cx + 0.68 * w, cy + 0.6 * h), 0, 180, fill=255)
    crop = _apply(crop, oval.filter(ImageFilter.GaussianBlur(max(1, w / 60))))
    box = crop.getchannel("A").point(lambda a: 255 if a > 24 else 0).getbbox() or (0, 0, *crop.size)
    return crop.crop(box), (x - left - box[0], y - top - box[1], w, h)
