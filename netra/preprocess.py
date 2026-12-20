"""Crop to the retina, pad to square, resize, save, and hash one image.

The crop is the same rule NetraSetu ships (ml-pipeline/preprocessing/ben_graham.py,
retinal_crop_box): green channel > 7, 15 px elliptical closing, largest contour's
bounding box. We then pad to a square instead of squashing, so the optic disc keeps
its shape across cameras with different aspect ratios.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import imagehash
import numpy as np
from PIL import Image


def retinal_crop_box(image: np.ndarray) -> tuple[int, int, int, int]:
    gray = image[:, :, 1]
    _, mask = cv2.threshold(gray, 7, 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0, 0, image.shape[1], image.shape[0]
    x, y, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))
    x, y = max(0, x), max(0, y)
    return x, y, min(w, image.shape[1] - x), min(h, image.shape[0] - y)


def pad_to_square(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    side = max(h, w)
    top, left = (side - h) // 2, (side - w) // 2
    return cv2.copyMakeBorder(img, top, side - h - top, left, side - w - left,
                              cv2.BORDER_CONSTANT, value=(0, 0, 0))


def read_rgb(path: str | Path) -> np.ndarray:
    # cv2.imread fails on non-ASCII Windows paths; decode from bytes instead.
    data = np.fromfile(str(path), dtype=np.uint8)
    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"could not decode image {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def process_one(src: str, out_paths: dict[int, str], jpeg_quality: int = 95,
                overwrite: bool = False) -> dict:
    """Write one resized JPEG per size and return metadata for the manifest.

    Returns keys: orig_w, orig_h, format, crop_w, crop_h, phash, ok, error.
    """
    meta = {"orig_w": -1, "orig_h": -1, "format": Path(src).suffix.lower().lstrip("."),
            "crop_w": -1, "crop_h": -1, "phash": "", "ok": False, "error": ""}
    try:
        rgb = read_rgb(src)
        meta["orig_h"], meta["orig_w"] = rgb.shape[:2]
        x, y, w, h = retinal_crop_box(rgb)
        meta["crop_w"], meta["crop_h"] = w, h
        square = pad_to_square(rgb[y:y + h, x:x + w])
        smallest = None
        for size in sorted(out_paths, reverse=True):
            dst = Path(out_paths[size])
            resized = cv2.resize(square, (size, size), interpolation=cv2.INTER_AREA)
            smallest = resized
            if overwrite or not dst.is_file():
                dst.parent.mkdir(parents=True, exist_ok=True)
                ok, buf = cv2.imencode(".jpg", cv2.cvtColor(resized, cv2.COLOR_RGB2BGR),
                                       [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
                if not ok:
                    raise ValueError("JPEG encode failed")
                buf.tofile(str(dst))
        # Hash the processed image so the same photo saved at different
        # resolutions or with different borders still collides.
        meta["phash"] = str(imagehash.phash(Image.fromarray(smallest), hash_size=8))
        meta["ok"] = True
    except Exception as exc:  # noqa: BLE001 - recorded per image, run continues
        meta["error"] = f"{type(exc).__name__}: {exc}"
    return meta
