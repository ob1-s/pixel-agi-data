"""Shared data, provenance, sprite and metric utilities."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from PIL import Image


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def git_blob_sha(data: bytes) -> str:
    header = f"blob {len(data)}\0".encode()
    return hashlib.sha1(header + data).hexdigest()


def rgba_png(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.convert("RGBA").save(buffer, format="PNG", optimize=False)
    return buffer.getvalue()


def normalize_transparency(image: Image.Image) -> Image.Image:
    """Make transparent RGB zero so alpha-hidden noise never affects hashes."""
    im = image.convert("RGBA")
    data = bytearray(im.tobytes())
    for off in range(0, len(data), 4):
        if data[off + 3] == 0:
            data[off:off + 3] = b"\0\0\0"
    return Image.frombytes("RGBA", im.size, bytes(data))


def stats(image: Image.Image) -> dict:
    im = normalize_transparency(image)
    data = im.tobytes()
    opaque = [(data[i], data[i + 1], data[i + 2], data[i + 3]) for i in range(0, len(data), 4) if data[i + 3] > 0]
    bbox = im.getchannel("A").getbbox()
    return {
        "width": im.width, "height": im.height, "foreground_pixels": len(opaque),
        "foreground_fraction": round(len(opaque) / (im.width * im.height), 6),
        "colors_rgba": len(set(opaque)),
        "alpha_levels": len(set(data[3::4])),
        "foreground_bbox_xyxy": list(bbox) if bbox else None,
        "rgba_sha256": sha256(data),
    }


def foreground_metrics(reference: Image.Image, prediction: Image.Image) -> dict:
    ref, pred = normalize_transparency(reference), normalize_transparency(prediction)
    if ref.size != pred.size:
        raise ValueError(f"Size mismatch: {ref.size} vs {pred.size}")
    rr, pp = ref.tobytes(), pred.tobytes()
    ref_fg = union = intersection = ref_exact = pred_fg = 0
    for i in range(0, len(rr), 4):
        a, b = rr[i + 3] > 0, pp[i + 3] > 0
        ref_fg += a
        pred_fg += b
        union += a or b
        intersection += a and b
        ref_exact += bool(a and rr[i:i + 4] == pp[i:i + 4])
    return {
        "foreground_exact": round(ref_exact / ref_fg, 6) if ref_fg else 1.,
        "alpha_iou": round(intersection / union, 6) if union else 1.,
        "foreground_precision": round(intersection / pred_fg, 6) if pred_fg else (1. if not ref_fg else 0.),
        "foreground_recall": round(intersection / ref_fg, 6) if ref_fg else 1.,
        "foreground_pixels": ref_fg, "predicted_foreground_pixels": pred_fg,
    }


def split_group(name: str, seed: str = "pixel-agi-v1") -> str:
    """Stable splits by *unit/character*, never by animation frame."""
    h = hashlib.sha256((seed + "/" + name).encode()).digest()
    percentile = int.from_bytes(h[:8], "big") / (2 ** 64)
    return "train" if percentile < .80 else "val" if percentile < .90 else "test"


def jsonl_write(path: Path, items: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(d, ensure_ascii=False, sort_keys=True) + "\n" for d in items), encoding="utf-8")


def jsonl_read(path: Path) -> list[dict]:
    return [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines() if s.strip()]
