"""Reference-grounded supervision: reconstruction and deterministic repair pairs.

These are synthetic *tasks derived from human-made artwork*, NOT recorded
human drawing sessions and NOT evidence of successful model generation.
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from PIL import Image, ImageDraw
from .core import jsonl_read, jsonl_write, normalize_transparency, rgba_png, sha256


def _patch_mask(image: Image.Image, rng: random.Random, patch_size: int = 8):
    """Place corruption on actual artwork rather than blank transparent space."""
    alpha = image.getchannel("A")
    b = alpha.getbbox()
    if b is None:
        raise ValueError("Cannot corrupt empty image")
    x0, y0, x1, y1 = b
    size = max(2, min(patch_size, x1 - x0, y1 - y0))
    a = alpha.load()
    occupied = [(x, y) for y in range(y0, y1) for x in range(x0, x1) if a[x, y]]
    if not occupied:
        raise ValueError("No visible pixels")
    candidates = []
    for _ in range(32):
        cx, cy = occupied[rng.randrange(len(occupied))]
        x = max(0, min(image.width - size, cx - size // 2))
        y = max(0, min(image.height - size, cy - size // 2))
        count = sum(bool(a[xx, yy]) for yy in range(y, y + size) for xx in range(x, x + size))
        candidates.append((count, (x, y, x + size, y + size)))
    return max(candidates, key=lambda t: t[0])[1]


def corrupt(image: Image.Image, task_id: str, mode: str, patch_size: int = 8):
    """Purely deterministic corruption, with a local edit mask and full target."""
    rng = random.Random(int(sha256(task_id.encode())[:16], 16))
    im = normalize_transparency(image)
    x0, y0, x1, y1 = _patch_mask(im, rng, patch_size)
    edited = im.copy()
    if mode == "erase_patch":
        ImageDraw.Draw(edited).rectangle((x0, y0, x1 - 1, y1 - 1), fill=(0, 0, 0, 0))
    elif mode == "shift_color_patch":
        px = edited.load()
        # Replace only occupied pixels; deliberately damage the local palette.
        for y in range(y0, y1):
            for x in range(x0, x1):
                r, g, b, a = px[x, y]
                if a:
                    px[x, y] = (g, b, r, a)
    elif mode == "pixel_drop_patch":
        px = edited.load()
        for y in range(y0, y1):
            for x in range(x0, x1):
                if (x+y) % 3 == 0:
                    px[x, y] = (0, 0, 0, 0)
    else:
        raise ValueError("Unknown corruption type: " + mode)
    return edited, [x0, y0, x1, y1]


def make_tasks(root: Path, manifest: Path, output: Path, per_image: int = 3) -> dict:
    items = jsonl_read(manifest)
    output.mkdir(parents=True, exist_ok=True)
    modes = ("erase_patch", "shift_color_patch", "pixel_drop_patch")[:per_image]
    tasks = []
    for it in items:
        loc = it.get("image", it.get("path"))
        # Manifest-relative paths for ingested corpus, root-relative for examples.
        path = (manifest.parent / loc) if "image" in it else (root / loc)
        ref = normalize_transparency(Image.open(path))
        tasks.append({
            "id": "reconstruct/" + it["id"], "task_type": "image_to_code_reconstruction",
            "split": it["split"], "unit_id": it["unit_id"],
            "visible_reference_image": str(path.relative_to(root)),
            "notes": "Agent sees the image visually, not its raw pixel matrix or source encoding",
            "target_image": str(path.relative_to(root)),
        })
        for mode in modes:
            ident = "repair/" + it["id"] + "/" + mode
            damaged, region = corrupt(ref, ident, mode, patch_size=8)
            stem = sha256(ident.encode())[:20]
            image_rel = Path("inputs") / (stem + ".png")
            (output / image_rel).parent.mkdir(parents=True, exist_ok=True)
            (output / image_rel).write_bytes(rgba_png(damaged))
            tasks.append({
                "id": ident, "task_type": "local_pixel_repair", "split": it["split"], "unit_id": it["unit_id"],
                "visible_input_image": str((output / image_rel).relative_to(root)),
                "target_image": str(path.relative_to(root)),
                "region_xyxy": region, "corruption": mode,
                "notes": "Synthetic corruption; target is original artwork; no artist trajectory implied",
            })
    jsonl_write(output / "tasks.jsonl", tasks)
    return {"images": len(items), "tasks": len(tasks), "repair_tasks": len(items) * len(modes)}
