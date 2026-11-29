"""Streaming pixel-grid SFT examples built from permissioned raster source art.

This is deterministic task synthesis, NOT human-agent trajectory supervision.
One human-made image can give many supervised local edit tasks. Never count
these as independent artworks. Images may be rendered on demand by the loader.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
from collections import Counter
from pathlib import Path
from PIL import Image
from .core import jsonl_read, normalize_transparency, stats

ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
TASK_MODES = ("erase", "color_shift", "drop_pixels")


def _seed(text: str) -> int:
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big")


def palette_rows(image: Image.Image, bbox: tuple[int, int, int, int]):
    """Lossless, locally indexed palette tile; no target pixels in the user prompt."""
    region = normalize_transparency(image).crop(bbox)
    colors = [px if px[3] else (0, 0, 0, 0) for px in region.getdata()]
    palette = list(dict.fromkeys(colors))
    width = 1 if len(palette) <= len(ALPHABET) else 2
    if len(palette) > len(ALPHABET) ** 2:
        raise ValueError("Too many patch colors for two-digit base62")
    mapping = {color: i for i, color in enumerate(palette)}
    def encode(i):
        return ALPHABET[i] if width == 1 else ALPHABET[i // 62] + ALPHABET[i % 62]
    rows = []
    for y in range(region.height):
        rows.append("".join(encode(mapping[colors[y * region.width + x]]) for x in range(region.width)))
    return {"colors": ["#" + "".join(f"{v:02x}" for v in c) for c in palette], "symbol_width": width, "rows": rows}


def decode_palette_rows(encoding: dict) -> Image.Image:
    """Pure decoder used to check target reconstruction and proposed model outputs."""
    width = encoding["symbol_width"]
    pal = [tuple(bytes.fromhex(c.lstrip("#"))) for c in encoding["colors"]]
    rows = encoding["rows"]
    if width not in (1, 2) or not rows:
        raise ValueError("Invalid grid encoding")
    row_len = len(rows[0])
    if row_len % width or any(len(r) != row_len for r in rows):
        raise ValueError("Non-rectangular pixel tile")
    def read(sym):
        idx = ALPHABET.index(sym) if width == 1 else ALPHABET.index(sym[0]) * 62 + ALPHABET.index(sym[1])
        return pal[idx]
    flat = [read(row[i:i+width]) for row in rows for i in range(0, row_len, width)]
    image = Image.new("RGBA", (row_len // width, len(rows)))
    image.putdata(flat)
    return image


class OccupancySampler:
    """Fast foreground-biased region sampler using an alpha summed-area table.

    Created once per source image; each sampled patch takes O(1) occupancy
    queries instead of repeatedly scanning mostly transparent regions.
    """
    def __init__(self, image: Image.Image):
        self.width, self.height = image.size
        alpha = image.getchannel("A")
        raw = alpha.tobytes()
        self.occupied = [(i % self.width, i // self.width) for i,a in enumerate(raw) if a]
        # Opaque scene backgrounds can have alpha=255 everywhere. Pure alpha
        # sampling disproportionately chooses blank skies/walls. Prefer local
        # boundaries and color transitions for most patch placements.
        rgba = image.convert('RGBA').tobytes()
        self.edges = []
        w=self.width
        for y in range(1, self.height, 2):
            for x in range(1, self.width, 2):
                i=(y*w+x)*4
                if not rgba[i+3]:
                    continue
                if rgba[i:i+4] != rgba[i-4:i] or rgba[i:i+4] != rgba[i-w*4:i-w*4+4]:
                    self.edges.append((x,y))
        stride = self.width + 1
        self.prefix = [0] * (stride * (self.height + 1))
        for y in range(self.height):
            acc = 0
            for x in range(self.width):
                acc += bool(raw[y*self.width + x])
                self.prefix[(y+1)*stride + x+1] = self.prefix[y*stride+x+1] + acc

    def density(self, x: int, y: int, size: int) -> int:
        p = self.prefix; w = self.width + 1
        return p[(y+size)*w+x+size] - p[y*w+x+size] - p[(y+size)*w+x] + p[y*w+x]

    def choose(self, patch: int, rng: random.Random):
        if not self.occupied:
            return None
        size = min(patch, self.width, self.height)
        # At least 25% of the local patch should contain actual artwork.
        threshold = max(2, math.ceil(.25 * size * size))
        best = (0, None)
        for _ in range(32):
            anchors = self.edges if self.edges and rng.random() < .8 else self.occupied
            cx,cy = anchors[rng.randrange(len(anchors))]
            x = max(0, min(self.width-size, cx-rng.randrange(size)))
            y = max(0, min(self.height-size, cy-rng.randrange(size)))
            count = self.density(x,y,size)
            if count >= threshold:
                return x,y,x+size,y+size
            if count > best[0]:
                best = count,(x,y,x+size,y+size)
        # Truly filamentary sprites get a best-effort fallback, but avoid
        # generating patches that are almost entirely transparent.
        return best[1] if best[0] >= max(2, math.ceil(.12*size*size)) else None


def choose_bbox(image: Image.Image, patch: int, rng: random.Random):
    """Convenience entrypoint; prefer one persistent sampler per image."""
    return OccupancySampler(image).choose(patch, rng)


def damage(image: Image.Image, bbox: tuple[int,int,int,int], mode: str, salt: int):
    """Deterministic visual input renderer: only the selected region is changed."""
    im = normalize_transparency(image).copy()
    pixels = im.load()
    x0,y0,x1,y1 = bbox
    rng = random.Random(salt)
    for y in range(y0,y1):
        for x in range(x0,x1):
            r,g,b,a = pixels[x,y]
            if mode == "erase":
                pixels[x,y] = (0,0,0,0)
            elif mode == "color_shift" and a:
                pixels[x,y] = (g,b,r,a)
            elif mode == "drop_pixels" and rng.random() < .55:
                pixels[x,y] = (0,0,0,0)
            elif mode not in TASK_MODES:
                raise ValueError("Bad corruption mode")
    return im


def render_input(root: Path, record: dict) -> Image.Image:
    """Compute multimodal input from original source + recipe (never from target grid)."""
    source = normalize_transparency(Image.open(root / record["source_image"]))
    box = tuple(record["bbox"])
    return damage(source, box, record["mode"], record["salt"])


def _source_path(root: Path, manifest: Path, item: dict):
    if "image" in item:
        return manifest.parent / item["image"]
    return root / item["path"]


def build_sft(root: Path, manifest: Path, out: Path, *, per_image: int = 16,
              patch_sizes=(4, 8, 16), split="train", shard_size=10000,
              seed="pixelagi-sft-v1", max_records=None) -> dict:
    """Stream bounded-memory, deterministic SFT task JSONL; never writes duplicate images.

    Output records contain assistant tile target + input rendering recipe. These
    are NOT ready-made text-only SFT examples: the actual input is a rendered
    image. Use a multimodal loader; text-only training would leak semantics.
    """
    if per_image < 1 or shard_size < 1 or any(p < 2 for p in patch_sizes):
        raise ValueError("per_image, shard_size and patch sizes must be positive")
    if split not in ("train", "val", "test"):
        raise ValueError("Choose a single split")
    if max_records is not None and max_records < 1:
        raise ValueError("max_records must be positive")
    out.mkdir(parents=True, exist_ok=True)
    manifest_entries = jsonl_read(manifest)
    selected = [x for x in manifest_entries if x["split"] == split]
    count = 0
    groups = set()
    used_modes = Counter()
    count_source = Counter()
    shard = 0
    fh = None
    paths = []
    try:
        for item in selected:
            source = _source_path(root, manifest, item)
            if not source.exists():
                raise FileNotFoundError(source)
            image = normalize_transparency(Image.open(source))
            if image.getchannel("A").getbbox() is None:
                continue
            seen = set()  # Eliminate identical (mode, bbox) within each source.
            sampler = OccupancySampler(image)
            attempts = 0
            emitted = 0
            rng = random.Random(_seed(seed + "/" + item["id"]))
            while emitted < per_image and attempts < per_image * 12:
                if max_records is not None and count >= max_records:
                    break
                attempts += 1
                patch = patch_sizes[rng.randrange(len(patch_sizes))]
                bbox = sampler.choose(patch, rng)
                if bbox is None:
                    break
                mode = TASK_MODES[rng.randrange(len(TASK_MODES))]
                key = (mode, bbox)
                if key in seen:
                    continue
                seen.add(key)
                salt = rng.getrandbits(32)
                region = image.crop(bbox)
                # Keep a small number of simple flat-fill tasks, but avoid a
                # corpus dominated by uninformative opaque background patches.
                short_histogram = region.getcolors(maxcolors=2)
                if short_histogram is not None and len(short_histogram) == 1:
                    if rng.random() < .9:
                        continue
                corrupted = damage(image, bbox, mode, salt)
                if corrupted.crop(bbox).tobytes() == region.tobytes():
                    continue
                tile = palette_rows(image, bbox)
                label = {"tool": "tile", "x": bbox[0], "y": bbox[1], **tile}
                record = {
                    "id": hashlib.sha256(f"{seed}/{item['id']}/{mode}/{bbox}/{salt}".encode()).hexdigest()[:24],
                    "schema": "pixelagi-sft-v1", "source_id": item["id"], "source_image": str(source.relative_to(root)),
                    "source_sha256": item["image_sha256"], "unit_id": item["unit_id"],
                    "split": split, "license": item["source"]["license"], "task": "pixel_patch_repair",
                    "synthetic_supervision": True, "mode": mode, "bbox": list(bbox), "salt": salt,
                    "input": {"modality": "image", "render": "pixelagi_data.sft.render_input"},
                    "instruction": f"Repair the damaged {bbox[2]-bbox[0]}x{bbox[3]-bbox[1]} pixel region at ({bbox[0]},{bbox[1]}). "
                                   "Return one JSON tile action. Preserve pixels outside the region.",
                    "assistant": label,
                }
                if count % shard_size == 0:
                    if fh: fh.close()
                    path = out / f"{split}-{shard:05d}.jsonl"
                    paths.append(str(path))
                    fh = path.open("w", encoding="utf-8")
                    shard += 1
                fh.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
                used_modes[mode] += 1
                count_source[item["id"]] += 1
                count += 1
                emitted += 1
                groups.add(item["unit_id"])
            if max_records is not None and count >= max_records:
                break
    finally:
        if fh: fh.close()
    report = {
        "split": split, "records": count, "distinct_images": len(count_source),
        "distinct_units": len(groups), "modes": dict(used_modes), "requested_per_image": per_image,
        "shards": [Path(p).name for p in paths], "synthetic_supervision": True,
        "important": "Records are patch tasks, NOT independent original artworks or human trajectories",
    }
    (out / f"{split}-report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def materialize_view(root: Path, record: dict, image_out: Path) -> dict:
    """Adapter for image-conditioned chat SFT; no source/target grid in user turns."""
    im = render_input(root, record)
    image_out.parent.mkdir(parents=True, exist_ok=True)
    im.save(image_out, format="PNG")
    return {"id": record["id"], "messages": [
        {"role": "user", "content": [
            {"type": "image", "image": str(image_out)},
            {"type": "text", "text": record["instruction"]},
        ]},
        {"role": "assistant", "content": json.dumps(record["assistant"], separators=(",", ":"))},
    ]}
