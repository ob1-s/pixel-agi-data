"""Download immutable CC0 source atlases, extract genuine original frames.

Mirrored Duelyst frame metadata is a *converted* representation of original
plist frame coordinates. Do not claim these labels are artist brush strokes.
"""
from __future__ import annotations

import io
import json
import random
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path
from PIL import Image
from .core import git_blob_sha, jsonl_write, normalize_transparency, rgba_png, sha256, split_group, stats

RAW_HOST = "https://raw.githubusercontent.com/"
_ALLOWED = ("open-duelyst/duelyst", "t73liu/open-duelyst-assets", "eturner58/game-assets")


def raw_url(repo: str, revision: str, relative: str) -> str:
    if repo not in _ALLOWED:
        raise ValueError("Source repository not in explicit allowlist")
    if len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
        raise ValueError("Source must be pinned to a 40-character immutable commit")
    from urllib.parse import quote
    return RAW_HOST + repo + "/" + revision + "/" + quote(relative, safe="/")


def fetch(url: str, cache: Path, expected_git_sha: str | None = None) -> bytes:
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / sha256(url.encode())
    if path.exists():
        data = path.read_bytes()
    else:
        if not url.startswith(RAW_HOST):
            raise ValueError("Download URL not permitted")
        last_error = None
        for delay in (0, 1, 2, 4):
            if delay: time.sleep(delay)
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "pixelagi-data/0.1 (+research)"})
                with urllib.request.urlopen(req, timeout=25) as response:
                    data = response.read(30 * 1024 * 1024 + 1)
                if len(data) > 30 * 1024 * 1024:
                    raise ValueError("Download exceeds 30 MiB limit")
                break
            except (urllib.error.URLError, TimeoutError) as exc:
                last_error = exc
        else:
            raise RuntimeError(f"Cannot fetch {url}: {last_error}")
    if expected_git_sha and git_blob_sha(data) != expected_git_sha:
        raise ValueError("Git blob integrity check failed for " + url)
    if not path.exists():
        path.write_bytes(data)
    return data


def choose_frames(frames_by_action: dict, per_action: int, max_total: int) -> list[tuple[str, dict]]:
    """Spread picks across each action's sequence, not just its first frames."""
    choices = []
    priority = ("idle", "breathing", "attack", "run", "move", "cast", "hit", "death", "appear")
    keys = sorted(frames_by_action, key=lambda k: (priority.index(k) if k in priority else 99, k))
    for action in keys:
        arr = frames_by_action[action]
        if not isinstance(arr, list) or not arr:
            continue
        k = min(len(arr), per_action)
        indices = sorted(set(round(i * (len(arr) - 1) / max(k - 1, 1)) for i in range(k)))
        choices.extend((action, arr[i]) for i in indices)
    # Round-robin actions to preserve action diversity when max_total is small.
    groups = {a: [(a, f) for a2, f in choices if a2 == a] for a in keys}
    picked = []
    while len(picked) < max_total:
        advanced = False
        for action in keys:
            if groups[action] and len(picked) < max_total:
                picked.append(groups[action].pop(0)); advanced = True
        if not advanced: break
    return picked


def build_duelyst(root: Path, catalog: Path, *, max_units: int = 32, per_action: int = 2, max_per_unit: int = 8) -> dict:
    config = json.loads(catalog.read_text(encoding="utf-8"))
    source = config["source"]
    cache, out = root / "cache", root / "data"
    manifest = []
    errors = []
    seen = set()
    units = config["units"][:max_units]
    for unit in units:
        uid = unit["id"]
        try:
            prefix = f"assets/units/{uid}"
            meta_url = raw_url(source["repo"], source["revision"], prefix + ".json")
            atlas_url = raw_url(source["repo"], source["revision"], prefix + ".png")
            meta_raw = fetch(meta_url, cache)
            atlas_raw = fetch(atlas_url, cache)
            meta = json.loads(meta_raw)
            atlas = Image.open(io.BytesIO(atlas_raw)).convert("RGBA")
            if atlas.size != (meta["width"], meta["height"]):
                raise ValueError("Atlas dimensions contradict metadata")
            choices = choose_frames(meta["frames"], per_action, max_per_unit)
            for action, frame in choices:
                box = tuple(frame[k] for k in ("x0", "y0", "x1", "y1"))
                if not (0 <= box[0] < box[2] <= atlas.width and 0 <= box[1] < box[3] <= atlas.height):
                    raise ValueError("Invalid frame bbox: " + repr(box))
                crop = normalize_transparency(atlas.crop(box))
                st = stats(crop)
                if st["foreground_pixels"] < 80 or st["foreground_fraction"] < .003:
                    continue
                duplicate_key = st["rgba_sha256"]
                if duplicate_key in seen:
                    continue
                seen.add(duplicate_key)
                ident = f"duelyst/{uid}/{action}/{frame['frame_name'].rsplit('.',1)[0]}"
                loc = Path("frames") / (ident + ".png")
                path = out / loc
                path.parent.mkdir(parents=True, exist_ok=True)
                png = rgba_png(crop)
                path.write_bytes(png)
                manifest.append({
                    "id": ident, "split": split_group(uid), "unit_id": uid, "animation_action": action,
                    "frame_name": frame["frame_name"], "image": str(loc), "image_sha256": sha256(png),
                    "palette_semantics": "derived from original RGBA, not artist-authored palette",
                    "caption": None, "caption_reviewed": False,
                    "source": {
                        "project": "Duelyst original", "author": "Counterplay Games artists",
                        "license": "CC0-1.0", "license_url": source["license_url"],
                        "canonical_repo": source["canonical_repo"], "mirror_repo": source["repo"],
                        "mirror_revision": source["revision"], "atlas_url": atlas_url,
                        "metadata_url": meta_url, "atlas_sha256": sha256(atlas_raw),
                        "metadata_sha256": sha256(meta_raw), "source_frame_bbox": list(box),
                        "source_metadata_type": "plist converted to JSON by mirror maintainer",
                    },
                    "stats": st,
                })
        except Exception as exc:
            errors.append({"unit": uid, "error": str(exc)})
    jsonl_write(out / "manifest.jsonl", manifest)
    report = {"source_units_requested": len(units), "frames_saved": len(manifest),
              "groups_per_split": dict(Counter({s: len({x['unit_id'] for x in manifest if x['split'] == s}) for s in ("train", "val", "test")})),
              "frames_per_split": dict(Counter(x["split"] for x in manifest)),
              "failures": errors}
    (out / "ingestion_report.json").write_text(json.dumps(report, indent=2))
    return report


def index_examples(root: Path) -> dict:
    """Register local, provenance-mapped sample references without fetching."""
    config = json.loads((root / "registry" / "sample_provenance.json").read_text())
    items = []
    for spec in config:
        loc = Path(spec["path"])
        data = (root / loc).read_bytes()
        im = Image.open(io.BytesIO(data)).convert("RGBA")
        items.append({"id": spec["id"], "unit_id": spec["unit_id"], "split": split_group(spec["unit_id"]),
                      "path": str(loc), "image_sha256": sha256(data), "source": spec["source"], "stats": stats(im),
                      "caption": None, "caption_reviewed": False})
    jsonl_write(root / "examples" / "manifest.jsonl", items)
    return {"samples": len(items), "units": len(set(v["unit_id"] for v in items))}
