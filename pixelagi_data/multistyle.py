"""License-gated, cross-artist pixel-art ingestion from a pinned local CC0 mirror.

Input is a sparse, pinned checkout and NOT arbitrary web-scraped data. The code
never follows external symlinks, never treats an unreviewed license as CC0, and
keeps input artist labels distinct from automatically generated training tasks.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from PIL import Image, UnidentifiedImageError
from .core import jsonl_write, normalize_transparency, rgba_png, sha256, stats

EXCLUDED_PARTS = {"preview", "screenshots", "screenshots-old", "source", "psd", "docs", "audio", "music", ".git"}
EXCLUDED_NAMES = ("preview", "cover", "screenshot", "mockup", "example", "promo", "logo", "banner", "readme", "_x2", "_x3", "_x4", "@2x", "@4x")
RESERVED_ARTISTS = {"run", "angais", "codepawl"}  # restricted model-generated / project-only assets


def _inside(path: Path, directory: Path) -> bool:
    try:
        return path.resolve().is_relative_to(directory.resolve())
    except (ValueError, OSError):
        return False


def verify_pack(pack_dir: Path, root: Path, config: dict) -> tuple[Path, str]:
    if not _inside(pack_dir, root) or pack_dir.is_symlink():
        raise ValueError("Pack path escapes pinned source checkout")
    license_paths = [p for p in pack_dir.rglob('*') if p.is_file() and p.name.lower() in ('license.txt', 'licence.txt') and _inside(p, root)]
    # All selected packs are expected to carry one license under their 2D/ scope.
    if not license_paths:
        raise ValueError("No local pack license; quarantined")
    licenses = []
    for file in license_paths:
        text = file.read_text(encoding='utf-8', errors='replace')
        if not ("SPDX-License-Identifier: CC0-1.0" in text or "CC0 1.0 Universal" in text or "Creative Commons Zero" in text or "Creative Commons Zero, CC0" in text or "CC0 1.0" in text):
            raise ValueError("Incompatible or ambiguous license: " + str(file))
        licenses.append((file, text))
    return licenses[0][0], sha256("\n".join(x[1] for x in licenses).encode('utf-8'))


def _candidates(pack_dir: Path, *, seed: str):
    groups = defaultdict(list)
    for file in pack_dir.rglob('*.png'):
        if not file.is_file() or file.is_symlink() or not _inside(file, pack_dir):
            continue
        rel = file.relative_to(pack_dir)
        bits = [p.lower() for p in rel.parts]
        if any(b in EXCLUDED_PARTS for b in bits[:-1]) or any(x in bits[-1] for x in EXCLUDED_NAMES):
            continue
        if file.stat().st_size > 16 * 1024 * 1024:
            continue
        bucket = str(rel.parent).split('/')[0]
        groups[bucket].append(file)
    rng = random.Random(seed)
    for key in groups:
        groups[key].sort()
        rng.shuffle(groups[key])
    keys = sorted(groups)
    rng.shuffle(keys)
    while keys:
        next_keys = []
        for key in keys:
            if groups[key]:
                yield groups[key].pop()
            if groups[key]:
                next_keys.append(key)
        keys = next_keys


def frame_slices(image: Image.Image, spec: dict, rel_path: str = '', max_per_file: int = 24):
    """Split real, REGULAR sprite sheets, not painted scenes or guessed object boxes.

    A filename such as `Run (32x32).png` supplies explicit frame dimensions.
    Otherwise only unambiguous horizontal animation strips and *named* tileset
    atlases are sliced. Provenance stores both the original image and pixel bbox.
    """
    name = Path(rel_path).name.lower()
    meta = re.search(r'\((\d{1,3})x(\d{1,3})\)', name)
    tw = th = 0
    if meta:
        tw, th = map(int, meta.groups())
    elif spec.get('tile_size') and spec.get('tile_filename_substring','').lower() in name:
        tw = th = int(spec['tile_size'])
    elif 'tileset' in name and min(image.size) >= 256 and max(image.size) <= 2048:
        tw = th = 32
    elif (image.width >= image.height * 3 and image.height <= 128 and
          ('spritesheet' in rel_path.lower() or image.width % image.height == 0)):
        tw = th = image.height
    if not (8 <= tw <= 128 and 8 <= th <= 128 and image.width % tw == 0 and image.height % th == 0):
        yield None, image
        return
    boxes = [(x,y,x+tw,y+th) for y in range(0,image.height,th) for x in range(0,image.width,tw)]
    if len(boxes) <= 1:
        yield None, image
        return
    # Deterministic broad sample of the grid; do not only take the first row.
    seed=int.from_bytes(hashlib.sha256(rel_path.encode()).digest()[:8], 'big')
    random.Random(seed).shuffle(boxes)
    for box in boxes[:max_per_file]:
        yield box, image.crop(box)


def ingest_multistyle(root: Path, source_root: Path, registry_file: Path, *, max_packs=None, max_images_per_pack=75,
                      artist_splits: dict | None = None, out_dir: Path | None = None, pack_ids: set[str] | None = None) -> dict:
    """Build independent artist/style manifest. A license mismatch aborts the pack.

    The image files are copies of actual CC0 human artwork. Alterations only
    normalize fully transparent pixels and optionally perform declared grid cuts.
    """
    cfg = json.loads(registry_file.read_text())
    source = cfg['source']
    if len(source['revision']) != 40 or not all(c in '0123456789abcdef' for c in source['revision']):
        raise ValueError('Source revision must be immutable 40-hex commit')
    source_root = source_root.resolve()
    if not source_root.exists():
        raise FileNotFoundError(source_root)
    artist_splits = artist_splits or cfg['artist_splits']
    assert set(artist_splits).issuperset({'val', 'test'})
    out = out_dir or root/'data'/'multistyle'
    out.mkdir(parents=True, exist_ok=True)
    records, failures, stats_by_pack = [], [], []
    seen = set()
    pack_specs = [x for x in cfg['packs'] if pack_ids is None or x['id'] in pack_ids]
    pack_specs = pack_specs[:max_packs] if max_packs else pack_specs
    if pack_ids and len(pack_specs) != len(pack_ids):
        raise ValueError('Unknown requested pack ID: '+repr(sorted(pack_ids-set(x['id'] for x in pack_specs))))
    for spec in pack_specs:
        pid, artist = spec['id'], spec['artist']
        if artist.lower() in RESERVED_ARTISTS or spec.get('review_status') != 'approved-cc0':
            failures.append({'pack': pid, 'status': 'quarantined', 'reason': 'unapproved source or excluded creator'})
            continue
        packdir = (source_root / spec['path'])
        try:
            licfile, lic_hash = verify_pack(packdir, source_root, spec)
            saved = 0
            for file in _candidates(packdir, seed=source['revision']+pid):
                if saved >= max_images_per_pack:
                    break
                try:
                    with Image.open(file) as opened:
                        if opened.format != 'PNG' or opened.width > 2048 or opened.height > 2048 or opened.width < 8 or opened.height < 8:
                            continue
                        # Unsupported or incomplete Git LFS pointers are skipped, not silently indexed.
                        image = normalize_transparency(opened)
                except (OSError, ValueError, UnidentifiedImageError):
                    continue
                # Explicit named-grid extraction only, never resize a real sprite to fake extra data.
                tile_mode = spec.get('tile_size') if spec.get('tile_filename_substring', '').lower() in file.name.lower() else None
                for box, img in frame_slices(image, {'tile_size': tile_mode}, str(file.relative_to(packdir))):
                    if saved >= max_images_per_pack:
                        break
                    if img.width > 1024 or img.height > 1024:
                        continue
                    # Remove empty transparent padding while retaining the exact
                    # original file + sub-frame coordinates in provenance.
                    alpha_bbox = img.getchannel('A').getbbox()
                    if not alpha_bbox: continue
                    padding = 2
                    crop_bbox=(max(0,alpha_bbox[0]-padding),max(0,alpha_bbox[1]-padding),
                               min(img.width,alpha_bbox[2]+padding),min(img.height,alpha_bbox[3]+padding))
                    img=img.crop(crop_bbox)
                    st = stats(img)
                    if st['foreground_pixels'] < 12 or st['colors_rgba'] > 2048:
                        continue
                    duplicate = st['rgba_sha256']
                    if duplicate in seen:
                        continue
                    seen.add(duplicate)
                    rel = file.relative_to(source_root)
                    suffix = '' if box is None else f"/{box[0]}-{box[1]}"
                    uid = f"community/{pid}/{str(rel.relative_to(spec['path'])).rsplit('.', 1)[0]}{suffix}"
                    rel_dest = Path('frames') / (hashlib.sha256(uid.encode()).hexdigest()[:20]+'.png')
                    written = rgba_png(img)
                    path = out/rel_dest
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(written)
                    split = 'test' if artist in artist_splits['test'] else 'val' if artist in artist_splits['val'] else 'train'
                    records.append({
                        'id': uid, 'unit_id': f"{artist}/{pid}", 'split': split, 'image': str(rel_dest), 'image_sha256': sha256(written),
                        'artist': artist, 'pack_id': pid, 'domain': spec['domain'], 'style_tags': spec['style_tags'],
                        'concept_tags': spec['concept_tags'], 'ambience_tags': spec['ambience_tags'],
                        'source': {'project': spec['title'], 'author': artist, 'license': 'CC0-1.0',
                                   'license_url': spec['source_url'], 'mirror_repo': source['repo'],
                                   'mirror_revision': source['revision'], 'mirror_file': str(rel),
                                   'source_license_file': str(licfile.relative_to(source_root)), 'source_license_sha256': lic_hash,
                                   'original_file_sha256': sha256(file.read_bytes()), 'source_frame_bbox': list(box) if box else None,
                                   'normalized_crop_bbox': list(crop_bbox),
                                   'provenance_status': 'pack-rights-verified; file-human-authorship-inherited-from-pack'},
                        'stats': st,
                        'task_provenance': 'art-human-made; future SFT corrections are synthetic'
                    })
                    saved += 1
            stats_by_pack.append({'pack': pid, 'artist': artist, 'images': saved, 'split': split if saved else None})
        except Exception as exc:
            failures.append({'pack': pid, 'status': 'failed', 'reason': str(exc)[:400]})
    records.sort(key=lambda x: x['id'])
    jsonl_write(out/'manifest.jsonl', records)
    report = {'source': source, 'packs_requested': len(pack_specs), 'packs_successful': sum(x['images']>0 for x in stats_by_pack),
              'unique_images': len(records), 'unique_artists': len({x['artist'] for x in records}),
              'distinct_domains': dict(Counter(x['domain'] for x in records)),
              'artist_per_split': {s: sorted({x['artist'] for x in records if x['split']==s}) for s in ['train', 'val', 'test']},
              'images_per_split': dict(Counter(x['split'] for x in records)), 'pack_stats': stats_by_pack, 'failures': failures,
              'note': 'Images are source artwork; generated SFT tasks are deterministic synthetic supervision, not human drawing trajectories.'}
    (out/'ingestion_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    return report
