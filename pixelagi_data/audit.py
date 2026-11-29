"""Cross-artist provenance and diversity audit for a frozen multistyle corpus."""
from __future__ import annotations
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from PIL import Image
from .core import jsonl_read, sha256, normalize_transparency


def _dhash(image: Image.Image) -> int:
    im = normalize_transparency(image).convert('RGB').resize((9, 8), Image.Resampling.NEAREST).convert('L')
    v = list(im.getdata())
    result = 0
    for y in range(8):
        for x in range(8):
            result = (result << 1) | int(v[y*9+x] > v[y*9+x+1])
    return result


def audit_multistyle(root: Path, manifest_file: Path, *, max_findings=100):
    data = jsonl_read(manifest_file)
    by_split = defaultdict(set)
    by_artist, by_domain, by_style, by_ambience, by_concept = (Counter() for _ in range(5))
    resolutions = Counter()
    sha_to_split = defaultdict(set)
    phashes = []
    failures = []
    for x in data:
        split = x.get('split')
        artist = x.get('artist')
        if split not in ('train', 'val', 'test') or not artist:
            failures.append({'id': x.get('id'), 'reason': 'Missing split/artist'})
            continue
        by_split[split].add(artist)
        by_artist[artist] += 1
        by_domain[x['domain']] += 1
        for tag in x.get('style_tags', []): by_style[tag] += 1
        for tag in x.get('ambience_tags', []): by_ambience[tag] += 1
        for tag in x.get('concept_tags', []): by_concept[tag] += 1
        resolutions[f"{x['stats']['width']}x{x['stats']['height']}"] += 1
        if x['source'].get('license') != 'CC0-1.0':
            failures.append({'id': x.get('id'), 'reason': 'Not explicitly CC0'})
        path = manifest_file.parent / x['image']
        if not path.is_file():
            failures.append({'id': x.get('id'), 'reason': 'Missing materialized PNG'})
            continue
        if sha256(path.read_bytes()) != x['image_sha256']:
            failures.append({'id': x.get('id'), 'reason': 'Source image SHA-256 mismatch'})
            continue
        with Image.open(path) as im:
            phashes.append((x['id'], artist, split, _dhash(im)))
        sha_to_split[x['stats']['rgba_sha256']].add(split)
    split_overlaps={f'{a}-{b}':sorted(by_split[a]&by_split[b]) for a,b in [('train','val'),('train','test'),('val','test')]}
    sha_cross=sum(len(s)>1 for s in sha_to_split.values())
    if any(split_overlaps.values()) or sha_cross:
        failures.append({'reason': 'Train/eval leakage: artist or exact RGBA duplicate', 'overlaps': split_overlaps, 'sha_cross': sha_cross})
    # LSH candidate search for near duplicates across creators (review hints, not bans).
    buckets=defaultdict(list)
    suspected=[]
    for id, artist, split, h in phashes:
        seen=set()
        for i in range(4):
            key=(i, (h >> (i*16)) & 65535)
            for previous in buckets[key]:
                other_id, other_artist, other_split, other_hash=previous
                if other_id in seen or other_artist==artist:continue
                seen.add(other_id)
                d=(h^other_hash).bit_count()
                if d<=3:
                    suspected.append({'a': id, 'b': other_id, 'artists':[artist,other_artist], 'splits':[split,other_split], 'dhash_hamming':d})
                    if len(suspected)>=max_findings:
                        break
            buckets[key].append((id,artist,split,h))
            if len(suspected)>=max_findings:break
        if len(suspected)>=max_findings:break
    return {'images':len(data), 'artists':len(by_artist),'artist_by_split':{s:sorted(by_split[s]) for s in ('train','val','test')},
            'artist_overlap':split_overlaps,'exact_duplicates_across_splits':sha_cross,
            'counts':{'artists':dict(by_artist),'domains':dict(by_domain),'styles':dict(by_style),
                      'ambiences':dict(by_ambience),'concepts':dict(by_concept), 'resolutions': dict(resolutions)},
            'suspected_cross_artist_near_duplicates':suspected, 'findings_truncated':len(suspected)>=max_findings,
            'errors':failures,'valid':not failures,
            'policy':'Perceptual candidates require human review; exact duplicates and artist split overlaps fail.'}
