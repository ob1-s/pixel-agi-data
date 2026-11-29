# Curation and licensing gates

1. **Upstream source:** identify author/owner and primary original project, not just a mirror or third-party collection.
2. **Allowed license:** explicit CC0/public domain or separately vetted permissive reuse, including commercial model training and use. Unknown licenses => quarantine; do not fetch into training corpus.
3. **Provenance:** preserve immutable commit/tag for repositories; record source URL, original path/animation frame coordinates, SHA-256 of download and extracted output. Avoid depending on mutable `main` links.
4. **Mechanical validity:** RGBA conversion without filtering; no interpolated resizing of training targets; validate atlas/frame bounds; normalize RGB of transparent pixels; reject empty sources.
5. **Clustering and grouping:** group all frames from the same unit in a single split. Prefer further split by character family/theme/source artist when available.
6. **Quality:** sample source at native resolution; note palette size, alpha distribution, exact duplicates, and broken export artifacts. Require actual human visual review before calling an example high-quality.
7. **Task generation:** separate original human-authored image from synthetic patch masks and corruptions. Store corruption seed and coordinates.
8. **Evaluation:** do not optimize or tune a method on the final held-out test set. Use validation to iterate. Do not inflate scores via transparent background.

## Quarantined source classes

- Unclear-origin asset packs or unattributed scraped sprites.
- Non-commercial model weights or generated outputs that forbid training/derivatives.
- Mixed-license community repositories without verified per-file grants.
- Sources that contain copyrighted game art under an unrelated `MIT` code license.

## Design for future additions

Add structured entries in `registry/` with source/license/provenance. Build adapters to ingest PNG, annotated sprite atlas coordinates, and editable Aseprite files (if provided permissively). Reuse the same frame manifest and stable group splitting. Don't call extracted command programs actual artist trajectories.
