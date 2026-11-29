# Pixel-AGI · Data Lab

**A provenance-first dataset builder for a tiny programmable pixel-art agent.**

Goal: train/evaluate small vision-language models that choose where/how to edit an exact RGBA or palette-indexed raster canvas with short actions. **No SVG, no Aseprite clone, no model dependencies, no pseudo-human drawing trajectories.**

## What exists today (v0.1)

- **5 real, verified CC0 example PNGs:** 1 complex Duelyst character frame (100×100) + 4 Kenney sprites (18×18 / 24×24), all with per-file source records and checksums.
- **32 real Duelyst sprite-sheet sources selected** across bosses, six factions, and neutral units. Seed catalog pins a specific revision of the maintained mirror, which contains PNG atlases + frame-coordinate JSON converted from the original game .plist files.
- **Automated downloader and slicer** for up to 8 frames per unit, stratified across animation actions. Frame records include SHA-256 source hashes, original sheet coordinates, frame size, colors, alpha occupancy, and exact source URLs.
- **Character-level train/val/test split**; frames from the same character never cross splits. Exact duplicate RGBA frames are dropped.
- **Honest task generator**: visual reconstruction and deterministic masked/corrupted local repair, with explicit flags that generated corruption is *not* a historical human drawing action.
- **Benchmark metrics:** foreground exact-match, alpha IoU, precision, recall. Never evaluate only full-canvas accuracy: 90% background can create misleadingly high results.

**Important:** The 32 source catalog entries are *not* 32 downloaded or processed assets in this package. Live bulk downloading requires network access. The checked-in benchmark contains five actually materialized CC0 images and a runnable offline test suite. No VLM was run; no user data was used.

## Quick start

```bash
python -m pip install -e .
pixelagi-data index-examples
pixelagi-data preview
pixelagi-data make-tasks --manifest examples/manifest.jsonl
python -m unittest discover -s tests -v
```

To build the initial **32-unit Duelyst corpus** on a computer or GitHub Actions runner with network access:

```bash
pixelagi-data ingest-duelyst --max-units 32 --per-action 2 --max-per-unit 8
pixelagi-data make-tasks --manifest data/manifest.jsonl
pixelagi-data preview --manifest data/manifest.jsonl --output data/contact.png
```

The resulting corpus is under `data/`, downloaded cache under `cache/` (both gitignored). Use the manual GitHub Actions `build-cc0-dataset` workflow to fetch, validate and upload a downloadable artifact without committing hundreds of images into Git history.

## Data model

Each frame record (`data/manifest.jsonl`) contains:

```json
{
  "id": "duelyst/boss_andromeda/idle/boss_andromeda_idle_000",
  "unit_id": "boss_andromeda",
  "split": "train",
  "animation_action": "idle",
  "image": "frames/duelyst/boss_andromeda/idle/boss_andromeda_idle_000.png",
  "source": {
    "license": "CC0-1.0",
    "mirror_revision": "9fd0a16b611be8c9b991806ec5a6f602aa981823",
    "source_frame_bbox": [101, 707, 201, 807]
  },
  "stats": {"foreground_pixels": 987, "colors_rgba": 18}
}
```

Example is schematic; actual split is computed deterministically from the unit ID. The frame is artist-made; its manifest and extraction tasks are mechanically derived.

## What we're **not** doing

- No model-generated pixels masquerading as human artwork.
- No scraped sources with unknown rights or model-output training prohibitions.
- No frame-level random split that leaks animated character poses into test sets.
- No AI captions presented as expert human annotations.
- No assumption that a short exact grid encoding is an agent's good drawing policy.

## Source rights

- **Duelyst:** The 2023 original public release is CC0-1.0. Canonical repository: [open-duelyst/duelyst](https://github.com/open-duelyst/duelyst). We use pinned atlas/frame-coordinate copies from [t73liu/open-duelyst-assets](https://github.com/t73liu/open-duelyst-assets). Track canonical and mirror provenance separately.
- **Kenney:** [Pixel Platformer](https://kenney.nl/assets/pixel-platformer) is CC0-1.0; example images were previously imported from a repository copy of this pack.
- Our pipeline code is MIT; code license **does not relicense source artwork**. Source attribution records are preserved voluntarily even when not legally required.

See [DATA_CARD](docs/DATA_CARD.md), [CURATION](docs/CURATION.md), and [RESEARCH](docs/RESEARCH.md).

## SFT and benchmarks (v0.2)

This repository now has a **streaming, multimodal SFT task generator**. It stores a source reference, deterministic image-damage recipe, and short ground-truth `tile(x,y,palette,rows)` action. It **does not create one copied PNG per training sample**. At training time `render_input(root, task)` produces the damaged input image; `materialize_view` demonstrates a chat-style *image-conditioned* example. **Do not provide `source_image`, `assistant`, or the clean source image to the model as input.**

```bash
pixelagi-data index-examples
pixelagi-data make-sft --manifest examples/manifest.jsonl --split train --per-image 64 --shard-size 10000
pixelagi-data make-sft --manifest examples/manifest.jsonl --split val --per-image 16
pixelagi-data baseline-bench --tasks data/sft/val-00000.jsonl
```

Current local tests: **12/12 pass** (includes lossless palette-grid roundtrip, deterministic sharding, image rendering, split isolation, oracle and do-nothing baseline). These tasks are **synthetic supervision from human art**, not human brush histories. The seed set is too small for meaningful generalization claims.

### 10 million is a task-count target, not an artwork-count claim

10M can be streamed and sharded with bounded memory. But **32 source characters cannot provide 10M independent examples**. Collect thousands of distinct *permissioned, deduplicated* artworks and cap repeated near-identical crops per artwork. Track `distinct_images`, `distinct_units`, license/source, palette entropy, and corruption diversity separately from raw training examples. A 10M target only makes sense after smaller-scale learning curves (e.g. 5K → 50K → 500K) beat fixed held-out baselines.

For research-grade evaluation, freeze an entirely unseen character/asset-family holdout before training, and later add source/artist-holdout splits. The `bench.py` evaluator measures **patch RGBA exact-match**, foreground match and **alpha IoU**, plus preservation outside edited regions and action bytes. Always report do-nothing and oracle bounds; oracle performance is *not* a model result.

See [SFT_AND_BENCH](docs/SFT_AND_BENCH.md).

## Expanded source catalog

A second [pinned catalog](registry/duelyst_catalog_v1.json) contains **499 verified paired atlas+metadata filenames** discovered from the first GitHub directory listing (an API-capped page). This is **metadata, not downloaded examples**, and does not imply every sheet has passed per-frame validation. Source revision is fixed; the 32-unit curated seed remains the default.

```bash
pixelagi-data ingest-duelyst --catalog registry/duelyst_catalog_v1.json --max-units 128
pixelagi-data make-sft --manifest data/manifest.jsonl --split train --per-image 32
```

The manual GitHub Actions builder allows choosing `expanded` and 128/499 units. Inspect its failed-unit report before declaring a dataset usable. At 8 frames per unit and 32 tasks per frame, the **theoretical cap** for 499 units is ~127K tasks, not 10M; real counts will be lower due to deduplication and missing frames. To reach 10M responsibly, add *many more distinct licensed art sources* rather than hammering the same handful of sprites with randomized corruption.
