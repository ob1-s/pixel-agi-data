# Pixel-AGI · Data Lab

**A provenance-first dataset builder for a tiny programmable pixel-art agent.**

Goal: train/evaluate small vision-language models that choose where/how to edit an exact RGBA or palette-indexed raster canvas with short actions. **No SVG, no Aseprite clone, no model dependencies, no pseudo-human drawing trajectories.**

> **Research training gate (Nov 2026):** GPU training is not yet benchmark-qualified. Read the [evidence-based SFT protocol](docs/TRAINING_PROTOCOL_2026-11.md) and [blocking preflight issue](https://github.com/ob1-s/pixel-agi-data/issues/1). The prototype trainer requires an explicit unvalidated-smoke acknowledgment and must not be treated as a tuned recipe.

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

## Multi-artist, multi-domain v1 (Nov 29, 2026)

Our initial Duelyst-only benchmark proved the renderer and repair SFT task mechanics, but is **one studio / one visual domain**. The new [multi-artist registry](registry/multistyle_cc0_v1.json) catalogues **40 CC0 candidate packs from 12 independent creators**. Categories include monochrome and 1-bit icons, detailed fantasy, gothic horror, sunny platformers, ambient parallax scenes, top-down RPG and towns, sci-fi, nature, UI, effects and textures.

The live pilot has a [dedicated GitHub workflow](.github/workflows/multistyle-pilot.yml), and a separate [expanded build](.github/workflows/multistyle-expanded.yml) uses **hard per-pack LFS object and byte budgets**. Only source packs carrying independently verified CC0 license files are admitted; it intentionally does **not** inherit a blanket license from the mixed-license upstream asset repository. Source artwork and synthesized pixel repair tasks are counted separately, and author-level validation/test splits are disjoint from training. See [protocol](docs/MULTISTYLE.md) for rights checks, limitations, and benchmark design.

```bash
# Download only some curated, explicitly CC0 source PNGs, not the whole upstream asset repository.
PIXELAGI_LFS_FILES_PER_PACK=35 PIXELAGI_LFS_MIB_PER_PACK=5 \
  bash scripts_sparse_fetch_multistyle.sh /tmp/cc0-originals \
  0x72-dungeon-tileset-ii ansimuz-gothicvania-cemetery pixel-adventure
pixelagi-data ingest-multistyle --source-root /tmp/cc0-originals \
  --pack-ids 0x72-dungeon-tileset-ii,ansimuz-gothicvania-cemetery,pixel-adventure
pixelagi-data audit-multistyle
```

**Do not label this as 10 million independently created examples.** We target 10M supervised *edit tasks* over a large, deduplicated, permissioned source-art corpus, with independent artist and concept holdouts. A baseline model still needs to be trained; no SFT improvement is claimed.

## Multi-artist real-art expanded release (Nov 29, 2026)

The new pinned CC0-only collector produced **1,575 distinct images from 12 creators and 31,200 synthetic patch-repair tasks** (37 of 40 packs yielded qualifying images) with creator-held-out validation and test. This is a successful engineering release, **not** evidence of pixel-art generation quality or trained-model performance. See [release audit](docs/MULTISTYLE_RELEASE.md) and [vision-to-action SFT baseline](docs/VLM_BASELINE.md).
