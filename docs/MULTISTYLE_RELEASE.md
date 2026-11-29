# Multi-style CC0 corpus: first expanded reproducible release

**Status:** SUCCESS, [GitHub Actions #46220305647](https://github.com/ob1-s/pixel-agi-data/actions/runs/46220305647), 2026-11-29 UTC. This file reports actual downloaded assets and synthetic SFT labels, not projected counts.

## Frozen source

- Source: `series-ai/jam-ready-assets` at `64f9ddc33d42353f9eee105e0a16ec48323f2d20`.
- Per-pack `License.txt` must explicitly identify CC0 1.0. Other licenses (including RUN License, even though its assets may be freely usable in RUN games) are **not eligible**.
- Exact original atlas filename and SHA-256, source revision, per-frame coordinates, and imported crop coordinates recorded per image.
- 40 packs selected by explicit registry, 37 yielded usable original images. Two packs were quarantined due to missing local license text; another yielded no qualified images.

## Actual dataset

| Metric | Observed |
|---|---:|
| Distinct source-derived images | **1,575** |
| Independent creators | **12** |
| Selected packs | 40 |
| Packs with ≥1 qualified image | 37 |
| Conceptual subject domains | 13 |
| Train images / artists | 1,110 / 9 |
| Validation images / artists | 315 / 1 (GrafxKid) |
| Test images / artists | 150 / 2 (Ansimuz; Pixel Frog) |
| Train SFT repair tasks | **21,925** |
| Validation SFT repair tasks | **6,275** |
| Test SFT repair tasks | **3,000** |
| **SFT repair tasks total** | **31,200** |

**Quality controls:** the audit found zero exact-pixel duplicates across splits and no creator crossing train/val/test. Perceptual near-duplicate flags exist and are not proof of leakage; the dHash heuristic is very sensitive to simple monochrome silhouettes and requires review. Count 1,575 as distinct **exact images**, not 1,575 independent drawing decisions or studio styles.

**Composition:** Foozle 564 images, GrafxKid 315, Kenney 260 (approximately 72% combined). This is an important dataset imbalance; use creator-balanced sampling and report results per artist. Source diversity is still the major bottleneck.

## Scientific scope

The exported SFT tasks are target-aware **synthetic patch corruptions of human-made artwork**. They are not human action recordings. They predominantly teach local pixel restoration; some erased patches are not uniquely reconstructible from the damaged image alone. For an objective SFT baseline, use `pixelagi_data.vlm.chat_sft_example(...,objective="reference_copy")` to show the actual reference **as an image** alongside the damaged canvas. Test unguided artistic completions as a separate, inherently ambiguous task family.

A short exact palette-grid action teaches pixels-to-code transcription, not automatically competent original illustration. Our research question is whether this skill transfers into iterative selective editing, then genuinely new compositions. No Qwen model has been trained or evaluated yet.

## Reproduction

Download the `pixelagi-multistyle-cc0-expanded` artifact from the build run; artifact retention is temporary (30 days).

```
pixelagi-data ingest-multistyle --help
pixelagi-data audit-multistyle --help
pixelagi-data make-sft --help
pixelagi-data inspect-vlm --tasks data/multistyle/sft/val-00000.jsonl
```

Future releases need: artist/style quality curation, separate studio-level benchmarks, exact and perceptual de-dup across all previous corpora, caption/ambience annotations with source provenance, curated complex scenes and animation consistency, and an SFT learning curve on the same fixed test sets.
