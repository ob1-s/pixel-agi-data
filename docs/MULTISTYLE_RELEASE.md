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


## Structure-aware SFT refresh (sampler v3; November 29, 2026)

[Successful build #46220854875](https://github.com/ob1-s/pixel-agi-data/actions/runs/46220854875) generated **31,033** synthetic training/benchmark tasks from the same 1,575 source images and 12 artists:

| Split | SFT tasks | Distinct source images used |
|---|---:|---:|
| Train | 21,828 | 1,104 |
| Validation | 6,267 | 315 |
| Test | 2,938 | 150 |

The updated sampler chooses local pixel-color transitions rather than predominantly opaque foreground. On the first 500 fixed-seed GrafxKid validation tasks, multi-color targets increased from **74.2%** to **99.0%**, and mean local edge fraction rose from **24.6%** to **32.2%**. The no-op exact-pixel baseline **rose** from 29.9% to 36.2%; do not misrepresent the new distribution as a no-op accuracy improvement. This is a task-information change, not model performance.

The new **recommended artifact** is `pixelagi-multistyle-cc0-expanded` on build #46220854875; the earlier 31,200-task release remains reproducible as build #46220305647. Both artifacts have temporary Actions retention; source assets are re-downloadable from the pinned original revision.

Two attempted packs were quarantined for unavailable local license evidence, and another produced no usable images. Automated dHash finds possible cross-artist near-matches on simple monochrome shapes; these require manual triage before any strong perceptual-leakage claim. Actual artist holdouts and exact RGBA cross-split hashes remain clean.
