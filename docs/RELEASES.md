# Pixel-AGI real-art pilot — quality sampler v2

Run: [GitHub Actions #46217991416](https://github.com/ob1-s/pixel-agi-data/actions/runs/46217991416) (completed successfully, November 29, 2026 UTC).

## Released data

| Measure | Count |
|---|---:|
| Candidate source units requested | 128 |
| Successfully extracted distinct character groups | 128 |
| Extracted real human-made animation frames | 862 |
| Exact unique frame SHA-256 values | 862 |
| Source ingestion failures | 0 |
| Train frames / character groups | 671 / 101 |
| Validation frames / character groups | 63 / 9 |
| Test frames / character groups | 128 / 18 |
| Train SFT patch tasks | 10,736 |
| Validation SFT patch tasks | 1,008 |
| Test SFT patch tasks | 2,048 |
| **Total SFT patch tasks** | **13,792** |

Original artwork: Duelyst (CC0-1.0), derived from pinned atlas metadata at `t73liu/open-duelyst-assets@9fd0a16b611be8c9b991806ec5a6f602aa981823`; licensed at [canonical release](https://github.com/open-duelyst/duelyst/blob/main/LICENSE). Programmatic task pairs are **synthetic edit tasks**, NOT recorded human painting trajectories.

## Baseline checks

First 500 validation tasks: *do-nothing* exact RGBA patch accuracy **36.382%**; alpha IoU **0.468749**. First 500 test tasks: do-nothing patch exact **37.5336%**; alpha IoU **0.495061**.

Oracle target-aware patch encoder gets **100%**, by design. This is NOT a model result. It merely verifies lossless target representation and evaluator correctness.

Quality sampler v2 selects patches with at least 25% artwork pixels when feasible (12% fallback). The earlier 128-unit pilot produced ~55% no-op RGBA patch accuracy, demonstrating why empty background must not dominate evaluation.

## Artifact

Workflow artifact: `pixelagi-128-human-art-pilot`. GitHub Actions artifacts are ephemeral (30-day retention). ZIP checksum, SHA-256:

```
ad171e6268851cda95b4416e72f216ed89915c0c97d4a0a1ef32aa6a47441767
```

The artifact includes `manifest.jsonl`, 862 extracted frame PNGs, compact SFT JSONL shards, per-split reports and a contact sheet. Image-conditioned inputs are reconstructed on demand by `pixelagi_data.sft.render_input`. Model loaders **must** keep label/clean-source fields out of the user input.

## Limitations and next milestones

- One game/studio is not enough to claim artistic diversity. Add independent CC0 sources and evaluate pack/studio holdouts.
- Animation poses are correlated; splits are by character, not by frame.
- SFT is patch repair, not autonomous whole-image creation or original human action imitation.
- Model benchmark: submit JSONL of predicted `tile` actions, score with `pixelagi-data eval-predictions`; no Qwen weights have been fine-tuned or evaluated yet.
- Scaling toward **10M** *training tasks* requires many more independent licensed artworks. Increasing crop variants on the same 862 frames would produce mostly redundant supervision.
