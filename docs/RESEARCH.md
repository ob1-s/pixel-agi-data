# Pixel-AGI research plan — after data

**Hypothesis:** a small VLM can improve pixel-art quality *per generated token* by drawing on an editable palette grid at adaptive spatial scales.

## Frozen, honest evaluation slices

1. Silhouette recreation from a visually shown reference (avoid inputting raw palette matrix to agent).
2. Palette-aware fill/shading after a coarse silhouette exists.
3. Local 8×8/16×16 repair of a damaged sprite without altering correct neighboring pixels.
4. Unseen character reconstruction, grouped by source-unit ID.
5. Source/artist-held-out test once additional CC0 collections exist.

## Baselines to compare

- Empty grid baseline (reveals alpha-background scoring traps).
- Uniform-grid local patch agent.
- Adaptive multi-level crop/patch agent.
- Code-drawing agent using same base pixel/line/stamp operations.
- Oracle target-aware run-length/quadtree encoders for **representation upper bounds only**, never model-performance results.

## Metrics and reproducibility

Evaluate alpha IoU, exact pixels on the actual reference foreground, palette color error, false positives, human preference and fidelity vs generated **model token count**. Fix prompt, observation resolution, image reference, tool action budget and model sampling seed when comparing. Capture every action and image render. Compute a separate 'program payload in bytes' statistic; byte count is not tokenizer length.

**First real model milestone:** give Qwen3.5 2B a real unseen crop, 128–512 emitted tokens, and at most 4 redraw iterations. Compare visually judged improvement against a uniform-grid agent. No model-based performance claims exist yet.
