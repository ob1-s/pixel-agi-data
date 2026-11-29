# Pixel-AGI: two-image vision-to-action baseline

The first SFT is deliberately narrow: given a **reference crop** and a **damaged canvas crop**, predict one exact palette tile operation. Reference and canvas views are losslessly zoomed by nearest-neighbor interpolation for vision encoders. It measures whether a small VLM can transcribe *visible, locally relevant pixels into valid actions*, not whether it can invent beautiful art.

## Example format

- User image 1: clean CC0 reference crop (only for `reference_copy`), composited onto an explicit checkerboard so alpha is visible to RGB-only encoders.
- User image 2: damaged canvas crop, same coordinates.
- User text: canvas dimensions, target bbox in global pixel coordinates, crop bbox, one JSON action constraint.
- Assistant text: `{ "tool": "tile", "x": ..., "y": ..., "colors": [...], "symbol_width": ..., "rows": [...] }`.

For `unguided_restore`, the user sees **only** the damaged crop. Its exact target is not uniquely inferable after erasing or recoloring. Track it as an *ambiguous image completion* benchmark and supplement exact-match scores with perceptual and human ratings; never compare it naively against `reference_copy`.

The vision exporter lives in `pixelagi_data.vlm.chat_sft_example(root, task, objective='reference_copy')`, returning an in-memory record with image markers in `messages` and a separate `images: [PIL.Image,...]` column. This is the convention documented for TRL conversational VLM datasets. It is **not** a text-only JSONL corpus: passing only the target JSON records to an SFT trainer would be information leakage / target memorization rather than vision grounding.

```python
from pixelagi_data.core import jsonl_read
from pixelagi_data.vlm import chat_sft_example
from pathlib import Path

root=Path('.')
task=jsonl_read(root / 'data/sft/train-00000.jsonl')[0]
record=chat_sft_example(root,task)
assert len(record['messages'][0]['content'])==3  # text + 2 zoomed images
```

Inspect the two vision images without running a model:

```bash
pixelagi-data inspect-vlm --tasks data/sft/val-00000.jsonl \
  --objective reference_copy --output data/vlm-reference-preview.png
```

## Actual experiments

Train three sizes of the same Qwen3.5 VLM family with identical fixed artist-heldout partitions:

1. **Zero-shot** via a fixed two-image prompt, one correction action and fixed output budget.
2. **SFT** on `reference_copy` with 2K / 10K / 50K training examples; compare `0.8B` vs `2B` vs `4B` if hardware budget permits. Track parsed action validity, exact foreground restoration, alpha IoU, compute and sampled token count.
3. **Transfer test** on unseen creators without supplying image 1 (`unguided_restore`), then on new prompts with no reference. These **test different skills**; perfect copying does not imply creative artistry.

Do not report the oracle as a model. Keep source artwork out of the user text except when the task explicitly supplies a reference **image**. For a valid blind test, inspect any near-duplicate findings across artists and reject suspected leaks.

### Operational caveats

- Full-image resizing can destroy individual pixel details; nearest-neighbor crops preserve them.
- The training set should limit repeated near-identical frames per artist and cap tasks per original artwork.
- Unverified LFS packs and restricted-license material must never be used.
- We have **not trained a Qwen model** in this repo and do not claim these hyperparameters or datasets guarantee performance.
- A compact exact palette tile is a copying strategy, not necessarily a short *generative program*. Later benchmarks must test hierarchical selective edits and novel compositions.

## Information-dense patches (sampler v3)

Alpha occupancy alone treats an entirely opaque, flat-color sky as maximally informative. The sampler now uses deterministic color-transition anchors 80% of the time, plus a small uniform sampling allowance (roughly 10% of candidate flat patches). It detects genuine local pixel edges even if all alpha values are 255. On the initial 500-example validation slice of the 1,575-image corpus, the fraction of multi-color target patches rose from **74.2% to 99.0%**; the average fraction of local edge pixels rose from **24.6% to 32.2%**. These are *task selection* metrics, not model performance. The ordinary no-op exact-match baseline actually rose from 29.9% to 36.2%, so **do not claim** the new sampler improved that metric. Regenerate the complete SFT release to publish v3 counts.

## TRL compatibility

Hugging Face TRL's documented VLM dataset format requires top-level `images` (a list of PIL images) alongside conversational `messages` containing `{"type":"image"}` placeholders, **not** embedded PIL objects within the message content. `chat_sft_example` follows this convention. Use `SFTConfig(max_length=None)` to avoid truncating image tokens. This adapter is offline-unit-tested; the Qwen/GPU trainer itself has not yet been executed.

## Optional single-GPU LoRA trainer (baseline only)

The optional launcher `scripts/train_qwen_vlm.py` creates TRL `prompt`/`completion` conversations with two PIL images per example. Training is **completion-only**, so the model learns the JSON action rather than simply reproducing the user prompt. It defaults to the 0.8B instruction model and 512 records for a cheap first SFT sanity check. The GPU path uses LoRA; its learning rate and training steps are provisional, not tuned results.

```bash
pip install -e .
python scripts/train_qwen_vlm.py --root /path/to/artifact-root --dry-run

# Requires a CUDA GPU + separately installed modern compatible libraries:
# Install a TESTED compatible stack and record exact versions/commits.
# Qwen3.5's model card currently recommends the latest Transformers; do not assume
# transformers>=4.57 suffices. See docs/TRAINING_PROTOCOL_2026-11.md.
pip install -U trl transformers datasets peft accelerate
python scripts/train_qwen_vlm.py --root /path/to/artifact-root \
  --train --allow-unvalidated-smoke --model Qwen/Qwen3.5-0.8B --max-train 512 --max-steps 100
```

Download the expanded corpus artifact and extract its `frames/` and `sft/` entries into `data/multistyle/` inside the specified root first. `--dry-run` has been executed against the actual artifact; **GPU fine-tuning has not**. Before announcing a model win, run zero-shot and LoRA inference on exactly the same creator-held-out benchmark and submit both sets of actions through `pixelagi-data eval-predictions`.
