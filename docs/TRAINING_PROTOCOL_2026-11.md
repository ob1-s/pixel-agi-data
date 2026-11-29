# Pixel-AGI: evidence-based SFT protocol (research review, 2026-11-29)

**Status: NOT APPROVED FOR AN INTERPRETABLE GPU RESULT.** This document audits the existing implementation, specifies preflight gates and defines controlled experiments. It is not a claim that Qwen3.5 VLM fine-tuning or the given settings have been tested.

## Primary technical references

1. [Qwen3.5-0.8B model card](https://huggingface.co/Qwen/Qwen3.5-0.8B) — architecture, model behavior, inference dependencies and thinking configuration. The model is Apache-2.0.
2. [Hugging Face TRL — SFTTrainer](https://huggingface.co/docs/trl/sft_trainer) — vision datasets, image tokens, completion-only loss and correct training dataset format.
3. [Hugging Face PEFT — LoRA](https://huggingface.co/docs/peft/package_reference/lora) — `all-linear` targets and adapter settings.
4. [ModelScope ms-swift Qwen3.5 example](https://github.com/modelscope/ms-swift/blob/main/examples/models/qwen3_5/transformers.sh) — real Qwen3.5 LoRA reference (`1e-4`, rank 8, alpha 32, BF16, 5% warmup, periodic eval). **This script is for 35B-A3B and handwriting OCR, NOT a validated recipe for 0.8B pixel art.**
5. [Qwen3-VL official fine-tuning framework](https://github.com/QwenLM/Qwen3-VL/blob/main/qwen-vl-finetune/README.md) — explicit LLM / projector / vision tuning controls, multimodal data format, and training schedule. **Different model generation, reference only.**
6. [Fico — visual fidelity/compression evaluation, Findings of ACL 2026](https://aclanthology.org/2026.findings-acl.1758/) — visual detail can be lost in VLM image preprocessing.
7. [Fine-tuning VLMs Without Forgetting Is Easier Than You Think, 2025 preprint](https://openreview.net/pdf/278c682d3fdae858e47cc6e1111e5d282dd787fa.pdf) — evaluation under distinct image and instruction distribution shifts; task and model are different, so results are not direct prescriptions.
8. [DoReMi (NeurIPS 2023)](https://proceedings.neurips.cc/paper_files/paper/2023/hash/dcba6be91359358c2355cd920da3fcbd-Abstract-Conference.html) — formal data-mixture optimization, a motivation for measuring per-domain distribution rather than copying this algorithm without evidence.

These are published team guidance and primary research, **not personal interviews with researchers**. Any model/version-specific compatibility assertion requires a real integration test.

## Research questions: separate them

- **RQ0: perception/action format.** Can the multimodal 0.8B model reliably transcribe a tiny, visible, pixel-aligned clean reference region into a valid, compact palette action? Exact-match appropriate; compare with a trivial deterministic copy baseline that is 100% by design. This is a calibration of the visual-to-action interface, **not artistic intelligence**.
- **RQ1: context-driven repair.** Given damaged pixels and surrounding unmodified context **without** a clean target reference, can the model improve structural/palette quality on held-out artists? Exact-target similarity is imperfect because multiple repairs may be artistically plausible. Report exact scores as one metric alongside image structure and blind human ratings.
- **RQ2: transfer.** Does SFT for RQ0/RQ1 improve results when a previously unseen artist/pack is presented, and on alternative instructions and patch placements? Test in-domain vs out-of-domain **images AND task/instruction formats** separately.
- **RQ3: artist-in-the-loop.** Can it choose/edit a region iteratively under a fixed budget? This is a later test; do not infer success from RQ0.

A deterministic copier should beat any neural model on RQ0's intrinsic lossless transcription task. If not, diagnose the image processor / tokenization, **not** increase model size or rank immediately.

## Audit of current `scripts/train_qwen_vlm.py`

| Check | State | Decision |
|---|---|---|
| Genuine RGB multi-image examples (not text-only targets) | Offline dry-run passes | Keep; inspect processed tensors on GPU |
| Target loss excludes prompt | `completion_only_loss=True` set, not validated at token-label level | **BLOCKER:** inspect `labels`, ensure all prompt/vision tokens masked and assistant JSON tokens unmasked |
| Image pipeline preserves exact logical pixels | Nearest-neighbor zoom, checkerboard; unverified inside actual processor | **BLOCKER:** inspect processor postprocessing and image-token count at 4/8/16 logical px |
| Correct Qwen3.5 multimodal load | Untested against pinned TRL/Transformers versions | **BLOCKER:** end-to-end forward/backward/checkpoint/resume on target GPU |
| Controlled learning-rate schedule | `1e-4` hardcoded, no explicit warmup | BLOCKER to interpreting comparisons |
| 100 steps × effective batch 8 on first 512 tasks | May revisit examples and preferentially sample first files | Replace with seeded balanced sampler and epoch/processed-token accounting |
| Training-only dataset | Yes (refuses val/test examples) | Keep; **add** held-out `eval_dataset` and save-best selection |
| Model/module choice | LoRA `all-linear` (may reach vision-side layers depending on implementation) | Explicitly inspect trainable module names and counts; ablate vision freeze vs adaptation |
| Evaluation of decoded model actions | Exists separately, but not linked to training checkpoints | **BLOCKER:** decode+apply checkpoint predictions and compare against frozen baseline |
| Reproducibility | No validated dependency lock/commit/seed/optimizer record | Require manifest / model and processor revisions / environment metadata |

**Do not silently borrow** high-parameter, different-architecture recipes: `1e-4` and rank 8 appear in ModelScope Qwen3.5 guidance, but that reference is a very different 35B-A3B system and task. The existing rank 16 / alpha 32 / dropout 0.05 are not "wrong"; they are **unjustified for this task until measured**.

## Dataset and benchmark integrity gates (before SFT)

1. Freeze train/val/test **source-image IDs, creator IDs, exact pixel checksums, task IDs, task generator version and corruption seeds**. Never change the test set after inspecting failures.
2. Keep creator-heldout validation and test; exclude near-duplicates (not merely byte-identical frames) after manual review of suspicious dHash candidates. Our 12-artist corpus has only **three held-out creators**, too few for high-confidence population-wide artistic generalization.
3. Sample by source artist/pack first, image second, task third. Report unbalanced and creator-balanced regimes separately; cap tasks per image. Do **not** shuffle the current flat 31K examples and assume it eliminates style imbalance.
4. Stratify and log patch widths (4, 8, 16), corruption type, palette size, alpha occupancy, edge density, resolution and subject domain; keep a small number of easy/flat regions to test calibration. Version every change.
5. Add negative controls: **image-shuffled pairs**, text-only prompts, no-reference, exact-reference-copy deterministic oracle, and no-op. A finetuned model must show that vision information—not dataset leakage or JSON syntax memorization—drives improvement.
6. Sample unit: confidence intervals/bootstrap over **artists/asset groups**, not just thousands of correlated crops. Always include per-artist/per-domain metrics and all missing/invalid outputs.

## Processor/token preflight (non-negotiable)

- Freeze a known-good, tested tuple of Python, PyTorch, CUDA, Transformers, TRL, PEFT, processor and model **revision SHA**, after it successfully runs.
- Log final processed image dimensions and multimodal token counts for both reference and damaged views, including image token budget / potential resizing. Pixel-art nearest zoom is a hypothesis; it is not proof that the vision encoder retains single-pixel detail.
- Compute p50/p95/p99 of input and completion *tokens* **using the actual model processor/tokenizer**; JSON chars are not tokens. Also measure palette size, 4/8/16 patch distributions, and max valid output length.
- Keep `max_length=None` until verified that a cap never truncates image tokens (TRL guidance).
- Explicitly verify loss masking on the packed batch: all input/image tokens have label `-100`; only desired completion tokens contribute to CE. Verify nonzero gradients go to expected adapter parameters and none to unintentionally unfrozen base weights.
- Set and log image crop scaling / alpha display method; compare checkerboard vs alternate explicit-alpha rendering on the exact same examples.
- Test one forward+backward step, 32-example overfit, save/reload and deterministic generation *before* running a full experiment.

## Proposed first controlled search (candidates, NOT validated defaults)

**Stage 0 (no fine-tuning):** same pinned instruction-tuned Qwen3.5-0.8B and deterministic model decoding on the held-out set. Include zero-shot and few-shot where budgets allow. Do not blindly reuse Qwen's creative text/chat sampling parameters for exact JSON; tune deterministic/low-variance decoding under one common output-token cap, reporting failures.

**Stage 1 (GPU integration & overfit):** 32 diverse image-conditioned tasks, one explicitly fixed LoRA scope. Confirm zero data leakage, actual visual gradients, and that loss/pixel accuracy can approach perfect on these training examples; inspect at least one saved/reloaded adapter. If this fails, investigate representation and preprocessing before hyperparameter tuning.

**Stage 2 (smallest useful SFT):** two fixed sizes such as 2K and 10K **source-balanced** tasks. For 0.8B, start from the documented PEFT/ms-swift neighborhood and compare learning rates **{5e-5, 1e-4}** first, holding effective batch and trainable modules constant. Only add 2e-4 if improvement/saturation justifies an exploratory arm. Candidate LoRA settings rank 8, alpha 16/32, dropout 0 or 0.05; sweep *one axis at a time initially*. Do not claim any winner in advance.
 
- Candidate precision BF16 on hardware that supports it; don't silently fall back to FP16 without a stability check.
- Candidate AdamW with cosine schedule, 3–5% warmup, gradient clipping, fixed seed. These are conventional references, **not individually verified optimal values**.
- Fixed effective batch examples (e.g. 8 or 16) when possible, but also log **total labeled output tokens seen** because grid completion lengths vary substantially. Define training by epochs/examples/tokens, **not just `max_steps=100`**.
- Evaluate periodically on frozen artist-heldout validation; save candidate checkpoints and select by **valid actionable restorations on unseen creators**, not minimum training loss alone.
- Repeat the best configuration across at least 3 seeds before a strong claim. Compare same compute and same tasks to 2B only if 0.8B baseline has nontrivial signal.

**Stage 3 (scope ablation):** compare adapter placement on text/reasoning blocks only vs vision-side tuning where supported; Qwen3-VL distinguishes vision, language and projector scopes. `all-linear` is a documented PEFT strategy but do not assume what it includes in the actual Qwen3.5 implementation.

**Stage 4 (bootstrapping data):** model-proposed regions and/or action sequences are retained as candidates only. Reward checks against original heldout-free artwork; human check on creative/ambiguous patches. Reject trivial copy and overly redundant samples. Measure incremental training gain per *independent artwork* and per GPU-hour.

## Launch acceptance criteria

A GPU run may be called an **engineering smoke test** once it completes forward/backward, save/reload and generation. It may be called a **controlled SFT experiment** only after dataset freeze, processor/token/mask audit, source balance, frozen validation, full decoding evaluator, reproducible config and baselines are in place. It may be called **an improvement** only with held-out metrics against the same zero-shot model and deterministic non-ML baselines, plus uncertainty/per-artist breakdown.

**No Qwen3.5 GPU training run has been executed or validated by this audit.** Do not report prototype hyperparameters as recommendations.
