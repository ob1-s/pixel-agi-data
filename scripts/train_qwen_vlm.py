#!/usr/bin/env python3
"""Small-budget multimodal LoRA SFT pilot (optional GPU/TRL dependencies).

Default --dry-run checks multimodal records without model downloads or GPU.
Actual --train uses modern TRL's conversational VLM training. This path has
not been GPU-tested in this environment: pin libraries after first successful run.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

from pixelagi_data.core import jsonl_read
from pixelagi_data.vlm import chat_sft_example


def records(root: Path, glob_pattern: str, maximum: int):
    shards=sorted(root.glob(glob_pattern))
    if not shards:
        raise FileNotFoundError(f'No SFT shards: {root}/{glob_pattern}')
    total=0
    for shard in shards:
        for task in jsonl_read(shard):
            if task['split'] != 'train':
                raise ValueError('This trainer refuses validation/test source tasks')
            row=chat_sft_example(root,task,objective='reference_copy')
            yield {'prompt':[row['messages'][0]],
                   'completion':[row['messages'][1]],
                   'images':row['images']}
            total+=1
            if total>=maximum:
                return


def main(argv=None):
    p=argparse.ArgumentParser(description='Pixel-AGI Qwen VLM SFT LoRA baseline')
    p.add_argument('--root',type=Path,default=Path('.'))
    p.add_argument('--train-shards',default='data/multistyle/sft/train-*.jsonl')
    p.add_argument('--model',default='Qwen/Qwen3.5-0.8B')
    p.add_argument('--output',type=Path,default=Path('runs/qwen3.5-0.8b-pixelagi-lora'))
    p.add_argument('--max-train',type=int,default=512)
    p.add_argument('--max-steps',type=int,default=100)
    p.add_argument('--dry-run',action='store_true',help='Validate dataset, without downloading model or using GPU')
    p.add_argument('--train',action='store_true',help='Opt in to GPU training (UNVALIDATED SMOKE ONLY)')
    p.add_argument('--allow-unvalidated-smoke',action='store_true',help='Explicitly allow unvalidated GPU engineering smoke test; never report as controlled SFT')
    args=p.parse_args(argv)
    if not args.dry_run and not args.train:
        p.error('Choose --dry-run or --train explicitly')
    if args.train and not args.allow_unvalidated_smoke:
        p.error('GPU recipe is UNVALIDATED. Read docs/TRAINING_PROTOCOL_2026-11.md and GitHub issue #1. Only for an engineering smoke test pass --allow-unvalidated-smoke explicitly; no benchmark claims permitted.')
    if args.max_train<1 or args.max_steps<1:
        p.error('max-train and max-steps must be positive')
    root=args.root.resolve()
    if args.dry_run:
        xs=list(records(root,args.train_shards,min(args.max_train,2)))
        for i,x in enumerate(xs):
            assert len(x['images'])==2
            assert all(im.mode=='RGB' for im in x['images'])
            assert [p['type'] for p in x['prompt'][0]['content']]==['text','image','image']
            assert x['completion'][0]['content'][0]['text'] not in x['prompt'][0]['content'][0]['text']
            print(json.dumps({'index':i,'inputs':[im.size for im in x['images']],
                'target_json_chars':len(x['completion'][0]['content'][0]['text'])}))
        print(f'validated {len(xs)} multimodal reference-guided example(s), NO GPU or model weights loaded')
        return
    try:
        import torch
        from datasets import Dataset
        from peft import LoraConfig
        from trl import SFTTrainer, SFTConfig
        from transformers import AutoProcessor
    except ImportError as exc:
        raise SystemExit('GPU mode requires current transformers, datasets, peft and trl packages') from exc
    if not torch.cuda.is_available():
        raise SystemExit('GPU mode requires CUDA; use --dry-run to validate data')
    print('WARNING: UNVALIDATED TRAINING PROTOTYPE, ENGINEERING SMOKE TEST ONLY. No checkpoint is benchmark-qualified.')
    inputs=list(records(root,args.train_shards,args.max_train))
    if not inputs:
        raise SystemExit('No eligible training data')
    # Hugging Face Dataset converts PIL images to its Image feature.
    dataset=Dataset.from_list(inputs)
    print(f'SFT train records={len(dataset)}; vision images per record=2; objective=reference_copy')
    config=SFTConfig(output_dir=str(args.output),max_steps=args.max_steps,
         max_length=None, # CRITICAL: do not truncate vision tokens
         completion_only_loss=True,packing=False,
         per_device_train_batch_size=1,gradient_accumulation_steps=8,
         gradient_checkpointing=True,learning_rate=1e-4,
         bf16=bool(torch.cuda.is_bf16_supported()),fp16=not torch.cuda.is_bf16_supported(),
         logging_steps=10,save_steps=args.max_steps,save_total_limit=2,
         report_to='none',remove_unused_columns=False)
    lora=LoraConfig(r=16,lora_alpha=32,lora_dropout=.05,bias='none',target_modules='all-linear')
    trainer=SFTTrainer(model=args.model,args=config,processing_class=AutoProcessor.from_pretrained(args.model),
                       train_dataset=dataset,peft_config=lora)
    trainer.train()
    trainer.save_model(str(args.output))
    print(f'SFT pilot saved to {args.output}; this is NOT an agentic art quality result')

if __name__=='__main__':main()
