"""Tiny offline benchmark harness for image-conditioned pixel patch predictions.

Evaluates *supplied* action JSON; it does not claim to run a VLM.
Holdouts are immutable per source unit, and results are disaggregated by task.
"""
from __future__ import annotations

import json
from pathlib import Path
from PIL import Image
from .core import foreground_metrics, jsonl_read, normalize_transparency
from .sft import render_input, decode_palette_rows


def apply_tile(image: Image.Image, action: dict) -> Image.Image:
    if action.get("tool") != "tile":
        raise ValueError("Expected a tile action")
    tile = decode_palette_rows(action)
    x,y = action["x"],action["y"]
    if not isinstance(x,int) or not isinstance(y,int) or x<0 or y<0 or x+tile.width>image.width or y+tile.height>image.height:
        raise ValueError("Out-of-bounds tile")
    output = image.copy()
    output.paste(tile, (x,y))
    return output


def patch_metrics(reference: Image.Image, predicted: Image.Image, bbox):
    ref=normalize_transparency(reference).crop(tuple(bbox))
    pred=normalize_transparency(predicted).crop(tuple(bbox))
    rr,pp=ref.tobytes(),pred.tobytes()
    total=max(1, ref.width*ref.height)
    exact=sum(rr[i:i+4]==pp[i:i+4] for i in range(0,len(rr),4))/total
    color_mae=sum(abs(a-b) for a,b in zip(rr,pp))/(len(rr)*255) if rr else 0
    return {**foreground_metrics(ref,pred),"patch_rgba_exact":round(exact,6),"patch_rgba_mae":round(color_mae,6)}


def score_prediction(root:Path, task:dict, action:dict, *, check_outside=True):
    """Metrics on damaged region + explicit outside-preservation score."""
    source=normalize_transparency(Image.open(root/task["source_image"]))
    before=render_input(root,task)
    after=apply_tile(before,action)
    metrics=patch_metrics(source,after,task["bbox"])
    if check_outside:
        outside=before.copy()
        outside.paste(after.crop(tuple(task["bbox"])),tuple(task["bbox"]))
        metrics["outside_unchanged"]=after.tobytes()==outside.tobytes()
    metrics["action_bytes"]=len(json.dumps(action,separators=(",",":"),ensure_ascii=False).encode("utf-8"))
    return metrics


def baseline_report(root:Path, tasks_file:Path, maximum=500):
    """No model needed: compare do-nothing vs oracle; sets metrics' sanity bounds."""
    tasks=jsonl_read(tasks_file)
    if any(x["split"]=="train" for x in tasks):
        raise ValueError("Benchmark must not include training split")
    records=[]
    for task in tasks[:maximum]:
        ref=normalize_transparency(Image.open(root/task["source_image"]))
        damaged=render_input(root,task)
        naive=patch_metrics(ref,damaged,task["bbox"])
        oracle=score_prediction(root,task,task["assistant"])
        assert oracle["patch_rgba_exact"] == 1.0
        assert oracle["outside_unchanged"]
        records.append({"task_id":task["id"],"split":task["split"],"no_op":naive,"oracle":oracle})
    if not records:
        return {"tasks":0,"error":"No held-out tasks"}
    mean=lambda key,part:round(sum(row[part][key] for row in records)/len(records),6)
    return {"tasks":len(records),"no_op_patch_exact":mean("patch_rgba_exact","no_op"),
            "no_op_alpha_iou":mean("alpha_iou","no_op"),
            "oracle_patch_exact":mean("patch_rgba_exact","oracle"),
            "oracle_action_bytes":round(sum(r["oracle"]["action_bytes"] for r in records)/len(records),1),
            "note":"Oracle receives reference pixels in label; it is an upper bound, NOT model performance."}
