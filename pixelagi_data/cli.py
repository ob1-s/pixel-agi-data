"""Command-line interface for reproducible dataset creation."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from .ingest import build_duelyst, index_examples
from .curriculum import make_tasks
from .preview import contact_sheet
from .sft import build_sft, materialize_view
from .bench import baseline_report, evaluate_predictions


def main(argv=None):
    parser = argparse.ArgumentParser(prog="pixelagi-data")
    parser.add_argument("--root", type=Path, default=Path("."))
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("index-examples")
    ingest = sub.add_parser("ingest-duelyst")
    ingest.add_argument("--catalog", type=Path, default=Path("registry/duelyst_seed_v0.json"))
    ingest.add_argument("--max-units", type=int, default=32)
    ingest.add_argument("--per-action", type=int, default=2)
    ingest.add_argument("--max-per-unit", type=int, default=8)
    tasks = sub.add_parser("make-tasks")
    tasks.add_argument("--manifest", type=Path, default=Path("data/manifest.jsonl"))
    tasks.add_argument("--per-image", type=int, default=3, choices=(1, 2, 3))
    sft = sub.add_parser("make-sft")
    sft.add_argument("--manifest", type=Path, default=Path("examples/manifest.jsonl"))
    sft.add_argument("--output", type=Path, default=Path("data/sft"))
    sft.add_argument("--split", choices=("train","val","test"), default="train")
    sft.add_argument("--per-image", type=int, default=16)
    sft.add_argument("--max-records", type=int, default=None)
    sft.add_argument("--shard-size", type=int, default=10000)
    bench = sub.add_parser("baseline-bench")
    bench.add_argument("--tasks", type=Path, default=Path("data/sft/val-00000.jsonl"))
    model = sub.add_parser("eval-predictions")
    model.add_argument("--tasks", type=Path, required=True)
    model.add_argument("--predictions", type=Path, required=True)
    model.add_argument("--maximum", type=int, default=None)
    sheet = sub.add_parser("preview")
    sheet.add_argument("--manifest", type=Path, default=Path("examples/manifest.jsonl"))
    sheet.add_argument("--output", type=Path, default=Path("examples/preview/contact.png"))
    sheet.add_argument("--max-items", type=int, default=32)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    if args.command == "index-examples":
        result = index_examples(root)
    elif args.command == "ingest-duelyst":
        result = build_duelyst(root, root / args.catalog,
                               max_units=args.max_units, per_action=args.per_action,
                               max_per_unit=args.max_per_unit)
    elif args.command == "make-tasks":
        manifest = (root / args.manifest).resolve()
        result = make_tasks(root, manifest, root / ("examples" if manifest.parent == root / "examples" else "data") / "tasks", args.per_image)
    elif args.command == "make-sft":
        result = build_sft(root, (root / args.manifest).resolve(), (root / args.output).resolve(),
                           per_image=args.per_image, split=args.split,
                           shard_size=args.shard_size, max_records=args.max_records)
    elif args.command == "baseline-bench":
        result = baseline_report(root, (root / args.tasks).resolve())
    elif args.command == "eval-predictions":
        result = evaluate_predictions(root, (root / args.tasks).resolve(), (root / args.predictions).resolve(), maximum=args.maximum)
    else:
        manifest = (root / args.manifest).resolve()
        target = (root / args.output).resolve()
        contact_sheet(root, manifest, target, max_items=args.max_items)
        result = {"preview": str(target)}
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
