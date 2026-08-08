#!/usr/bin/env python3
"""Build mined_semantic_specs.json from correlation mining (manual + discover)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mine_semantic_task_correlations import mine_one, print_report
from semantic_task_mining import build_mined_spec, save_mined_specs
from semantic_task_specs import TASK_SPECS

DEFAULT_REPORT = Path(__file__).parent / "semantic_task_correlation_report.json"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--all", action="store_true", help="re-mine all TASK_SPECS")
    parser.add_argument("--dataset", type=str, default=None)
    parser.add_argument("--task", type=str, default=None)
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--max-entities", type=int, default=80_000)
    parser.add_argument("--discover", action="store_true", default=True)
    parser.add_argument("--max-concepts", type=int, default=8)
    parser.add_argument("--min-abs-pearson", type=float, default=0.015)
    args = parser.parse_args()

    reports = []
    if args.all or (args.dataset and args.task):
        pairs = sorted(TASK_SPECS.keys()) if args.all else [(args.dataset, args.task)]
        for dataset, task in pairs:
            print(f"Mining {dataset}/{task}...", flush=True)
            try:
                rep = mine_one(
                    dataset,
                    task,
                    cache_dir=str(Path.home() / ".cache/relbench_examples"),
                    split=args.split,
                    max_entities=args.max_entities,
                    seed=42,
                    discover=args.discover,
                    min_hit_rate=0.002,
                )
                reports.append(rep)
                print_report(rep)
            except Exception as exc:
                print(f"  SKIP {dataset}/{task}: {exc}", flush=True)
        args.report.write_text(json.dumps(reports, indent=2))
        print(f"Updated report: {args.report}")
    elif args.report.is_file():
        reports = json.loads(args.report.read_text())
    else:
        parser.error("need --all, --dataset/--task, or existing --report")

    mined = {}
    for rep in reports:
        spec = build_mined_spec(
            rep,
            max_concepts=args.max_concepts,
            min_abs_pearson=args.min_abs_pearson,
        )
        if spec is None:
            print(f"  no mined concepts: {rep['dataset']}/{rep['task']}", flush=True)
            continue
        key = (spec.dataset, spec.task)
        mined[key] = spec
        names = [c[0] for c in spec.concepts]
        print(f"  {spec.dataset}/{spec.task}: {len(names)} concepts -> {names}", flush=True)

    save_mined_specs(mined)
    print(f"Wrote mined_semantic_specs.json ({len(mined)} tasks)")


if __name__ == "__main__":
    main()
