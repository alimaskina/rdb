#!/usr/bin/env python3
"""Build honest_semantic_specs.json (train select → val gate, no test)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from honest_semantic_mining import (
    HONEST_REPORT_PATH,
    build_all_honest_specs,
    save_honest_specs,
)
from semantic_task_specs import TASK_SPECS

DEFAULT_TASKS = [
    ("rel-amazon", "user-churn"),
    ("rel-amazon", "user-ltv"),
    ("rel-amazon", "item-ltv"),
    ("rel-hm", "item-sales"),
    ("rel-stack", "post-votes"),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--dataset", type=str, default=None)
    parser.add_argument("--task", type=str, default=None)
    parser.add_argument("--max-train-rows", type=int, default=12_000)
    parser.add_argument("--max-val-rows", type=int, default=8_000)
    parser.add_argument("--max-concepts", type=int, default=6)
    args = parser.parse_args()

    if args.all:
        tasks = sorted(TASK_SPECS.keys())
    elif args.dataset and args.task:
        tasks = [(args.dataset, args.task)]
    else:
        tasks = DEFAULT_TASKS

    specs, reports = build_all_honest_specs(
        tasks,
        max_train_rows=args.max_train_rows,
        max_val_rows=args.max_val_rows,
        max_concepts=args.max_concepts,
        discover=True,
    )
    save_honest_specs(specs, merge=True)
    HONEST_REPORT_PATH.write_text(json.dumps(reports, indent=2))

    print(f"Wrote honest_semantic_specs.json ({len(specs)} tasks)")
    print(f"Report: {HONEST_REPORT_PATH}")
    for rep in reports:
        n = len(rep["selected"])
        names = [s["name"] for s in rep["selected"]]
        print(f"  {rep['dataset']}/{rep['task']}: {n} concepts {names}")


if __name__ == "__main__":
    main()
