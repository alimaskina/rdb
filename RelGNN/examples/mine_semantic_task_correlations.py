#!/usr/bin/env python3
"""Fast correlation check for semantic_task regex features vs target (before full training).

Usage:
  python mine_semantic_task_correlations.py --dataset rel-stack --task post-votes
  python mine_semantic_task_correlations.py --all --split train --max-entities 50000
  python mine_semantic_task_correlations.py --dataset rel-amazon --task user-churn --discover
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from scipy import stats

from relbench.base import TaskType
from relbench.datasets import get_dataset
from relbench.tasks import get_task
from semantic_task_features import (
    Concept,
    build_entity_feature_matrix,
    load_semantic_hits,
)
from semantic_task_mining import is_noise_term
from semantic_task_specs import TASK_SPECS, SemanticTaskSpec, get_semantic_task_spec

DEFAULT_CACHE = os.path.expanduser("~/.cache/relbench_examples")

DISCOVER_CANDIDATES: Dict[str, List[tuple[str, str]]] = {
    "default": [
        ("question_mark", r"\?"),
        ("negation", r"not |never |no "),
        ("superlative", r"best|worst|always|never"),
        ("urgency", r"urgent|asap|quick|fast|soon"),
        ("thanks", r"thank|thanks"),
        ("numbers", r"\b\d{2,}\b"),
    ],
}


def _strip_html(text: str) -> str:
    if not text:
        return ""
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _safe_corr(x: np.ndarray, y: np.ndarray) -> tuple[float | None, float | None]:
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 30:
        return None, None
    x, y = x[mask], y[mask]
    if np.std(x) < 1e-12:
        return None, None
    pr = float(stats.pearsonr(x, y)[0])
    sr = float(stats.spearmanr(x, y)[0])
    return pr, sr


def _primary_feature_col(concept: Concept, same_table: bool) -> str:
    if same_table:
        return concept.hit_col
    return concept.entity_cols()[0]  # hit_mean


def mine_one(
    dataset: str,
    task_name: str,
    *,
    cache_dir: str,
    split: str,
    max_entities: int,
    seed: int,
    discover: bool,
    min_hit_rate: float,
) -> Dict[str, Any]:
    entity_task = get_task(dataset, task_name, download=False)
    db = get_dataset(dataset, download=False).get_db()
    spec, concepts, source_df, hit_arrays = load_semantic_hits(
        db, cache_dir, dataset, task_name
    )
    same_table = spec.entity_table == spec.source_table and spec.join_via is None
    feat = build_entity_feature_matrix(
        db, spec, concepts, hit_arrays, source_df, entity_task.entity_col
    )

    table = entity_task.get_table(split)
    labels = table.df[[entity_task.entity_col, entity_task.target_col]].copy()
    if max_entities and len(labels) > max_entities:
        labels = labels.sample(max_entities, random_state=seed)

    merged = labels.merge(
        feat.reset_index().rename(columns={"index": entity_task.entity_col}),
        on=entity_task.entity_col,
        how="inner",
    )
    if len(merged) < 100:
        raise ValueError(f"too few merged rows ({len(merged)}) — check entity key alignment")
    y = merged[entity_task.target_col].astype(float).to_numpy()
    is_binary = entity_task.task_type == TaskType.BINARY_CLASSIFICATION

    pattern_map = dict(spec.concepts)
    rows: List[Dict[str, Any]] = []
    for concept in concepts:
        col = _primary_feature_col(concept, same_table)
        x = merged[col].astype(float).to_numpy()
        hit_rate = float(np.mean(x > 0))
        pr, sr = _safe_corr(x, y)
        rows.append(
            {
                "concept": concept.name,
                "feature": col,
                "pattern": pattern_map.get(concept.name, ""),
                "hit_rate": hit_rate,
                "pearson": pr,
                "spearman": sr,
                "abs_pearson": abs(pr) if pr is not None else None,
                "keep": hit_rate >= min_hit_rate and pr is not None and abs(pr) >= 0.01,
            }
        )

    rows.sort(key=lambda r: (r["abs_pearson"] is None, -(r["abs_pearson"] or 0)))

    discovered: List[Dict[str, Any]] = []
    if discover:
        discovered = _discover_patterns(
            merged, entity_task, spec, source_df, hit_arrays, y, min_hit_rate
        )

    return {
        "dataset": dataset,
        "task": task_name,
        "split": split,
        "n_entities": len(merged),
        "target_col": entity_task.target_col,
        "task_type": entity_task.task_type.name,
        "higher_is_better": is_binary or entity_task.task_type == TaskType.REGRESSION,
        "description": spec.description,
        "concepts": rows,
        "recommended_keep": [r["concept"] for r in rows if r["keep"]],
        "discovered": discovered,
    }


def _discover_patterns(
    merged: pd.DataFrame,
    entity_task,
    spec: SemanticTaskSpec,
    source_df: pd.DataFrame,
    hit_arrays: Dict[str, np.ndarray],
    y: np.ndarray,
    min_hit_rate: float,
) -> List[Dict[str, Any]]:
    """High vs low target quartile TF-IDF lift + probe generic regex candidates."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    entity_col = entity_task.entity_col
    q25, q75 = np.quantile(y, [0.25, 0.75])
    if entity_task.task_type == TaskType.BINARY_CLASSIFICATION:
        high_mask = y >= 0.5
        low_mask = y < 0.5
    else:
        high_mask = y >= q75
        low_mask = y <= q25

    # Aggregate text per entity (same join as features)
    texts = source_df.groupby(spec.group_col)["_text"].apply(
        lambda s: " ".join(_strip_html(t) for t in s.head(50))
    ).to_dict()
    merged = merged.copy()
    merged["_text"] = merged[entity_col].map(texts).fillna("")

    hi = merged.loc[high_mask, "_text"].tolist()
    lo = merged.loc[low_mask, "_text"].tolist()
    if len(hi) < 20 or len(lo) < 20:
        return []

    vec = TfidfVectorizer(max_features=500, ngram_range=(1, 2), min_df=10, stop_words="english")
    vec.fit(hi + lo)
    hi_mean = np.asarray(vec.transform(hi).mean(axis=0)).ravel()
    lo_mean = np.asarray(vec.transform(lo).mean(axis=0)).ravel()
    lift = (hi_mean + 1e-6) / (lo_mean + 1e-6)
    terms = vec.get_feature_names_out()
    top_idx = np.argsort(lift)[-15:][::-1]

    out: List[Dict[str, Any]] = []
    for i in top_idx:
        term = terms[i]
        if len(term) < 3 or is_noise_term(term, term):
            continue
        pat = re.escape(term)
        hits = pd.Series(merged["_text"]).str.contains(pat, case=False, regex=True, na=False)
        x = hits.astype(float).to_numpy()
        hr = float(x.mean())
        pr, sr = _safe_corr(x, y)
        out.append(
            {
                "term": term,
                "lift_high_vs_low": float(lift[i]),
                "hit_rate": hr,
                "pearson": pr,
                "suggested_regex": pat,
            }
        )
    out.sort(key=lambda r: abs(r["pearson"] or 0), reverse=True)

    for name, pattern in DISCOVER_CANDIDATES["default"]:
        hits = pd.Series(merged["_text"]).str.contains(pattern, regex=True, na=False, case=False)
        x = hits.astype(float).to_numpy()
        hr = float(x.mean())
        if hr < min_hit_rate:
            continue
        pr, sr = _safe_corr(x, y)
        out.append(
            {
                "term": name,
                "lift_high_vs_low": None,
                "hit_rate": hr,
                "pearson": pr,
                "suggested_regex": pattern,
            }
        )
    return out[:25]


def print_report(report: Dict[str, Any]) -> None:
    key = f"{report['dataset']}/{report['task']}"
    print(f"\n=== {key} ({report['split']}, n={report['n_entities']}) ===")
    print(f"target={report['target_col']} ({report['task_type']})")
    print(f"keep (|r|>=0.01, hit>={0.02}): {report['recommended_keep'] or '(none)'}")
    print(f"{'concept':<20} {'hit%':>6} {'pearson':>8} {'spearman':>8}")
    for r in report["concepts"]:
        pr = f"{r['pearson']:+.4f}" if r["pearson"] is not None else "   n/a"
        sr = f"{r['spearman']:+.4f}" if r["spearman"] is not None else "   n/a"
        print(f"{r['concept']:<20} {100*r['hit_rate']:5.1f}% {pr:>8} {sr:>8}")
    if report.get("discovered"):
        print("  discover top:")
        for d in report["discovered"][:8]:
            pr = f"{d['pearson']:+.4f}" if d["pearson"] is not None else "n/a"
            print(f"    {d['term']!r:24} hit={100*d['hit_rate']:.1f}% r={pr}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default=None)
    parser.add_argument("--task", type=str, default=None)
    parser.add_argument("--all", action="store_true", help="mine all TASK_SPECS")
    parser.add_argument("--split", type=str, default="train", choices=["train", "val"])
    parser.add_argument("--max-entities", type=int, default=80_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cache-dir", type=str, default=DEFAULT_CACHE)
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--discover", action="store_true", help="TF-IDF + extra regex probes")
    parser.add_argument("--min-hit-rate", type=float, default=0.002, help="min entity hit rate")
    args = parser.parse_args()

    if args.all:
        pairs = sorted(TASK_SPECS.keys())
    elif args.dataset and args.task:
        pairs = [(args.dataset, args.task)]
    else:
        parser.error("pass --dataset/--task or --all")

    reports = []
    for dataset, task in pairs:
        print(f"Mining {dataset}/{task}...", flush=True)
        try:
            rep = mine_one(
                dataset,
                task,
                cache_dir=args.cache_dir,
                split=args.split,
                max_entities=args.max_entities,
                seed=args.seed,
                discover=args.discover,
                min_hit_rate=args.min_hit_rate,
            )
            reports.append(rep)
            print_report(rep)
        except Exception as exc:
            print(f"  SKIP {dataset}/{task}: {exc}", flush=True)

    out_path = args.out_json or Path(__file__).parent / "semantic_task_correlation_report.json"
    out_path.write_text(json.dumps(reports, indent=2))
    print(f"\nWrote {out_path} ({len(reports)} tasks)")


if __name__ == "__main__":
    main()
