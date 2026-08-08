#!/usr/bin/env python3
"""Precompute text_stats caches for rel-amazon (run once before training)."""

from __future__ import annotations

import os

from features import apply_text_stats_features
from stype_loader import load_col_to_stype_dict

from relbench.datasets import get_dataset

if __name__ == "__main__":
    cache_dir = os.path.expanduser("~/.cache/relbench_examples")
    dataset = get_dataset("rel-amazon", download=True)
    db = dataset.get_db()
    col_to_stype = load_col_to_stype_dict("rel-amazon", db, cache_dir)
    apply_text_stats_features(db, col_to_stype, cache_dir)
    print("DONE text_stats cache", flush=True)
