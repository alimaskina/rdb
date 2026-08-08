#!/usr/bin/env python3
"""Precompute semantic v2 feature cache for rel-amazon / item-ltv."""

from __future__ import annotations

import os

import torch

from semantic_features_v2 import apply_semantic_v2_features
from stype_loader import load_col_to_stype_dict
from text_embedder import get_text_embedder_cfg

from relbench.datasets import get_dataset


def main() -> None:
    cache_dir = os.path.expanduser("~/.cache/relbench_examples")
    embedder_name = os.environ.get("TEXT_EMBEDDER", "tfidf")
    tfidf_max_features = int(os.environ.get("TFIDF_MAX_FEATURES", "300"))

    dataset = get_dataset("rel-amazon", download=False)
    db = dataset.get_db()
    col_to_stype_dict = load_col_to_stype_dict("rel-amazon", db, cache_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    text_embedder_cfg = get_text_embedder_cfg(
        embedder_name,
        db,
        col_to_stype_dict,
        device=device,
        max_features=tfidf_max_features,
    )
    apply_semantic_v2_features(
        db,
        col_to_stype_dict,
        cache_dir,
        embedder_name,
        text_embedder_cfg,
        tfidf_max_features=tfidf_max_features,
    )
    print("done", flush=True)


if __name__ == "__main__":
    main()
