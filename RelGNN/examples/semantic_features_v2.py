"""Task-specific semantic features v2 for rel-amazon / item-ltv.

v1 used long NL paragraphs + TF-IDF cosine — weak match, wrong signs vs LTV.
v2 uses data-driven Amazon-review regex hits + product-level aggregates
(the prediction target is product LTV, not individual reviews).

Optional short-anchor cosine: set env ``SEM2_COSINE=1`` (slower, often redundant).
"""

from __future__ import annotations

import os
import re
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Union

import numpy as np
import pandas as pd
from torch_frame import stype
from torch_frame.config.text_embedder import TextEmbedderConfig

from relbench.base import Database
from text_embedder import _to_text

SEM2_PREFIX = "sem2_"
PROD_SEM2_PREFIX = "prod_sem2_"


@dataclass(frozen=True)
class SemanticV2Concept:
    name: str
    pattern: re.Pattern

    @property
    def hit_col(self) -> str:
        return f"{SEM2_PREFIX}{self.name}_hit"

    @property
    def cos_col(self) -> str:
        return f"{SEM2_PREFIX}{self.name}_cos"

    def product_hit_cols(self) -> Tuple[str, str, str]:
        base = f"{PROD_SEM2_PREFIX}{self.name}"
        return f"{base}_hit_mean", f"{base}_hit_max", f"{base}_hit_pct"


def _compile(pattern: str) -> re.Pattern:
    return re.compile(pattern, re.IGNORECASE)


ITEM_LTV_V2_SPECS: Tuple[Tuple[str, str], ...] = (
    (
        "page_turner",
        r"couldn'?t put|one sitting|read it in one night|finished in (?:a )?(?:day|night)|page turner|devoured|stay(?:ed)? up all night",
    ),
    (
        "series_momentum",
        r"next book|can'?t wait|rest of the series|book\s*\d|sequel|other books by|looking forward to the next",
    ),
    (
        "children_oneoff",
        r"\bkids\b|\bchildren\b|illustrations|cute story|\b\d+\s*year\s*old\b|\bdaughter\b|\bson\b|picture book",
    ),
    (
        "anti_demand",
        r"don'?t buy|waste of money|do not recommend|returned it|skip this|wouldn'?t recommend|save your money",
    ),
    (
        "must_read",
        r"must read|well written|highly engaging|compelling read|masterful",
    ),
    (
        "reference_oneoff",
        r"good reference|for class|textbook|required reading|assigned|syllabus",
    ),
)


def get_item_ltv_v2_concepts() -> List[SemanticV2Concept]:
    return [SemanticV2Concept(name=n, pattern=_compile(p)) for n, p in ITEM_LTV_V2_SPECS]


def _use_cosine() -> bool:
    return os.environ.get("SEM2_COSINE", "0") == "1"


def _cache_path(cache_dir: str, embedder_name: str, tfidf_max_features: int) -> Path:
    mode = "hits_cos" if _use_cosine() else "hits"
    root = Path(cache_dir) / "rel-amazon" / "semantic_features_v2"
    # Regex hits are embedder-agnostic — one cache for glove/tfidf/zero/...
    if mode == "hits":
        return root / "review_hits.npz"
    suffix = f"_{embedder_name}"
    if embedder_name == "tfidf":
        suffix += f"_f{tfidf_max_features}"
    return root / f"review_{mode}{suffix}.npz"


def _regex_chunk(args: tuple[list[str], re.Pattern]) -> np.ndarray:
    chunk, pattern = args
    return pd.Series(chunk).str.contains(pattern, regex=True, na=False).astype(np.float32).to_numpy()


def _regex_hits(texts: List[str], pattern: re.Pattern, chunk_size: int = 400_000) -> np.ndarray:
    chunks = [texts[i : i + chunk_size] for i in range(0, len(texts), chunk_size)]
    n_workers = min(8, max(1, (os.cpu_count() or 4) - 1))
    if len(chunks) <= 1 or n_workers == 1:
        return np.concatenate([_regex_chunk((c, pattern)) for c in chunks])
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        parts = list(pool.map(_regex_chunk, [(c, pattern) for c in chunks]))
    return np.concatenate(parts)


def _add_product_aggregates(
    db: Database,
    col_to_stype_dict: dict,
    concepts: List[SemanticV2Concept],
    *,
    include_cosine: bool,
) -> None:
    review_df = db.table_dict["review"].df
    product_df = db.table_dict["product"].df
    grouped = review_df.groupby("product_id")
    product_stypes = col_to_stype_dict.setdefault("product", {})
    prod_cols: List[str] = []

    for concept in concepts:
        hit_mean, hit_max, hit_pct = concept.product_hit_cols()
        prod_cols.extend(concept.product_hit_cols())
        hit_stats = grouped[concept.hit_col].agg(["mean", "max", "sum", "count"])
        product_df[hit_mean] = (
            product_df.index.to_series().map(hit_stats["mean"]).fillna(0.0).astype(np.float32)
        )
        product_df[hit_max] = (
            product_df.index.to_series().map(hit_stats["max"]).fillna(0.0).astype(np.float32)
        )
        product_df[hit_pct] = (
            product_df.index.to_series()
            .map(hit_stats["sum"] / hit_stats["count"].clip(lower=1))
            .fillna(0.0)
            .astype(np.float32)
        )
        for col in concept.product_hit_cols():
            product_stypes[col] = stype.numerical

        if include_cosine:
            cos_mean = f"{PROD_SEM2_PREFIX}{concept.name}_cos_mean"
            cos_max = f"{PROD_SEM2_PREFIX}{concept.name}_cos_max"
            prod_cols.extend([cos_mean, cos_max])
            cos_stats = grouped[concept.cos_col].agg(["mean", "max"])
            product_df[cos_mean] = (
                product_df.index.to_series().map(cos_stats["mean"]).fillna(0.0).astype(np.float32)
            )
            product_df[cos_max] = (
                product_df.index.to_series().map(cos_stats["max"]).fillna(0.0).astype(np.float32)
            )
            product_stypes[cos_mean] = stype.numerical
            product_stypes[cos_max] = stype.numerical

    n_with = int((product_df[concepts[0].product_hit_cols()[0]] > 0).sum())
    print(
        f"semantic_v2: product aggregates ({len(prod_cols)} cols) "
        f"products_with_signal={n_with}/{len(product_df)}",
        flush=True,
    )


def apply_semantic_v2_features(
    db: Database,
    col_to_stype_dict: dict,
    cache_dir: str,
    embedder_name: str,
    text_embedder_cfg: Union[TextEmbedderConfig, Dict[str, TextEmbedderConfig]],
    *,
    tfidf_max_features: int = 300,
    chunk_size: int = 100_000,
) -> None:
    """Regex hits on reviews; mean/max/pct on products (optional cosine)."""
    concepts = get_item_ltv_v2_concepts()
    review_df = db.table_dict["review"].df
    n_reviews = len(review_df)
    include_cosine = _use_cosine()
    review_cols = [c.hit_col for c in concepts]
    if include_cosine:
        review_cols.extend(c.cos_col for c in concepts)
    cache_path = _cache_path(cache_dir, embedder_name, tfidf_max_features)

    if cache_path.is_file():
        print(f"semantic_v2: load cache {cache_path}", flush=True)
        data = np.load(cache_path)
        if len(data[review_cols[0]]) != n_reviews:
            raise ValueError(f"semantic_v2 cache size mismatch for {cache_path}")
        for col in review_cols:
            review_df[col] = data[col].astype(np.float32)
    else:
        texts = [_to_text(v) for v in review_df["review_text"]]
        arrays: Dict[str, np.ndarray] = {}
        for concept in concepts:
            print(f"semantic_v2: regex hits for {concept.name}", flush=True)
            arrays[concept.hit_col] = _regex_hits(texts, concept.pattern)

        if include_cosine:
            from semantic_features import (
                _cosine_similarity,
                _encode_texts,
                _resolve_review_text_embedder,
            )

            embedder = _resolve_review_text_embedder(text_embedder_cfg)
            anchor_texts = [
                "couldn't put it down read in one night finished in one sitting page turner devoured",
                "next book can't wait rest of the series sequel other books by",
                "my kids loved illustrations cute story year old daughter son children",
                "don't buy waste of money skip do not recommend returned",
                "must read well written compelling masterful",
                "good reference for class textbook required reading syllabus",
            ]
            print(f"semantic_v2: cosine with {embedder_name}", flush=True)
            anchor_emb = _encode_texts(embedder, anchor_texts)
            cos_parts: Dict[str, List[np.ndarray]] = {c.cos_col: [] for c in concepts}
            for i in range(0, n_reviews, chunk_size):
                chunk_texts = texts[i : i + chunk_size]
                chunk_emb = _encode_texts(embedder, chunk_texts)
                sims = _cosine_similarity(chunk_emb, anchor_emb)
                for j, concept in enumerate(concepts):
                    cos_parts[concept.cos_col].append(sims[:, j])
            for concept in concepts:
                arrays[concept.cos_col] = np.concatenate(cos_parts[concept.cos_col], axis=0).astype(
                    np.float32
                )

        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache_path, **arrays)
        print(f"semantic_v2: cached {cache_path}", flush=True)
        for col in review_cols:
            review_df[col] = arrays[col]

    review_stypes = col_to_stype_dict.setdefault("review", {})
    for col in review_cols:
        review_stypes[col] = stype.numerical
    print(f"semantic_v2: review +{len(review_cols)} cols", flush=True)

    _add_product_aggregates(db, col_to_stype_dict, concepts, include_cosine=include_cosine)
