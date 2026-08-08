"""Extra numerical features for rel-amazon (sentiment, universal text stats, etc.).

Universal text stats (``text_stats``) — language-agnostic, no ML, work on any string:
  length/volume   : char_len_log, word_count_log, unique_word_log
  lexicon         : ttr, avg_word_len, long_word_ratio
  surface/style   : punct_ratio, upper_ratio, digit_ratio, caps_word_ratio
  readability     : sentence_len_log, flesch_proxy

Applied per text column (see TEXT_STAT_SPECS) + product-level aggregates from reviews.
"""

from __future__ import annotations

import os
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from torch_frame import stype
from tqdm import tqdm

from relbench.base import Database

REVIEW_SENTIMENT_COL = "sentiment"
PRODUCT_SENTIMENT_COL = "review_sentiment_mean"

TEXT_STAT_METRICS = (
    "char_len_log",
    "word_count_log",
    "unique_word_log",
    "ttr",
    "avg_word_len",
    "long_word_ratio",
    "punct_ratio",
    "upper_ratio",
    "digit_ratio",
    "caps_word_ratio",
    "sentence_len_log",
    "flesch_proxy",
)

# (table, source column, output prefix)
TEXT_STAT_SPECS: tuple[tuple[str, str, str], ...] = (
    ("review", "review_text", "text"),
    ("review", "summary", "summary"),
    ("product", "description", "desc"),
    ("product", "title", "title"),
    ("product", "brand", "brand"),
    ("customer", "customer_name", "name"),
)

# Aggregated from review-level stats onto product nodes (for item-ltv target).
PRODUCT_REVIEW_AGG_METRICS = (
    "review_char_len_mean",
    "review_word_count_mean",
    "review_ttr_mean",
    "review_flesch_mean",
    "review_punct_mean",
    "review_count_log",
)

_PUNCT_RE = re.compile(r"[^\w\s]", re.UNICODE)
_VOWEL_RE = re.compile(r"[aeiouy]+", re.IGNORECASE)
_SENT_SPLIT_RE = re.compile(r"[.!?]+")


def _to_text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and value != value:
        return ""
    return str(value)


def _estimate_syllables(word: str) -> int:
    word = word.lower().strip()
    if not word:
        return 0
    if len(word) <= 3:
        return 1
    groups = _VOWEL_RE.findall(word)
    count = len(groups)
    if word.endswith("e") and count > 1:
        count -= 1
    return max(1, count)


def text_stats_row(text: str) -> dict[str, float]:
    """Compute universal text metrics for one string."""
    t = _to_text(text)
    chars = len(t)
    words = t.split()
    n_words = len(words)
    if n_words == 0:
        return {name: 0.0 for name in TEXT_STAT_METRICS}

    lower_words = [w.lower() for w in words]
    unique = len(set(lower_words))
    letters = sum(c.isalpha() for c in t)
    upper = sum(c.isupper() for c in t)
    digits = sum(c.isdigit() for c in t)
    punct = len(_PUNCT_RE.findall(t))
    word_lens = [len(w) for w in words]
    avg_word_len = float(np.mean(word_lens))
    long_word_ratio = sum(l > 6 for l in word_lens) / n_words
    caps_word_ratio = sum(w.isupper() and len(w) > 1 for w in words) / n_words
    sentence_count = max(1, len(_SENT_SPLIT_RE.findall(t)))
    words_per_sentence = n_words / sentence_count
    syllables = sum(_estimate_syllables(w) for w in words)
    syllables_per_word = syllables / n_words
    flesch_proxy = 206.835 - 1.015 * words_per_sentence - 84.6 * syllables_per_word

    return {
        "char_len_log": float(np.log1p(chars)),
        "word_count_log": float(np.log1p(n_words)),
        "unique_word_log": float(np.log1p(unique)),
        "ttr": unique / n_words,
        "avg_word_len": avg_word_len,
        "long_word_ratio": float(long_word_ratio),
        "punct_ratio": punct / max(chars, 1),
        "upper_ratio": upper / max(letters, 1),
        "digit_ratio": digits / max(chars, 1),
        "caps_word_ratio": float(caps_word_ratio),
        "sentence_len_log": float(np.log1p(words_per_sentence)),
        "flesch_proxy": float(flesch_proxy),
    }


def _stats_chunk(texts: list[str]) -> list[dict[str, float]]:
    return [text_stats_row(t) for t in texts]


def _rows_to_arrays(rows: list[dict[str, float]]) -> dict[str, np.ndarray]:
    out = {name: np.empty(len(rows), dtype=np.float32) for name in TEXT_STAT_METRICS}
    for i, row in enumerate(rows):
        for name in TEXT_STAT_METRICS:
            out[name][i] = row[name]
    return out


def _compute_text_stats_parallel(texts: list[str], desc: str) -> dict[str, np.ndarray]:
    n_workers = min(8, max(1, (os.cpu_count() or 4) - 1))
    chunk_size = 50_000
    chunks = [texts[i : i + chunk_size] for i in range(0, len(texts), chunk_size)]
    rows: list[dict[str, float]] = []
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        for part in tqdm(pool.map(_stats_chunk, chunks), total=len(chunks), desc=desc):
            rows.extend(part)
    return _rows_to_arrays(rows)


def _compute_text_stats_inline(texts: list[str]) -> dict[str, np.ndarray]:
    return _rows_to_arrays([text_stats_row(t) for t in texts])


def _load_or_compute_stats(
    cache_path: Path,
    texts: list[str],
    *,
    parallel: bool,
    desc: str,
) -> dict[str, np.ndarray]:
    if cache_path.is_file():
        print(f"text_stats: load cache {cache_path}", flush=True)
        data = np.load(cache_path)
        if len(next(iter(data.values()))) != len(texts):
            raise ValueError(f"text_stats cache size mismatch for {cache_path}")
        return {k: data[k].astype(np.float32) for k in TEXT_STAT_METRICS}

    print(f"text_stats: computing {cache_path.name} ({len(texts)} rows)", flush=True)
    stats = _compute_text_stats_parallel(texts, desc) if parallel else _compute_text_stats_inline(texts)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, **stats)
    print(f"text_stats: cached {cache_path}", flush=True)
    return stats


def _score_chunk(chunk: list[str]) -> list[float]:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

    analyzer = SentimentIntensityAnalyzer()
    return [analyzer.polarity_scores(_to_text(t))["compound"] for t in chunk]


def _vader_scores(texts: list[str]) -> np.ndarray:
    n_workers = min(8, max(1, (os.cpu_count() or 4) - 1))
    chunk_size = 100_000
    chunks = [texts[i : i + chunk_size] for i in range(0, len(texts), chunk_size)]
    out: list[float] = []
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        for part in tqdm(pool.map(_score_chunk, chunks), total=len(chunks), desc="vader_sentiment"):
            out.extend(part)
    return np.asarray(out, dtype=np.float32)


def apply_sentiment_features(
    db: Database,
    col_to_stype_dict: dict,
    cache_dir: str,
) -> None:
    """VADER compound on review.summary + mean sentiment per product."""
    review_df = db.table_dict["review"].df
    cache_path = Path(cache_dir) / "rel-amazon" / "review_sentiment_compound.npy"
    if cache_path.is_file():
        print(f"sentiment: load cache {cache_path}", flush=True)
        scores = np.load(cache_path)
        if len(scores) != len(review_df):
            raise ValueError(f"sentiment cache size {len(scores)} != reviews {len(review_df)}")
    else:
        print("sentiment: scoring review.summary with VADER", flush=True)
        texts = [_to_text(s) for s in review_df["summary"]]
        scores = _vader_scores(texts)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, scores)
        print(f"sentiment: cached {cache_path}", flush=True)

    review_df[REVIEW_SENTIMENT_COL] = scores
    col_to_stype_dict.setdefault("review", {})[REVIEW_SENTIMENT_COL] = stype.numerical

    mean_by_product = review_df.groupby("product_id")[REVIEW_SENTIMENT_COL].mean()
    product_df = db.table_dict["product"].df
    product_df[PRODUCT_SENTIMENT_COL] = (
        product_df.index.to_series().map(mean_by_product).fillna(0.0).astype(np.float32)
    )
    col_to_stype_dict.setdefault("product", {})[PRODUCT_SENTIMENT_COL] = stype.numerical
    n_with = int((product_df[PRODUCT_SENTIMENT_COL] != 0).sum())
    print(
        f"sentiment: review.{REVIEW_SENTIMENT_COL} + product.{PRODUCT_SENTIMENT_COL} "
        f"products_with_reviews={n_with}/{len(product_df)}",
        flush=True,
    )


def apply_text_stats_features(
    db: Database,
    col_to_stype_dict: dict,
    cache_dir: str,
) -> None:
    """Universal text complexity / style / readability proxies as numerical columns."""
    cache_root = Path(cache_dir) / "rel-amazon" / "text_stats"
    review_stats: dict[str, np.ndarray] | None = None

    for table, col, prefix in TEXT_STAT_SPECS:
        df = db.table_dict[table].df
        texts = [_to_text(v) for v in df[col]]
        cache_path = cache_root / f"{table}_{col}.npz"
        parallel = table == "review" and col == "review_text"
        stats = _load_or_compute_stats(
            cache_path,
            texts,
            parallel=parallel,
            desc=f"text_stats/{table}.{col}",
        )
        table_stypes = col_to_stype_dict.setdefault(table, {})
        for metric in TEXT_STAT_METRICS:
            out_col = f"{prefix}_{metric}"
            df[out_col] = stats[metric]
            table_stypes[out_col] = stype.numerical
        if table == "review" and col == "review_text":
            review_stats = stats
        print(f"text_stats: {table}.{col} -> {len(TEXT_STAT_METRICS)} cols ({prefix}_*)", flush=True)

    if review_stats is None:
        raise RuntimeError("review_text stats missing")

    review_df = db.table_dict["review"].df
    product_df = db.table_dict["product"].df
    review_tmp = review_df[["product_id"]].copy()
    review_tmp["char_len_log"] = review_stats["char_len_log"]
    review_tmp["word_count_log"] = review_stats["word_count_log"]
    review_tmp["ttr"] = review_stats["ttr"]
    review_tmp["flesch_proxy"] = review_stats["flesch_proxy"]
    review_tmp["punct_ratio"] = review_stats["punct_ratio"]
    grouped = review_tmp.groupby("product_id").agg(
        review_char_len_mean=("char_len_log", "mean"),
        review_word_count_mean=("word_count_log", "mean"),
        review_ttr_mean=("ttr", "mean"),
        review_flesch_mean=("flesch_proxy", "mean"),
        review_punct_mean=("punct_ratio", "mean"),
        review_count=("char_len_log", "size"),
    )
    product_df["review_char_len_mean"] = (
        product_df.index.to_series().map(grouped["review_char_len_mean"]).fillna(0.0).astype(np.float32)
    )
    product_df["review_word_count_mean"] = (
        product_df.index.to_series().map(grouped["review_word_count_mean"]).fillna(0.0).astype(np.float32)
    )
    product_df["review_ttr_mean"] = (
        product_df.index.to_series().map(grouped["review_ttr_mean"]).fillna(0.0).astype(np.float32)
    )
    product_df["review_flesch_mean"] = (
        product_df.index.to_series().map(grouped["review_flesch_mean"]).fillna(0.0).astype(np.float32)
    )
    product_df["review_punct_mean"] = (
        product_df.index.to_series().map(grouped["review_punct_mean"]).fillna(0.0).astype(np.float32)
    )
    product_df["review_count_log"] = (
        product_df.index.to_series().map(grouped["review_count"]).fillna(0.0).map(np.log1p).astype(np.float32)
    )
    product_stypes = col_to_stype_dict.setdefault("product", {})
    for metric in PRODUCT_REVIEW_AGG_METRICS:
        product_stypes[metric] = stype.numerical
    n_with = int((product_df["review_count_log"] > 0).sum())
    print(
        f"text_stats: product review aggregates ({', '.join(PRODUCT_REVIEW_AGG_METRICS)}) "
        f"products_with_reviews={n_with}/{len(product_df)}",
        flush=True,
    )


def apply_extra_features(
    names: list[str],
    db: Database,
    col_to_stype_dict: dict,
    cache_dir: str,
) -> None:
    for name in names:
        if name == "sentiment":
            apply_sentiment_features(db, col_to_stype_dict, cache_dir)
        elif name == "text_stats":
            apply_text_stats_features(db, col_to_stype_dict, cache_dir)
        elif name == "semantic":
            raise ValueError(
                "semantic features require text_embedder_cfg; "
                "call apply_semantic_features from relgnn_train_node.py"
            )
        elif name == "semantic_v2":
            raise ValueError(
                "semantic_v2 features require text_embedder_cfg; "
                "call apply_semantic_v2_features from relgnn_train_node.py"
            )
        elif name == "semantic_task":
            raise ValueError(
                "semantic_task requires dataset/task; call apply_semantic_task_features from relgnn_train_node.py"
            )
        elif name == "semantic_task_mined":
            raise ValueError(
                "semantic_task_mined requires dataset/task; call apply_mined_semantic_task_features from relgnn_train_node.py"
            )
        else:
            raise ValueError(
                f"Unknown extra feature: {name!r} "
                f"(use sentiment, text_stats, semantic, semantic_v2, semantic_task, semantic_task_mined)"
            )


def extra_features_cache_suffix(names: list[str]) -> str:
    if not names:
        return ""
    return "_extra_" + "_".join(sorted(names))
