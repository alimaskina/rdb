"""Task-specific regex semantic features for RelBench node tasks."""

from __future__ import annotations

import os
import re
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from torch_frame import stype

from relbench.base import Database
from semantic_task_specs import SemanticTaskSpec, get_semantic_task_spec
from honest_semantic_mining import get_honest_semantic_task_spec
from semantic_task_mining import get_mined_semantic_task_spec
from text_embedder import _to_text

SEM_PREFIX = "sem_"
PROD_PREFIX = "prod_sem_"


@dataclass(frozen=True)
class Concept:
    name: str
    pattern: re.Pattern

    @property
    def hit_col(self) -> str:
        return f"{SEM_PREFIX}{self.name}_hit"

    def entity_cols(self) -> Tuple[str, str, str]:
        base = f"{PROD_PREFIX}{self.name}"
        return f"{base}_hit_mean", f"{base}_hit_max", f"{base}_hit_pct"


def _compile_spec(spec: SemanticTaskSpec) -> Tuple[SemanticTaskSpec, List[Concept]]:
    concepts = [Concept(name=n, pattern=re.compile(p, re.IGNORECASE)) for n, p in spec.concepts]
    return spec, concepts


def _cache_path(
    cache_dir: str, dataset: str, task: str, *, mined: bool = False, honest: bool = False
) -> Path:
    if honest:
        suffix = "_honest"
    elif mined:
        suffix = "_mined"
    else:
        suffix = ""
    return Path(cache_dir) / dataset / "semantic_task" / f"{task}{suffix}_hits.npz"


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


def _concat_text(df: pd.DataFrame, cols: Tuple[str, ...]) -> pd.Series:
    text = df[cols[0]].map(_to_text)
    for col in cols[1:]:
        text = text + " " + df[col].map(_to_text)
    return text.str.strip()


def _build_source_frame(db: Database, spec: SemanticTaskSpec) -> pd.DataFrame:
    src = db.table_dict[spec.source_table].df
    if spec.join_via is None:
        out = pd.DataFrame(
            {
                spec.group_col: src[spec.group_col].values,
                "_text": _concat_text(src, spec.text_cols).values,
            }
        )
        out["_src_idx"] = np.arange(len(out))
        return out

    bridge_table, src_fkey, tgt_fkey, entity_fkey = spec.join_via
    bridge = db.table_dict[bridge_table].df[[entity_fkey, src_fkey]].drop_duplicates()
    tmp = src[[tgt_fkey]].copy()
    tmp["_text"] = _concat_text(src, spec.text_cols)
    tmp = tmp.reset_index().rename(columns={"index": "_src_idx"})
    if tgt_fkey not in tmp.columns:
        tmp[tgt_fkey] = src[tgt_fkey].values
    merged = tmp.merge(bridge, left_on=tgt_fkey, right_on=src_fkey, how="inner")
    return merged[[entity_fkey, "_text", "_src_idx"]].rename(columns={entity_fkey: spec.group_col})


def _attach_source_hits(
    db: Database,
    col_to_stype_dict: dict,
    spec: SemanticTaskSpec,
    concepts: List[Concept],
    source_df: pd.DataFrame,
    hit_arrays: Dict[str, np.ndarray],
) -> None:
    if spec.join_via is not None:
        return
    src_df = db.table_dict[spec.source_table].df
    if len(source_df) != len(src_df):
        return
    stypes = col_to_stype_dict.setdefault(spec.source_table, {})
    for concept in concepts:
        col = concept.hit_col
        src_df[col] = hit_arrays[col]
        stypes[col] = stype.numerical
    print(
        f"semantic_task/{spec.task}: source {spec.source_table} +{len(concepts)} hit cols",
        flush=True,
    )


def _attach_entity_hits_direct(
    db: Database,
    col_to_stype_dict: dict,
    spec: SemanticTaskSpec,
    concepts: List[Concept],
    hit_arrays: Dict[str, np.ndarray],
) -> None:
    """Entity row is 1:1 with source row (post-votes, item-sales, ad-ctr)."""
    entity_df = db.table_dict[spec.entity_table].df
    stypes = col_to_stype_dict.setdefault(spec.entity_table, {})
    for concept in concepts:
        entity_df[concept.hit_col] = hit_arrays[concept.hit_col]
        stypes[concept.hit_col] = stype.numerical
    print(
        f"semantic_task/{spec.task}: entity {spec.entity_table} +{len(concepts)} hit cols",
        flush=True,
    )


def _add_entity_aggregates(
    db: Database,
    col_to_stype_dict: dict,
    spec: SemanticTaskSpec,
    concepts: List[Concept],
    hit_arrays: Dict[str, np.ndarray],
    source_df: pd.DataFrame,
) -> None:
    entity_df = db.table_dict[spec.entity_table].df
    tmp = source_df[[spec.group_col]].copy()
    for concept in concepts:
        tmp[concept.hit_col] = hit_arrays[concept.hit_col]

    grouped = tmp.groupby(spec.group_col)
    entity_stypes = col_to_stype_dict.setdefault(spec.entity_table, {})
    prod_cols: List[str] = []

    for concept in concepts:
        mean_col, max_col, pct_col = concept.entity_cols()
        prod_cols.extend(concept.entity_cols())
        stats = grouped[concept.hit_col].agg(["mean", "max", "sum", "count"])
        entity_df[mean_col] = (
            entity_df.index.to_series().map(stats["mean"]).fillna(0.0).astype(np.float32)
        )
        entity_df[max_col] = (
            entity_df.index.to_series().map(stats["max"]).fillna(0.0).astype(np.float32)
        )
        entity_df[pct_col] = (
            entity_df.index.to_series()
            .map(stats["sum"] / stats["count"].clip(lower=1))
            .fillna(0.0)
            .astype(np.float32)
        )
        for col in concept.entity_cols():
            entity_stypes[col] = stype.numerical

    n_with = int((entity_df[concepts[0].entity_cols()[0]] > 0).sum())
    print(
        f"semantic_task/{spec.task}: {spec.entity_table} aggregates +{len(prod_cols)} cols "
        f"entities_with_signal={n_with}/{len(entity_df)}",
        flush=True,
    )


def load_semantic_hits(
    db: Database,
    cache_dir: str,
    dataset: str,
    task: str,
    *,
    spec: SemanticTaskSpec | None = None,
    mined: bool = False,
    recompute: bool = False,
) -> Tuple[SemanticTaskSpec, List[Concept], pd.DataFrame, Dict[str, np.ndarray]]:
    """Load or compute regex hit arrays (same cache as training)."""
    if spec is None:
        spec = (
            get_mined_semantic_task_spec(dataset, task)
            if mined
            else get_semantic_task_spec(dataset, task)
        )
    concepts = [Concept(name=n, pattern=re.compile(p, re.IGNORECASE)) for n, p in spec.concepts]
    cache_path = _cache_path(cache_dir, dataset, task, mined=mined)
    source_df = _build_source_frame(db, spec)
    n_rows = len(source_df)
    hit_cols = [c.hit_col for c in concepts]

    if not recompute and cache_path.is_file():
        data = np.load(cache_path)
        if len(data[hit_cols[0]]) != n_rows:
            raise ValueError(f"semantic_task cache size mismatch: {cache_path}")
        hit_arrays = {col: data[col].astype(np.float32) for col in hit_cols}
        return spec, concepts, source_df, hit_arrays

    texts = source_df["_text"].tolist()
    hit_arrays = {}
    for concept in concepts:
        print(f"semantic_task/{task}: regex {concept.name} ({n_rows} rows)", flush=True)
        hit_arrays[concept.hit_col] = _regex_hits(texts, concept.pattern)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, **hit_arrays)
    print(f"semantic_task: cached {cache_path}", flush=True)
    return spec, concepts, source_df, hit_arrays


def _entity_key_col(db: Database, spec: SemanticTaskSpec, entity_col: str) -> str:
    table = db.table_dict[spec.entity_table]
    if entity_col in table.df.columns:
        return entity_col
    if table.pkey_col and table.pkey_col in table.df.columns:
        return table.pkey_col
    if spec.group_col in table.df.columns:
        return spec.group_col
    raise KeyError(f"Cannot resolve entity key for {spec.entity_table} (wanted {entity_col})")


def build_entity_feature_matrix(
    db: Database,
    spec: SemanticTaskSpec,
    concepts: List[Concept],
    hit_arrays: Dict[str, np.ndarray],
    source_df: pd.DataFrame,
    entity_col: str,
) -> pd.DataFrame:
    """Entity-level features that training adds (hits and/or aggregates)."""
    entity_df = db.table_dict[spec.entity_table].df
    key_col = _entity_key_col(db, spec, entity_col)
    same_table = spec.entity_table == spec.source_table and spec.join_via is None

    if same_table:
        keys = entity_df[key_col].values
        data: Dict[str, np.ndarray] = {}
        for concept in concepts:
            data[concept.hit_col] = hit_arrays[concept.hit_col]
            mean_col, max_col, pct_col = concept.entity_cols()
            data[mean_col] = hit_arrays[concept.hit_col]
            data[max_col] = hit_arrays[concept.hit_col]
            data[pct_col] = hit_arrays[concept.hit_col]
        return pd.DataFrame(data, index=keys)

    tmp = source_df[[spec.group_col]].copy()
    for concept in concepts:
        tmp[concept.hit_col] = hit_arrays[concept.hit_col]
    grouped = tmp.groupby(spec.group_col)

    keys = entity_df[key_col].values
    data = {}
    for concept in concepts:
        mean_col, max_col, pct_col = concept.entity_cols()
        stats = grouped[concept.hit_col].agg(["mean", "max", "sum", "count"])
        mean_s = stats["mean"]
        max_s = stats["max"]
        pct_s = stats["sum"] / stats["count"].clip(lower=1)
        data[mean_col] = entity_df[key_col].map(mean_s).fillna(0.0).to_numpy(np.float32)
        data[max_col] = entity_df[key_col].map(max_s).fillna(0.0).to_numpy(np.float32)
        data[pct_col] = entity_df[key_col].map(pct_s).fillna(0.0).to_numpy(np.float32)
    return pd.DataFrame(data, index=keys)


def apply_semantic_task_features(
    db: Database,
    col_to_stype_dict: dict,
    cache_dir: str,
    dataset: str,
    task: str,
    *,
    mined: bool = False,
    honest: bool = False,
) -> None:
    if honest:
        tag = "semantic_task_honest"
        spec = get_honest_semantic_task_spec(dataset, task)
    elif mined:
        tag = "semantic_task_mined"
        spec = get_mined_semantic_task_spec(dataset, task)
    else:
        tag = "semantic_task"
        spec = get_semantic_task_spec(dataset, task)
    concepts = [Concept(name=n, pattern=re.compile(p, re.IGNORECASE)) for n, p in spec.concepts]
    cache_path = _cache_path(cache_dir, dataset, task, mined=mined, honest=honest)
    source_df = _build_source_frame(db, spec)
    n_rows = len(source_df)
    hit_cols = [c.hit_col for c in concepts]

    if cache_path.is_file():
        print(f"semantic_task: load cache {cache_path}", flush=True)
        data = np.load(cache_path)
        if len(data[hit_cols[0]]) != n_rows:
            raise ValueError(f"semantic_task cache size mismatch: {cache_path}")
        hit_arrays = {col: data[col].astype(np.float32) for col in hit_cols}
    else:
        texts = source_df["_text"].tolist()
        hit_arrays = {}
        for concept in concepts:
            print(f"{tag}/{task}: regex {concept.name} ({n_rows} rows)", flush=True)
            hit_arrays[concept.hit_col] = _regex_hits(texts, concept.pattern)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache_path, **hit_arrays)
        print(f"{tag}: cached {cache_path}", flush=True)

    same_table = spec.entity_table == spec.source_table and spec.join_via is None
    if same_table:
        _attach_entity_hits_direct(db, col_to_stype_dict, spec, concepts, hit_arrays)
    else:
        _attach_source_hits(db, col_to_stype_dict, spec, concepts, source_df, hit_arrays)
        _add_entity_aggregates(db, col_to_stype_dict, spec, concepts, hit_arrays, source_df)

    print(
        f"{tag}/{task}: {len(concepts)} concepts — {spec.description}",
        flush=True,
    )


def apply_mined_semantic_task_features(
    db: Database,
    col_to_stype_dict: dict,
    cache_dir: str,
    dataset: str,
    task: str,
) -> None:
    apply_semantic_task_features(
        db, col_to_stype_dict, cache_dir, dataset, task, mined=True
    )


def apply_honest_semantic_task_features(
    db: Database,
    col_to_stype_dict: dict,
    cache_dir: str,
    dataset: str,
    task: str,
) -> None:
    apply_semantic_task_features(
        db, col_to_stype_dict, cache_dir, dataset, task, honest=True
    )
