"""Honest semantic feature selection: train candidates → val gate → locked spec.

Rules (no test peeking):
  1. Generate/score candidates on TRAIN rows only.
  2. Keep top candidates that replicate on VAL (same sign, |r| >= min_val).
  3. Lock spec to honest_semantic_specs.json before any test evaluation.
  4. For review-linked tasks, only text with review_time <= row timestamp.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from relbench.base import Database, TaskType
from relbench.datasets import get_dataset
from relbench.tasks import get_task
from semantic_task_mining import is_noise_term, sanitize_concept_name
from semantic_task_specs import SemanticTaskSpec, get_semantic_task_spec
from text_embedder import _to_text

HONEST_SPECS_PATH = Path(__file__).resolve().parent / "honest_semantic_specs.json"
HONEST_REPORT_PATH = Path(__file__).resolve().parent / "honest_semantic_selection_report.json"

# Seed-locked manual candidates per task (domain priors, not tuned on test).
MANUAL_CANDIDATES: Dict[Tuple[str, str], List[Tuple[str, str]]] = {
    ("rel-amazon", "user-churn"): [
        ("series_hook", r"next book|can'?t wait|rest of the series|sequel"),
        ("disengagement", r"disappoint|waste|return|refund|terrible|won'?t buy again"),
        ("loyalty_signal", r"love this author|every book by|always buy|fan of"),
        ("short_complaint", r"too short|not worth|boring|couldn'?t finish|gave up"),
        ("gift_oneoff", r"gift for|birthday gift|present for|bought for my"),
        ("deep_reader", r"re-?read|reread|thought.?provoking|stayed with me"),
    ],
    ("rel-amazon", "user-ltv"): [
        ("series_spend", r"next book|rest of the series|other books by|book\s*\d"),
        ("page_turner", r"couldn'?t put|page turner|devoured|stay(?:ed)? up all night"),
        ("premium_ok", r"worth every penny|expensive but worth|worth the price"),
        ("bargain_hunter", r"great price|on sale|good value|bargain|cheap"),
        ("low_spend_tone", r"free|library|borrowed|returned|refund"),
        ("high_engagement", r"couldn'?t put|page turner|must read|highly recommend"),
    ],
    ("rel-amazon", "item-ltv"): [
        ("series_momentum", r"next book|can'?t wait|rest of the series|sequel|book\s*\d"),
        ("page_turner", r"couldn'?t put|one sitting|page turner|devoured"),
        ("children_oneoff", r"\bkids\b|children|illustrations|year old|picture book"),
        ("must_read", r"must read|well written|highly engaging|compelling"),
        ("anti_demand", r"don'?t buy|waste of money|returned|skip this"),
    ],
    ("rel-hm", "item-sales"): [
        ("kids_line", r"kids|child|baby|junior"),
        ("basic_essential", r"basic|essential|wardrobe staple|everyday|classic"),
        ("party_occasion", r"party|evening|occasion|cocktail|festive"),
        ("sport_active", r"sport|gym|training|running|workout|active"),
        ("premium_fabric", r"silk|cashmere|wool|leather|premium|luxury"),
        ("high_waist", r"high waist|high-waist|waist"),
        ("swimwear", r"swimwear|bikini|swimsuit|beach"),
    ],
    ("rel-stack", "post-votes"): [
        ("clear_question", r"\?$|how do i|how to|what is|why does"),
        ("repro_steps", r"minimal example|reproduc|MCVE|sample code|version"),
        ("debugging", r"error|exception|fail|bug|doesn'?t work|not working"),
        ("comparison", r"vs\.|versus|compare|difference between|better than"),
    ],
}


WEAK_DISCOVER = frozenset(
    {
        "ago",
        "needed",
        "high",
        "body",
        "bust",
        "good",
        "best",
        "love",
        "great",
        "nice",
        "well",
        "just",
        "also",
        "very",
        "really",
        "fitted",
    }
)


def _is_weak_discover(name: str, pattern: str) -> bool:
    if not name.startswith("disc_"):
        return False
    term = pattern.replace("\\ ", " ").strip().lower()
    stem = name.replace("disc_", "", 1).replace("_", " ")
    if term in WEAK_DISCOVER or stem in WEAK_DISCOVER:
        return True
    if " " not in term and len(term) < 6:
        return True
    return False


def _strip_html(text: str) -> str:
    text = re.sub(r"<[^>]+>", " ", text or "")
    return re.sub(r"\s+", " ", text).strip()


def _safe_corr(x: np.ndarray, y: np.ndarray) -> float | None:
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 50:
        return None
    x, y = x[mask], y[mask]
    if np.std(x) < 1e-12:
        return None
    return float(stats.pearsonr(x, y)[0])


def _entity_key_col(db: Database, spec: SemanticTaskSpec, entity_col: str) -> str:
    table = db.table_dict[spec.entity_table]
    if entity_col in table.df.columns:
        return entity_col
    if table.pkey_col and table.pkey_col in table.df.columns:
        return table.pkey_col
    return spec.group_col


def _label_rows(entity_task, split: str, max_rows: int, seed: int) -> pd.DataFrame:
    table = entity_task.get_table(split)
    cols = [entity_task.entity_col, entity_task.target_col]
    if entity_task.time_col and entity_task.time_col in table.df.columns:
        cols.append(entity_task.time_col)
    df = table.df[cols].copy()
    if max_rows and len(df) > max_rows:
        df = df.sample(max_rows, random_state=seed)
    return df


def _build_temporal_text_map(
    db: Database,
    spec: SemanticTaskSpec,
    entity_task,
    labels: pd.DataFrame,
) -> pd.Series:
    """Per label row: aggregate source text with temporal cutoff when possible."""
    entity_col = entity_task.entity_col
    src = db.table_dict[spec.source_table].df

    if spec.source_table == "review" and "review_time" in src.columns and entity_task.time_col:
        needed = labels[entity_col].unique()
        rev = src[src[spec.group_col].isin(needed)][[spec.group_col, "review_time"]].copy()
        for col in spec.text_cols:
            rev[col] = src.loc[rev.index, col]
        rev["_text"] = _concat_text(rev, spec.text_cols).map(_strip_html)
        rev_by_entity = {
            eid: g.sort_values("review_time")
            for eid, g in rev.groupby(spec.group_col)
        }

        time_col = entity_task.time_col
        out: Dict[Any, str] = {}
        for eid, grp in labels.groupby(entity_col):
            rev_e = rev_by_entity.get(eid)
            if rev_e is None or rev_e.empty:
                for idx in grp.index:
                    out[idx] = ""
                continue
            times = pd.to_datetime(rev_e["review_time"])
            texts = rev_e["_text"].to_numpy()
            for idx, ts in zip(grp.index, grp[time_col]):
                pos = int(times.searchsorted(pd.Timestamp(ts), side="right"))
                out[idx] = " ".join(texts[max(0, pos - 100) : pos])
        return pd.Series(out).reindex(labels.index).fillna("")

    if spec.join_via is not None:
        bridge_table, src_fkey, tgt_fkey, entity_fkey = spec.join_via
        bridge = db.table_dict[bridge_table].df[[entity_fkey, src_fkey]]
        art = src[[tgt_fkey]].copy()
        art["_text"] = _concat_text(src, spec.text_cols)
        merged = bridge.merge(art, left_on=src_fkey, right_on=tgt_fkey, how="inner")
        texts = merged.groupby(entity_fkey)["_text"].apply(
            lambda s: " ".join(_strip_html(t) for t in s.head(50))
        )
        return labels[entity_col].map(texts).fillna("")

    # Static / 1:1 source text
    key_col = _entity_key_col(db, spec, entity_col)
    static = src.set_index(key_col) if key_col in src.columns else src
    text_series = _concat_text(src, spec.text_cols).map(_strip_html)
    if key_col in src.columns:
        text_map = pd.Series(text_series.values, index=src[key_col].values)
        return labels[entity_col].map(text_map).fillna("")
    return pd.Series([""] * len(labels), index=labels.index)


def _concat_text(df: pd.DataFrame, cols: Tuple[str, ...]) -> pd.Series:
    text = df[cols[0]].map(_to_text)
    for col in cols[1:]:
        text = text + " " + df[col].map(_to_text)
    return text.str.strip()


def _discover_candidates(texts: Sequence[str], y: np.ndarray, top_n: int = 12) -> List[Tuple[str, str]]:
    from sklearn.feature_extraction.text import TfidfVectorizer

    if len(texts) < 100:
        return []
    texts = [t[:4000] for t in texts]
    y = np.asarray(y, dtype=float)
    if len(np.unique(y)) <= 1:
        return []
    q25, q75 = np.quantile(y, [0.25, 0.75])
    if np.unique(y).size <= 2:
        hi = y >= 0.5
        lo = y < 0.5
    else:
        hi = y >= q75
        lo = y <= q25
    hi_t = [texts[i] for i in range(len(texts)) if hi[i]]
    lo_t = [texts[i] for i in range(len(texts)) if lo[i]]
    if len(hi_t) < 30 or len(lo_t) < 30:
        return []

    vec = TfidfVectorizer(max_features=400, ngram_range=(1, 2), min_df=15, stop_words="english")
    vec.fit(hi_t + lo_t)
    hi_m = np.asarray(vec.transform(hi_t).mean(axis=0)).ravel()
    lo_m = np.asarray(vec.transform(lo_t).mean(axis=0)).ravel()
    lift = (hi_m + 1e-6) / (lo_m + 1e-6)
    terms = vec.get_feature_names_out()
    order = np.argsort(lift)[::-1]

    out: List[Tuple[str, str]] = []
    for i in order:
        term = terms[i]
        if is_noise_term(term, term):
            continue
        name = f"disc_{sanitize_concept_name(term)}"
        out.append((name, re.escape(term)))
        if len(out) >= top_n:
            break
    return out


def _score_pattern(texts: Sequence[str], y: np.ndarray, pattern: str) -> Dict[str, Any]:
    hits = pd.Series(texts).str.contains(pattern, regex=True, case=False, na=False).astype(float)
    x = hits.to_numpy()
    r = _safe_corr(x, y)
    return {"pearson": r, "hit_rate": float(x.mean())}


def select_honest_concepts(
    dataset: str,
    task: str,
    *,
    cache_dir: str = "",
    max_train_rows: int = 12_000,
    max_val_rows: int = 8_000,
    seed: int = 42,
    max_concepts: int = 6,
    min_train_abs_r: float = 0.012,
    min_val_abs_r: float = 0.008,
    min_hit_rate: float = 0.003,
    discover: bool = True,
) -> Dict[str, Any]:
    entity_task = get_task(dataset, task, download=False)
    print(f"honest_mining: load db {dataset} ...", flush=True)
    db = get_dataset(dataset, download=False).get_db()
    base = get_semantic_task_spec(dataset, task)

    print(f"honest_mining: label rows train/val ...", flush=True)
    train_labels = _label_rows(entity_task, "train", max_train_rows, seed)
    val_labels = _label_rows(entity_task, "val", max_val_rows, seed)

    train_texts = _build_temporal_text_map(db, base, entity_task, train_labels)
    val_texts = _build_temporal_text_map(db, base, entity_task, val_labels)
    print(f"honest_mining: scored texts ready ({len(train_texts)} train)", flush=True)
    y_train = train_labels[entity_task.target_col].astype(float).to_numpy()
    y_val = val_labels[entity_task.target_col].astype(float).to_numpy()

    key = (dataset, task)
    candidates = list(MANUAL_CANDIDATES.get(key, list(base.concepts)))
    if discover:
        candidates.extend(_discover_candidates(train_texts.tolist(), y_train))

    seen = set()
    uniq: List[Tuple[str, str]] = []
    for name, pat in candidates:
        pn = pat.lower()
        if pn in seen:
            continue
        seen.add(pn)
        uniq.append((name, pat))

    scored: List[Dict[str, Any]] = []
    for name, pattern in uniq:
        if _is_weak_discover(name, pattern):
            continue
        tr = _score_pattern(train_texts.tolist(), y_train, pattern)
        va = _score_pattern(val_texts.tolist(), y_val, pattern)
        if tr["pearson"] is None or va["pearson"] is None:
            continue
        if tr["hit_rate"] < min_hit_rate:
            continue
        if abs(tr["pearson"]) < min_train_abs_r:
            continue
        if abs(va["pearson"]) < min_val_abs_r:
            continue
        if np.sign(tr["pearson"]) != np.sign(va["pearson"]):
            continue
        scored.append(
            {
                "name": name,
                "pattern": pattern,
                "train_r": tr["pearson"],
                "val_r": va["pearson"],
                "train_hit": tr["hit_rate"],
                "val_hit": va["hit_rate"],
                "score": 0.6 * abs(tr["pearson"]) + 0.4 * abs(va["pearson"]),
            }
        )

    scored.sort(key=lambda r: r["score"], reverse=True)
    selected = scored[:max_concepts]

    spec = SemanticTaskSpec(
        dataset=dataset,
        task=task,
        source_table=base.source_table,
        text_cols=base.text_cols,
        entity_table=base.entity_table,
        group_col=base.group_col,
        concepts=tuple((s["name"], s["pattern"]) for s in selected),
        description=f"[honest val-gated] {base.description} ({len(selected)} concepts)",
        join_via=base.join_via,
    )

    return {
        "dataset": dataset,
        "task": task,
        "protocol": {
            "train_rows": len(train_labels),
            "val_rows": len(val_labels),
            "test_used_for_selection": False,
            "temporal_text": spec.source_table == "review",
            "seed": seed,
            "min_train_abs_r": min_train_abs_r,
            "min_val_abs_r": min_val_abs_r,
        },
        "candidates_tested": len(uniq),
        "selected": selected,
        "spec": spec_to_dict(spec) if selected else None,
    }


def spec_to_dict(spec: SemanticTaskSpec) -> Dict[str, Any]:
    d = asdict(spec)
    d["concepts"] = list(spec.concepts)
    return d


def spec_from_dict(d: Dict[str, Any]) -> SemanticTaskSpec:
    return SemanticTaskSpec(
        dataset=d["dataset"],
        task=d["task"],
        source_table=d["source_table"],
        text_cols=tuple(d["text_cols"]),
        entity_table=d["entity_table"],
        group_col=d["group_col"],
        concepts=tuple(tuple(c) for c in d["concepts"]),
        description=d.get("description", ""),
        join_via=tuple(d["join_via"]) if d.get("join_via") else None,
    )


def save_honest_specs(
    specs: Dict[Tuple[str, str], SemanticTaskSpec],
    *,
    merge: bool = True,
) -> None:
    payload: Dict[str, Any] = {}
    if merge and HONEST_SPECS_PATH.is_file():
        payload = json.loads(HONEST_SPECS_PATH.read_text())
    for s in specs.values():
        payload[f"{s.dataset}/{s.task}"] = spec_to_dict(s)
    HONEST_SPECS_PATH.write_text(json.dumps(payload, indent=2))


def get_honest_semantic_task_spec(dataset: str, task: str) -> SemanticTaskSpec:
    if not HONEST_SPECS_PATH.is_file():
        raise KeyError(f"Missing {HONEST_SPECS_PATH}. Run build_honest_semantic_specs.py")
    raw = json.loads(HONEST_SPECS_PATH.read_text())
    key = f"{dataset}/{task}"
    if key not in raw:
        raise KeyError(f"No honest spec for {dataset}/{task}")
    return spec_from_dict(raw[key])


def build_all_honest_specs(
    tasks: Sequence[Tuple[str, str]],
    **kwargs,
) -> Tuple[Dict[Tuple[str, str], SemanticTaskSpec], List[Dict[str, Any]]]:
    specs: Dict[Tuple[str, str], SemanticTaskSpec] = {}
    reports: List[Dict[str, Any]] = []
    for dataset, task in tasks:
        rep = select_honest_concepts(dataset, task, **kwargs)
        reports.append(rep)
        if rep["spec"]:
            spec = spec_from_dict(rep["spec"])
            specs[(dataset, task)] = spec
    return specs, reports
