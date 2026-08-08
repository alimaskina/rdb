"""Select semantic regex concepts from correlation mining reports."""

from __future__ import annotations

import json
import re
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

from semantic_task_specs import SemanticTaskSpec, TASK_SPECS, get_semantic_task_spec

MINED_SPECS_PATH = Path(__file__).resolve().parent / "mined_semantic_specs.json"

# Terms too generic or markup artifacts — drop from discover pool.
NOISE_TERM_RE = re.compile(
    r"^(span|div|class|href|quot|http|www|ref|art|utf8|phi|mathbf|container|"
    r"cm_cr|string|provide|non|using|version|information|stars|type|text|guide|study)$",
    re.I,
)
NOISE_SUBSTR = re.compile(
    r"(span\s+class|class\s+math|<code>|cm_cr_arp|utf8|&#|&lt;|&gt;)",
    re.I,
)


def sanitize_concept_name(term: str) -> str:
    name = re.sub(r"[^a-z0-9]+", "_", term.lower()).strip("_")
    return name[:40] or "term"


def is_noise_term(term: str, pattern: str) -> bool:
    t = term.strip().lower()
    if len(t) < 3:
        return True
    if NOISE_TERM_RE.match(t):
        return True
    if NOISE_SUBSTR.search(term) or NOISE_SUBSTR.search(pattern):
        return True
    # duplicated ngrams like "swimwear swimwear"
    parts = t.split()
    if len(parts) == 2 and parts[0] == parts[1]:
        return True
    return False


def _candidate_rows(report: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for r in report.get("concepts") or []:
        if r.get("pearson") is None:
            continue
        rows.append(
            {
                "name": r["concept"],
                "pattern": r["pattern"],
                "pearson": r["pearson"],
                "hit_rate": r.get("hit_rate", 0),
                "source": "manual",
            }
        )
    for d in report.get("discovered") or []:
        if d.get("pearson") is None:
            continue
        term = d.get("term") or ""
        pat = d.get("suggested_regex") or term
        if is_noise_term(term, pat):
            continue
        rows.append(
            {
                "name": f"mined_{sanitize_concept_name(term)}",
                "pattern": pat if pat else re.escape(term),
                "pearson": d["pearson"],
                "hit_rate": d.get("hit_rate", 0),
                "source": "discover",
            }
        )
    rows.sort(key=lambda r: abs(r["pearson"]), reverse=True)
    return rows


def select_mined_concepts(
    report: Dict[str, Any],
    *,
    max_concepts: int = 8,
    min_abs_pearson: float = 0.015,
    min_hit_rate: float = 0.005,
    prefer_discover: int = 4,
) -> Tuple[Tuple[str, str], ...]:
    """Return top regex concepts for a task from a mining report."""
    seen_patterns: set[str] = set()
    chosen: List[Tuple[str, str]] = []

    manual = [r for r in _candidate_rows(report) if r["source"] == "manual"]
    discover = [r for r in _candidate_rows(report) if r["source"] == "discover"]

    def try_add(row: Dict[str, Any]) -> bool:
        if abs(row["pearson"]) < min_abs_pearson or row["hit_rate"] < min_hit_rate:
            return False
        pat_norm = row["pattern"].lower()
        if pat_norm in seen_patterns:
            return False
        seen_patterns.add(pat_norm)
        chosen.append((row["name"], row["pattern"]))
        return True

    for row in manual:
        if len(chosen) >= max_concepts:
            break
        try_add(row)

    n_disc = 0
    for row in discover:
        if len(chosen) >= max_concepts:
            break
        if n_disc >= prefer_discover:
            break
        if try_add(row):
            n_disc += 1

    for row in discover:
        if len(chosen) >= max_concepts:
            break
        try_add(row)

    for row in manual:
        if len(chosen) >= max_concepts:
            break
        try_add(row)

    return tuple(chosen)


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


def build_mined_spec(report: Dict[str, Any], **kwargs) -> SemanticTaskSpec | None:
    base = get_semantic_task_spec(report["dataset"], report["task"])
    concepts = select_mined_concepts(report, **kwargs)
    if not concepts:
        return None
    desc = f"[mined] {base.description} ({len(concepts)} concepts from corr mining)"
    return SemanticTaskSpec(
        dataset=base.dataset,
        task=base.task,
        source_table=base.source_table,
        text_cols=base.text_cols,
        entity_table=base.entity_table,
        group_col=base.group_col,
        concepts=concepts,
        description=desc,
        join_via=base.join_via,
    )


def save_mined_specs(specs: Dict[str, SemanticTaskSpec], path: Path = MINED_SPECS_PATH) -> None:
    payload = {f"{s.dataset}/{s.task}": spec_to_dict(s) for s in specs.values()}
    path.write_text(json.dumps(payload, indent=2))


def load_mined_specs(path: Path = MINED_SPECS_PATH) -> Dict[Tuple[str, str], SemanticTaskSpec]:
    if not path.is_file():
        return {}
    raw = json.loads(path.read_text())
    out: Dict[Tuple[str, str], SemanticTaskSpec] = {}
    for key, d in raw.items():
        spec = spec_from_dict(d)
        out[(spec.dataset, spec.task)] = spec
    return out


def get_mined_semantic_task_spec(dataset: str, task: str) -> SemanticTaskSpec:
    specs = load_mined_specs()
    key = (dataset, task)
    if key not in specs:
        raise KeyError(f"No mined spec for {dataset}/{task}. Run build_mined_semantic_specs.py")
    return specs[key]
