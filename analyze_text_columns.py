#!/usr/bin/env python3
"""Analyze text columns across RelBench datasets."""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import pandas as pd
from torch_frame import stype

from relbench.datasets import get_dataset, get_dataset_names
from relbench.modeling.utils import get_stype_proposal

# Focus on core RelBench datasets (v1 + v2), skip TGB/CTU/dbinfer for now
CORE_PREFIXES = ("rel-",)
SKIP = {"rel-mimic"}  # requires PhysioNet credentials


@dataclass
class TextColStats:
    dataset: str
    table: str
    column: str
    inferred_stype: str
    n_rows: int
    n_null: int
    null_pct: float
    n_unique: int
    unique_pct: float
    char_len_mean: float
    char_len_median: float
    char_len_p95: float
    char_len_max: int
    word_count_mean: float
    sample_values: list[str]


def is_text_like(stype_) -> bool:
    return stype_ in {
        stype.text_embedded,
        stype.text_tokenized,
    }


def analyze_string_col(series: pd.Series) -> dict:
    non_null = series.dropna()
    if len(non_null) == 0:
        return {
            "char_len_mean": 0.0,
            "char_len_median": 0.0,
            "char_len_p95": 0.0,
            "char_len_max": 0,
            "word_count_mean": 0.0,
            "sample_values": [],
        }

    str_vals = non_null.astype(str)
    char_lens = str_vals.str.len()
    word_counts = str_vals.str.split().str.len()

    samples = str_vals.sample(min(3, len(str_vals)), random_state=42).tolist()
    samples = [s[:200] + ("..." if len(s) > 200 else "") for s in samples]

    return {
        "char_len_mean": round(float(char_lens.mean()), 1),
        "char_len_median": round(float(char_lens.median()), 1),
        "char_len_p95": round(float(char_lens.quantile(0.95)), 1),
        "char_len_max": int(char_lens.max()),
        "word_count_mean": round(float(word_counts.mean()), 1),
        "sample_values": samples,
    }


def analyze_dataset(name: str, download: bool = True) -> list[TextColStats]:
    print(f"\n=== {name} ===", flush=True)
    dataset = get_dataset(name, download=download)
    db = dataset.get_db()
    col_to_stype = get_stype_proposal(db)

    results = []
    for table_name, table in db.table_dict.items():
        inferred = col_to_stype.get(table_name, {})
        df = table.df

        for col, stype_ in inferred.items():
            ser = df[col]
            is_text_stype = is_text_like(stype_)
            is_object = pd.api.types.is_object_dtype(ser.dtype) or pd.api.types.is_string_dtype(ser.dtype)

            # Also flag long string columns misclassified as categorical
            extra_note = ""
            if not is_text_stype and is_object:
                non_null = ser.dropna().astype(str)
                if len(non_null) > 0:
                    median_len = non_null.str.len().median()
                    if median_len > 30:
                        extra_note = " (object, median_len>30, maybe text?)"

            if not is_text_stype and not extra_note:
                continue

            stats = analyze_string_col(ser)
            n_rows = len(ser)
            n_null = int(ser.isna().sum())
            n_unique = int(ser.nunique(dropna=True))

            row = TextColStats(
                dataset=name,
                table=table_name,
                column=col,
                inferred_stype=str(stype_.value) + extra_note,
                n_rows=n_rows,
                n_null=n_null,
                null_pct=round(100 * n_null / max(n_rows, 1), 2),
                n_unique=n_unique,
                unique_pct=round(100 * n_unique / max(n_rows - n_null, 1), 2),
                **stats,
            )
            results.append(row)
            print(
                f"  {table_name}.{col}: stype={row.inferred_stype}, "
                f"rows={n_rows:,}, null={row.null_pct}%, "
                f"unique={n_unique:,}, median_chars={row.char_len_median}",
                flush=True,
            )

    return results


def main():
    download = "--no-download" not in sys.argv
    only = None
    for arg in sys.argv[1:]:
        if arg.startswith("--only="):
            only = arg.split("=", 1)[1].split(",")

    names = [
        n for n in get_dataset_names()
        if any(n.startswith(p) for p in CORE_PREFIXES) and n not in SKIP
    ]
    if only:
        names = [n for n in names if n in only]
    names.sort()

    all_results: list[TextColStats] = []
    for name in names:
        try:
            all_results.extend(analyze_dataset(name, download=download))
        except Exception as e:
            print(f"  ERROR: {e}", flush=True)

    out = Path(__file__).parent / "text_columns_report.json"
    out.write_text(json.dumps([asdict(r) for r in all_results], indent=2, ensure_ascii=False))
    print(f"\nSaved {len(all_results)} text column entries to {out}")

    # Summary table
    print("\n" + "=" * 100)
    print(f"{'Dataset':<18} {'Table.Col':<35} {'Stype':<20} {'Rows':>10} {'MedChars':>9}")
    print("-" * 100)
    for r in sorted(all_results, key=lambda x: (x.dataset, x.table, x.column)):
        print(
            f"{r.dataset:<18} {r.table + '.' + r.column:<35} "
            f"{r.inferred_stype:<20} {r.n_rows:>10,} {r.char_len_median:>9.0f}"
        )


if __name__ == "__main__":
    main()
