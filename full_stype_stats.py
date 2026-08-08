#!/usr/bin/env python3
"""Full column stype assignment stats for RelBench datasets."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd
from torch_frame import stype

from relbench.datasets import get_dataset, get_dataset_names
from relbench.modeling.utils import get_stype_proposal

SKIP = {"rel-mimic"}
OUT_DIR = Path(__file__).parent / "reports"
OUT_DIR.mkdir(exist_ok=True)


@dataclass
class ColStat:
    dataset: str
    table: str
    column: str
    pandas_dtype: str
    inferred_stype: str
    n_rows: int
    n_null: int
    null_pct: float
    n_unique: int
    is_string_like: bool
    char_len_median: float | None
    char_len_p95: float | None
    char_len_max: int | None


def is_string_like(series: pd.Series) -> bool:
    return pd.api.types.is_object_dtype(series.dtype) or pd.api.types.is_string_dtype(
        series.dtype
    )


def text_stats(series: pd.Series) -> tuple[float | None, float | None, int | None]:
    if not is_string_like(series):
        return None, None, None
    non_null = series.dropna()
    if len(non_null) == 0:
        return 0.0, 0.0, 0
    try:
        s = non_null.astype(str)
    except Exception:
        return None, None, None
    lens = s.str.len()
    return (
        round(float(lens.median()), 1),
        round(float(lens.quantile(0.95)), 1),
        int(lens.max()),
    )


def analyze_dataset(name: str) -> list[ColStat]:
    print(f"Processing {name}...", flush=True)
    db = get_dataset(name, download=False).get_db()
    col_to_stype = get_stype_proposal(db)
    rows: list[ColStat] = []

    for table_name, table in db.table_dict.items():
        inferred = col_to_stype.get(table_name, {})
        df = table.df
        for col in df.columns:
            if col not in inferred:
                continue
            ser = df[col]
            stype_ = inferred[col]
            n_rows = len(ser)
            n_null = int(ser.isna().sum())
            try:
                n_unique = int(ser.nunique(dropna=True))
            except TypeError:
                n_unique = -1
            str_like = is_string_like(ser)
            med, p95, mx = text_stats(ser)

            rows.append(
                ColStat(
                    dataset=name,
                    table=table_name,
                    column=col,
                    pandas_dtype=str(ser.dtype),
                    inferred_stype=stype_.value,
                    n_rows=n_rows,
                    n_null=n_null,
                    null_pct=round(100 * n_null / max(n_rows, 1), 2),
                    n_unique=n_unique,
                    is_string_like=str_like,
                    char_len_median=med,
                    char_len_p95=p95,
                    char_len_max=mx,
                )
            )
    return rows


def build_summaries(all_rows: list[ColStat]) -> dict:
    by_dataset: dict[str, list[ColStat]] = defaultdict(list)
    for r in all_rows:
        by_dataset[r.dataset].append(r)

    summary = {
        "total_columns": len(all_rows),
        "total_datasets": len(by_dataset),
        "global_stype_counts": dict(Counter(r.inferred_stype for r in all_rows)),
        "string_like_stype_counts": dict(
            Counter(r.inferred_stype for r in all_rows if r.is_string_like)
        ),
        "datasets": {},
    }

    for ds, cols in sorted(by_dataset.items()):
        stype_counts = Counter(c.inferred_stype for c in cols)
        string_cols = [c for c in cols if c.is_string_like]
        string_stype = Counter(c.inferred_stype for c in string_cols)

        summary["datasets"][ds] = {
            "total_columns": len(cols),
            "total_tables": len({c.table for c in cols}),
            "stype_counts_all_columns": dict(stype_counts),
            "string_like_columns": len(string_cols),
            "string_like_stype_counts": dict(string_stype),
            "text_embedded_columns": [
                {
                    "table": c.table,
                    "column": c.column,
                    "n_rows": c.n_rows,
                    "n_unique": c.n_unique,
                    "null_pct": c.null_pct,
                    "char_len_median": c.char_len_median,
                    "char_len_p95": c.char_len_p95,
                }
                for c in cols
                if c.inferred_stype == "text_embedded"
            ],
            "categorical_from_strings": [
                {"table": c.table, "column": c.column, "n_unique": c.n_unique}
                for c in string_cols
                if c.inferred_stype == "categorical"
            ],
            "multicategorical_from_strings": [
                {"table": c.table, "column": c.column, "n_unique": c.n_unique}
                for c in string_cols
                if c.inferred_stype == "multicategorical"
            ],
            "all_columns": [asdict(c) for c in cols],
        }

    return summary


def write_markdown(summary: dict, path: Path) -> None:
    lines = [
        "# RelBench: полная статистика присвоения stype",
        "",
        "Pipeline: `get_stype_proposal()` → `infer_df_stype()` на сэмпле до 1000 строк.",
        "",
        f"- **Датасетов:** {summary['total_datasets']}",
        f"- **Колонок всего:** {summary['total_columns']}",
        "",
        "## Глобально по stype (все колонки)",
        "",
        "| stype | count |",
        "|-------|------:|",
    ]
    for st, n in sorted(
        summary["global_stype_counts"].items(), key=lambda x: -x[1]
    ):
        lines.append(f"| `{st}` | {n} |")

    lines += [
        "",
        "## Глобально по stype (только string/object колонки)",
        "",
        "| stype | count |",
        "|-------|------:|",
    ]
    for st, n in sorted(
        summary["string_like_stype_counts"].items(), key=lambda x: -x[1]
    ):
        lines.append(f"| `{st}` | {n} |")

    for ds, info in summary["datasets"].items():
        lines += [
            "",
            f"## {ds}",
            "",
            f"Таблиц: {info['total_tables']}, колонок: {info['total_columns']}, "
            f"string/object: {info['string_like_columns']}",
            "",
            "### Распределение stype (все колонки)",
            "",
            "| stype | count |",
            "|-------|------:|",
        ]
        for st, n in sorted(
            info["stype_counts_all_columns"].items(), key=lambda x: -x[1]
        ):
            lines.append(f"| `{st}` | {n} |")

        if info["string_like_stype_counts"]:
            lines += [
                "",
                "### Распределение stype (string/object колонки)",
                "",
                "| stype | count |",
                "|-------|------:|",
            ]
            for st, n in sorted(
                info["string_like_stype_counts"].items(), key=lambda x: -x[1]
            ):
                lines.append(f"| `{st}` | {n} |")

        lines += [
            "",
            "### Все колонки",
            "",
            "| table | column | pandas dtype | stype | rows | null% | unique | med chars |",
            "|-------|--------|--------------|-------|-----:|------:|-------:|----------:|",
        ]
        for c in info["all_columns"]:
            med = c["char_len_median"]
            med_s = f"{med:.0f}" if med is not None else "—"
            lines.append(
                f"| {c['table']} | {c['column']} | {c['pandas_dtype']} | "
                f"`{c['inferred_stype']}` | {c['n_rows']:,} | {c['null_pct']}% | "
                f"{c['n_unique']:,} | {med_s} |"
            )

    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    names = sorted(
        n for n in get_dataset_names() if n.startswith("rel-") and n not in SKIP
    )
    all_rows: list[ColStat] = []
    errors = {}

    for name in names:
        try:
            all_rows.extend(analyze_dataset(name))
        except Exception as e:
            errors[name] = str(e)
            print(f"  ERROR {name}: {e}", flush=True)

    summary = build_summaries(all_rows)
    summary["errors"] = errors

    json_path = OUT_DIR / "full_stype_stats.json"
    json_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    md_path = OUT_DIR / "full_stype_stats.md"
    write_markdown(summary, md_path)

    # flat CSV for spreadsheet use
    csv_path = OUT_DIR / "full_stype_stats.csv"
    pd.DataFrame([asdict(r) for r in all_rows]).to_csv(csv_path, index=False)

    print(f"\nWrote:\n  {json_path}\n  {md_path}\n  {csv_path}")
    print(f"Total columns: {len(all_rows)}")


if __name__ == "__main__":
    main()
