"""Load column stypes for materialize (checkpoint-compatible overrides)."""

from __future__ import annotations

import json
from pathlib import Path

from torch_frame import stype

from relbench.base import Database
from relbench.modeling.utils import get_stype_proposal

EXAMPLES_DIR = Path(__file__).resolve().parent
PINNED_DIR = EXAMPLES_DIR / "pinned_stypes"


def load_col_to_stype_dict(
    dataset_name: str,
    db: Database,
    cache_dir: str,
    stypes_file: str | None = None,
) -> dict:
    if stypes_file:
        path = Path(stypes_file)
    elif (PINNED_DIR / f"{dataset_name}.stypes.json").exists():
        path = PINNED_DIR / f"{dataset_name}.stypes.json"
    else:
        path = Path(cache_dir) / dataset_name / "stypes.json"

    if path.exists():
        with open(path) as f:
            col_to_stype_dict = json.load(f)
        for table, col_to_stype in col_to_stype_dict.items():
            for col, stype_str in col_to_stype.items():
                col_to_stype[col] = stype(stype_str)
        return col_to_stype_dict

    col_to_stype_dict = get_stype_proposal(db)
    out = Path(cache_dir) / dataset_name / "stypes.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(col_to_stype_dict, f, indent=2, default=str)
    return col_to_stype_dict
