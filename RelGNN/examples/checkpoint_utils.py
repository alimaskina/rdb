"""Checkpoint loading helpers for RelGNN eval and training resume."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import torch
from torch.nn import Module


def training_checkpoint_name(dataset: str, task: str, text_embedder: str, extra_suffix: str = "") -> str:
    return f"{dataset}_{task}_{text_embedder}{extra_suffix}_latest.pt"


def best_checkpoint_name(dataset: str, task: str, text_embedder: str, extra_suffix: str = "") -> str:
    return f"{dataset}_{task}_{text_embedder}{extra_suffix}.pth"


def resolve_training_checkpoint(
    checkpoint_dir: str | Path,
    dataset: str,
    task: str,
    text_embedder: str,
    extra_suffix: str = "",
    resume: Optional[str] = None,
) -> Optional[Path]:
    """Return checkpoint path from explicit ``resume`` or ``auto`` lookup."""
    if resume is None:
        return None
    ckpt_dir = Path(checkpoint_dir)
    if resume == "auto":
        path = ckpt_dir / training_checkpoint_name(dataset, task, text_embedder, extra_suffix)
        return path if path.is_file() else None
    path = Path(resume).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Resume checkpoint not found: {path}")
    return path


def save_training_checkpoint(
    path: str | Path,
    *,
    epoch: int,
    model: Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[torch.optim.lr_scheduler.LRScheduler],
    best_val_metric: float,
    best_model_state_dict: dict[str, Any],
    epochs_without_improve: int,
    metadata: dict[str, Any],
) -> None:
    payload = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "best_val_metric": best_val_metric,
        "best_model_state_dict": best_model_state_dict,
        "epochs_without_improve": epochs_without_improve,
        "metadata": metadata,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".pt.tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(path)


def load_training_checkpoint(
    path: str | Path,
    *,
    model: Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[torch.optim.lr_scheduler.LRScheduler],
    expected_metadata: dict[str, Any],
) -> dict[str, Any]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    saved_meta = payload.get("metadata", {})
    for key, expected in expected_metadata.items():
        if saved_meta.get(key) != expected:
            raise ValueError(
                f"Checkpoint metadata mismatch for {key!r}: "
                f"saved={saved_meta.get(key)!r} expected={expected!r}"
            )

    model.load_state_dict(payload["model_state_dict"])
    optimizer.load_state_dict(payload["optimizer_state_dict"])
    if scheduler is not None:
        if payload.get("scheduler_state_dict") is None:
            raise ValueError("Checkpoint has no scheduler state but resume expects one")
        scheduler.load_state_dict(payload["scheduler_state_dict"])

    return {
        "epoch": int(payload["epoch"]),
        "best_val_metric": float(payload["best_val_metric"]),
        "best_model_state_dict": payload["best_model_state_dict"],
        "epochs_without_improve": int(payload["epochs_without_improve"]),
    }


def filter_state_dict(state_dict: dict, *, drop_substrings: tuple[str, ...] = ()) -> dict:
    if not drop_substrings:
        return state_dict
    return {
        key: value
        for key, value in state_dict.items()
        if not any(sub in key for sub in drop_substrings)
    }


def load_relgnn_checkpoint(
    model: Module,
    checkpoint_path: str,
    *,
    drop_edge_substrings: tuple[str, ...] = ("AcceptedAnswerId",),
) -> tuple[list[str], list[str]]:
    """Load a RelGNN checkpoint, ignoring obsolete graph edge types when needed."""
    state_dict = torch.load(checkpoint_path, weights_only=False)
    if drop_edge_substrings:
        state_dict = filter_state_dict(state_dict, drop_substrings=drop_edge_substrings)

    incompatible = model.load_state_dict(state_dict, strict=False)
    return list(incompatible.missing_keys), list(incompatible.unexpected_keys)
