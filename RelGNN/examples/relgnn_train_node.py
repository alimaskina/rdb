#!/usr/bin/env python3
"""Train RelGNN on a node task with a chosen text embedder (glove / tfidf / zero).

For rel-amazon / item-ltv from scratch, use ``run_item_ltv_train.sh`` (lr=0.0005,
cosine, 50 ep). The argparse default lr=0.005 is too high for item-ltv (~55 MAE).
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict

import numpy as np
import torch

# PyTorch 2.6+ defaults weights_only=True; TensorFrame materialize caches need False.
_torch_load = torch.load


def _torch_load_compat(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _torch_load(*args, **kwargs)


torch.load = _torch_load_compat
from atomic_routes import get_atomic_routes
from checkpoint_utils import (
    best_checkpoint_name,
    load_training_checkpoint,
    resolve_training_checkpoint,
    save_training_checkpoint,
    training_checkpoint_name,
)
from features import apply_extra_features, extra_features_cache_suffix
from semantic_features import apply_semantic_features
from semantic_features_v2 import apply_semantic_v2_features
from semantic_task_features import (
    apply_honest_semantic_task_features,
    apply_mined_semantic_task_features,
    apply_semantic_task_features,
)

SEMANTIC_EXTRA_FEATURES = frozenset(
    {"semantic", "semantic_v2", "semantic_task", "semantic_task_mined", "semantic_task_honest"}
)
from relgnn_model import RelGNN_Model
from stype_loader import load_col_to_stype_dict
from text_embedder import (
    TEXT_EMBEDDER_CHOICES,
    get_materialize_cache_dir,
    get_text_embedder_cfg,
)
from torch.nn import BCEWithLogitsLoss, L1Loss
from torch_geometric.loader import NeighborLoader
from torch_geometric.seed import seed_everything
from tqdm import tqdm
from utils import get_configs

from relbench.base import Dataset, EntityTask, TaskType
from relbench.datasets import get_dataset
from relbench.modeling.graph import get_node_train_table_input, make_pkey_fkey_graph
from relbench.tasks import get_task

parser = argparse.ArgumentParser()
parser.add_argument("--dataset", type=str, default="rel-amazon")
parser.add_argument("--task", type=str, default="item-ltv")
parser.add_argument(
    "--text_embedder",
    type=str,
    default="glove",
    choices=TEXT_EMBEDDER_CHOICES,
)
parser.add_argument("--lr", type=float, default=0.005)
parser.add_argument("--weight-decay", type=float, default=0.0)
parser.add_argument("--grad-clip", type=float, default=0.0, help="max grad norm (0=disable)")
parser.add_argument(
    "--scheduler",
    type=str,
    default="none",
    choices=["none", "cosine"],
    help="LR scheduler after each epoch",
)
parser.add_argument("--epochs", type=int, default=10)
parser.add_argument(
    "--patience",
    type=int,
    default=0,
    help="early-stop if val metric does not improve for N epochs (0=disable)",
)
parser.add_argument(
    "--max_steps_per_epoch",
    type=int,
    default=2000,
    help="cap train steps per epoch; 0 = full loader",
)
parser.add_argument("--num_workers", type=int, default=0)
parser.add_argument(
    "--extra-features",
    type=str,
    default=None,
    help="Comma-separated engineered features: sentiment, text_stats, semantic, semantic_v2, semantic_task, semantic_task_mined, semantic_task_honest",
)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument(
    "--cache_dir",
    type=str,
    default=os.path.expanduser("~/.cache/relbench_examples"),
)
parser.add_argument("--checkpoint_dir", type=str, default="checkpoints_train")
parser.add_argument(
    "--resume",
    type=str,
    default=None,
    help="Resume training from checkpoint path or 'auto' (latest in checkpoint_dir)",
)
parser.add_argument(
    "--save-every-epoch",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="Save full training checkpoint after each epoch (for --resume)",
)
parser.add_argument("--tfidf_max_features", type=int, default=300)
parser.add_argument("--tfidf_fit_max_rows", type=int, default=500_000)
parser.add_argument("--stypes_file", type=str, default=None)
parser.add_argument("--out-json", type=Path, default=None)
parser.add_argument("--log-test-every", type=int, default=5, help="log test metric every N epochs (0=disable)")
parser.add_argument("--channels", type=int, default=None)
parser.add_argument("--num-heads", type=int, default=None)
parser.add_argument("--num-model-layers", type=int, default=None)
parser.add_argument("--batch-size", type=int, default=None)
parser.add_argument("--num-neighbors", type=int, default=None)
parser.add_argument("--num-layers", type=int, default=None, help="sampling depth (loader)")
parser.add_argument(
    "--subgraph-type",
    type=str,
    default=None,
    choices=["directional", "bidirectional"],
)
args = parser.parse_args()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if torch.cuda.is_available():
    torch.set_num_threads(1)
seed_everything(args.seed)

dataset: Dataset = get_dataset(args.dataset, download=True)
task: EntityTask = get_task(args.dataset, args.task, download=True)
model_config, loader_config = get_configs(args.dataset, args.task)
if args.channels is not None:
    model_config["channels"] = args.channels
if args.num_heads is not None:
    model_config["num_heads"] = args.num_heads
if args.num_model_layers is not None:
    model_config["num_model_layers"] = args.num_model_layers
if args.batch_size is not None:
    loader_config["batch_size"] = args.batch_size
if args.num_neighbors is not None:
    loader_config["num_neighbors"] = args.num_neighbors
if args.num_layers is not None:
    loader_config["num_layers"] = args.num_layers
if args.subgraph_type is not None:
    loader_config["subgraph_type"] = args.subgraph_type
print("=== RelGNN train config ===", flush=True)
print(f"dataset={args.dataset} task={args.task} embedder={args.text_embedder}", flush=True)
print(f"model_config={model_config}", flush=True)
print(f"loader_config={loader_config}", flush=True)
print(f"lr={args.lr} epochs={args.epochs} max_steps_per_epoch={args.max_steps_per_epoch}", flush=True)
print(
    f"wd={args.weight_decay} grad_clip={args.grad_clip} scheduler={args.scheduler} patience={args.patience}",
    flush=True,
)

for key, val in (
    ("channels", args.channels),
    ("num_heads", args.num_heads),
    ("num_model_layers", args.num_model_layers),
):
    if val is not None:
        model_config[key] = val
for key, val in (
    ("batch_size", args.batch_size),
    ("num_neighbors", args.num_neighbors),
    ("num_layers", args.num_layers),
    ("subgraph_type", args.subgraph_type),
):
    if val is not None:
        loader_config[key] = val

col_to_stype_dict = load_col_to_stype_dict(
    args.dataset,
    dataset.get_db(),
    args.cache_dir,
    stypes_file=args.stypes_file,
)

extra_features = (
    [x.strip() for x in args.extra_features.split(",") if x.strip()] if args.extra_features else []
)
db = dataset.get_db()
non_semantic_features = [x for x in extra_features if x not in SEMANTIC_EXTRA_FEATURES]
if non_semantic_features:
    print(f"extra_features={non_semantic_features}", flush=True)
    apply_extra_features(non_semantic_features, db, col_to_stype_dict, args.cache_dir)
extra_suffix = extra_features_cache_suffix(extra_features)

mat_cache = get_materialize_cache_dir(args.text_embedder)
if args.text_embedder == "tfidf" and args.tfidf_max_features != 300:
    mat_cache = f"{mat_cache}_f{args.tfidf_max_features}"
mat_cache = f"{mat_cache}{extra_suffix}"

text_embedder_cfg = get_text_embedder_cfg(
    args.text_embedder,
    db,
    col_to_stype_dict,
    device=device,
    max_features=args.tfidf_max_features,
    fit_max_rows=args.tfidf_fit_max_rows,
)
if "semantic" in extra_features:
    print("extra_features includes semantic (cosine projection on review_text)", flush=True)
    apply_semantic_features(
        db,
        col_to_stype_dict,
        args.cache_dir,
        args.text_embedder,
        text_embedder_cfg,
        tfidf_max_features=args.tfidf_max_features,
    )
if "semantic_v2" in extra_features:
    print(
        "extra_features includes semantic_v2 (regex + short-anchor cosine + product aggregates)",
        flush=True,
    )
    apply_semantic_v2_features(
        db,
        col_to_stype_dict,
        args.cache_dir,
        args.text_embedder,
        text_embedder_cfg,
        tfidf_max_features=args.tfidf_max_features,
    )
if "semantic_task_honest" in extra_features:
    print(f"extra_features includes semantic_task_honest for {args.dataset}/{args.task}", flush=True)
    apply_honest_semantic_task_features(
        db,
        col_to_stype_dict,
        args.cache_dir,
        args.dataset,
        args.task,
    )
elif "semantic_task_mined" in extra_features:
    print(f"extra_features includes semantic_task_mined for {args.dataset}/{args.task}", flush=True)
    apply_mined_semantic_task_features(
        db,
        col_to_stype_dict,
        args.cache_dir,
        args.dataset,
        args.task,
    )
elif "semantic_task" in extra_features:
    print(f"extra_features includes semantic_task for {args.dataset}/{args.task}", flush=True)
    apply_semantic_task_features(
        db,
        col_to_stype_dict,
        args.cache_dir,
        args.dataset,
        args.task,
    )
data, col_stats_dict = make_pkey_fkey_graph(
    db,
    col_to_stype_dict=col_to_stype_dict,
    text_embedder_cfg=text_embedder_cfg,
    cache_dir=f"{args.cache_dir}/{args.dataset}/{mat_cache}",
)

clamp_min, clamp_max = None, None
if task.task_type == TaskType.BINARY_CLASSIFICATION:
    out_channels = 1
    loss_fn = BCEWithLogitsLoss()
    tune_metric = "roc_auc"
    higher_is_better = True
elif task.task_type == TaskType.REGRESSION:
    out_channels = 1
    loss_fn = L1Loss()
    tune_metric = "mae"
    higher_is_better = False
    train_table = task.get_table("train")
    clamp_min, clamp_max = np.percentile(train_table.df[task.target_col].to_numpy(), [2, 98])
elif task.task_type == TaskType.MULTILABEL_CLASSIFICATION:
    out_channels = task.num_labels
    loss_fn = BCEWithLogitsLoss()
    tune_metric = "multilabel_auprc_macro"
    higher_is_better = True
else:
    raise ValueError(f"Unsupported task type: {task.task_type}")

print(
    f"Sanity: entity={task.entity_table} target={task.target_col} "
    f"train={len(task.get_table('train'))} val={len(task.get_table('val'))} "
    f"test={len(task.get_table('test'))} "
    f"clamp=[{clamp_min}, {clamp_max}] "
    f"steps/epoch={args.max_steps_per_epoch}",
    flush=True,
)

loader_dict: Dict[str, NeighborLoader] = {}
entity_table = task.entity_table
for split in ["train", "val", "test"]:
    table = task.get_table(split)
    table_input = get_node_train_table_input(table=table, task=task)
    entity_table = table_input.nodes[0]
    loader_dict[split] = NeighborLoader(
        data,
        num_neighbors=[int(loader_config["num_neighbors"] / 2**i) for i in range(loader_config["num_layers"])],
        time_attr="time",
        input_nodes=table_input.nodes,
        input_time=table_input.time,
        transform=table_input.transform,
        subgraph_type=loader_config["subgraph_type"],
        batch_size=loader_config["batch_size"],
        temporal_strategy="uniform",
        shuffle=split == "train",
        num_workers=args.num_workers,
        persistent_workers=args.num_workers > 0,
    )

print("=== sanity ===", flush=True)
for split in ["train", "val", "test"]:
    n = len(task.get_table(split))
    print(f"  {split}: {n} rows, entity_table={task.entity_table}", flush=True)
clamp_str = (
    f"[{clamp_min:.4g}, {clamp_max:.4g}]"
    if clamp_min is not None and clamp_max is not None
    else "[None, None]"
)
print(f"  target_col={task.target_col} clamp={clamp_str}", flush=True)
print(f"  train loader steps={len(loader_dict['train'])} batch={loader_config['batch_size']}", flush=True)
print(f"  num_neighbors per hop={[int(loader_config['num_neighbors'] / 2**i) for i in range(loader_config['num_layers'])]}", flush=True)

atomic_routes_list = get_atomic_routes(data.edge_types)
model = RelGNN_Model(
    data=data,
    col_stats_dict=col_stats_dict,
    out_channels=out_channels,
    norm="batch_norm",
    atomic_routes=atomic_routes_list,
    **model_config,
).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
scheduler = (
    torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    if args.scheduler == "cosine"
    else None
)

ckpt_dir = Path(args.checkpoint_dir)
ckpt_dir.mkdir(parents=True, exist_ok=True)
latest_ckpt_path = ckpt_dir / training_checkpoint_name(
    args.dataset, args.task, args.text_embedder, extra_suffix
)
best_ckpt_path = ckpt_dir / best_checkpoint_name(
    args.dataset, args.task, args.text_embedder, extra_suffix
)
resume_metadata = {
    "dataset": args.dataset,
    "task": args.task,
    "text_embedder": args.text_embedder,
    "extra_features": extra_features,
    "seed": args.seed,
    "model_config": model_config,
    "loader_config": loader_config,
    "clamp_min": float(clamp_min) if clamp_min is not None else None,
    "clamp_max": float(clamp_max) if clamp_max is not None else None,
    "model_config": model_config,
    "loader_config": loader_config,
}

start_epoch = 1
state_dict = None
best_val_metric = -math.inf if higher_is_better else math.inf
epochs_without_improve = 0
resume_path = resolve_training_checkpoint(
    ckpt_dir,
    args.dataset,
    args.task,
    args.text_embedder,
    extra_suffix,
    resume=args.resume,
)
if resume_path is not None:
    resumed = load_training_checkpoint(
        resume_path,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        expected_metadata=resume_metadata,
    )
    start_epoch = resumed["epoch"] + 1
    best_val_metric = resumed["best_val_metric"]
    state_dict = resumed["best_model_state_dict"]
    epochs_without_improve = resumed["epochs_without_improve"]
    print(
        f"Resumed from {resume_path} at epoch {start_epoch}/{args.epochs} "
        f"best_val_{tune_metric}={best_val_metric:.4f}",
        flush=True,
    )
elif args.resume is not None:
    print(f"No checkpoint to resume (looked for {latest_ckpt_path})", flush=True)

show_progress = sys.stderr.isatty()


def release_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def train_epoch() -> float:
    model.train()
    loss_accum = count_accum = 0.0
    steps = 0
    total_steps = min(len(loader_dict["train"]), args.max_steps_per_epoch or len(loader_dict["train"]))
    for batch in tqdm(loader_dict["train"], total=total_steps, desc="train", disable=not show_progress):
        batch = batch.to(device)
        optimizer.zero_grad()
        pred = model(batch, task.entity_table)
        pred = pred.view(-1) if pred.size(1) == 1 else pred
        loss = loss_fn(pred.float(), batch[entity_table].y.float())
        loss.backward()
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()
        loss_accum += loss.detach().item() * pred.size(0)
        count_accum += pred.size(0)
        steps += 1
        if args.max_steps_per_epoch and steps >= args.max_steps_per_epoch:
            break
    return loss_accum / max(count_accum, 1)


@torch.no_grad()
def predict(loader: NeighborLoader) -> np.ndarray:
    model.eval()
    pred_list = []
    for batch in tqdm(loader, desc="eval", disable=not show_progress):
        batch = batch.to(device)
        pred = model(batch, task.entity_table)
        if task.task_type == TaskType.REGRESSION:
            pred = torch.clamp(pred, clamp_min, clamp_max)
        if task.task_type in (TaskType.BINARY_CLASSIFICATION, TaskType.MULTILABEL_CLASSIFICATION):
            pred = torch.sigmoid(pred)
        pred = pred.view(-1) if pred.size(1) == 1 else pred
        pred_list.append(pred.detach().cpu())
    return torch.cat(pred_list, dim=0).numpy()


if start_epoch > args.epochs:
    print(f"Training already complete through epoch {start_epoch - 1}", flush=True)

for epoch in range(start_epoch, args.epochs + 1):
    train_loss = train_epoch()
    val_pred = predict(loader_dict["val"])
    val_metrics = task.evaluate(val_pred, task.get_table("val"))
    val_score = val_metrics[tune_metric]
    print(
        f"Epoch {epoch:02d}: train_loss={train_loss:.4f} val_{tune_metric}={val_score:.4f}",
        flush=True,
    )
    if args.log_test_every and epoch % args.log_test_every == 0:
        test_pred = predict(loader_dict["test"])
        test_score = task.evaluate(test_pred)[tune_metric]
        print(f"  test_{tune_metric}={float(test_score):.4f}", flush=True)

    improved = (higher_is_better and val_score >= best_val_metric) or (
        not higher_is_better and val_score <= best_val_metric
    )
    if improved:
        best_val_metric = val_score
        state_dict = copy.deepcopy(model.state_dict())
        epochs_without_improve = 0
    else:
        epochs_without_improve += 1
    if scheduler is not None:
        scheduler.step()
        print(f"  lr={scheduler.get_last_lr()[0]:.6g}", flush=True)
    if args.patience > 0 and epochs_without_improve >= args.patience:
        print(f"Early stop at epoch {epoch} (patience={args.patience})", flush=True)
        break

    if args.save_every_epoch and state_dict is not None:
        save_training_checkpoint(
            latest_ckpt_path,
            epoch=epoch,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            best_val_metric=best_val_metric,
            best_model_state_dict=state_dict,
            epochs_without_improve=epochs_without_improve,
            metadata=resume_metadata,
        )
        print(f"  saved checkpoint: {latest_ckpt_path}", flush=True)

    release_memory()

    if args.patience and epochs_without_improve >= args.patience:
        print(f"Early stop at epoch {epoch} (patience={args.patience})", flush=True)
        break

if state_dict is None:
    raise RuntimeError("No training checkpoint produced (0 epochs completed?)")
model.load_state_dict(state_dict)

val_pred = predict(loader_dict["val"])
val_metrics = task.evaluate(val_pred, task.get_table("val"))
test_pred = predict(loader_dict["test"])
test_metrics = task.evaluate(test_pred)
print(f"Best val: {val_metrics}", flush=True)
print(f"Test metric: {test_metrics[tune_metric]}", flush=True)

torch.save(state_dict, best_ckpt_path)
print(f"Saved best checkpoint: {best_ckpt_path}", flush=True)

result = {
    "timestamp": datetime.now().isoformat(),
    "dataset": args.dataset,
    "task": args.task,
    "text_embedder": args.text_embedder,
    "extra_features": extra_features,
    "tune_metric": tune_metric,
    "higher_is_better": higher_is_better,
    "epochs": args.epochs,
    "max_steps_per_epoch": args.max_steps_per_epoch,
    "lr": args.lr,
    "weight_decay": args.weight_decay,
    "grad_clip": args.grad_clip,
    "scheduler": args.scheduler,
    "patience": args.patience,
    "seed": args.seed,
    "model_config": model_config,
    "loader_config": loader_config,
    "clamp_min": float(clamp_min) if clamp_min is not None else None,
    "clamp_max": float(clamp_max) if clamp_max is not None else None,
    "val_metric": float(val_metrics[tune_metric]),
    "test_metric": float(test_metrics[tune_metric]),
    "checkpoint": str(best_ckpt_path),
    "latest_checkpoint": str(latest_ckpt_path),
    "resumed_from": str(resume_path) if resume_path is not None else None,
}
out_json = args.out_json or Path(
    f"train_{args.dataset}_{args.task}_{args.text_embedder}{extra_suffix}_seed{args.seed}.json"
)
out_json.write_text(json.dumps(result, indent=2))
print(f"Wrote {out_json}", flush=True)
