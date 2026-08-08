#!/usr/bin/env python3
"""Train RelGNN on a link-prediction task with a chosen text embedder."""

from __future__ import annotations

import argparse
import copy
import gc
import json
import os
import sys
import warnings
from datetime import datetime
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F

_torch_load = torch.load


def _torch_load_compat(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _torch_load(*args, **kwargs)


torch.load = _torch_load_compat

from atomic_routes import get_atomic_routes
from relgnn_model import RelGNN_Model
from stype_loader import load_col_to_stype_dict
from text_embedder import (
    TEXT_EMBEDDER_CHOICES,
    get_materialize_cache_dir,
    get_text_embedder_cfg,
)
from torch_geometric.loader import NeighborLoader
from torch_geometric.seed import seed_everything
from torch_geometric.typing import NodeType
from tqdm import tqdm
from utils import get_configs

from relbench.base import Dataset, RecommendationTask, TaskType
from relbench.datasets import get_dataset
from relbench.modeling.graph import get_link_train_table_input, make_pkey_fkey_graph
from relbench.modeling.loader import SparseTensor
from relbench.tasks import get_task

parser = argparse.ArgumentParser()
parser.add_argument("--dataset", type=str, default="rel-avito")
parser.add_argument("--task", type=str, default="user-ad-visit")
parser.add_argument(
    "--text_embedder",
    type=str,
    default="glove",
    choices=TEXT_EMBEDDER_CHOICES,
)
parser.add_argument("--lr", type=float, default=0.001)
parser.add_argument("--weight-decay", type=float, default=0.0)
parser.add_argument(
    "--scheduler",
    type=str,
    default="none",
    choices=["none", "cosine"],
)
parser.add_argument("--patience", type=int, default=0)
parser.add_argument("--epochs", type=int, default=10)
parser.add_argument("--eval_epochs_interval", type=int, default=1)
parser.add_argument("--max_steps_per_epoch", type=int, default=2000)
parser.add_argument("--num_workers", type=int, default=0)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument(
    "--cache_dir",
    type=str,
    default=os.path.expanduser("~/.cache/relbench_examples"),
)
parser.add_argument("--checkpoint_dir", type=str, default="checkpoints_train")
parser.add_argument("--out-json", type=Path, default=None)
parser.add_argument("--channels", type=int, default=None)
parser.add_argument("--num-heads", type=int, default=None)
parser.add_argument("--num-model-layers", type=int, default=None)
parser.add_argument("--batch-size", type=int, default=None)
parser.add_argument("--num-neighbors", type=int, default=None)
parser.add_argument("--num-layers", type=int, default=None)
args = parser.parse_args()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if torch.cuda.is_available():
    torch.set_num_threads(1)
seed_everything(args.seed)

dataset: Dataset = get_dataset(args.dataset, download=True)
task: RecommendationTask = get_task(args.dataset, args.task, download=True)
assert task.task_type == TaskType.LINK_PREDICTION
tune_metric = "link_prediction_map"

model_config, loader_config = get_configs(args.dataset, args.task)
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
):
    if val is not None:
        loader_config[key] = val

print("=== RelGNN link train config ===", flush=True)
print(
    f"dataset={args.dataset} task={args.task} embedder={args.text_embedder}",
    flush=True,
)
print(f"model_config={model_config}", flush=True)
print(f"loader_config={loader_config}", flush=True)
print(f"lr={args.lr} epochs={args.epochs} scheduler={args.scheduler} patience={args.patience}", flush=True)

col_to_stype_dict = load_col_to_stype_dict(
    args.dataset,
    dataset.get_db(),
    args.cache_dir,
)
db = dataset.get_db()
mat_cache = get_materialize_cache_dir(args.text_embedder)
text_embedder_cfg = get_text_embedder_cfg(
    args.text_embedder,
    db,
    col_to_stype_dict,
    device=device,
)
data, col_stats_dict = make_pkey_fkey_graph(
    db,
    col_to_stype_dict=col_to_stype_dict,
    text_embedder_cfg=text_embedder_cfg,
    cache_dir=f"{args.cache_dir}/{args.dataset}/{mat_cache}",
)

num_neighbors = [
    int(loader_config.get("num_neighbors", 128) / 2**i)
    for i in range(loader_config.get("num_layers", 2))
]
loader_dict: Dict[str, NeighborLoader] = {}
dst_nodes_dict: Dict[str, Tuple[NodeType, torch.Tensor]] = {}
for split in ["train", "val", "test"]:
    table = task.get_table(split)
    table_input = get_link_train_table_input(table, task)
    dst_nodes_dict[split] = table_input.dst_nodes
    loader_dict[split] = NeighborLoader(
        data,
        num_neighbors=num_neighbors,
        time_attr="time",
        input_nodes=table_input.src_nodes,
        input_time=table_input.src_time,
        subgraph_type=loader_config.get("subgraph_type", "bidirectional"),
        batch_size=loader_config["batch_size"],
        temporal_strategy="last",
        shuffle=split == "train",
        num_workers=args.num_workers,
        persistent_workers=args.num_workers > 0,
    )

atomic_routes_list = get_atomic_routes(data.edge_types)
model = RelGNN_Model(
    data=data,
    col_stats_dict=col_stats_dict,
    out_channels=1,
    norm="batch_norm",
    atomic_routes=atomic_routes_list,
    id_awareness=True,
    **model_config,
).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
scheduler = (
    torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    if args.scheduler == "cosine"
    else None
)
train_sparse_tensor = SparseTensor(dst_nodes_dict["train"][1], device=device)

show_progress = sys.stderr.isatty()
state_dict = None
best_val_metric = 0.0
epochs_without_improve = 0


def release_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def train_epoch() -> float:
    model.train()
    loss_accum = count_accum = 0.0
    steps = 0
    total_steps = min(len(loader_dict["train"]), args.max_steps_per_epoch)
    for batch in tqdm(loader_dict["train"], total=total_steps, desc="train", disable=not show_progress):
        batch = batch.to(device)
        out = model.forward_dst_readout(
            batch, task.src_entity_table, task.dst_entity_table
        ).flatten()
        batch_size = batch[task.src_entity_table].batch_size
        input_id = batch[task.src_entity_table].input_id
        src_batch, dst_index = train_sparse_tensor[input_id]
        target = torch.isin(
            batch[task.dst_entity_table].batch
            + batch_size * batch[task.dst_entity_table].n_id,
            src_batch + batch_size * dst_index,
        ).float()
        optimizer.zero_grad()
        loss = F.binary_cross_entropy_with_logits(out, target)
        loss.backward()
        optimizer.step()
        loss_accum += float(loss) * out.numel()
        count_accum += out.numel()
        steps += 1
        if steps >= args.max_steps_per_epoch:
            break
    if count_accum == 0:
        warnings.warn(
            f"Did not sample a single '{task.dst_entity_table}' node in any mini-batch."
        )
    return loss_accum / max(count_accum, 1)


@torch.no_grad()
def predict(loader: NeighborLoader) -> np.ndarray:
    model.eval()
    pred_list = []
    for batch in tqdm(loader, desc="eval", disable=not show_progress):
        batch = batch.to(device)
        out = (
            model.forward_dst_readout(
                batch, task.src_entity_table, task.dst_entity_table
            )
            .detach()
            .flatten()
        )
        batch_size = batch[task.src_entity_table].batch_size
        scores = torch.zeros(batch_size, task.num_dst_nodes, device=out.device)
        scores[
            batch[task.dst_entity_table].batch, batch[task.dst_entity_table].n_id
        ] = torch.sigmoid(out)
        _, pred_mini = torch.topk(scores, k=task.eval_k, dim=1)
        pred_list.append(pred_mini.cpu())
    return torch.cat(pred_list, dim=0).numpy()


for epoch in range(1, args.epochs + 1):
    train_loss = train_epoch()
    if epoch % args.eval_epochs_interval == 0:
        val_pred = predict(loader_dict["val"])
        val_metrics = task.evaluate(val_pred, task.get_table("val"))
        val_score = val_metrics[tune_metric]
        print(
            f"Epoch {epoch:02d}: train_loss={train_loss:.4f} "
            f"val_{tune_metric}={val_score:.4f}",
            flush=True,
        )
        if val_score > best_val_metric:
            best_val_metric = val_score
            state_dict = copy.deepcopy(model.state_dict())
            epochs_without_improve = 0
        else:
            epochs_without_improve += 1
    if scheduler is not None:
        scheduler.step()
    if args.patience > 0 and epochs_without_improve >= args.patience:
        print(f"Early stop at epoch {epoch} (patience={args.patience})", flush=True)
        break
    release_memory()

if state_dict is None:
    raise RuntimeError("No training checkpoint produced")
model.load_state_dict(state_dict)

val_pred = predict(loader_dict["val"])
val_metrics = task.evaluate(val_pred, task.get_table("val"))
test_pred = predict(loader_dict["test"])
test_metrics = task.evaluate(test_pred)
print(f"Best val: {val_metrics}", flush=True)
print(f"Test metric: {test_metrics[tune_metric]}", flush=True)

ckpt_dir = Path(args.checkpoint_dir)
ckpt_dir.mkdir(parents=True, exist_ok=True)
best_ckpt_path = ckpt_dir / f"{args.dataset}_{args.task}_{args.text_embedder}.pth"
torch.save(state_dict, best_ckpt_path)

result = {
    "timestamp": datetime.now().isoformat(),
    "dataset": args.dataset,
    "task": args.task,
    "text_embedder": args.text_embedder,
    "tune_metric": tune_metric,
    "higher_is_better": True,
    "epochs": args.epochs,
    "max_steps_per_epoch": args.max_steps_per_epoch,
    "lr": args.lr,
    "weight_decay": args.weight_decay,
    "scheduler": args.scheduler,
    "patience": args.patience,
    "seed": args.seed,
    "model_config": model_config,
    "loader_config": loader_config,
    "val_metric": float(val_metrics[tune_metric]),
    "test_metric": float(test_metrics[tune_metric]),
    "checkpoint": str(best_ckpt_path),
}
out_json = args.out_json or Path(
    f"train_{args.dataset}_{args.task}_{args.text_embedder}_seed{args.seed}.json"
)
out_json.write_text(json.dumps(result, indent=2))
print(f"Wrote {out_json}", flush=True)
