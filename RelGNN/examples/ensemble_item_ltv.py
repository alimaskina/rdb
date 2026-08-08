#!/usr/bin/env python3
"""Ensemble test predictions from GloVe + TF-IDF scratch checkpoints."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from atomic_routes import get_atomic_routes
from checkpoint_utils import load_relgnn_checkpoint
from features import apply_extra_features, extra_features_cache_suffix
from relgnn_model import RelGNN_Model
from stype_loader import load_col_to_stype_dict
from text_embedder import get_materialize_cache_dir, get_text_embedder_cfg
from torch_geometric.loader import NeighborLoader
from torch_geometric.seed import seed_everything
from tqdm import tqdm
from utils import get_configs

from relbench.datasets import get_dataset
from relbench.modeling.graph import get_node_train_table_input, make_pkey_fkey_graph
from relbench.tasks import get_task

parser = argparse.ArgumentParser()
parser.add_argument("--dataset", type=str, default="rel-amazon")
parser.add_argument("--task", type=str, default="item-ltv")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--cache_dir", type=str, default=os.path.expanduser("~/.cache/relbench_examples"))
parser.add_argument("--out-json", type=Path, default=Path("train_rel-amazon_item-ltv_ensemble_glove_tfidf.json"))
parser.add_argument("--weights", type=str, default="0.5,0.5", help="glove,tfidf weights")
parser.add_argument(
    "--glove-train-json",
    type=Path,
    default=Path("train_rel-amazon_item-ltv_lr0005_cos50_glove_seed42.json"),
)
parser.add_argument(
    "--tfidf-train-json",
    type=Path,
    default=Path("train_rel-amazon_item-ltv_lr0005_cos50_tfidf_seed42.json"),
)
parser.add_argument("--extra-features", type=str, default=None)
args = parser.parse_args()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if torch.cuda.is_available():
    torch.set_num_threads(1)
seed_everything(args.seed)

w_glove, w_tfidf = (float(x) for x in args.weights.split(","))
dataset = get_dataset(args.dataset, download=True)
task = get_task(args.dataset, args.task, download=True)
_, loader_config = get_configs(args.dataset, args.task)

train_table = task.get_table("train")
clamp_min, clamp_max = np.percentile(train_table.df[task.target_col].to_numpy(), [2, 98])


def load_train_meta(train_json: Path) -> dict:
    if not train_json.is_file():
        raise FileNotFoundError(f"Missing train JSON: {train_json}")
    return json.loads(train_json.read_text())


extra_features = [x.strip() for x in args.extra_features.split(",") if x.strip()] if args.extra_features else []
col_to_stype_dict = load_col_to_stype_dict(args.dataset, dataset.get_db(), args.cache_dir)
db = dataset.get_db()
if extra_features:
    apply_extra_features(extra_features, db, col_to_stype_dict, args.cache_dir)
extra_suffix = extra_features_cache_suffix(extra_features)


@torch.no_grad()
def predict(embedder: str, ckpt_path: Path, member_model_config: dict) -> tuple[np.ndarray, np.ndarray]:
    cfg = get_text_embedder_cfg(embedder, db, col_to_stype_dict, device=device)
    mat_cache = f"{get_materialize_cache_dir(embedder)}{extra_suffix}"
    data, col_stats = make_pkey_fkey_graph(
        db,
        col_to_stype_dict=col_to_stype_dict,
        text_embedder_cfg=cfg,
        cache_dir=f"{args.cache_dir}/{args.dataset}/{mat_cache}",
    )
    loaders = {}
    for split in ["val", "test"]:
        table = task.get_table(split)
        tin = get_node_train_table_input(table=table, task=task)
        loaders[split] = NeighborLoader(
            data,
            num_neighbors=[int(loader_config["num_neighbors"] / 2**i) for i in range(loader_config["num_layers"])],
            time_attr="time",
            input_nodes=tin.nodes,
            input_time=tin.time,
            transform=tin.transform,
            subgraph_type=loader_config["subgraph_type"],
            batch_size=loader_config["batch_size"],
            temporal_strategy="uniform",
            shuffle=False,
            num_workers=0,
        )
    model = RelGNN_Model(
        data=data,
        col_stats_dict=col_stats,
        out_channels=1,
        norm="batch_norm",
        atomic_routes=get_atomic_routes(data.edge_types),
        **member_model_config,
    ).to(device)
    load_relgnn_checkpoint(model, str(ckpt_path))
    model.eval()
    out = {}
    for split, loader in loaders.items():
        preds = []
        for batch in tqdm(loader, desc=f"{embedder}/{split}"):
            batch = batch.to(device)
            pred = model(batch, task.entity_table).view(-1)
            pred = torch.clamp(pred, clamp_min, clamp_max)
            preds.append(pred.detach().cpu())
        out[split] = torch.cat(preds, dim=0).numpy()
    return out["val"], out["test"]


glove_meta = load_train_meta(args.glove_train_json)
tfidf_meta = load_train_meta(args.tfidf_train_json)
glove_ckpt = Path(glove_meta["checkpoint"])
tfidf_ckpt = Path(tfidf_meta["checkpoint"])
print(f"Ensemble weights: glove={w_glove} tfidf={w_tfidf}", flush=True)
print(f"glove ckpt={glove_ckpt}", flush=True)
print(f"tfidf ckpt={tfidf_ckpt}", flush=True)

val_g, test_g = predict("glove", glove_ckpt, glove_meta["model_config"])
val_t, test_t = predict("tfidf", tfidf_ckpt, tfidf_meta["model_config"])

val_pred = w_glove * val_g + w_tfidf * val_t
test_pred = w_glove * test_g + w_tfidf * test_t
val_m = task.evaluate(val_pred, task.get_table("val"))["mae"]
test_m = task.evaluate(test_pred)["mae"]
print(f"GloVe alone:  val={task.evaluate(val_g, task.get_table('val'))['mae']:.4f} test={task.evaluate(test_g)['mae']:.4f}")
print(f"TF-IDF alone: val={task.evaluate(val_t, task.get_table('val'))['mae']:.4f} test={task.evaluate(test_t)['mae']:.4f}")
print(f"Ensemble:     val={val_m:.4f} test={test_m:.4f}")

result = {
    "dataset": args.dataset,
    "task": args.task,
    "method": "ensemble_glove_tfidf",
    "weights": {"glove": w_glove, "tfidf": w_tfidf},
    "checkpoints": {"glove": str(glove_ckpt), "tfidf": str(tfidf_ckpt)},
    "glove_test": float(task.evaluate(test_g)["mae"]),
    "tfidf_test": float(task.evaluate(test_t)["mae"]),
    "val_metric": float(val_m),
    "test_metric": float(test_m),
}
args.out_json.write_text(json.dumps(result, indent=2))
print(f"Wrote {args.out_json}")
