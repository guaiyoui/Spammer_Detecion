"""Run the compact v4 reference GraphSAGE + active-learning protocol.

This file is retained only for an exact baseline comparison.  The primary
release entry point is ``src/run_v8.py``.

The classifier always consumes native UserFeature.txt.  Amazon-CN uses its
original J01 graph; HE-Amazon uses a k-NN graph built from the included aligned
clean31 coordinates, which are discarded before model training.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from core import (EPS, build_artifact, degree_groups, edge_index, hash_array,
                  load_dataset, metric_record, minmax, outer_split,
                  proportional_sample, random_query, seed_everything,
                  write_json, xgb_probability)
from model import GraphSAGE

DATASETS = ("amazon_cn", "he_amazon")
DEFAULT_SEEDS = (10, 11, 12, 13, 14, 15)


@dataclass(frozen=True)
class Config:
    hidden: int = 256
    dropout: float = .3
    lr: float = 3e-3
    weight_decay: float = 1e-4
    focal_gamma: float = 2.0
    cn_epochs: int = 500
    he_epochs: int = 100
    graph_k: int = 10
    budget_fraction: float = .50
    cold_fraction: float = .10
    min_cold_start: int = 64
    query_batch_size: int = 20
    random_anchor_fraction: float = .15
    selector_initial_epochs: int = 30
    selector_update_epochs: int = 3
    selector_reference_batch: int = 20
    mc_dropout_passes: int = 6
    swa_decay: float = .999
    swa_start_fraction: float = .60
    lr_min: float = 1e-6
    lr_warmup: int = 10


def focal_loss(logits: torch.Tensor, target: torch.Tensor, selected: np.ndarray,
               gamma: float) -> torch.Tensor:
    nodes = torch.from_numpy(selected).to(logits.device)
    ce = F.cross_entropy(logits[nodes], target[nodes], reduction="none")
    return ((1.0 - torch.exp(-ce)).pow(gamma) * ce).mean()


def probability(model: GraphSAGE, x: torch.Tensor, graph: torch.Tensor) -> torch.Tensor:
    return torch.softmax(model(x, graph), dim=1)[:, 1]


class ParameterEMA:
    """Parameter EMA retained exactly from the validated v2B recipe."""
    def __init__(self, model: GraphSAGE, decay: float) -> None:
        self.model, self.decay, self.steps = model, decay, 0
        self.average = {name: value.detach().clone() for name, value in model.named_parameters()}

    def update(self) -> None:
        self.steps += 1
        decay = min(self.decay, (1.0 + self.steps) / (10.0 + self.steps))
        with torch.no_grad():
            for name, value in self.model.named_parameters():
                self.average[name] = decay * self.average[name] + (1.0 - decay) * value.detach()

    def apply(self) -> dict[str, torch.Tensor]:
        original = {}
        with torch.no_grad():
            for name, value in self.model.named_parameters():
                original[name] = value.detach().clone()
                value.copy_(self.average[name])
        return original

    def restore(self, original: dict[str, torch.Tensor]) -> None:
        with torch.no_grad():
            for name, value in self.model.named_parameters():
                value.copy_(original[name])


def cosine_lr(epoch: int, total: int, config: Config) -> float:
    if epoch < config.lr_warmup:
        return config.lr * (epoch + 1) / max(config.lr_warmup, 1)
    ratio = (epoch - config.lr_warmup) / max(total - config.lr_warmup, 1)
    return config.lr_min + .5 * (config.lr - config.lr_min) * (1.0 + np.cos(np.pi * ratio))


def make_model(x: torch.Tensor, config: Config) -> GraphSAGE:
    return GraphSAGE(x.shape[1], config.hidden, config.dropout).to(x.device)


def train_final(x: torch.Tensor, graph: torch.Tensor, labels: np.ndarray,
                selected: np.ndarray, seed: int, epochs: int, config: Config) -> tuple[np.ndarray, dict]:
    seed_everything(seed)
    model = make_model(x, config)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    target = torch.from_numpy(labels.astype(np.int64)).to(x.device)
    ema, start = ParameterEMA(model, config.swa_decay), int(config.swa_start_fraction * epochs)
    model.train()
    for epoch in range(epochs):
        optimizer.param_groups[0]["lr"] = cosine_lr(epoch, epochs, config)
        optimizer.zero_grad(set_to_none=True)
        loss = focal_loss(model(x, graph), target, selected, config.focal_gamma)
        loss.backward()
        optimizer.step()
        if epoch >= start:
            ema.update()
    model.eval()
    original = ema.apply()
    with torch.no_grad():
        score = probability(model, x, graph).cpu().numpy()
    ema.restore(original)
    return score, {"ema_steps": ema.steps}


class Selector:
    def __init__(self, x: torch.Tensor, graph: torch.Tensor, seed: int, config: Config) -> None:
        seed_everything(seed)
        self.x, self.graph, self.config = x, graph, config
        self.model = make_model(x, config)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=config.lr, weight_decay=config.weight_decay)

    def update(self, labels: np.ndarray, selected: np.ndarray, epochs: int) -> None:
        target = torch.from_numpy(labels.astype(np.int64)).to(self.x.device)
        self.model.train()
        for _ in range(epochs):
            self.optimizer.zero_grad(set_to_none=True)
            loss = focal_loss(self.model(self.x, self.graph), target, selected, self.config.focal_gamma)
            loss.backward()
            self.optimizer.step()

    def entropy(self) -> np.ndarray:
        samples = []
        self.model.train()
        with torch.no_grad():
            for _ in range(self.config.mc_dropout_passes):
                samples.append(probability(self.model, self.x, self.graph).cpu().numpy())
        mean = np.asarray(samples).mean(axis=0)
        return -(mean * np.log(mean + EPS) + (1.0 - mean) * np.log(1.0 - mean + EPS))

    def embedding(self) -> np.ndarray:
        self.model.eval()
        with torch.no_grad():
            self.model(self.x, self.graph)
            return F.normalize(self.model.node_embedding, dim=1).cpu().numpy()


def matched_updates(before: int, added: int, config: Config) -> int:
    return max(0, int(np.ceil((before + added) * config.selector_update_epochs / config.selector_reference_batch))
               - int(np.ceil(before * config.selector_update_epochs / config.selector_reference_batch)))


def active_query(x: torch.Tensor, graph: torch.Tensor, labels: np.ndarray, pool: np.ndarray,
                 seed: int, config: Config) -> tuple[np.ndarray, list[dict]]:
    rng = np.random.RandomState(seed + 2718)
    budget = int(np.floor(config.budget_fraction * len(pool)))
    cold = min(budget, max(config.min_cold_start, int(np.ceil(config.cold_fraction * budget))))
    groups = degree_groups(graph, len(labels))
    selected = proportional_sample(pool, groups, cold, rng)
    selector = Selector(x, graph, seed + 811, config)
    selector.update(labels, selected, config.selector_initial_epochs)
    history, acquired = [{"round": 0, "selected": int(len(selected)), "selected_sha256": hash_array(selected)}], 0
    while len(selected) < budget:
        candidates = np.setdiff1d(pool, selected, assume_unique=False)
        count = min(config.query_batch_size, budget - len(selected))
        anchors = proportional_sample(candidates, groups, int(np.floor(config.random_anchor_fraction * count)), rng)
        candidates = np.setdiff1d(candidates, anchors, assume_unique=False)
        entropy, needed = selector.entropy(), count - len(anchors)
        shortlist = candidates[np.argsort(-minmax(entropy[candidates]), kind="mergesort")[:min(len(candidates), max(100, 8 * needed))]]
        embedding = selector.embedding()
        nearest = (1.0 - embedding[shortlist] @ embedding[selected].T).min(axis=1)
        available, chosen = np.ones(len(shortlist), dtype=bool), []
        for _ in range(needed):
            utility = .75 * minmax(entropy[shortlist]) + .25 * minmax(nearest)
            utility[~available] = -np.inf
            pick = int(np.argmax(utility))
            chosen.append(int(shortlist[pick]))
            available[pick] = False
            nearest = np.minimum(nearest, 1.0 - embedding[shortlist] @ embedding[shortlist[pick]])
        new = np.asarray(sorted(np.concatenate((anchors, np.asarray(chosen, dtype=np.int64)))), dtype=np.int64)
        selected = np.asarray(sorted(np.concatenate((selected, new))), dtype=np.int64)
        updates = matched_updates(acquired, len(new), config)
        selector.update(labels, selected, updates)
        acquired += len(new)
        history.append({"round": len(history), "selected": int(len(selected)), "anchors": int(len(anchors)),
                        "guided": int(needed), "selector_update_epochs": updates,
                        "selected_sha256": hash_array(selected)})
    return selected, history


def save_record(path: Path, method: str, data_name: str, seed: int, split, labeled: np.ndarray,
                labels: np.ndarray, score: np.ndarray, config: Config, **extra: object) -> None:
    write_json(path, {"method": method, "dataset": data_name, "seed": seed, "pool_size": len(split.pool),
                      "test_size": len(split.test), "labeled_count": len(labeled),
                      "budget_fraction": config.budget_fraction, "selected_sha256": hash_array(labeled),
                      "selected_nodes": labeled.tolist(), "metrics": metric_record(labels[split.test], score[split.test]),
                      "protocol": {"threshold": .5, "label_messages": False, "mixup": False,
                                   "pseudo_labels": False, "probability_fusion": False}, **extra})


def run_one(data_root: Path, output: Path, data_name: str, seed: int,
            device: torch.device, config: Config) -> None:
    data = load_dataset(data_root, data_name)
    split = outer_split(data.y, seed)
    x_value, raw_graph, audit = build_artifact(data, split.pool, data_root, config.graph_k)
    x, graph = torch.from_numpy(x_value).to(device), edge_index(raw_graph, device)
    random = random_query(split.pool, seed, config.budget_fraction)
    active, history = active_query(x, graph, data.y, split.pool, seed, config)
    epochs = config.cn_epochs if data_name == "amazon_cn" else config.he_epochs
    for method, labeled in (("random_gnn", random), ("active_gnn", active)):
        score, diagnostics = train_final(x, graph, data.y, labeled, seed + 7001, epochs, config)
        save_record(output / "runs" / f"{data_name}_seed{seed}_{method}.json", method, data_name, seed,
                    split, labeled, data.y, score, config, graph_audit=audit,
                    active_history=history if method == "active_gnn" else None, training_diagnostics=diagnostics)
    for method, labeled in (("xgb_random_labels", random), ("xgb_active_same_labels", active)):
        score = xgb_probability(x_value, data.y, labeled, seed)
        save_record(output / "runs" / f"{data_name}_seed{seed}_{method}.json", method, data_name, seed,
                    split, labeled, data.y, score, config, graph_audit=audit)


def summary(output: Path, datasets: tuple[str, ...], args: argparse.Namespace, config: Config) -> dict:
    rows = [json.loads(path.read_text()) for path in sorted((output / "runs").glob("*.json"))]
    result = {"frozen_config": {"runner": vars(args), "model": asdict(config)}, "datasets": {}}
    for name in datasets:
        current = [row for row in rows if row["dataset"] == name]
        result["datasets"][name] = {}
        for method in ("active_gnn", "random_gnn", "xgb_random_labels", "xgb_active_same_labels"):
            values = np.asarray([row["metrics"]["f1"] for row in current if row["method"] == method])
            std = values.std(ddof=1) if len(values) > 1 else 0.0
            result["datasets"][name][method] = {"n": len(values), "f1_mean": float(values.mean()),
                                                 "f1_std": float(std), "stability": float(values.mean() - .5 * std)}
    write_json(output / "summary.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/v4"))
    parser.add_argument("--datasets", default=",".join(DATASETS))
    parser.add_argument("--seeds", default=",".join(map(str, DEFAULT_SEEDS)))
    parser.add_argument("--budget-fraction", type=float, default=.50)
    parser.add_argument("--cn-epochs", type=int, default=500)
    parser.add_argument("--he-epochs", type=int, default=100)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    datasets = tuple(value for value in args.datasets.split(",") if value)
    seeds = tuple(int(value) for value in args.seeds.split(",") if value)
    if not set(datasets).issubset(DATASETS) or not 0 < args.budget_fraction <= .5:
        raise ValueError("datasets must be amazon_cn/he_amazon and budget must be in (0, .5].")
    config = Config(cn_epochs=args.cn_epochs, he_epochs=args.he_epochs, budget_fraction=args.budget_fraction)
    (args.out_dir / "runs").mkdir(parents=True, exist_ok=True)
    for name in datasets:
        for seed in seeds:
            print(f"[v4] dataset={name} seed={seed}", flush=True)
            run_one(args.data_root, args.out_dir, name, seed, torch.device(args.device), config)
    args.datasets, args.seeds = datasets, seeds
    print(json.dumps(summary(args.out_dir, datasets, args, config), indent=2, default=str))


if __name__ == "__main__":
    main()
