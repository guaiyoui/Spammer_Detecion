"""Run the compact v8 GraphSAGE + community pretraining protocol.

The classifier consumes only native ``UserFeature.txt``.  Communities are
derived from the final label-free message graph.  Before the unchanged v4
focal fine-tuning, boundary nodes contrast their ego-neighbourhood context
across two graph views.  HE clean31 coordinates remain graph-construction-only.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import networkx as nx
import numpy as np
import torch
import torch.nn.functional as F

from core import (build_artifact, edge_index, load_dataset, outer_split,
                  random_query, write_json)
from run_v4 import (DATASETS, DEFAULT_SEEDS, Config, ParameterEMA, active_query,
                    focal_loss, make_model, probability, save_record, seed_everything,
                    summary)


def community_hierarchy(graph, seed: int = 0, recursive_min_size: int = 32):
    """Reproduce the frozen weighted-Louvain macro/micro hierarchy without labels."""
    network = nx.from_scipy_sparse_array(graph.tocsr(), edge_attribute="weight")
    macro_groups = nx.community.louvain_communities(network, weight="weight", resolution=1.0, seed=seed)
    macro_groups = sorted(macro_groups, key=lambda members: min(members))
    macro = np.empty(graph.shape[0], dtype=np.int64)
    micro = np.empty(graph.shape[0], dtype=np.int64)
    offset, recursive = 0, 0
    for macro_id, members in enumerate(macro_groups):
        nodes = sorted(int(node) for node in members)
        macro[np.asarray(nodes, dtype=np.int64)] = macro_id
        subgraph = network.subgraph(nodes)
        if len(nodes) >= recursive_min_size and subgraph.number_of_edges() > 0:
            children = nx.community.louvain_communities(
                subgraph, weight="weight", resolution=1.0, seed=seed + 7919 + macro_id,
            )
            children = sorted(children, key=lambda child: min(child))
            recursive += 1
        else:
            children = [set(nodes)]
        for child in children:
            micro[np.asarray(sorted(child), dtype=np.int64)] = offset
            offset += 1
    sizes = np.bincount(micro)
    return macro, micro, {"method": "weighted_louvain_then_recursive_louvain",
                          "macro_count": int(macro.max() + 1), "micro_count": int(micro.max() + 1),
                          "recursive_blocks": int(recursive), "uses_labels": False,
                          "micro_singleton_count": int(np.sum(sizes == 1))}


def role_masks(edge, macro, micro, device):
    src, dst = edge.detach().cpu().numpy()
    degree = np.bincount(src, minlength=len(macro)).astype(np.float32)
    internal = np.bincount(src[macro[src] == macro[dst]], minlength=len(macro)).astype(np.float32)
    ratio = internal / np.maximum(degree, 1.0)
    micro_size = np.bincount(micro, minlength=int(micro.max()) + 1)
    core = (ratio >= .70) & (micro_size[micro] >= 3)
    boundary = (ratio <= .55) & (degree >= 2) & ~core
    return torch.from_numpy(core).to(device), torch.from_numpy(boundary).to(device), {
        "core_fraction": float(core.mean()), "boundary_fraction": float(boundary.mean()),
        "core_nodes": int(core.sum()), "boundary_nodes": int(boundary.sum()), "uses_labels": False,
    }


def drop_edges(edge, probability):
    if probability <= 0:
        return edge
    keep = torch.rand(edge.size(1), device=edge.device) >= probability
    return edge[:, keep]


def neighbour_mean(z, edge):
    src, dst = edge
    total = z.new_zeros(z.shape)
    total.index_add_(0, dst, z[src])
    count = z.new_zeros((z.size(0), 1))
    count.index_add_(0, dst, torch.ones((len(dst), 1), device=z.device, dtype=z.dtype))
    return total / count.clamp_min(1.0)


def sampled_nce(anchor, positive, bank, count, temperature, seed):
    if len(anchor) == 0 or len(bank) == 0:
        return anchor.new_zeros(())
    generator = torch.Generator(device=anchor.device)
    generator.manual_seed(int(seed))
    choices = torch.randint(len(bank), (len(anchor), count), generator=generator, device=anchor.device)
    normalized = F.normalize(anchor, dim=1)
    positive_logit = (normalized * F.normalize(positive, dim=1)).sum(dim=1, keepdim=True)
    negative_logit = torch.einsum("bd,bkd->bk", normalized, F.normalize(bank[choices], dim=2))
    logits = torch.cat((positive_logit, negative_logit), dim=1) / temperature
    return F.cross_entropy(logits, torch.zeros(len(anchor), dtype=torch.long, device=anchor.device))


def pretrain(model, x, edge, micro, boundary, args, seed, config):
    optimizer = torch.optim.Adam(model.parameters(), lr=args.pretrain_lr, weight_decay=config.weight_decay)
    model.train(); final = {}
    boundary_nodes = torch.where(boundary)[0]
    for epoch in range(args.pretrain_epochs):
        optimizer.zero_grad(set_to_none=True)
        view_a, view_b = drop_edges(edge, args.edge_drop), drop_edges(edge, args.edge_drop)
        xa = F.dropout(x, p=args.feature_drop, training=True)
        xb = F.dropout(x, p=args.feature_drop, training=True)
        model(xa, view_a); za = model.node_embedding
        model(xb, view_b); zb = model.node_embedding
        context = neighbour_mean(zb, view_b)
        bank = context[boundary_nodes]
        loss = sampled_nce(za[boundary_nodes], context[boundary_nodes], bank,
                           args.negative_count, args.temperature, seed + 2003 + epoch)
        loss.backward(); optimizer.step()
        final = {"boundary_contrast": float(loss.detach()), "boundary_anchors": int(len(boundary_nodes))}
    return {"pretrain_epochs": int(args.pretrain_epochs), **final}


def train_final(x, edge, labels, selected, micro, boundary, seed, epochs, config, args):
    seed_everything(seed)
    model = make_model(x, config)
    pre_diag = pretrain(model, x, edge, micro, boundary, args, seed + 991, config)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    target = torch.from_numpy(labels.astype(np.int64)).to(x.device)
    ema, start = ParameterEMA(model, config.swa_decay), int(config.swa_start_fraction * epochs)
    model.train()
    for epoch in range(epochs):
        optimizer.param_groups[0]["lr"] = config.lr_min + .5 * (config.lr - config.lr_min) * (1.0 + np.cos(np.pi * max(epoch - config.lr_warmup, 0) / max(epochs - config.lr_warmup, 1))) if epoch >= config.lr_warmup else config.lr * (epoch + 1) / max(config.lr_warmup, 1)
        optimizer.zero_grad(set_to_none=True)
        loss = focal_loss(model(x, edge), target, selected, config.focal_gamma)
        loss.backward(); optimizer.step()
        if epoch >= start:
            ema.update()
    model.eval(); original = ema.apply()
    with torch.no_grad():
        score = probability(model, x, edge).cpu().numpy()
    ema.restore(original)
    return score, {"ema_steps": ema.steps, **pre_diag}


def run_one(data_root, output, name, seed, device, config, args):
    data = load_dataset(data_root, name)
    split = outer_split(data.y, seed)
    x_value, graph, graph_audit = build_artifact(data, split.pool, data_root, config.graph_k)
    x, edge = torch.from_numpy(x_value).to(device), edge_index(graph, device)
    macro, micro, community_audit = community_hierarchy(graph)
    macro_core, boundary, role_audit = role_masks(edge, macro, micro, device)
    random = random_query(split.pool, seed, config.budget_fraction)
    active, history = active_query(x, edge, data.y, split.pool, seed, config)
    epochs = config.cn_epochs if name == "amazon_cn" else config.he_epochs
    audit = {"graph": graph_audit, "communities": community_audit, "roles": role_audit,
             "labels_in_graph": False, "label_message": False, "he_clean31_as_model_feature": False}
    for method, labeled in (("random_gnn", random), ("active_gnn", active)):
        score, diagnostics = train_final(x, edge, data.y, labeled, torch.from_numpy(micro).to(device), boundary,
                                         seed + 7001, epochs, config, args)
        save_record(output / "runs" / f"{name}_seed{seed}_{method}.json", method, name, seed, split, labeled,
                    data.y, score, config, graph_audit=audit,
                    active_history=history if method == "active_gnn" else None,
                    training_diagnostics=diagnostics,
                    protocol_v8={"pretext": "boundary-to-ego contrast", "uses_unqueried_labels": False})
    for method, labeled in (("xgb_random_labels", random), ("xgb_active_same_labels", active)):
        score = __import__("run_v4").xgb_probability(x_value, data.y, labeled, seed)
        save_record(output / "runs" / f"{name}_seed{seed}_{method}.json", method, name, seed, split, labeled,
                    data.y, score, config, graph_audit=audit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data")); parser.add_argument("--out-dir", type=Path, default=Path("outputs/v8"))
    parser.add_argument("--datasets", default=",".join(DATASETS)); parser.add_argument("--seeds", default=",".join(map(str, DEFAULT_SEEDS)))
    parser.add_argument("--budget-fraction", type=float, default=.50); parser.add_argument("--cn-epochs", type=int, default=500); parser.add_argument("--he-epochs", type=int, default=100)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--pretrain-epochs", type=int, default=50); parser.add_argument("--pretrain-lr", type=float, default=.001)
    parser.add_argument("--edge-drop", type=float, default=.20); parser.add_argument("--feature-drop", type=float, default=.15)
    parser.add_argument("--negative-count", type=int, default=32); parser.add_argument("--temperature", type=float, default=.20)
    args = parser.parse_args(); args.datasets = tuple(x for x in args.datasets.split(",") if x); args.seeds = tuple(int(x) for x in args.seeds.split(",") if x)
    if not set(args.datasets).issubset(DATASETS) or not 0 < args.budget_fraction <= .5:
        raise ValueError("datasets must be amazon_cn/he_amazon and budget must be in (0,.5].")
    config = Config(cn_epochs=args.cn_epochs, he_epochs=args.he_epochs, budget_fraction=args.budget_fraction)
    (args.out_dir / "runs").mkdir(parents=True, exist_ok=True); device = torch.device(args.device)
    for name in args.datasets:
        for seed in args.seeds:
            print(f"[v8] dataset={name} seed={seed} device={device}", flush=True)
            run_one(args.data_root, args.out_dir, name, seed, device, config, args)
    result = summary(args.out_dir, args.datasets, args, config)
    result["v8_method"] = {"encoder": "two-layer JK GraphSAGE", "pretext": "boundary-to-ego contrast across two label-free graph views", "pretrain_epochs": args.pretrain_epochs, "uses_unqueried_labels": False, "he_clean31_as_model_feature": False}
    write_json(args.out_dir / "summary.json", result)
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
