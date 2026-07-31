"""Data loading, label-free graph construction, metrics, and baselines."""
from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler, normalize

EPS = 1e-8
LABEL_BASE = {"amazon_cn": 1, "he_amazon": 0}


@dataclass(frozen=True)
class Data:
    name: str
    raw_x: np.ndarray
    y: np.ndarray
    j01: sp.csr_matrix

    @property
    def n(self) -> int:
        return len(self.y)


@dataclass(frozen=True)
class Split:
    pool: np.ndarray
    test: np.ndarray


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def hash_array(value: np.ndarray) -> str:
    digest = hashlib.sha256()
    digest.update(str(value.shape).encode())
    digest.update(str(value.dtype).encode())
    digest.update(np.ascontiguousarray(value).view(np.uint8))
    return digest.hexdigest()


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")


def load_dataset(data_root: Path, name: str) -> Data:
    """Load native features, observed binary labels, and the original J01 graph."""
    root = data_root / name
    raw_x = np.loadtxt(root / "UserFeature.txt", delimiter="\t").astype(np.float32)
    if raw_x.ndim == 1:
        raw_x = raw_x[:, None]
    y = np.full(len(raw_x), -1, dtype=np.int64)
    with (root / "UserLabel.txt").open(encoding="utf-8") as handle:
        next(handle)
        for line in handle:
            parts = line.split()
            if len(parts) >= 3:
                node, label = int(parts[1]) - LABEL_BASE[name], int(parts[2])
                if 0 <= node < len(y) and label in (0, 1):
                    y[node] = label
    rows, cols = [], []
    with (root / "J01Network.txt").open(encoding="utf-8") as handle:
        for line in handle:
            left, right = line.split()
            source, target = int(left) - 1, int(right) - 1
            if 0 <= source < len(y) and 0 <= target < len(y) and source != target:
                rows.append(source)
                cols.append(target)
    graph = sp.coo_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)),
                          shape=(len(y), len(y))).tocsr()
    graph = graph.maximum(graph.T).tocsr()
    graph.setdiag(0.0)
    graph.eliminate_zeros()
    return Data(name=name, raw_x=raw_x, y=y, j01=graph)


def outer_split(y: np.ndarray, seed: int) -> Split:
    """The frozen 80/20 stratified split over observed labels only."""
    valid = np.flatnonzero(y >= 0)
    rng = np.random.RandomState(seed)
    pool, test = [], []
    for label in (0, 1):
        nodes = valid[y[valid] == label].copy()
        rng.shuffle(nodes)
        cut = int(np.floor(.8 * len(nodes)))
        pool.extend(nodes[:cut])
        test.extend(nodes[cut:])
    return Split(np.asarray(sorted(pool), dtype=np.int64),
                 np.asarray(sorted(test), dtype=np.int64))


def native_knn_graph(coordinates: np.ndarray, k: int) -> sp.csr_matrix:
    """The self-tuned cosine k-NN graph used only for HE-Amazon."""
    coordinates = normalize(coordinates, norm="l2")
    width = min(k + 1, len(coordinates))
    distance, index = NearestNeighbors(n_neighbors=width, metric="cosine").fit(coordinates).kneighbors(coordinates)
    rows = np.repeat(np.arange(len(coordinates)), width - 1)
    cols = index[:, 1:].reshape(-1)
    local = np.maximum(distance[:, 1:].mean(axis=1), 1e-4)
    scale = local[rows] * local[cols]
    weights = np.exp(-(distance[:, 1:].reshape(-1) ** 2) / scale).astype(np.float32)
    graph = sp.csr_matrix((weights, (rows, cols)), shape=(len(coordinates), len(coordinates)))
    graph = graph.maximum(graph.T).tocsr()
    graph.setdiag(0.0)
    graph.eliminate_zeros()
    return graph


def build_artifact(data: Data, pool: np.ndarray, data_root: Path, graph_k: int) -> tuple[np.ndarray, sp.csr_matrix, dict]:
    """Standardize native input on the pool and build one graph without labels."""
    x = StandardScaler().fit(data.raw_x[pool]).transform(data.raw_x).astype(np.float32)
    if data.name == "amazon_cn":
        graph, source = data.j01, "original J01Network.txt"
        graph_only = None
    else:
        archive_path = data_root / "he_graph" / "he_amazon_clean.npz"
        with np.load(archive_path, allow_pickle=False) as archive:
            coordinates = np.column_stack((archive["BASE"], archive["IMG"])).astype(np.float32)
        if coordinates.shape[0] != data.n:
            raise ValueError("HE clean coordinates are not aligned with UserFeature rows.")
        coordinates = np.nan_to_num(coordinates, nan=0.0, posinf=0.0, neginf=0.0)
        coordinates = StandardScaler().fit(coordinates[pool]).transform(coordinates).astype(np.float32)
        graph, source = native_knn_graph(coordinates, graph_k), "aligned BASE(16)+IMG(15) clean coordinates"
        graph_only = {"path": str(archive_path), "keys": ["BASE", "IMG"], "shape": list(coordinates.shape)}
    coo = graph.tocoo()
    audit = {
        "node_features": {"source": "UserFeature.txt", "shape": list(data.raw_x.shape),
                          "sha256": hash_array(data.raw_x), "raw_input_only": True},
        "graph": {"source": source, "edges": int(graph.nnz // 2), "graph_k": graph_k if data.name == "he_amazon" else None,
                  "graph_only_coordinates": graph_only, "uses_labels": False},
        "edge_index_shape": [2, int(coo.nnz)],
    }
    return x, graph, audit


def edge_index(graph: sp.csr_matrix, device: torch.device) -> torch.Tensor:
    graph = graph.tocoo()
    return torch.from_numpy(np.vstack((graph.row, graph.col)).astype(np.int64)).to(device)


def degree_groups(edge_index_value: torch.Tensor, n: int, bins: int = 8) -> np.ndarray:
    degree = np.bincount(edge_index_value[0].detach().cpu().numpy(), minlength=n)
    order = np.argsort(degree, kind="mergesort")
    rank = np.empty(n, dtype=np.int64)
    rank[order] = np.arange(n, dtype=np.int64)
    return np.minimum((rank * bins) // max(n, 1), bins - 1).astype(np.int64)


def proportional_sample(candidates: np.ndarray, groups: np.ndarray, count: int,
                        rng: np.random.RandomState) -> np.ndarray:
    candidates = np.asarray(candidates, dtype=np.int64)
    count = min(int(count), len(candidates))
    if count <= 0:
        return np.empty(0, dtype=np.int64)
    buckets = {int(group): candidates[groups[candidates] == group]
               for group in np.unique(groups[candidates])}
    chosen: list[int] = []
    for group in sorted(buckets, key=lambda item: (-len(buckets[item]), item)):
        if len(chosen) == count:
            break
        chosen.append(int(buckets[group][rng.randint(len(buckets[group]))]))
    remaining = np.setdiff1d(candidates, np.asarray(chosen, dtype=np.int64), assume_unique=False)
    if len(chosen) < count:
        rng.shuffle(remaining)
        chosen.extend(remaining[:count - len(chosen)].tolist())
    return np.asarray(sorted(chosen), dtype=np.int64)


def random_query(pool: np.ndarray, seed: int, fraction: float) -> np.ndarray:
    rng = np.random.RandomState(seed + 2718)
    count = int(np.floor(fraction * len(pool)))
    return np.asarray(sorted(rng.choice(pool, size=count, replace=False)), dtype=np.int64)


def minmax(value: np.ndarray) -> np.ndarray:
    return (value - value.min()) / max(float(value.max() - value.min()), EPS)


def metric_record(y_true: np.ndarray, score: np.ndarray) -> dict:
    prediction = (score >= .5).astype(np.int64)
    return {"f1": float(f1_score(y_true, prediction, zero_division=0)),
            "precision": float(precision_score(y_true, prediction, zero_division=0)),
            "recall": float(recall_score(y_true, prediction, zero_division=0)), "threshold": .5}


def xgb_probability(x: np.ndarray, y: np.ndarray, labeled: np.ndarray, seed: int) -> np.ndarray:
    from xgboost import XGBClassifier
    model = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=.05, subsample=.85,
                          colsample_bytree=.8, objective="binary:logistic", eval_metric="logloss",
                          tree_method="hist", n_jobs=8, random_state=seed)
    model.fit(x[labeled], y[labeled])
    return model.predict_proba(x)[:, 1]
