# Spammer Detection: Compact v8 Reproduction

This repository is the minimal reproducible release for the v8
community-informed GraphSAGE + active-learning experiments on Amazon-CN and
HE-Amazon.

## What is included

- `data/`: the exact seven immutable files required at runtime.
- `src/core.py`: data loading, observed-label 80/20 split, label-free graph
  construction, standardisation, active-query utilities, metrics, and XGBoost.
- `src/model.py`: two-layer Jumping-Knowledge GraphSAGE.
- `src/run_v8.py`: the complete v8 training, community pretraining, and
  active-learning protocol.
- `src/run_v4.py`: the compact v4 baseline retained for exact comparison.
- `results/initial_results.json`: the six-seed reference curves and v8 50%
  development result.

No label propagation, pseudo-labels, Mixup, gates, probability fusion, or
community-label features are included. The v8 community signal is a
label-free pretraining target, not an additional prediction feature.

## Protocol

- Evaluation: observed labels are split stratified 80/20 for every outer seed.
- Node input: both models receive only `UserFeature.txt`.
- Graph: Amazon-CN uses the original J01 graph. HE-Amazon uses one cosine k-NN
  graph derived from aligned `BASE(16)+IMG(15)` coordinates. These 31D values
  are graph-construction-only and never enter the GNN or XGBoost feature input.
- Communities: weighted Louvain macro communities with one recursive
  micro-community partition, computed from the final message graph without
  labels.
- GNN: the same two-layer JK GraphSAGE, focal loss, cosine schedule, and
  parameter EMA as v4.
- Community pretraining: in two edge/feature-drop views, boundary nodes are
  contrasted against their own ego-neighbourhood context. This avoids forcing
  boundary nodes toward a single community mean. The pretraining reads no
  labels.
- Active learning: 64-node degree-stratified cold start; then 20 nodes per
  round (3 degree-stratified anchors and 17 entropy-diverse nodes). The
  acquisition model is updated after each round; the final predictor is trained
  from scratch using all queried labels.
- Budget: a percentage of the 80% outer-training pool. The fixed test threshold
  is 0.5.

The v8 result is community-informed through the boundary-to-ego pretraining
target. Community IDs, community label aggregates, neighbour labels, and
clean31 values are never prediction features. Active acquisition remains the
validated v4 entropy-diverse procedure.

## Environment

Tested with Python 3.10, PyTorch 2.5.1+cu121, PyG 2.7.0, CUDA 12.1 wheels, and
an NVIDIA GPU. Install PyTorch/PyG according to your CUDA platform, then:

```bash
pip install -r requirements.txt
```

For the tested CUDA wheel set:

```bash
pip install torch==2.5.1+cu121 --index-url https://download.pytorch.org/whl/cu121
pip install torch-geometric==2.7.0 pyg-lib==0.4.0+pt25cu121 torch-scatter==2.1.2+pt25cu121 torch-sparse==0.6.18+pt25cu121 -f https://data.pyg.org/whl/torch-2.5.1+cu121.html
pip install -r requirements.txt
```

## Reproduce

Run from the repository root. The command below reproduces one fast outer seed;
use the six reported seeds for the table.

```bash
python src/run_v8.py --datasets amazon_cn,he_amazon --seeds 10 --budget-fraction 0.10 --out-dir outputs/smoke

python src/run_v8.py --datasets amazon_cn,he_amazon --seeds 10,11,12,13,14,15 --budget-fraction 0.05 --out-dir outputs/budget05
python src/run_v8.py --datasets amazon_cn,he_amazon --seeds 10,11,12,13,14,15 --budget-fraction 0.10 --out-dir outputs/budget10
python src/run_v8.py --datasets amazon_cn,he_amazon --seeds 10,11,12,13,14,15 --budget-fraction 0.50 --out-dir outputs/budget50
```

Each command writes `summary.json` and one JSON record per dataset/seed/method.
Because GPU scatter operations are not bitwise deterministic on every CUDA
stack, active selected-node hashes can diverge after many rounds, but aggregate
results should remain within the reported seed variation.

## Reference results

F1 is mean +/- sample standard deviation. GNN uses active labels; XGBoost uses
random labels at the same budget. The first six rows are v4 reference curves;
the last two rows are the v8 frozen-label development evaluation.

| Method | Dataset | Budget | Active GNN | Random XGBoost |
|---|---|---:|---:|---:|
| v4 reference | Amazon-CN | 5% | 0.8896 +/- 0.0181 | 0.8237 +/- 0.0227 |
| v4 reference | Amazon-CN | 10% | 0.9193 +/- 0.0124 | 0.8648 +/- 0.0076 |
| v4 reference | Amazon-CN | 50% | 0.9320 +/- 0.0093 | 0.9057 +/- 0.0123 |
| v4 reference | HE-Amazon | 5% | 0.7525 +/- 0.0204 | 0.6153 +/- 0.0556 |
| v4 reference | HE-Amazon | 10% | 0.7932 +/- 0.0133 | 0.6720 +/- 0.0277 |
| v4 reference | HE-Amazon | 50% | 0.8153 +/- 0.0135 | 0.7556 +/- 0.0192 |
| v8 development | Amazon-CN | 50% | 0.9310 +/- 0.0096 | 0.9057 +/- 0.0123 |
| v8 development | HE-Amazon | 50% | 0.8207 +/- 0.0112 | 0.7556 +/- 0.0192 |

See `data/MANIFEST.sha256` for exact file hashes and `results/initial_results.json`
for machine-readable values and run settings.

## Data note

The supplied data are included solely to reproduce this research experiment.
Before redistribution or other use, verify that you have the necessary rights
for the original source data.
