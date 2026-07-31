# Spammer Detection: Compact v4 Reproduction

This repository is the minimal reproducible release for the validated v4
GraphSAGE + active-learning experiments on Amazon-CN and HE-Amazon.

## What is included

- `data/`: the exact seven immutable files required at runtime.
- `src/core.py`: data loading, observed-label 80/20 split, label-free graph
  construction, standardisation, active-query utilities, metrics, and XGBoost.
- `src/model.py`: two-layer Jumping-Knowledge GraphSAGE.
- `src/run_v4.py`: the complete v4 training and active-learning protocol.
- `results/initial_results.json`: the six-seed 5%, 10%, and 50% initial results.

No exploratory encoders, label propagation, pseudo-labels, Mixup, gates,
community features, fusion, or unused graph variants are included.

## Protocol

- Evaluation: observed labels are split stratified 80/20 for every outer seed.
- Node input: both models receive only `UserFeature.txt`.
- Graph: Amazon-CN uses the original J01 graph. HE-Amazon uses one cosine k-NN
  graph derived from aligned `BASE(16)+IMG(15)` coordinates. These 31D values
  are graph-construction-only and never enter the GNN or XGBoost feature input.
- GNN: two-layer JK GraphSAGE, focal loss, cosine schedule, and parameter EMA.
- Active learning: 64-node degree-stratified cold start; then 20 nodes per
  round (3 degree-stratified anchors and 17 entropy-diverse nodes). The
  acquisition model is updated after each round; the final predictor is trained
  from scratch using all queried labels.
- Budget: a percentage of the 80% outer-training pool. The fixed test threshold
  is 0.5.

The current v4 result is graph-informed but does **not** explicitly feed a
community ID, community feature, community label aggregate, or label message to
the model. Any apparent community effect is only implicit through graph message
passing and representation diversity.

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
python src/run_v4.py --datasets amazon_cn,he_amazon --seeds 10 --budget-fraction 0.10 --out-dir outputs/smoke

python src/run_v4.py --datasets amazon_cn,he_amazon --seeds 10,11,12,13,14,15 --budget-fraction 0.05 --out-dir outputs/budget05
python src/run_v4.py --datasets amazon_cn,he_amazon --seeds 10,11,12,13,14,15 --budget-fraction 0.10 --out-dir outputs/budget10
python src/run_v4.py --datasets amazon_cn,he_amazon --seeds 10,11,12,13,14,15 --budget-fraction 0.50 --out-dir outputs/budget50
```

Each command writes `summary.json` and one JSON record per dataset/seed/method.
Because GPU scatter operations are not bitwise deterministic on every CUDA
stack, active selected-node hashes can diverge after many rounds, but aggregate
results should remain within the reported seed variation.

## Initial six-seed results

F1 is mean +/- sample standard deviation. GNN uses active labels; XGBoost uses
random labels at the same budget.

| Dataset | Budget | Active GNN | Random XGBoost |
|---|---:|---:|---:|
| Amazon-CN | 5% | 0.8896 +/- 0.0181 | 0.8237 +/- 0.0227 |
| Amazon-CN | 10% | 0.9193 +/- 0.0124 | 0.8648 +/- 0.0076 |
| Amazon-CN | 50% | 0.9320 +/- 0.0093 | 0.9057 +/- 0.0123 |
| HE-Amazon | 5% | 0.7525 +/- 0.0204 | 0.6153 +/- 0.0556 |
| HE-Amazon | 10% | 0.7932 +/- 0.0133 | 0.6720 +/- 0.0277 |
| HE-Amazon | 50% | 0.8153 +/- 0.0135 | 0.7556 +/- 0.0192 |

See `data/MANIFEST.sha256` for exact file hashes and `results/initial_results.json`
for machine-readable values and run settings.

## Data note

The supplied data are included solely to reproduce this research experiment.
Before redistribution or other use, verify that you have the necessary rights
for the original source data.
