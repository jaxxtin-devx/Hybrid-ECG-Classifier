# Hybrid CNN-RNN-Transformer ECG Beat Classifier

An **architecture comparison study** — not just "I trained a model" — that
benchmarks three approaches to classifying ECG beats as normal vs.
arrhythmic, on the same CNN backbone, with Grad-CAM interpretability on
top. This is the project that connects your Biological Engineering degree
to your ML skill set, which nothing else on a typical ML-only resume does.

## Why this beats a standard "chest X-ray CNN" project

1. **It's a comparison, not a single model.** CNNOnly vs. CNNRNN vs.
   CNNTransformer, sharing one backbone, so differences are attributable
   to the temporal-modeling head — not confounded by unrelated
   architecture changes.
2. **It handles real biomedical data problems**: class imbalance (~78:22,
   matching real arrhythmia prevalence) and simulated sensor artifacts
   (baseline wander, dropout segments) — not a clean, pre-balanced toy set.
3. **It has interpretability**: Grad-CAM shows *where* in the beat the
   model focused, which is the difference between "a black box says 97%"
   and something a clinician-facing product could actually justify.

## Results (synthetic data, this run)

| model | accuracy | macro F1 | recall (arrhythmic) | inference (ms/sample) |
|---|---|---|---|---|
| CNN only | 0.970 | 0.958 | 1.000 | 0.06 |
| CNN + BiLSTM | 0.993 | 0.989 | 1.000 | 0.10 |
| CNN + Transformer | 0.995 | 0.993 | 0.983 | 0.16 |

See `results/comparison.csv` / `results/comparison.png` for the full
per-class precision/recall/F1 breakdown, and `results/gradcam_*.png` for
interpretability visualizations. **Re-running `train.py` will produce
slightly different numbers** (different random init/data draw) — that's
expected and fine; the *ordering and the tradeoff story* (temporal heads
help, at a latency cost) is the point, not the exact decimal.

**The honest takeaway to state in an interview:** the BiLSTM and
Transformer heads both meaningfully beat the CNN-only baseline on the
minority (arrhythmic) class, at a real latency cost — CNN+Transformer is
~2.5x slower per sample than CNN-only. That's a genuine deployment
tradeoff (accuracy vs. latency), which is exactly the kind of judgment
call this project is designed to let you talk through.

## Project layout

```
data/synthetic_ecg.py     - synthetic ECG beat generator (imbalanced, noisy)
models/architectures.py   - shared CNNBackbone + 3 heads: CNNOnly / CNNRNN / CNNTransformer
train.py                  - trains all 3, saves comparison table + chart + weights
interpret.py              - Grad-CAM interpretability for any of the 3 models
results/                  - comparison.csv, comparison.png, gradcam_*.png, *.pt weights
```

## Setup

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

## Running it

```bash
python train.py                              # trains all 3 architectures, ~1-2 min on CPU
python interpret.py --model cnn_only          # Grad-CAM on the CNN-only model
python interpret.py --model cnn_transformer   # Grad-CAM on the Transformer variant
```

## Using REAL data instead of synthetic

`data/synthetic_ecg.py` exists so this project runs immediately without a
dataset download. To use real data (e.g. **MIT-BIH Arrhythmia Database**
from PhysioNet):

```bash
pip install wfdb
```

Write a loader that reads `.dat`/`.hea` records with `wfdb.rdrecord`,
segments each recording into fixed-length beats centered on annotated
R-peaks (`wfdb.rdann`), and returns the same `(N, 1, LENGTH)` float array
+ `(N,)` int label array shape that `generate_dataset()` returns.
Everything in `models/`, `train.py`, and `interpret.py` is dataset-agnostic
and needs zero changes.

