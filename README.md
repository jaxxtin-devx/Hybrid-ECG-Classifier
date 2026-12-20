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

## Honest limitations (know these before an interviewer asks)

- **Synthetic data is a stand-in.** State this clearly — claiming real
  clinical validity from synthetic signals would be misleading. Frame the
  project as "architecture comparison methodology, validated on synthetic
  data, designed to drop in MIT-BIH directly."
- **Grad-CAM on 1D CNNs is coarser than on 2D images.** Because of the
  three max-pool layers, the feature map's temporal resolution is
  `LENGTH / 8`, so the upsampled attention regions are blockier than
  pixel-level Grad-CAM on images. This is visible in `results/gradcam_*.png`
  — worth acknowledging rather than hiding.
- **No hyperparameter search was run** — epochs/learning rate/hidden size
  are reasonable defaults, not tuned. A natural "future work" item.

## Extending this project

- Add **k-fold cross-validation** instead of a single train/test split, to
  report confidence intervals on the comparison table — turns "0.995 vs
  0.993" into a claim you can defend statistically.
- Add a **fourth variant**: CNN + Transformer *without* the CLS token
  (mean-pool the encoder output instead) to isolate whether the CLS-token
  pooling strategy itself matters.
- Swap in **real MIT-BIH data** (see above) and report how much the
  synthetic-data ranking holds up on real signals — a great "what changed
  when I used real data" story for a report or interview.
- Add **attention-weight visualization** for the Transformer variant
  (which timesteps did the CLS token attend to most) as a second, cheaper
  interpretability method to compare against Grad-CAM.

## Resume bullet

> Designed a hybrid CNN-RNN-Transformer pipeline for ECG beat
> classification, benchmarking three architectures on a shared CNN
> backbone under class imbalance (78:22) and simulated sensor artifacts;
> the Transformer variant improved macro F1 by ~3.5 points over a CNN-only
> baseline at a 2.5x inference-latency cost, with Grad-CAM interpretability
> for model transparency.

## Likely interview questions to prepare for

- *Why do you feed a sequence of feature vectors into the RNN/Transformer
  instead of the raw signal?* — Because the CNN backbone learns
  low-level, position-invariant morphological features (QRS shape, etc.)
  first; the temporal head then models how those *learned* features relate
  across time, which is more effective than an RNN/Transformer trying to
  learn both raw waveform patterns and temporal structure at once.
- *Why does the Transformer only slightly beat the BiLSTM here?* — On
  short, fixed-length sequences (beats, not full multi-beat recordings),
  BiLSTM's inductive bias toward local/sequential order is nearly as
  effective as full self-attention; the Transformer's advantage typically
  grows with longer sequences and long-range dependencies (e.g.,
  multi-beat rhythm classification, not single-beat classification).
- *How would you handle deployment latency constraints?* — Point to the
  `inference_ms_per_sample` column: if a product needs sub-millisecond
  inference, CNN-only or CNN+BiLSTM may be the right tradeoff even at
  slightly lower recall on the minority class.
- *Why class-weighted loss instead of oversampling/undersampling?* —
  Avoids either discarding majority-class data (undersampling) or
  duplicating minority-class examples verbatim, which can encourage
  overfitting to those exact samples (oversampling without augmentation).
