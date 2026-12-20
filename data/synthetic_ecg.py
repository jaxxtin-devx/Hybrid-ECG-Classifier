"""
Synthetic single-lead ECG beat generator.

This exists so the whole pipeline (CNN / CNN+RNN / CNN+Transformer,
training, Grad-CAM) is runnable and verifiable without needing to download
a real dataset (e.g. MIT-BIH from PhysioNet) into this environment.

To use REAL data instead: swap this module for a loader that reads
MIT-BIH / PTB-XL records (e.g. via the `wfdb` package) and produces the
same (N, 1, LENGTH) float array + (N,) int label array shape. Everything
downstream (models/, train.py, interpret.py) is dataset-agnostic.

Class balance is intentionally skewed (~78:22) to mirror real arrhythmia
datasets, where abnormal beats are the minority class — this is what
makes accuracy alone a misleading metric and motivates reporting
precision/recall/F1 per class.
"""

import numpy as np

LENGTH = 250  # samples per beat, ~0.7s at a 360Hz-like synthetic rate
CLASS_NAMES = ["normal", "arrhythmic"]


def _gaussian_bump(x, center, width, height):
    return height * np.exp(-0.5 * ((x - center) / width) ** 2)


def _normal_beat(x, rng):
    """P-QRS-T-like shape via three Gaussian bumps. Wider jitter than a
    "clean" toy dataset would use, so the two classes overlap somewhat —
    a task that's trivially separable teaches you nothing about which
    architecture handles ambiguity better."""
    p = _gaussian_bump(x, 60 + rng.normal(0, 5), rng.uniform(6, 10), 0.15)
    qrs_width = rng.uniform(4, 9)  # sometimes overlaps arrhythmic QRS width range
    qrs = _gaussian_bump(x, 125 + rng.normal(0, 6), qrs_width, rng.uniform(0.75, 1.1))
    t = _gaussian_bump(x, 180 + rng.normal(0, 6), rng.uniform(12, 18), rng.uniform(0.15, 0.35))
    return p + qrs + t


def _arrhythmic_beat(x, rng):
    """Distorted morphology: wider/shifted QRS, extra ectopic spike,
    missing or inverted T wave — loosely modeling premature ventricular
    contraction (PVC)-like beats. Deliberately made to sometimes resemble
    a normal beat (small/no spike, mild QRS shift) so the classes are not
    linearly separable in the raw signal."""
    qrs_center = 125 + rng.normal(0, 14)
    qrs = _gaussian_bump(x, qrs_center, rng.uniform(6, 15), rng.uniform(0.7, 1.3))
    has_spike = rng.random() < 0.6  # not every arrhythmic beat shows the tell-tale spike
    extra_spike = (
        _gaussian_bump(x, qrs_center + rng.uniform(12, 30), rng.uniform(3, 6), rng.uniform(0.15, 0.45))
        if has_spike else 0.0
    )
    t = _gaussian_bump(x, 180 + rng.normal(0, 7), rng.uniform(12, 18), rng.choice([-0.25, -0.1, 0.15]))
    return qrs + extra_spike + t


def _corrupt(signal, rng, noise_std=0.09, dropout_prob=0.25, dropout_frac=0.10):
    """Adds Gaussian noise, baseline wander, and occasionally zeroes out a
    short segment (simulating lead disconnection / motion artifact) —
    real biomedical signals are rarely clean, and handling this is a
    talking point in the README."""
    signal = signal + rng.normal(0, noise_std, size=signal.shape)
    wander = 0.05 * np.sin(np.linspace(0, rng.uniform(1, 3) * np.pi, len(signal)))
    signal = signal + wander
    if rng.random() < dropout_prob:
        drop_len = int(len(signal) * dropout_frac)
        start = rng.integers(0, len(signal) - drop_len)
        signal[start:start + drop_len] = 0.0
    return signal


def generate_dataset(n_samples: int = 4000, imbalance_ratio: float = 0.22, seed: int = 42):
    """Returns X: (n_samples, 1, LENGTH) float32, y: (n_samples,) int64."""
    rng = np.random.default_rng(seed)
    x_axis = np.arange(LENGTH)
    n_pos = int(n_samples * imbalance_ratio)
    n_neg = n_samples - n_pos

    signals, labels = [], []
    for _ in range(n_neg):
        s = _corrupt(_normal_beat(x_axis, rng), rng)
        signals.append(s)
        labels.append(0)
    for _ in range(n_pos):
        s = _corrupt(_arrhythmic_beat(x_axis, rng), rng)
        signals.append(s)
        labels.append(1)

    X = np.stack(signals).astype(np.float32)[:, None, :]  # (N, 1, LENGTH)
    y = np.array(labels, dtype=np.int64)

    perm = rng.permutation(len(y))
    return X[perm], y[perm]


if __name__ == "__main__":
    X, y = generate_dataset(20)
    print("X shape:", X.shape, "y shape:", y.shape, "positive rate:", y.mean())
