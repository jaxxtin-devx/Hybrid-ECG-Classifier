"""
Grad-CAM for 1D signals: highlights which part of the ECG beat drove the
model's prediction. This is the piece that matters for biomedical/clinical
applications — a black-box "97% accurate" classifier is a hard sell to a
clinician; being able to show "the model focused on the QRS-adjacent
region for this arrhythmia call" is what makes the project defensible as
more than a benchmark exercise.

Works for any of the three architectures because they all expose
`feature_map(x)` — the pre-pool convolutional activations — via the same
interface (see models/architectures.py).

Run: python interpret.py            (uses a saved cnn_only checkpoint by default)
     python interpret.py --model cnn_transformer
"""

import argparse

import numpy as np
import torch
import torch.nn.functional as F

from data.synthetic_ecg import generate_dataset, CLASS_NAMES, LENGTH
from models.architectures import MODEL_REGISTRY


def grad_cam(model, x_single, target_class=None):
    """
    x_single: (1, 1, LENGTH) tensor, single example.
    Returns: importance curve of length LENGTH (upsampled from the
    conv feature map's temporal resolution), normalized to [0, 1].
    """
    model.eval()
    x_single = x_single.clone().requires_grad_(False)

    activations = {}

    def fwd_hook(module, inp, out):
        activations["value"] = out

    def bwd_hook(module, grad_in, grad_out):
        activations["grad"] = grad_out[0]

    # last conv layer in the backbone (before pooling) — standard Grad-CAM target
    last_conv = [m for m in model.backbone.net if isinstance(m, torch.nn.Conv1d)][-1]
    h1 = last_conv.register_forward_hook(fwd_hook)
    h2 = last_conv.register_full_backward_hook(bwd_hook)

    logits = model(x_single)
    if target_class is None:
        target_class = logits.argmax(dim=1).item()
    score = logits[0, target_class]

    model.zero_grad()
    score.backward()

    h1.remove()
    h2.remove()

    acts = activations["value"][0]     # (C, L')
    grads = activations["grad"][0]     # (C, L')
    weights = grads.mean(dim=1)        # (C,) global-average-pooled gradient per channel

    cam = F.relu((weights[:, None] * acts).sum(dim=0))  # (L',)
    cam = cam / (cam.max() + 1e-8)

    cam_upsampled = F.interpolate(
        cam[None, None, :], size=LENGTH, mode="linear", align_corners=False
    )[0, 0]

    return cam_upsampled.detach().numpy(), target_class, logits.softmax(dim=1)[0].detach().numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="cnn_only", choices=list(MODEL_REGISTRY.keys()))
    parser.add_argument("--n_examples", type=int, default=3)
    args = parser.parse_args()

    model = MODEL_REGISTRY[args.model](num_classes=2)
    state = torch.load(f"results/{args.model}.pt", map_location="cpu")
    model.load_state_dict(state)

    X, y = generate_dataset(n_samples=200, imbalance_ratio=0.3, seed=123)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # pick a mix of arrhythmic examples so the visualization is informative
    arrhythmic_idx = np.where(y == 1)[0][: args.n_examples]

    fig, axes = plt.subplots(len(arrhythmic_idx), 1, figsize=(8, 3 * len(arrhythmic_idx)))
    if len(arrhythmic_idx) == 1:
        axes = [axes]

    for ax, idx in zip(axes, arrhythmic_idx):
        x_single = torch.from_numpy(X[idx][None, ...])
        cam, pred_class, probs = grad_cam(model, x_single, target_class=int(y[idx]))

        signal = X[idx, 0]
        ax.plot(signal, color="black", linewidth=1, label="ECG signal")
        ax.fill_between(np.arange(LENGTH), signal.min(), signal.max(), where=cam > 0.5,
                         color="red", alpha=0.25, label="Grad-CAM focus (>0.5)")
        ax.set_title(
            f"True: {CLASS_NAMES[y[idx]]} | Pred: {CLASS_NAMES[pred_class]} "
            f"(p={probs[pred_class]:.2f}) — model: {args.model}"
        )
        ax.legend(loc="upper right", fontsize=8)

    fig.tight_layout()
    out_path = f"results/gradcam_{args.model}.png"
    fig.savefig(out_path, dpi=150)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
