"""
Trains CNNOnly, CNNRNN, and CNNTransformer on the same synthetic ECG data
split, then reports accuracy / precision / recall / F1 (per class, since
the dataset is imbalanced) and inference latency for each — this
comparison table is the core deliverable of the project.

Run: python train.py
Outputs: results/comparison.csv, results/comparison.png
"""

import time
import json

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_recall_fscore_support, accuracy_score

from data.synthetic_ecg import generate_dataset, CLASS_NAMES
from models.architectures import MODEL_REGISTRY

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 42
EPOCHS = 12
BATCH_SIZE = 64
LR = 1e-3


def set_seed(seed=SEED):
    torch.manual_seed(seed)
    np.random.seed(seed)


def make_loaders():
    X, y = generate_dataset(n_samples=4000, imbalance_ratio=0.22, seed=SEED)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED
    )
    train_ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
    test_ds = TensorDataset(torch.from_numpy(X_test), torch.from_numpy(y_test))

    # class-weighted sampling loss weight, since positives are the minority
    class_counts = np.bincount(y_train)
    class_weights = torch.tensor(len(y_train) / (len(class_counts) * class_counts), dtype=torch.float32)

    return (
        DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True),
        DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False),
        class_weights,
    )


def train_one_model(name, model_cls, train_loader, test_loader, class_weights):
    set_seed()
    model = model_cls(num_classes=2).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(DEVICE))

    model.train()
    for epoch in range(EPOCHS):
        total_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            opt.step()
            total_loss += loss.item() * xb.size(0)
        avg_loss = total_loss / len(train_loader.dataset)
        print(f"  [{name}] epoch {epoch + 1}/{EPOCHS}  loss={avg_loss:.4f}")

    # --- evaluation ---
    model.eval()
    all_preds, all_labels = [], []
    start = time.perf_counter()
    with torch.no_grad():
        for xb, yb in test_loader:
            xb = xb.to(DEVICE)
            logits = model(xb)
            preds = logits.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(yb.numpy())
    elapsed = time.perf_counter() - start
    per_sample_ms = (elapsed / len(all_labels)) * 1000

    acc = accuracy_score(all_labels, all_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average=None, labels=[0, 1], zero_division=0
    )
    macro_f1 = f1.mean()

    return model, {
        "model": name,
        "accuracy": round(acc, 4),
        "precision_normal": round(precision[0], 4),
        "recall_normal": round(recall[0], 4),
        "f1_normal": round(f1[0], 4),
        "precision_arrhythmic": round(precision[1], 4),
        "recall_arrhythmic": round(recall[1], 4),
        "f1_arrhythmic": round(f1[1], 4),
        "macro_f1": round(macro_f1, 4),
        "inference_ms_per_sample": round(per_sample_ms, 4),
    }


def main():
    train_loader, test_loader, class_weights = make_loaders()
    results = []
    trained_models = {}

    for name, cls in MODEL_REGISTRY.items():
        print(f"\nTraining {name} ...")
        model, metrics = train_one_model(name, cls, train_loader, test_loader, class_weights)
        results.append(metrics)
        trained_models[name] = model
        torch.save(model.state_dict(), f"results/{name}.pt")

    import os
    os.makedirs("results", exist_ok=True)

    import csv
    with open("results/comparison.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    print("\n=== COMPARISON TABLE ===")
    header = list(results[0].keys())
    print(" | ".join(header))
    for row in results:
        print(" | ".join(str(row[h]) for h in header))

    with open("results/comparison.json", "w") as f:
        json.dump(results, f, indent=2)

    plot_comparison(results)
    print("\nSaved: results/comparison.csv, results/comparison.json, results/comparison.png")
    print("Saved model weights: results/<model_name>.pt")


def plot_comparison(results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [r["model"] for r in results]
    metrics_to_plot = ["accuracy", "macro_f1", "recall_arrhythmic"]
    x = np.arange(len(names))
    width = 0.25

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for i, m in enumerate(metrics_to_plot):
        vals = [r[m] for r in results]
        ax.bar(x + i * width, vals, width, label=m)

    ax.set_xticks(x + width)
    ax.set_xticklabels(names)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Architecture comparison on synthetic ECG (minority class = arrhythmic)")
    ax.legend()
    fig.tight_layout()
    fig.savefig("results/comparison.png", dpi=150)


if __name__ == "__main__":
    import os
    os.makedirs("results", exist_ok=True)
    main()
