"""Utility functions for AVFF baseline."""
import yaml
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_auc_score, average_precision_score


def load_yaml(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def compute_metrics(labels: np.ndarray, scores: np.ndarray) -> dict:
    """Compute AUC, AP, ACC."""
    preds = (scores >= 0.5).astype(int)
    return {
        "auc": roc_auc_score(labels, scores),
        "ap": average_precision_score(labels, scores),
        "acc": float((preds == labels).mean()),
    }


def plot_curves(train_losses, val_metrics, save_path: str):
    """Plot training loss and validation AUC."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(train_losses, color="steelblue")
    ax1.set(title="Training Loss", xlabel="Epoch", ylabel="Loss")
    ax1.grid(True, alpha=0.3)

    epochs = sorted(val_metrics.keys())
    aucs = [val_metrics[e]["auc"] for e in epochs]
    ax2.plot(epochs, aucs, color="darkorange", marker="o")
    ax2.set(title="Validation AUC", xlabel="Epoch", ylabel="AUC")
    ax2.grid(True, alpha=0.3)
    ax2.axhline(y=0.5, color="gray", linestyle="--", alpha=0.5)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
