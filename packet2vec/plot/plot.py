"""ROC and precision/recall plots (port of plot/plot.py)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import auc, precision_recall_curve, roc_curve  # noqa: E402


def plot_roc(y_true, y_score, path, name: str = "") -> None:
    fpr, tpr, _ = roc_curve(y_true, y_score)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(fpr, tpr, color="darkorange", label=f"ROC curve (area = {auc(fpr, tpr):.3f})")
    ax.plot([0, 1], [0, 1], color="navy", linestyle="--")
    ax.set(xlim=(0, 1), ylim=(0, 1.05), xlabel="False Positive Rate", ylabel="True Positive Rate",
           title=f"{name} ROC")
    ax.legend(loc="lower right")
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def plot_pr(y_true, y_score, path, name: str = "") -> None:
    p, r, _ = precision_recall_curve(y_true, y_score)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(r, p, color="darkorange", label=f"Precision Recall curve (area = {auc(r, p):.3f})")
    ax.set(xlim=(0, 1), ylim=(0, 1.05), xlabel="Recall", ylabel="Precision", title=f"{name} Precision/Recall")
    ax.legend(loc="lower left")
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
