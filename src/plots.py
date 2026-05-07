import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from .config import LABELS, ARTIFACTS_DIR


def plot_training_curves(log_path, output_path=None):
    with open(log_path) as f:
        history = json.load(f)

    if output_path is None:
        output_path = ARTIFACTS_DIR / "training_curves.png"

    train_entries = [e for e in history if "loss" in e and "eval_loss" not in e]
    eval_entries  = [e for e in history if "eval_loss" in e]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    if train_entries:
        axes[0].plot([e["epoch"] for e in train_entries],
                     [e["loss"] for e in train_entries],
                     label="Train Loss", marker="o")
    if eval_entries:
        axes[0].plot([e["epoch"] for e in eval_entries],
                     [e["eval_loss"] for e in eval_entries],
                     label="Val Loss", marker="s")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Training & Validation Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    if eval_entries and "eval_macro_f1" in eval_entries[0]:
        axes[1].plot([e["epoch"] for e in eval_entries],
                     [e["eval_macro_f1"] for e in eval_entries],
                     label="Val Macro-F1", marker="o", color="green")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Macro-F1")
        axes[1].set_title("Validation Macro-F1")
        axes[1].set_ylim(0, 1.0)
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    return str(output_path)


def plot_confusion_matrix(cm, output_path=None):
    if output_path is None:
        output_path = ARTIFACTS_DIR / "confusion_matrix.png"

    cm = np.array(cm)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = cm.astype(float) / np.where(row_sums == 0, 1, row_sums)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    sns.heatmap(cm, annot=True, fmt="d", xticklabels=LABELS, yticklabels=LABELS,
                cmap="Blues", ax=axes[0])
    axes[0].set_title("Confusion Matrix (counts)")
    axes[0].set_ylabel("True")
    axes[0].set_xlabel("Predicted")

    sns.heatmap(cm_norm, annot=True, fmt=".2f", xticklabels=LABELS, yticklabels=LABELS,
                cmap="Blues", ax=axes[1], vmin=0, vmax=1)
    axes[1].set_title("Confusion Matrix (normalized by row)")
    axes[1].set_ylabel("True")
    axes[1].set_xlabel("Predicted")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    return str(output_path)


def plot_per_class_f1(metrics_a, metrics_b=None, label_a="Transformer", label_b="Baseline", output_path=None):
    if output_path is None:
        output_path = ARTIFACTS_DIR / "per_class_f1.png"

    x = np.arange(len(LABELS))
    width = 0.35 if metrics_b else 0.6

    fig, ax = plt.subplots(figsize=(13, 5))
    f1_a = [metrics_a["per_class_f1"][l] for l in LABELS]

    offset = -width / 2 if metrics_b else 0
    ax.bar(x + offset, f1_a, width, label=label_a)

    if metrics_b:
        f1_b = [metrics_b["per_class_f1"][l] for l in LABELS]
        ax.bar(x + width / 2, f1_b, width, label=label_b, alpha=0.75)

    ax.set_xticks(x)
    ax.set_xticklabels(LABELS)
    ax.set_ylabel("F1 Score")
    ax.set_title(f"Per-Class F1: {label_a} vs {label_b}" if metrics_b else f"Per-Class F1: {label_a}")
    ax.set_ylim(0, 1.1)
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    return str(output_path)
