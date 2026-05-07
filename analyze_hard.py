#!/usr/bin/env python3
"""Predict on hard.csv and surface error patterns.

Usage:
    python analyze_hard.py
    python analyze_hard.py --model_path artifacts/model --hard_data data/hard.csv
"""
import argparse
import json
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from src.config import LABELS, ID2LABEL, ARTIFACTS_DIR
from src.data import load_csv, clean_text, encode_labels
from src.metrics import compute_metrics_from_arrays
from src.plots import plot_confusion_matrix


def parse_args():
    p = argparse.ArgumentParser(description="Hard-set robustness probe")
    p.add_argument("--model_path", default="artifacts/model")
    p.add_argument("--hard_data", default="data/hard.csv")
    return p.parse_args()


def softmax(x):
    e = np.exp(x - x.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def main():
    args = parse_args()

    df = load_csv(args.hard_data)
    df["note"] = df["note"].map(clean_text)
    df = df.rename(columns={"primary_label": "label"})
    df = encode_labels(df)

    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_path)
    model.eval()
    device = torch.device("cpu")
    model = model.to(device)

    texts = df["note"].tolist()
    all_logits = []

    with torch.no_grad():
        for i in range(0, len(texts), 16):
            batch = texts[i:i + 16]
            enc = tokenizer(batch, truncation=True, padding=True,
                            max_length=128, return_tensors="pt")
            logits = model(**enc).logits.numpy()
            all_logits.append(logits)

    logits = np.vstack(all_logits)
    probs  = softmax(logits)

    sorted_idx = np.argsort(probs, axis=1)[:, ::-1]
    top1_idx   = sorted_idx[:, 0]
    top2_idx   = sorted_idx[:, 1]
    top1_prob  = probs[np.arange(len(probs)), top1_idx]
    top2_prob  = probs[np.arange(len(probs)), top2_idx]

    df["pred_label"] = [ID2LABEL[i] for i in top1_idx]
    df["pred_id"]    = top1_idx
    df["top2_label"] = [ID2LABEL[i] for i in top2_idx]
    df["top1_prob"]  = top1_prob
    df["top2_prob"]  = top2_prob
    df["margin"]     = top1_prob - top2_prob
    df["correct"]    = df["pred_label"] == df["label"]

    y_true  = df["label_id"].values
    y_pred  = df["pred_id"].values
    metrics = compute_metrics_from_arrays(y_true, y_pred)

    print(f"\nHard set results:")
    print(f"  Accuracy:  {metrics['accuracy']:.4f}")
    print(f"  Macro-F1:  {metrics['macro_f1']:.4f}")
    print("\nPer-class F1:")
    for label, f1 in metrics["per_class_f1"].items():
        support = sum(1 for t in y_true if ID2LABEL[t] == label)
        print(f"  {label:4s}: {f1:.3f}  (n={support})")

    out_csv = ARTIFACTS_DIR / "hard_set_predictions.csv"
    df[["id", "note", "label", "pred_label", "top2_label",
        "top1_prob", "top2_prob", "margin", "correct"]].to_csv(out_csv, index=False)

    out_metrics = ARTIFACTS_DIR / "hard_metrics.json"
    with open(out_metrics, "w") as f:
        json.dump(metrics, f, indent=2)

    cm_path = ARTIFACTS_DIR / "hard_confusion_matrix.png"
    plot_confusion_matrix(metrics["confusion_matrix"], output_path=cm_path)

    print(f"\nPredictions CSV → {out_csv}")
    print(f"Metrics         → {out_metrics}")
    print(f"Confusion matrix → {cm_path}")

    print("\n--- Wrong predictions (sorted by margin) ---")
    wrong = df[~df["correct"]].sort_values("margin")
    for _, row in wrong.head(15).iterrows():
        print(f"  true={row['label']} pred={row['pred_label']} "
              f"({row['top1_prob']:.2f}) vs {row['top2_label']} ({row['top2_prob']:.2f})")
        print(f"    \"{row['note'][:90]}\"")

    print("\n--- Low confidence (margin < 0.3) ---")
    low = df[df["margin"] < 0.3].sort_values("margin")
    for _, row in low.head(10).iterrows():
        flag = "WRONG" if not row["correct"] else "ok"
        print(f"  [{flag}] true={row['label']} pred={row['pred_label']} "
              f"margin={row['margin']:.2f}")
        print(f"    \"{row['note'][:90]}\"")


if __name__ == "__main__":
    main()
