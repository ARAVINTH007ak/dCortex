#!/usr/bin/env python3
"""Train and evaluate TF-IDF + Logistic Regression baseline.

Usage:
    python baseline.py
    python baseline.py --train_data data/train.csv --test_data data/test.csv
"""
import argparse
import json

from src.config import ARTIFACTS_DIR, ID2LABEL
from src.data import load_csv, clean_text, encode_labels, remove_test_overlap
from src.baseline_model import train_baseline, save_baseline
from src.metrics import compute_metrics_from_arrays
from src.plots import plot_confusion_matrix


def parse_args():
    p = argparse.ArgumentParser(description="TF-IDF + LR baseline")
    p.add_argument("--train_data", default="data/train.csv")
    p.add_argument("--test_data", default="data/test.csv")
    p.add_argument("--output", default="artifacts/baseline.pkl")
    return p.parse_args()


def main():
    args = parse_args()

    train_df = load_csv(args.train_data)
    train_df["note"] = train_df["note"].map(clean_text)
    train_df = encode_labels(train_df)

    test_df = load_csv(args.test_data)
    test_df["note"] = test_df["note"].map(clean_text)
    test_df = encode_labels(test_df)

    train_df = remove_test_overlap(train_df, args.test_data)
    print("Training TF-IDF + LR baseline ...")
    pipeline = train_baseline(train_df)
    save_baseline(pipeline, args.output)
    print(f"Saved → {args.output}")

    preds = pipeline.predict(test_df["note"])
    y_true = test_df["label_id"].values
    metrics = compute_metrics_from_arrays(y_true, preds)

    print(f"\nBaseline results on {args.test_data}:")
    print(f"  Accuracy:    {metrics['accuracy']:.4f}")
    print(f"  Macro-F1:    {metrics['macro_f1']:.4f}")
    print(f"  Weighted-F1: {metrics['weighted_f1']:.4f}")
    print("\nPer-class F1:")
    for label, f1 in metrics["per_class_f1"].items():
        support = sum(1 for t in y_true if ID2LABEL[t] == label)
        print(f"  {label:4s}: {f1:.3f}  (n={support})")

    out_metrics = ARTIFACTS_DIR / "baseline_metrics.json"
    with open(out_metrics, "w") as f:
        json.dump(metrics, f, indent=2)

    cm_path = ARTIFACTS_DIR / "baseline_confusion_matrix.png"
    plot_confusion_matrix(metrics["confusion_matrix"], output_path=cm_path)

    print(f"\nMetrics → {out_metrics}")
    print(f"Confusion matrix → {cm_path}")


if __name__ == "__main__":
    main()
