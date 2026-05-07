#!/usr/bin/env python3
"""Evaluate baseline or fine-tuned transformer on test.csv or hard.csv.

Usage:
    python evaluate.py --model baseline
    python evaluate.py --model transformer --latency
    python evaluate.py --model transformer --compare_baseline artifacts/baseline_metrics.json
"""
import argparse
import json
import numpy as np

from src.config import SEED, ID2LABEL, ARTIFACTS_DIR
from src.data import load_csv, clean_text, encode_labels
from src.metrics import compute_metrics_from_arrays
from src.plots import plot_confusion_matrix, plot_per_class_f1
from transformers import set_seed


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate a trained model")
    p.add_argument("--model", choices=["baseline", "transformer"], required=True)
    p.add_argument("--model_path", default=None)
    p.add_argument("--data", default="data/test.csv")
    p.add_argument("--latency", action="store_true", help="Run CPU latency benchmark")
    p.add_argument("--compare_baseline", default=None,
                   help="Path to baseline_metrics.json for side-by-side F1 plot")
    p.add_argument("--output_prefix", default=None)
    return p.parse_args()


def _predict_baseline(model_path, df):
    from src.baseline_model import load_baseline
    pipeline = load_baseline(model_path or "artifacts/baseline.pkl")
    return pipeline.predict(df["note"]), None


def _predict_transformer(model_path, df, run_latency):
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    from src.latency import benchmark_latency

    path = model_path or "artifacts/model"
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path)
    model.eval()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    texts = df["note"].tolist()
    all_preds = []

    with torch.no_grad():
        for i in range(0, len(texts), 32):
            batch = texts[i:i + 32]
            enc = tokenizer(batch, truncation=True, padding=True,
                            max_length=128, return_tensors="pt")
            enc = {k: v.to(device) for k, v in enc.items()}
            preds = model(**enc).logits.argmax(dim=-1).cpu().numpy()
            all_preds.extend(preds.tolist())

    latency_stats = None
    if run_latency:
        print("Benchmarking CPU latency (200 samples, batch=1) ...")
        latency_stats = benchmark_latency(
            model.to(torch.device("cpu")), tokenizer, texts
        )

    return np.array(all_preds), latency_stats


def main():
    args = parse_args()
    set_seed(SEED)

    df = load_csv(args.data)
    df["note"] = df["note"].map(clean_text)
    if "primary_label" in df.columns and "label" not in df.columns:
        df = df.rename(columns={"primary_label": "label"})
    df = encode_labels(df)
    y_true = df["label_id"].values

    prefix = args.output_prefix or args.model

    if args.model == "baseline":
        preds, latency_stats = _predict_baseline(args.model_path, df)
    else:
        preds, latency_stats = _predict_transformer(args.model_path, df, args.latency)

    metrics = compute_metrics_from_arrays(y_true, preds)
    if latency_stats:
        metrics["latency"] = latency_stats

    print(f"\nResults on {args.data}:")
    print(f"  Accuracy:    {metrics['accuracy']:.4f}")
    print(f"  Macro-F1:    {metrics['macro_f1']:.4f}")
    print(f"  Weighted-F1: {metrics['weighted_f1']:.4f}")
    if latency_stats:
        print(f"  Latency:     median={latency_stats['median_ms']:.1f}ms  "
              f"p95={latency_stats['p95_ms']:.1f}ms")
    print("\nPer-class F1:")
    for label, f1 in metrics["per_class_f1"].items():
        support = sum(1 for t in y_true if ID2LABEL[t] == label)
        print(f"  {label:4s}: {f1:.3f}  (n={support})")

    out_metrics = ARTIFACTS_DIR / f"{prefix}_metrics.json"
    with open(out_metrics, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nMetrics → {out_metrics}")

    cm_path = ARTIFACTS_DIR / f"{prefix}_confusion_matrix.png"
    plot_confusion_matrix(metrics["confusion_matrix"], output_path=cm_path)
    print(f"Confusion matrix → {cm_path}")

    if args.compare_baseline:
        with open(args.compare_baseline) as f:
            baseline_metrics = json.load(f)
        f1_path = ARTIFACTS_DIR / f"{prefix}_per_class_f1.png"
        plot_per_class_f1(metrics, baseline_metrics, output_path=f1_path)
        print(f"Per-class F1 comparison → {f1_path}")


if __name__ == "__main__":
    main()
