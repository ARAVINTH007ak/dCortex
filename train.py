#!/usr/bin/env python3
"""Fine-tune DeBERTa-v3-small for flight ops note classification.

Usage:
    python train.py
    python train.py --epochs 3 --lr 2e-5 --batch_size 16
"""
import argparse
from pathlib import Path
from transformers import set_seed

from src.config import SEED, MODEL_NAME, MAX_LEN, LABELS, ARTIFACTS_DIR
from src.data import load_csv, clean_text, encode_labels, make_splits, remove_test_overlap
from src.transformer_model import build_model, tokenize_dataset
from src.trainer import train_model
from src.plots import plot_training_curves


def parse_args():
    p = argparse.ArgumentParser(description="Fine-tune DeBERTa on ops notes")
    p.add_argument("--train_data", default="data/train.csv")
    p.add_argument("--model_name", default=MODEL_NAME)
    p.add_argument("--output_dir", default="artifacts/model")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--max_len", type=int, default=MAX_LEN)
    p.add_argument("--val_frac", type=float, default=0.1)
    return p.parse_args()


def main():
    args = parse_args()
    set_seed(SEED)

    print(f"Loading data from {args.train_data} ...")
    df = load_csv(args.train_data)
    df["note"] = df["note"].map(clean_text)
    df = encode_labels(df)

    df = remove_test_overlap(df, "data/test.csv")
    train_df, val_df = make_splits(df, val_frac=args.val_frac)
    print(f"Train: {len(train_df)}  Val: {len(val_df)}")

    print(f"Building model: {args.model_name}")
    tokenizer, model = build_model(args.model_name, num_labels=len(LABELS))

    train_ds = tokenize_dataset(train_df, tokenizer, args.max_len)
    val_ds   = tokenize_dataset(val_df, tokenizer, args.max_len)

    print("Training ...")
    trainer, log_path = train_model(
        model, tokenizer,
        train_ds, val_ds,
        train_df,
        output_dir=args.output_dir,
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
    )

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(out))
    tokenizer.save_pretrained(str(out))
    print(f"Model saved → {out}")

    curves_path = plot_training_curves(log_path)
    print(f"Training curves → {curves_path}")


if __name__ == "__main__":
    main()
