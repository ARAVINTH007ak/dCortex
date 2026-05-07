import pandas as pd
import pytest
from src.config import LABELS
from src.data import clean_text, encode_labels
from src.baseline_model import build_baseline, train_baseline


def _toy_df(n=60):
    df = pd.DataFrame({
        "id": range(n),
        "note": [
            f"ops note about {LABELS[i % len(LABELS)].lower()} delay number {i}"
            for i in range(n)
        ],
        "label": [LABELS[i % len(LABELS)] for i in range(n)],
    })
    df["note"] = df["note"].map(clean_text)
    return encode_labels(df)


def test_baseline_pipeline_has_fit_predict():
    p = build_baseline()
    assert hasattr(p, "fit") and hasattr(p, "predict")


def test_baseline_trains_without_error():
    df = _toy_df(60)
    p = train_baseline(df)
    preds = p.predict(df["note"])
    assert len(preds) == 60


def test_baseline_predictions_valid_label_ids():
    df = _toy_df(60)
    p = train_baseline(df)
    preds = p.predict(df["note"])
    assert set(preds).issubset(set(range(len(LABELS))))


def test_baseline_save_load(tmp_path):
    from src.baseline_model import save_baseline, load_baseline
    df = _toy_df(60)
    p = train_baseline(df)
    path = tmp_path / "baseline.pkl"
    save_baseline(p, str(path))
    loaded = load_baseline(str(path))
    preds_orig = p.predict(df["note"])
    preds_loaded = loaded.predict(df["note"])
    assert list(preds_orig) == list(preds_loaded)
