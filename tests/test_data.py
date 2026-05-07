import pandas as pd
import pytest
from src.config import LABELS, LABEL2ID
from src.data import clean_text, encode_labels, make_splits


def _make_df(n=100):
    return pd.DataFrame({
        "id": range(n),
        "note": [f"sample ops note {i}" for i in range(n)],
        "label": [LABELS[i % len(LABELS)] for i in range(n)],
    })


def test_clean_text_strips_whitespace():
    assert clean_text("  hello   world  ") == "hello world"


def test_clean_text_none_returns_empty():
    assert clean_text(None) == ""


def test_clean_text_non_string_returns_empty():
    assert clean_text(123) == ""


def test_clean_text_strips_label_prefix():
    assert clean_text("ATC: slot delay") == "slot delay"
    assert clean_text("Wx: fog at EWR") == "fog at EWR"
    assert clean_text("OD: company decision to hold") == "company decision to hold"


def test_clean_text_strips_inline_label_token():
    assert "ATC" not in clean_text("NK4492: ATC reroute for LAX")
    assert "wx" not in clean_text("convective wx at ATL").lower()


def test_clean_text_preserves_non_label_content():
    result = clean_text("captain timed out, replacement enroute")
    assert result == "captain timed out, replacement enroute"


def test_clean_text_terse_note():
    assert clean_text("Mech.") == "Mech."


def test_encode_labels_adds_column():
    df = encode_labels(_make_df(10))
    assert "label_id" in df.columns


def test_encode_labels_valid_range():
    df = encode_labels(_make_df(20))
    assert set(df["label_id"]).issubset(set(range(len(LABELS))))


def test_encode_labels_roundtrip():
    df = encode_labels(_make_df(20))
    id2label = {v: k for k, v in LABEL2ID.items()}
    assert all(id2label[row["label_id"]] == row["label"] for _, row in df.iterrows())


def test_make_splits_total_size():
    df = encode_labels(_make_df(100))
    train, val = make_splits(df, val_frac=0.1)
    assert len(train) + len(val) == 100


def test_make_splits_val_size():
    df = encode_labels(_make_df(100))
    _, val = make_splits(df, val_frac=0.2)
    assert len(val) == pytest.approx(20, abs=2)


def test_make_splits_stratified():
    df = encode_labels(_make_df(100))
    train, val = make_splits(df, val_frac=0.2)
    assert set(train["label"]) == set(val["label"])
