import re
import pandas as pd
from sklearn.model_selection import train_test_split
from .config import LABEL2ID, SEED

_LABEL_PREFIX_RE = re.compile(r'^(?:WX|LI|CR|AC|ATC|PX|AP|FL|OD|SE)\s*:\s*', re.IGNORECASE)
_LABEL_TOKEN_RE = re.compile(r'\b(?:WX|LI|CR|AC|ATC|PX|AP|FL|OD|SE)\b', re.IGNORECASE)


def load_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def clean_text(s) -> str:
    if not isinstance(s, str):
        return ""
    s = " ".join(s.strip().split())
    s = _LABEL_PREFIX_RE.sub("", s)
    s = _LABEL_TOKEN_RE.sub("", s)
    return " ".join(s.split())


def encode_labels(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["label_id"] = df["label"].map(LABEL2ID)
    return df


def remove_test_overlap(train_df: pd.DataFrame, test_path: str) -> pd.DataFrame:
    raw_train = pd.read_csv("data/train.csv")["note"]
    test_notes = set(pd.read_csv(test_path)["note"].tolist())
    overlap_ids = raw_train[raw_train.isin(test_notes)].index
    mask = ~train_df.index.isin(overlap_ids)
    removed = (~mask).sum()
    print(f"Removed {removed} training examples that appear in test.csv")
    return train_df[mask].reset_index(drop=True)


def make_splits(train_df: pd.DataFrame, val_frac: float = 0.1):
    train, val = train_test_split(
        train_df,
        test_size=val_frac,
        stratify=train_df["label"],
        random_state=SEED,
    )
    return train.reset_index(drop=True), val.reset_index(drop=True)
