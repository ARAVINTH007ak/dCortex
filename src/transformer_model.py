import pandas as pd
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from .config import LABEL2ID, ID2LABEL, MAX_LEN


def build_model(model_name: str, num_labels: int):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=num_labels,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )
    return tokenizer, model


def tokenize_dataset(df: pd.DataFrame, tokenizer, max_len: int = MAX_LEN) -> Dataset:
    dataset = Dataset.from_pandas(
        df[["note", "label_id"]].rename(columns={"label_id": "labels"})
    )

    def _tokenize(batch):
        return tokenizer(
            batch["note"],
            truncation=True,
            padding="max_length",
            max_length=max_len,
        )

    dataset = dataset.map(_tokenize, batched=True, remove_columns=["note"])
    dataset.set_format("torch")
    return dataset
