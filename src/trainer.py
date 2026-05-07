import json
from collections import Counter

import torch
from torch import nn
from transformers import Trainer, TrainingArguments, EarlyStoppingCallback

from .config import LABELS, SEED, ARTIFACTS_DIR
from .metrics import hf_compute_metrics


def compute_class_weights(train_df) -> torch.Tensor:
    counts = Counter(train_df["label_id"].tolist())
    total = sum(counts.values())
    n = len(LABELS)
    weights = [total / (n * counts.get(i, 1)) for i in range(n)]
    return torch.tensor(weights, dtype=torch.float)


class WeightedTrainer(Trainer):
    def __init__(self, class_weights=None, **kwargs):
        super().__init__(**kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits

        if self.class_weights is not None:
            weights = self.class_weights.to(logits.device)
            loss = nn.CrossEntropyLoss(weight=weights)(logits, labels)
        else:
            loss = nn.CrossEntropyLoss()(logits, labels)

        return (loss, outputs) if return_outputs else loss


def get_training_args(output_dir: str, epochs: int, lr: float, batch_size: int) -> TrainingArguments:
    return TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=lr,
        weight_decay=0.01,
        warmup_ratio=0.1,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        logging_strategy="epoch",
        seed=SEED,
        report_to="none",
        fp16=False,
    )


def train_model(model, tokenizer, train_ds, val_ds, train_df, output_dir,
                epochs=5, lr=2e-5, batch_size=16):
    class_weights = compute_class_weights(train_df)
    training_args = get_training_args(output_dir, epochs, lr, batch_size)

    trainer = WeightedTrainer(
        class_weights=class_weights,
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=hf_compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )

    trainer.train()

    log_path = ARTIFACTS_DIR / "training_log.json"
    with open(log_path, "w") as f:
        json.dump(trainer.state.log_history, f, indent=2)

    return trainer, str(log_path)
