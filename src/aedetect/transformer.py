"""Fine-tune a pretrained transformer (BERT family) for the same yes/no task.

Long texts are cut into overlapping windows of at most `max_len` tokens. Each window gets the document's label
for training; at prediction time the document's probability is the highest window probability, so one window
that mentions an adverse event is enough to flag the whole document. Short texts are one window.
This follows the thesis set-up for call transcripts (512-token windows, 50% overlap).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                          EarlyStoppingCallback, Trainer, TrainingArguments, set_seed)

from .evaluation import scores


@dataclass
class FineTuneConfig:
    model_name: str = "distilbert-base-uncased"
    max_len: int = 128
    overlap: float = 0.5
    learning_rate: float = 3e-5
    batch_size: int = 16
    grad_accum: int = 1  # effective batch = batch_size * grad_accum
    epochs: int = 2
    weight_decay: float = 0.01
    patience: int = 2
    seed: int = 42
    threshold: float = 0.5


class _Windows(torch.utils.data.Dataset):
    def __init__(self, items: list[dict]):
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> dict:
        return self.items[i]


def make_windows(tokenizer, texts, labels, doc_ids, max_len: int, overlap: float) -> tuple[_Windows, np.ndarray]:
    """Token windows for every document. Returns the dataset and the doc_id of each window."""
    body = max_len - 2  # room for the [CLS] and [SEP] tokens
    stride = max(1, body - int(body * overlap))
    items, owners = [], []
    for text, label, doc in zip(texts, labels, doc_ids):
        ids = tokenizer(str(text), add_special_tokens=False)["input_ids"]
        starts = [0] if len(ids) <= body else list(range(0, len(ids) - body + stride, stride))
        for s in starts:
            window = [tokenizer.cls_token_id, *ids[s:s + body], tokenizer.sep_token_id]
            items.append({"input_ids": window, "attention_mask": [1] * len(window), "labels": int(label)})
            owners.append(doc)
            if s + body >= len(ids):
                break
    return _Windows(items), np.asarray(owners)


def _window_metrics(eval_pred) -> dict:
    logits, labels = eval_pred
    return {"f1": f1_score(labels, logits.argmax(-1), zero_division=0)}


def fine_tune(train: pd.DataFrame, val: pd.DataFrame, cfg: FineTuneConfig, out_dir: Path | str,
              text_col: str = "text") -> tuple[Trainer, object]:
    """Train on `train`, keep the epoch with the best validation F1 (early stopping on validation)."""
    set_seed(cfg.seed)
    tok = AutoTokenizer.from_pretrained(cfg.model_name)
    tr, _ = make_windows(tok, train[text_col], train["label"], train["doc_id"], cfg.max_len, cfg.overlap)
    va, _ = make_windows(tok, val[text_col], val["label"], val["doc_id"], cfg.max_len, cfg.overlap)
    model = AutoModelForSequenceClassification.from_pretrained(cfg.model_name, num_labels=2)
    args = TrainingArguments(
        output_dir=str(out_dir), eval_strategy="epoch", save_strategy="epoch", logging_strategy="epoch",
        learning_rate=cfg.learning_rate, per_device_train_batch_size=cfg.batch_size,
        gradient_accumulation_steps=cfg.grad_accum,
        per_device_eval_batch_size=32, num_train_epochs=cfg.epochs, weight_decay=cfg.weight_decay,
        load_best_model_at_end=True, metric_for_best_model="f1", greater_is_better=True, save_total_limit=1,
        seed=cfg.seed, data_seed=cfg.seed, report_to="none", disable_tqdm=True, dataloader_pin_memory=False,
    )
    trainer = Trainer(model=model, args=args, train_dataset=tr, eval_dataset=va, processing_class=tok,
                      data_collator=DataCollatorWithPadding(tok), compute_metrics=_window_metrics,
                      callbacks=[EarlyStoppingCallback(early_stopping_patience=cfg.patience)])
    trainer.train()
    return trainer, tok


def predict_documents(trainer: Trainer, tok, df: pd.DataFrame, cfg: FineTuneConfig,
                      text_col: str = "text") -> pd.DataFrame:
    """Document-level probability (max over windows) and predicted label."""
    ds, owners = make_windows(tok, df[text_col], df["label"], df["doc_id"], cfg.max_len, cfg.overlap)
    logits = trainer.predict(ds).predictions
    p = torch.softmax(torch.tensor(logits), dim=-1)[:, 1].numpy()
    per_doc = pd.DataFrame({"doc_id": owners, "p": p}).groupby("doc_id")["p"].max()
    out = df[["doc_id", "label"]].set_index("doc_id").join(per_doc)
    out["pred"] = (out["p"] >= cfg.threshold).astype(int)
    return out.reset_index()


def document_scores(pred: pd.DataFrame) -> dict[str, float]:
    return scores(pred["label"], pred["pred"])
