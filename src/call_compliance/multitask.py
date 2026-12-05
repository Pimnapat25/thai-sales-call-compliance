"""Shared encoder with one small MLP head per checklist item.

Loss is the sum of per-label ``BCEWithLogitsLoss`` terms, each with
``pos_weight = n_negative / n_positive`` from the training split, because some items
(for example the licence statement) are rare. After training, each label gets its own
decision threshold chosen on the validation split to maximise F2.
"""

from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from call_compliance.metrics import macro_f2


class MultiTaskEncoder(nn.Module):
    """Encoder CLS vector -> dropout -> per-label (Linear, ReLU, Dropout, Linear) head."""

    def __init__(
        self,
        encoder: nn.Module,
        num_labels: int,
        hidden_dim: int = 512,
        dropout: float = 0.3,
        freeze_encoder: bool = False,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        if freeze_encoder:
            for p in self.encoder.parameters():
                p.requires_grad = False
        size = encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.heads = nn.ModuleList(
            nn.Sequential(
                nn.Linear(size, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, 1),
            )
            for _ in range(num_labels)
        )

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Return logits of shape (batch, num_labels)."""
        cls = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[
            :, 0
        ]
        cls = self.dropout(cls)
        return torch.cat([head(cls) for head in self.heads], dim=1)


def pos_weight(y: np.ndarray) -> torch.Tensor:
    """Per-label negative/positive ratio from a (n_samples, n_labels) 0/1 matrix."""
    pos = y.sum(axis=0).astype(np.float32)
    return torch.tensor((len(y) - pos) / (pos + 1e-5), dtype=torch.float32)


def make_loader(
    texts: list[str],
    y: np.ndarray | None,
    tokenizer: Any,
    max_length: int,
    batch_size: int,
    shuffle: bool,
) -> DataLoader:
    """Tokenise once and wrap ids, mask (and labels when given) in a DataLoader."""
    enc = tokenizer(
        texts, truncation=True, padding="max_length", max_length=max_length, return_tensors="pt"
    )
    tensors = [enc["input_ids"], enc["attention_mask"]]
    if y is not None:
        tensors.append(torch.tensor(y, dtype=torch.float32))
    return DataLoader(TensorDataset(*tensors), batch_size=batch_size, shuffle=shuffle)


@torch.no_grad()
def predict_proba(model: MultiTaskEncoder, loader: DataLoader) -> np.ndarray:
    """Sigmoid probabilities for every row of the loader."""
    model.eval()
    device = next(model.parameters()).device
    out = []
    for batch in loader:
        logits = model(batch[0].to(device), batch[1].to(device))
        out.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(out, axis=0)


def train(
    model: MultiTaskEncoder,
    train_loader: DataLoader,
    val_loader: DataLoader,
    y_val: np.ndarray,
    weights: torch.Tensor,
    epochs: int,
    lr: float,
    max_steps: int | None = None,
) -> list[dict[str, float]]:
    """AdamW training; logs train loss and validation macro F2 at threshold 0.5 per epoch."""
    device = next(model.parameters()).device
    criterion = nn.BCEWithLogitsLoss(pos_weight=weights.to(device))
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    history, step = [], 0
    for epoch in range(1, epochs + 1):
        model.train()
        total, batches = 0.0, 0
        for input_ids, mask, labels in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(input_ids.to(device), mask.to(device)), labels.to(device))
            loss.backward()
            optimizer.step()
            total, batches, step = total + loss.item(), batches + 1, step + 1
            if max_steps is not None and step >= max_steps:
                break
        val_pred = (predict_proba(model, val_loader) > 0.5).astype(int)
        history.append(
            {
                "epoch": epoch,
                "train_loss": total / max(batches, 1),
                "val_macro_f2": macro_f2(y_val, val_pred),
            }
        )
        if max_steps is not None and step >= max_steps:
            break
    return history
