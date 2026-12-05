"""Frozen-encoder CLS embeddings + one scikit-learn / boosting classifier per label.

The encoder (WangchanBERTa in the team's runs) is never updated. Each transcript becomes
one CLS vector; ``MultiOutputClassifier`` fits an independent binary model per label.
"""

from collections.abc import Callable
from typing import Any

import numpy as np
import torch
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.multioutput import MultiOutputClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from call_compliance.metrics import macro_f2

MODEL_FACTORY: dict[str, Callable[[int], Any]] = {
    "logistic_regression": lambda seed: LogisticRegression(max_iter=2000, C=1.0),
    "random_forest": lambda seed: RandomForestClassifier(
        n_estimators=500, max_depth=10, random_state=seed
    ),
    "gradient_boosting": lambda seed: GradientBoostingClassifier(
        n_estimators=100, learning_rate=0.1, max_depth=3, random_state=seed
    ),
    "decision_tree": lambda seed: DecisionTreeClassifier(
        max_depth=5, min_samples_split=10, random_state=seed
    ),
    "naive_bayes": lambda seed: GaussianNB(),
    "svm_linear": lambda seed: SVC(kernel="linear", C=1.0, probability=True, random_state=seed),
    "xgboost": lambda seed: XGBClassifier(
        n_estimators=100, max_depth=5, learning_rate=0.1, eval_metric="logloss", random_state=seed
    ),
    "catboost": lambda seed: CatBoostClassifier(
        iterations=100, learning_rate=0.1, depth=5, verbose=0, random_seed=seed
    ),
    "lightgbm": lambda seed: LGBMClassifier(
        n_estimators=100, learning_rate=0.1, max_depth=5, random_state=seed, verbose=-1
    ),
}


@torch.no_grad()
def cls_embeddings(
    texts: list[str],
    tokenizer: Any,
    encoder: torch.nn.Module,
    max_length: int = 512,
    batch_size: int = 8,
) -> np.ndarray:
    """Return the last-layer CLS vector for each text, shape (n_texts, hidden_size).

    Texts longer than ``max_length`` tokens are truncated.
    """
    encoder.eval()
    device = next(encoder.parameters()).device
    out = []
    for start in range(0, len(texts), batch_size):
        batch = tokenizer(
            texts[start : start + batch_size],
            truncation=True,
            padding=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(device)
        hidden = encoder(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
        out.append(hidden.last_hidden_state[:, 0, :].float().cpu().numpy())
    return np.concatenate(out, axis=0)


def make_model(name: str, seed: int) -> MultiOutputClassifier:
    """Wrap the named base classifier so it fits one copy per label."""
    return MultiOutputClassifier(MODEL_FACTORY[name](seed))


def leaderboard(
    names: list[str],
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    seed: int,
) -> tuple[list[tuple[str, float]], dict[str, MultiOutputClassifier]]:
    """Fit every named model and score macro F2 on the validation rows, best first."""
    scores, fitted = [], {}
    for name in names:
        model = make_model(name, seed).fit(x_train, y_train)
        scores.append((name, macro_f2(y_val, model.predict(x_val))))
        fitted[name] = model
    return sorted(scores, key=lambda s: s[1], reverse=True), fitted


def keyword_override(texts: list[str], preds: np.ndarray, column: int, keyword: str) -> np.ndarray:
    """Set one label from a substring rule (the team used it for the greeting label)."""
    preds = preds.copy()
    preds[:, column] = [int(keyword in t) for t in texts]
    return preds
