"""Competition metric (macro F-beta with beta=2) and per-label threshold tuning."""

import numpy as np
from sklearn.metrics import fbeta_score


def macro_f2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Macro-averaged F2 over the label columns of a (n_samples, n_labels) 0/1 matrix."""
    return float(fbeta_score(y_true, y_pred, beta=2, average="macro", zero_division=0))


def per_label_f2(y_true: np.ndarray, y_pred: np.ndarray) -> list[float]:
    """F2 for each label column."""
    return [
        float(fbeta_score(y_true[:, j], y_pred[:, j], beta=2, zero_division=0))
        for j in range(y_true.shape[1])
    ]


def tune_thresholds(
    y_true: np.ndarray,
    probs: np.ndarray,
    grid: np.ndarray | None = None,
) -> np.ndarray:
    """Pick, for each label, the probability threshold that maximises F2.

    Ties keep the first (lowest) threshold. Defaults to the grid 0.10, 0.11, ..., 0.89.
    """
    grid = np.arange(0.1, 0.9, 0.01) if grid is None else grid
    thresholds = np.full(y_true.shape[1], 0.5)
    for j in range(y_true.shape[1]):
        best = -1.0
        for t in grid:
            score = fbeta_score(
                y_true[:, j], (probs[:, j] > t).astype(int), beta=2, zero_division=0
            )
            if score > best:
                best, thresholds[j] = score, t
    return thresholds
