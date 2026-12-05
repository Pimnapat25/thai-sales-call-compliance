"""Row-wise majority vote across several prediction files."""

import pandas as pd

from call_compliance import LABEL_COLUMNS


def majority_vote(frames: list[pd.DataFrame], id_column: str = "id") -> pd.DataFrame:
    """Per id and label, keep the value most files agree on.

    Frames are aligned on ``id_column``. With an even number of files a tie resolves to
    False (the smaller value), which matches ``DataFrame.mode`` taking the first mode.
    """
    base = frames[0][[id_column]].copy()
    aligned = [f.set_index(id_column).loc[base[id_column], LABEL_COLUMNS] for f in frames]
    for col in LABEL_COLUMNS:
        votes = pd.concat([a[col].astype(int).reset_index(drop=True) for a in aligned], axis=1)
        base[col] = (votes.sum(axis=1) * 2 > len(frames)).astype(bool).to_numpy()
    return base
