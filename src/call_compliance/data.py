"""Loading the label table and transcripts, and the synthetic stand-ins used by ``--dry-run``."""

import random
from typing import Any

import numpy as np
import pandas as pd

from call_compliance import LABEL_COLUMNS

SYNTHETIC_PHRASES: list[str] = [
    "สวัสดีค่ะ",
    "ดิฉันชื่อสมหญิง ใจดี",
    "มีใบอนุญาตผู้แนะนำการลงทุน เลขที่ 012345",
    "วันนี้มาอัพเดทพอร์ตการลงทุน",
    "เพื่อปรับสัดส่วนการลงทุนให้เหมาะกับความเสี่ยง",
    "ขอเวลา 30 นาที สะดวกไหมคะ",
    "ตลาดหุ้นช่วงนี้ผันผวน",
    "ขอบคุณค่ะ",
]


def load_training_table(
    labels_csv: str, transcripts_csv: str, text_column: str = "text"
) -> pd.DataFrame:
    """Join the label CSV with a transcript CSV on ``id``; labels become 0/1 ints.

    Only ``id``, the text column and the six label columns are kept.
    """
    labels = pd.read_csv(labels_csv)
    texts = pd.read_csv(transcripts_csv)[["id", text_column]]
    df = labels[["id", *LABEL_COLUMNS]].merge(texts, on="id", how="inner")
    df[LABEL_COLUMNS] = df[LABEL_COLUMNS].fillna(False).astype(int)
    df[text_column] = df[text_column].fillna("").astype(str)
    return df


def load_texts(transcripts_csv: str, text_column: str = "text") -> pd.DataFrame:
    """Read ``id`` and the text column of a transcript CSV."""
    df = pd.read_csv(transcripts_csv)[["id", text_column]]
    df[text_column] = df[text_column].fillna("").astype(str)
    return df


def synthetic_table(n: int, seed: int, text_column: str = "text") -> pd.DataFrame:
    """Random Thai-like call texts with random labels, for dry runs only."""
    rng = random.Random(seed)
    texts = [" ".join(rng.sample(SYNTHETIC_PHRASES, k=4)) for _ in range(n)]
    labels = np.random.default_rng(seed).integers(0, 2, size=(n, len(LABEL_COLUMNS)))
    df = pd.DataFrame(labels, columns=LABEL_COLUMNS)
    df.insert(0, "id", [f"call-{i:04d}" for i in range(n)])
    df[text_column] = texts
    return df


def synthetic_audio(n: int, seed: int, sr: int = 16_000, seconds: float = 1.0) -> list[Any]:
    """Short tone-plus-noise clips standing in for call audio in dry runs."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(sr * seconds)) / sr
    clips = []
    for _ in range(n):
        freq = rng.uniform(150, 400)
        clip = 0.3 * np.sin(2 * np.pi * freq * t) + 0.05 * rng.standard_normal(len(t))
        clips.append(clip.astype(np.float32))
    return clips
