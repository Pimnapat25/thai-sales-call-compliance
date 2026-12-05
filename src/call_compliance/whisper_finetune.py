"""Whisper fine-tuning on Thai read speech with environmental noise mixed in.

Training audio is FLEURS ``th_th``. For each utterance a random ESC-50 clip from a few
noise categories is cut to 25-100 % of the utterance length and added at a random
position, scaled to a random SNR between 5 and 20 dB. Metric: character error rate.
"""

import random
from dataclasses import dataclass
from typing import Any

import jiwer
import numpy as np
import torch
from transformers import Seq2SeqTrainer, Seq2SeqTrainingArguments

NOISE_CATEGORIES: list[str] = [
    "white_noise",
    "pink_noise",
    "rain",
    "wind",
    "sea_waves",
    "engine",
    "airplane",
]


def mix_noise_segment(
    speech: np.ndarray,
    noise: np.ndarray,
    rng: random.Random,
    min_snr_db: float = 5.0,
    max_snr_db: float = 20.0,
) -> np.ndarray:
    """Add a noise slice to a random part of ``speech`` at a random SNR; returns a copy."""
    speech = speech.astype(np.float32).copy()
    n = len(speech)
    seg_len = rng.randint(max(1, int(0.25 * n)), n)
    start = rng.randint(0, n - seg_len)
    if len(noise) < seg_len:
        noise = np.tile(noise, int(np.ceil(seg_len / len(noise))))
    noise_start = rng.randint(0, len(noise) - seg_len)
    piece = noise[noise_start : noise_start + seg_len].astype(np.float32)
    snr_db = rng.uniform(min_snr_db, max_snr_db)
    speech_power = np.mean(speech[start : start + seg_len] ** 2)
    target = speech_power / (10 ** (snr_db / 10))
    piece = piece * np.sqrt(target / (np.mean(piece**2) + 1e-9))
    speech[start : start + seg_len] += piece
    return speech


@dataclass
class SpeechCollator:
    """Log-mel features + padded label ids (pad -> -100, leading start token removed)."""

    processor: Any
    decoder_start_token_id: int
    sampling_rate: int = 16_000

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        audio = [f["audio"]["array"] for f in features]
        feats = self.processor.feature_extractor(audio, sampling_rate=self.sampling_rate)
        batch = self.processor.feature_extractor.pad(
            [{"input_features": x} for x in feats.input_features], return_tensors="pt"
        )
        ids = self.processor.tokenizer([f["transcription"] for f in features]).input_ids
        padded = self.processor.tokenizer.pad([{"input_ids": i} for i in ids], return_tensors="pt")
        labels = padded["input_ids"].masked_fill(padded["attention_mask"].ne(1), -100)
        if (labels[:, 0] == self.decoder_start_token_id).all():
            labels = labels[:, 1:]
        batch["labels"] = labels
        return batch


def cer_metric(tokenizer: Any) -> Any:
    """Build a ``compute_metrics`` function returning CER in percent."""

    def compute(pred: Any) -> dict[str, float]:
        label_ids = np.where(pred.label_ids == -100, tokenizer.pad_token_id, pred.label_ids)
        hyp = tokenizer.batch_decode(pred.predictions, skip_special_tokens=True)
        ref = tokenizer.batch_decode(label_ids, skip_special_tokens=True)
        pairs = [(r, h) for r, h in zip(ref, hyp, strict=True) if r.strip()]
        if not pairs:
            return {"cer": 100.0}
        refs, hyps = zip(*pairs, strict=True)
        return {"cer": 100 * jiwer.cer(list(refs), list(hyps))}

    return compute


def build_trainer(
    model: Any,
    processor: Any,
    train_dataset: Any,
    eval_dataset: Any,
    args: dict[str, Any],
    output_dir: str,
) -> Seq2SeqTrainer:
    """Seq2SeqTrainer with generation-based CER evaluation and best-by-CER checkpointing."""
    training_args = Seq2SeqTrainingArguments(
        output_dir=output_dir,
        predict_with_generate=True,
        metric_for_best_model="cer",
        greater_is_better=False,
        remove_unused_columns=False,
        report_to=[],
        **args,
    )
    return Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=SpeechCollator(processor, model.config.decoder_start_token_id),
        compute_metrics=cer_metric(processor.tokenizer),
        processing_class=processor.feature_extractor,
    )
