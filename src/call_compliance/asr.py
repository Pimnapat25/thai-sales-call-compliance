"""Speech-to-text for the call recordings.

The main path is a Hugging Face ``automatic-speech-recognition`` pipeline (the team used
``nectec/Pathumma-whisper-th-large-v3``) over 30 s chunks with 2 s overlap. An optional
faster-whisper path loads CTranslate2 conversions of the same model.
"""

import re
from typing import Any

import librosa
import numpy as np
import torch
from transformers import pipeline

SAMPLE_RATE = 16_000


def load_audio(path: str, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Load a file as mono float32 at ``sr``."""
    y, _ = librosa.load(path, sr=sr, mono=True)
    return y.astype(np.float32)


def chunk_audio(
    y: np.ndarray, sr: int, chunk_s: float = 30.0, overlap_s: float = 2.0
) -> list[np.ndarray]:
    """Split into windows of ``chunk_s`` seconds that overlap by ``overlap_s`` seconds."""
    size = int(chunk_s * sr)
    step = size - int(overlap_s * sr)
    return [y[i : i + size] for i in range(0, max(len(y), 1), step)]


def remove_repetition(text: str, max_repeats: int = 2) -> str:
    """Drop a whitespace token once it repeats more than ``max_repeats`` times in a row.

    Whisper sometimes loops on one word in silent or noisy stretches.
    """
    kept, prev, count = [], None, 0
    for word in text.split():
        count = count + 1 if word == prev else 1
        if count <= max_repeats:
            kept.append(word)
        prev = word
    return " ".join(kept)


def apply_replacements(text: str, replacements: dict[str, str]) -> str:
    """Fix recurring ASR confusions with literal regex replacements."""
    for pattern, repl in replacements.items():
        text = re.sub(pattern, repl, text)
    return text


def spell_correct(text: str) -> str:
    """Re-tokenise with PyThaiNLP ``newmm`` and spell-correct out-of-dictionary words."""
    from pythainlp.corpus.common import thai_words
    from pythainlp.spell import correct
    from pythainlp.tokenize import word_tokenize

    vocab = thai_words()
    tokens = word_tokenize(text.replace(" ", ""), engine="newmm")
    return "".join(t if t in vocab or len(t) <= 1 else correct(t) for t in tokens)


def build_hf_pipeline(
    model: str | torch.nn.Module,
    language: str = "th",
    tokenizer: Any = None,
    feature_extractor: Any = None,
    device: str | None = None,
) -> Any:
    """Create a transformers ASR pipeline with Thai transcription forced in the decoder."""
    device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.startswith("cuda") else torch.float32
    asr = pipeline(
        "automatic-speech-recognition",
        model=model,
        tokenizer=tokenizer,
        feature_extractor=feature_extractor,
        dtype=dtype,
        device=device,
    )
    if language:
        asr.model.generation_config.language = language
        asr.model.generation_config.task = "transcribe"
    return asr


def transcribe(
    asr: Any,
    y: np.ndarray,
    sr: int = SAMPLE_RATE,
    chunk_s: float = 30.0,
    overlap_s: float = 2.0,
    max_new_tokens: int = 220,
) -> str:
    """Transcribe each chunk and join the texts with spaces."""
    texts = []
    for chunk in chunk_audio(y, sr, chunk_s, overlap_s):
        out = asr(
            {"raw": chunk, "sampling_rate": sr},
            generate_kwargs={"max_new_tokens": max_new_tokens},
        )
        texts.append(out["text"].strip())
    return " ".join(t for t in texts if t)


def load_faster_whisper(model_id: str) -> Any:
    """Load a CTranslate2 Whisper model with faster-whisper (in requirements-gpu.txt)."""
    from faster_whisper import WhisperModel

    device = "cuda" if torch.cuda.is_available() else "cpu"
    return WhisperModel(
        model_id, device=device, compute_type="float16" if device == "cuda" else "int8"
    )


def transcribe_faster_whisper(model: Any, y: np.ndarray, language: str = "th") -> str:
    """Transcribe a 16 kHz signal with a loaded faster-whisper model."""
    segments, _ = model.transcribe(y, language=language)
    return " ".join(seg.text.strip() for seg in segments)


def postprocess(text: str, cfg: dict[str, Any]) -> str:
    """Repetition removal, optional spell correction and literal fixes, in that order."""
    text = remove_repetition(text, cfg.get("max_repeats", 2))
    if cfg.get("spell_correct", False):
        text = spell_correct(text)
    return apply_replacements(text, cfg.get("replacements", {})).strip()
