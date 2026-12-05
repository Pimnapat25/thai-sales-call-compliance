import random
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from call_compliance import LABEL_COLUMNS
from call_compliance.asr import build_hf_pipeline, postprocess, remove_repetition, transcribe
from call_compliance.audio import preprocess
from call_compliance.config import load_config, set_seed
from call_compliance.data import synthetic_audio
from call_compliance.llm import build_messages, generate, parse_labels
from call_compliance.metrics import macro_f2, tune_thresholds
from call_compliance.pipelines import EVALUATE, TRAIN
from call_compliance.tiny_models import tiny_causal_lm, tiny_whisper
from call_compliance.vote import majority_vote
from call_compliance.whisper_finetune import mix_noise_segment

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


@pytest.mark.parametrize(
    "name",
    [
        "embed_classical.yaml",
        "multitask_wangchanberta.yaml",
        "whisper_large_v3_fleurs_noise.yaml",
    ],
)
def test_train_and_evaluate_dry_run(name: str, tmp_path: Path) -> None:
    cfg = load_config(CONFIGS / name)
    set_seed(cfg["seed"])
    TRAIN[cfg["task"]](cfg, True, tmp_path)
    report = EVALUATE[cfg["task"]](cfg, True, tmp_path)
    assert (tmp_path / "eval.json").exists()
    assert report


def test_asr_path_with_tiny_whisper(tmp_path: Path) -> None:
    model, processor = tiny_whisper(tmp_path)
    asr = build_hf_pipeline(model, None, processor.tokenizer, processor.feature_extractor, "cpu")
    y = preprocess(synthetic_audio(1, 0, seconds=2)[0], 16_000, "dynamic_denoise")
    text = transcribe(asr, y, 16_000, chunk_s=1.0, overlap_s=0.25, max_new_tokens=4)
    assert isinstance(postprocess(text, {"replacements": {"a": "b"}}), str)


def test_llm_path_with_tiny_decoder(tmp_path: Path) -> None:
    tokenizer, model = tiny_causal_lm(tmp_path)
    out = generate(model, tokenizer, build_messages("สวัสดีค่ะ", "system"), {"max_new_tokens": 4})
    labels, _ = parse_labels(out)
    assert len(labels) == len(LABEL_COLUMNS)


def test_parse_labels_json_and_lines() -> None:
    decomposed = "แนะนําชื่อและนามสกุล"  # how the prompt spells this key
    obj = {c: True for c in LABEL_COLUMNS[2:]} | {LABEL_COLUMNS[0]: False, decomposed: True}
    text = "<json>" + pd.Series(obj).to_json(force_ascii=False) + "</json>"
    labels, ok = parse_labels(text)
    assert ok and labels == [0, 1, 1, 1, 1, 1]
    lines = "\n".join(f"{c}: {'true' if i % 2 else 'false'}" for i, c in enumerate(LABEL_COLUMNS))
    assert parse_labels(lines) == ([0, 1, 0, 1, 0, 1], True)
    assert parse_labels("no answer") == ([0] * 6, False)


def test_majority_vote() -> None:
    ids = ["a", "b"]
    frames = [
        pd.DataFrame([[True] * 6, [False] * 6], columns=LABEL_COLUMNS).assign(id=ids),
        pd.DataFrame([[True] * 6, [True] * 6], columns=LABEL_COLUMNS).assign(id=ids),
        pd.DataFrame([[False] * 6, [False] * 6], columns=LABEL_COLUMNS).assign(id=ids[::-1]),
    ]
    voted = majority_vote(frames)
    assert voted[LABEL_COLUMNS].to_numpy().tolist() == [[True] * 6, [False] * 6]


def test_metrics_and_thresholds() -> None:
    y = np.array([[1, 0], [0, 1], [1, 1], [0, 0]])
    assert macro_f2(y, y) == pytest.approx(1.0)
    probs = np.array([[0.3, 0.1], [0.1, 0.8], [0.35, 0.9], [0.05, 0.2]])
    t = tune_thresholds(y, probs)
    assert macro_f2(y, (probs > t).astype(int)) == pytest.approx(1.0)


def test_text_and_noise_helpers() -> None:
    assert remove_repetition("ครับ ครับ ครับ ครับ ค่ะ", 2) == "ครับ ครับ ค่ะ"
    speech = np.ones(1000, dtype=np.float32)
    mixed = mix_noise_segment(
        speech, np.random.default_rng(0).standard_normal(300), random.Random(0)
    )
    assert mixed.shape == speech.shape and not np.allclose(mixed, speech)
    assert np.allclose(speech, 1.0)
