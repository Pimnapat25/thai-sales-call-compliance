"""Train and evaluate entry points used by ``scripts/train.py`` and ``scripts/evaluate.py``.

Every function takes the parsed YAML config and a ``dry_run`` flag. A dry run swaps the
private data for synthetic rows and the pretrained models for tiny random ones.
"""

import json
import random
import tempfile
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

from call_compliance import LABEL_COLUMNS
from call_compliance.classical import cls_embeddings, keyword_override, leaderboard
from call_compliance.data import load_texts, load_training_table, synthetic_audio, synthetic_table
from call_compliance.metrics import macro_f2, per_label_f2, tune_thresholds
from call_compliance.multitask import MultiTaskEncoder, make_loader, pos_weight, predict_proba
from call_compliance.multitask import train as train_multitask_model
from call_compliance.tiny_models import tiny_text_encoder, tiny_whisper
from call_compliance.whisper_finetune import NOISE_CATEGORIES, build_trainer, mix_noise_segment


def _write_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def _text_setup(cfg: dict[str, Any], dry_run: bool, tmp: str) -> tuple[pd.DataFrame, Any, Any]:
    """Return (training table, tokenizer, encoder) for the text classifiers."""
    data = cfg["data"]
    if dry_run:
        df = synthetic_table(cfg["dry_run"]["n_rows"], cfg["seed"], data["text_column"])
        tokenizer, encoder = tiny_text_encoder(tmp)
        return df, tokenizer, encoder
    from transformers import AutoModel, AutoTokenizer

    df = load_training_table(data["labels_csv"], data["transcripts_csv"], data["text_column"])
    tokenizer = AutoTokenizer.from_pretrained(cfg["encoder"]["model"])
    encoder = AutoModel.from_pretrained(cfg["encoder"]["model"])
    return df, tokenizer, encoder


def _split(n: int, cfg: dict[str, Any], dry_run: bool) -> tuple[np.ndarray, np.ndarray]:
    frac = cfg["data"]["val_fraction"]
    if dry_run:
        frac = cfg["dry_run"].get("val_fraction", frac)
    return train_test_split(np.arange(n), test_size=frac, random_state=cfg["seed"])


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _write_predictions(ids: pd.Series, preds: np.ndarray, path: Path) -> None:
    out = pd.DataFrame(preds.astype(bool), columns=LABEL_COLUMNS)
    out.insert(0, "id", ids.to_numpy())
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False, encoding="utf-8")


# ---------------------------------------------------------------- classical


def train_classical(
    cfg: dict[str, Any], dry_run: bool, output_dir: Path
) -> list[tuple[str, float]]:
    """Embed every transcript once, fit each classifier, save the best by validation F2."""
    with tempfile.TemporaryDirectory() as tmp:
        df, tokenizer, encoder = _text_setup(cfg, dry_run, tmp)
        enc = cfg["encoder"]
        x = cls_embeddings(
            df[cfg["data"]["text_column"]].tolist(),
            tokenizer,
            encoder.to(_device()),
            enc["max_length"],
            enc["batch_size"],
        )
    y = df[LABEL_COLUMNS].to_numpy()
    tr, va = _split(len(df), cfg, dry_run)
    names = cfg["dry_run"]["classifiers"] if dry_run else cfg["classifiers"]
    board, fitted = leaderboard(names, x[tr], y[tr], x[va], y[va], cfg["seed"])
    best = board[0][0]
    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(fitted[best], output_dir / "model.joblib")
    _write_json({"leaderboard": board, "best": best}, output_dir / "leaderboard.json")
    return board


def evaluate_classical(cfg: dict[str, Any], dry_run: bool, output_dir: Path) -> dict[str, Any]:
    """Score the saved model on the validation rows; predict the test transcripts if given."""
    model = joblib.load(output_dir / "model.joblib")
    text_col = cfg["data"]["text_column"]
    with tempfile.TemporaryDirectory() as tmp:
        df, tokenizer, encoder = _text_setup(cfg, dry_run, tmp)
        encoder = encoder.to(_device())
        enc = cfg["encoder"]
        _, va = _split(len(df), cfg, dry_run)
        val_texts = df[text_col].iloc[va].tolist()
        x_val = cls_embeddings(val_texts, tokenizer, encoder, enc["max_length"], enc["batch_size"])
        y_val = df[LABEL_COLUMNS].to_numpy()[va]
        pred = model.predict(x_val)
        report = {
            "val_macro_f2": macro_f2(y_val, pred),
            "val_per_label_f2": per_label_f2(y_val, pred),
        }
        keyword = cfg["rules"].get("greeting_keyword")
        if keyword:
            ruled = keyword_override(val_texts, pred, 0, keyword)
            report["val_macro_f2_with_greeting_rule"] = macro_f2(y_val, ruled)
        test_csv = cfg["data"].get("test_transcripts_csv")
        if test_csv and not dry_run:
            test = load_texts(test_csv, text_col)
            texts = test[text_col].tolist()
            x_test = cls_embeddings(texts, tokenizer, encoder, enc["max_length"], enc["batch_size"])
            test_pred = model.predict(x_test)
            if keyword:
                test_pred = keyword_override(texts, test_pred, 0, keyword)
            _write_predictions(test["id"], test_pred, output_dir / "test_predictions.csv")
    _write_json(report, output_dir / "eval.json")
    return report


# ---------------------------------------------------------------- multitask


def _multitask_model(cfg: dict[str, Any], encoder: Any) -> MultiTaskEncoder:
    return MultiTaskEncoder(
        encoder,
        num_labels=len(LABEL_COLUMNS),
        hidden_dim=cfg["head"]["hidden_dim"],
        dropout=cfg["head"]["dropout"],
        freeze_encoder=cfg["encoder"]["freeze"],
    ).to(_device())


def _multitask_sizes(cfg: dict[str, Any], dry_run: bool) -> tuple[int, int, int, int | None]:
    d = cfg["dry_run"] if dry_run else {}
    return (
        d.get("max_length", cfg["encoder"]["max_length"]),
        d.get("batch_size", cfg["train"]["batch_size"]),
        d.get("epochs", cfg["train"]["epochs"]),
        d.get("max_steps"),
    )


def train_multitask(cfg: dict[str, Any], dry_run: bool, output_dir: Path) -> list[dict[str, float]]:
    """Fit the shared-encoder model, tune per-label thresholds on validation, save both."""
    max_len, batch, epochs, max_steps = _multitask_sizes(cfg, dry_run)
    text_col = cfg["data"]["text_column"]
    with tempfile.TemporaryDirectory() as tmp:
        df, tokenizer, encoder = _text_setup(cfg, dry_run, tmp)
    y = df[LABEL_COLUMNS].to_numpy()
    tr, va = _split(len(df), cfg, dry_run)
    texts = df[text_col].tolist()
    train_loader = make_loader([texts[i] for i in tr], y[tr], tokenizer, max_len, batch, True)
    val_loader = make_loader([texts[i] for i in va], y[va], tokenizer, max_len, batch, False)
    model = _multitask_model(cfg, encoder)
    history = train_multitask_model(
        model,
        train_loader,
        val_loader,
        y[va],
        pos_weight(y[tr]),
        epochs,
        cfg["train"]["lr"],
        max_steps,
    )
    thresholds = tune_thresholds(y[va], predict_proba(model, val_loader))
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), output_dir / "model.pt")
    _write_json(
        {"history": history, "thresholds": thresholds.tolist()}, output_dir / "train_log.json"
    )
    return history


def evaluate_multitask(cfg: dict[str, Any], dry_run: bool, output_dir: Path) -> dict[str, Any]:
    """Validation F2 at 0.5 and at the tuned thresholds; test predictions if configured."""
    max_len, batch, _, _ = _multitask_sizes(cfg, dry_run)
    text_col = cfg["data"]["text_column"]
    log = json.loads((output_dir / "train_log.json").read_text(encoding="utf-8"))
    thresholds = np.array(log["thresholds"])
    with tempfile.TemporaryDirectory() as tmp:
        df, tokenizer, encoder = _text_setup(cfg, dry_run, tmp)
    model = _multitask_model(cfg, encoder)
    model.load_state_dict(torch.load(output_dir / "model.pt", map_location=_device()))
    y = df[LABEL_COLUMNS].to_numpy()
    _, va = _split(len(df), cfg, dry_run)
    texts = df[text_col].tolist()
    val_loader = make_loader([texts[i] for i in va], None, tokenizer, max_len, batch, False)
    probs = predict_proba(model, val_loader)
    report = {
        "val_macro_f2_at_0.5": macro_f2(y[va], (probs > 0.5).astype(int)),
        "val_macro_f2_tuned_thresholds": macro_f2(y[va], (probs > thresholds).astype(int)),
        "note": "tuned thresholds were chosen on this same validation split",
    }
    test_csv = cfg["data"].get("test_transcripts_csv")
    if test_csv and not dry_run:
        test = load_texts(test_csv, text_col)
        loader = make_loader(test[text_col].tolist(), None, tokenizer, max_len, batch, False)
        preds = (predict_proba(model, loader) > thresholds).astype(int)
        _write_predictions(test["id"], preds, output_dir / "test_predictions.csv")
    _write_json(report, output_dir / "eval.json")
    return report


# ---------------------------------------------------------------- whisper


def _load_noise(esc50_dir: str, sr: int = 16_000) -> list[np.ndarray]:
    import librosa

    meta = pd.read_csv(Path(esc50_dir) / "meta" / "esc50.csv")
    files = meta.loc[meta["category"].isin(NOISE_CATEGORIES), "filename"]
    return [librosa.load(Path(esc50_dir) / "audio" / f, sr=sr)[0] for f in files]


def _whisper_setup(cfg: dict[str, Any], dry_run: bool, tmp: str) -> tuple[Any, Any, Any, Any, Any]:
    """Return (model, processor, train set, eval set, test set)."""
    data, seed = cfg["data"], cfg["seed"]
    rng = random.Random(seed)
    if dry_run:
        model, processor = tiny_whisper(tmp)
        d = cfg["dry_run"]
        clips = synthetic_audio(d["n_train"] + d["n_eval"], seed)
        noise = synthetic_audio(2, seed + 1, seconds=0.5)
        rows = [
            {"audio": {"array": c, "sampling_rate": 16_000}, "transcription": "สวัสดีค่ะ"}
            for c in clips
        ]
        train = rows[: d["n_train"]]
        if data["add_noise"]:
            train = [
                {
                    "audio": {
                        "array": mix_noise_segment(
                            r["audio"]["array"],
                            rng.choice(noise),
                            rng,
                            data["min_snr_db"],
                            data["max_snr_db"],
                        ),
                        "sampling_rate": 16_000,
                    },
                    "transcription": r["transcription"],
                }
                for r in train
            ]
        held_out = rows[d["n_train"] :]
        return model, processor, train, held_out, held_out

    from datasets import Audio, load_dataset
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    processor = WhisperProcessor.from_pretrained(
        cfg["model"], language=cfg["language"], task="transcribe"
    )
    model = WhisperForConditionalGeneration.from_pretrained(cfg["model"])
    model.generation_config.language = cfg["language"]
    model.generation_config.task = "transcribe"
    model.generation_config.forced_decoder_ids = None
    name, subset = data["fleurs"]
    splits = {s: load_dataset(name, subset, split=s) for s in ("train", data["eval_split"], "test")}
    splits = {k: v.cast_column("audio", Audio(sampling_rate=16_000)) for k, v in splits.items()}
    train = splits["train"]
    if data["add_noise"]:
        noise = _load_noise(data["esc50_dir"])

        def add_noise(ex: dict[str, Any]) -> dict[str, Any]:
            mixed = mix_noise_segment(
                np.asarray(ex["audio"]["array"]),
                rng.choice(noise),
                rng,
                data["min_snr_db"],
                data["max_snr_db"],
            )
            return {"audio": {"array": mixed, "sampling_rate": 16_000}}

        train = train.map(add_noise)
    return model, processor, train, splits[data["eval_split"]], splits["test"]


def _whisper_args(cfg: dict[str, Any], dry_run: bool) -> dict[str, Any]:
    args = dict(cfg["train_args"])
    if dry_run:
        args.update(cfg["dry_run"]["train_args"])
    return args


def train_whisper(cfg: dict[str, Any], dry_run: bool, output_dir: Path) -> dict[str, Any]:
    """Fine-tune, keep the best checkpoint by eval-split CER, save model and processor."""
    with tempfile.TemporaryDirectory() as tmp:
        model, processor, train, held_out, _ = _whisper_setup(cfg, dry_run, tmp)
        trainer = build_trainer(
            model, processor, train, held_out, _whisper_args(cfg, dry_run), str(output_dir)
        )
        result = trainer.train()
        trainer.save_model(str(output_dir / "final"))
        processor.save_pretrained(str(output_dir / "final"))
    log = {"train_loss": result.training_loss, "log_history": trainer.state.log_history}
    _write_json(log, output_dir / "train_log.json")
    return log


def evaluate_whisper(cfg: dict[str, Any], dry_run: bool, output_dir: Path) -> dict[str, Any]:
    """CER of the saved model on the FLEURS test split (synthetic clips in a dry run)."""
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    with tempfile.TemporaryDirectory() as tmp:
        _, _, _, _, test = _whisper_setup(cfg, dry_run, tmp)
    model = WhisperForConditionalGeneration.from_pretrained(str(output_dir / "final"))
    processor = WhisperProcessor.from_pretrained(str(output_dir / "final"))
    trainer = build_trainer(
        model, processor, None, test, _whisper_args(cfg, dry_run), str(output_dir)
    )
    metrics = trainer.evaluate(metric_key_prefix="test")
    _write_json(metrics, output_dir / "eval.json")
    return metrics


TRAIN = {"classical": train_classical, "multitask": train_multitask, "whisper": train_whisper}
EVALUATE = {
    "classical": evaluate_classical,
    "multitask": evaluate_multitask,
    "whisper": evaluate_whisper,
}
