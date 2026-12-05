"""Transcribe call audio: python scripts/transcribe.py --config configs/asr_pathumma.yaml.

Writes a CSV with `id` and `text`. --dry-run runs a tiny random Whisper on synthetic tones.
"""

import argparse
import tempfile
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from call_compliance.asr import (
    SAMPLE_RATE,
    build_hf_pipeline,
    load_audio,
    load_faster_whisper,
    postprocess,
    transcribe,
    transcribe_faster_whisper,
)
from call_compliance.audio import preprocess
from call_compliance.config import load_config, set_seed
from call_compliance.data import synthetic_audio
from call_compliance.tiny_models import tiny_whisper


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--dry-run", action="store_true", help="synthetic audio + tiny model")
    args = parser.parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    asr_cfg = dict(cfg["asr"])

    with tempfile.TemporaryDirectory() as tmp:
        if args.dry_run:
            d = cfg["dry_run"]
            asr_cfg.update({k: d[k] for k in ("chunk_s", "overlap_s", "max_new_tokens")})
            model, processor = tiny_whisper(tmp)
            asr = build_hf_pipeline(
                model, None, processor.tokenizer, processor.feature_extractor, device="cpu"
            )
            clips = synthetic_audio(d["n_calls"], cfg["seed"], seconds=d["seconds"])
            calls = [(f"call-{i:04d}", c) for i, c in enumerate(clips)]
        else:
            ids = pd.read_csv(cfg["data"]["calls_csv"])["id"].tolist()
            audio_dir = Path(cfg["data"]["audio_dir"])
            calls = ((i, load_audio(str(audio_dir / f"{i}.wav"))) for i in ids)
            if asr_cfg["backend"] == "faster_whisper":
                asr = load_faster_whisper(asr_cfg["model"])
            else:
                asr = build_hf_pipeline(asr_cfg["model"], asr_cfg["language"])

        rows = []
        for call_id, y in tqdm(calls, desc="transcribing"):
            y = preprocess(y, SAMPLE_RATE, cfg["preprocess"]["method"])
            if asr_cfg["backend"] == "faster_whisper" and not args.dry_run:
                text = transcribe_faster_whisper(asr, y, asr_cfg["language"])
            else:
                text = transcribe(
                    asr,
                    y,
                    SAMPLE_RATE,
                    asr_cfg["chunk_s"],
                    asr_cfg["overlap_s"],
                    asr_cfg["max_new_tokens"],
                )
            rows.append({"id": call_id, "text": postprocess(text, cfg["postprocess"])})

    out = pd.DataFrame(rows)
    if args.dry_run:
        print(f"dry run: transcribed {len(out)} synthetic clips")
        return
    Path(cfg["data"]["output_csv"]).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(cfg["data"]["output_csv"], index=False, encoding="utf-8")
    print(f"wrote {len(out)} transcripts to {cfg['data']['output_csv']}")


if __name__ == "__main__":
    main()
