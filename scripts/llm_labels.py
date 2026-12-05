"""Zero-shot LLM step: python scripts/llm_labels.py --config configs/llm_<x>.yaml.

`step: correct` rewrites the transcript text; `step: extract` writes `id`, the six labels
and `parsed_ok`. --dry-run uses a tiny random decoder on synthetic text (its output is noise;
the run only checks that prompting, generation and parsing are wired up).
"""

import argparse
import tempfile
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from call_compliance import LABEL_COLUMNS
from call_compliance.config import load_config, set_seed
from call_compliance.data import load_texts, synthetic_table
from call_compliance.llm import build_messages, generate, load_llm, parse_labels
from call_compliance.tiny_models import tiny_causal_lm


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--dry-run", action="store_true", help="synthetic text + tiny model")
    args = parser.parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    text_col = cfg["data"]["text_column"]
    gen_kwargs = dict(cfg["llm"]["generate"])

    with tempfile.TemporaryDirectory() as tmp:
        if args.dry_run:
            df = synthetic_table(cfg["dry_run"]["n_calls"], cfg["seed"], text_col)[["id", text_col]]
            tokenizer, model = tiny_causal_lm(tmp)
            gen_kwargs = dict(cfg["dry_run"]["generate"])
            template_kwargs = {}
        else:
            df = load_texts(cfg["data"]["input_csv"], text_col)
            tokenizer, model = load_llm(cfg["llm"]["model"], cfg["llm"]["load_in_4bit"])
            template_kwargs = cfg["llm"]["template_kwargs"]

        outputs = []
        for text in tqdm(df[text_col], desc=cfg["step"]):
            messages = build_messages(
                cfg["prompt"]["user"].format(text=text), cfg["prompt"]["system"]
            )
            outputs.append(generate(model, tokenizer, messages, gen_kwargs, template_kwargs))

    if cfg["step"] == "correct":
        out = df.assign(**{text_col: outputs})
    else:
        parsed = [parse_labels(o) for o in outputs]
        out = pd.DataFrame([p[0] for p in parsed], columns=LABEL_COLUMNS).astype(bool)
        out.insert(0, "id", df["id"].to_numpy())
        out["parsed_ok"] = [p[1] for p in parsed]
    if args.dry_run:
        print(f"dry run: {cfg['step']} on {len(out)} synthetic calls")
        return
    Path(cfg["data"]["output_csv"]).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(cfg["data"]["output_csv"], index=False, encoding="utf-8")
    print(f"wrote {len(out)} rows to {cfg['data']['output_csv']}")


if __name__ == "__main__":
    main()
