"""Zero-shot LLM steps: transcript correction (Qwen3) and checklist extraction (Gemma 3).

Prompts live in the YAML configs. Generation uses the model's chat template through
transformers; nothing is fine-tuned here.
"""

import json
import re
import unicodedata
from typing import Any

import torch

from call_compliance import LABEL_COLUMNS

THINK_END = "</think>"


def build_messages(user_text: str, system_prompt: str | None = None) -> list[dict[str, str]]:
    """Chat messages with an optional system turn."""
    messages = [{"role": "system", "content": system_prompt}] if system_prompt else []
    return messages + [{"role": "user", "content": user_text}]


def load_llm(model_id: str, load_in_4bit: bool = False) -> tuple[Any, Any]:
    """Load tokenizer and causal LM; 4-bit loading needs bitsandbytes (requirements-gpu.txt)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    quant = BitsAndBytesConfig(load_in_4bit=True) if load_in_4bit else None
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype="auto", device_map="auto", quantization_config=quant
    )
    return tokenizer, model


@torch.no_grad()
def generate(
    model: Any,
    tokenizer: Any,
    messages: list[dict[str, str]],
    gen_kwargs: dict[str, Any],
    template_kwargs: dict[str, Any] | None = None,
) -> str:
    """Apply the chat template, generate, and return only the new text.

    If the tokenizer knows a ``</think>`` token (Qwen3 with thinking on), everything up to
    and including its last occurrence is dropped.
    """
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, **(template_kwargs or {})
    )
    inputs = tokenizer([prompt], return_tensors="pt", add_special_tokens=False).to(model.device)
    inputs.pop("token_type_ids", None)
    out = model.generate(**inputs, **gen_kwargs)[0][inputs["input_ids"].shape[1] :].tolist()
    think_id = tokenizer.convert_tokens_to_ids(THINK_END)
    if think_id != tokenizer.unk_token_id and think_id in out:
        out = out[len(out) - out[::-1].index(think_id) :]
    return tokenizer.decode(out, skip_special_tokens=True).strip()


def _norm(key: str) -> str:
    """NFKC + strip, so 'ํา' (U+0E4D U+0E32) and 'ำ' (U+0E33) compare equal."""
    return unicodedata.normalize("NFKC", key).strip().strip('"').strip()


def _to_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().strip('",').lower() == "true"


def parse_labels(text: str) -> tuple[list[int], bool]:
    """Read the six labels from an LLM answer.

    Accepts a JSON object (optionally inside ``<json>...</json>``) or ``key: true/false``
    lines. Missing labels default to 0. Returns (labels, parsed_ok) where parsed_ok means
    every label was found.
    """
    wanted = {_norm(c): i for i, c in enumerate(LABEL_COLUMNS)}
    found: dict[int, bool] = {}
    match = re.search(r"\{.*\}", text, flags=re.S)
    if match:
        try:
            obj = json.loads(match.group(0))
            for key, value in obj.items():
                if _norm(key) in wanted:
                    found[wanted[_norm(key)]] = _to_bool(value)
        except json.JSONDecodeError:
            pass
    if len(found) < len(LABEL_COLUMNS):
        for line in text.splitlines():
            if ":" not in line:
                continue
            key, value = line.split(":", 1)
            if _norm(key) in wanted:
                found.setdefault(wanted[_norm(key)], _to_bool(value))
    labels = [int(found.get(i, False)) for i in range(len(LABEL_COLUMNS))]
    return labels, len(found) == len(LABEL_COLUMNS)
