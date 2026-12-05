"""Randomly initialised tiny models and offline tokenizers for ``--dry-run`` and tests.

Nothing here downloads weights. The tokenizers are built from vocab files written to a
temporary folder, so the full code paths run on CPU in seconds.
"""

import json
from pathlib import Path

from transformers import (
    BertConfig,
    BertModel,
    BertTokenizer,
    Qwen2Config,
    Qwen2ForCausalLM,
    WhisperConfig,
    WhisperFeatureExtractor,
    WhisperForConditionalGeneration,
    WhisperProcessor,
    WhisperTokenizer,
)
from transformers.models.gpt2.tokenization_gpt2 import bytes_to_unicode

from call_compliance.data import SYNTHETIC_PHRASES

SPECIAL_TOKENS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
CHAT_TEMPLATE = (
    "{% for m in messages %}[{{ m['role'] }}] {{ m['content'] }}\n{% endfor %}"
    "{% if add_generation_prompt %}[assistant] {% endif %}"
)
WHISPER_SPECIALS = ["<|endoftext|>", "<|startoftranscript|>", "<|notimestamps|>"]


def _char_vocab(extra: str = "") -> list[str]:
    chars = sorted(set("".join(SYNTHETIC_PHRASES) + extra) - {" "})
    return SPECIAL_TOKENS + chars + ["##" + c for c in chars]


def tiny_bert_tokenizer(tmp_dir: str | Path) -> BertTokenizer:
    """Character-level WordPiece tokenizer covering the synthetic Thai phrases."""
    path = Path(tmp_dir) / "vocab.txt"
    extra = '0123456789abcdefghijklmnopqrstuvwxyz{}[]:,"<>/_-.trufalse'
    path.write_text("\n".join(_char_vocab(extra)), encoding="utf-8")
    tok = BertTokenizer(str(path), do_lower_case=False, tokenize_chinese_chars=False)
    tok.chat_template = CHAT_TEMPLATE
    return tok


def tiny_text_encoder(
    tmp_dir: str | Path, hidden_size: int = 32
) -> tuple[BertTokenizer, BertModel]:
    """Tiny random BERT encoder and its tokenizer."""
    tok = tiny_bert_tokenizer(tmp_dir)
    cfg = BertConfig(
        vocab_size=len(tok),
        hidden_size=hidden_size,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=64,
        max_position_embeddings=256,
    )
    return tok, BertModel(cfg)


def tiny_causal_lm(tmp_dir: str | Path) -> tuple[BertTokenizer, Qwen2ForCausalLM]:
    """Tiny random decoder-only LM sharing the character tokenizer (with a chat template)."""
    tok = tiny_bert_tokenizer(tmp_dir)
    cfg = Qwen2Config(
        vocab_size=len(tok),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        max_position_embeddings=512,
        pad_token_id=tok.pad_token_id,
        eos_token_id=tok.sep_token_id,
        bos_token_id=tok.cls_token_id,
    )
    return tok, Qwen2ForCausalLM(cfg)


def tiny_whisper(tmp_dir: str | Path) -> tuple[WhisperForConditionalGeneration, WhisperProcessor]:
    """Tiny random Whisper with a byte-level tokenizer (no merges) and an 80-bin front end."""
    tmp = Path(tmp_dir)
    byte_tokens = list(bytes_to_unicode().values())
    vocab = {tok: i for i, tok in enumerate(byte_tokens)}
    for special in WHISPER_SPECIALS:
        vocab[special] = len(vocab)
    (tmp / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
    (tmp / "merges.txt").write_text("#version: 0.2\n", encoding="utf-8")
    tokenizer = WhisperTokenizer(
        str(tmp / "vocab.json"), str(tmp / "merges.txt"), pad_token="<|endoftext|>"
    )
    tokenizer.add_special_tokens({"additional_special_tokens": WHISPER_SPECIALS[1:]})
    processor = WhisperProcessor(WhisperFeatureExtractor(feature_size=80), tokenizer)

    eot = vocab["<|endoftext|>"]
    sot = vocab["<|startoftranscript|>"]
    cfg = WhisperConfig(
        vocab_size=len(vocab),
        num_mel_bins=80,
        d_model=32,
        encoder_layers=1,
        decoder_layers=1,
        encoder_attention_heads=2,
        decoder_attention_heads=2,
        encoder_ffn_dim=64,
        decoder_ffn_dim=64,
        max_source_positions=1500,
        max_target_positions=64,
        decoder_start_token_id=sot,
        pad_token_id=eot,
        bos_token_id=eot,
        eos_token_id=eot,
        suppress_tokens=[],
        begin_suppress_tokens=[],
    )
    model = WhisperForConditionalGeneration(cfg)
    model.generation_config.max_length = 16
    model.generation_config.no_timestamps_token_id = vocab["<|notimestamps|>"]
    return model, processor
