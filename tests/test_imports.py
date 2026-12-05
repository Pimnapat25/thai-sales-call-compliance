import importlib

import pytest

MODULES = [
    "call_compliance",
    "call_compliance.asr",
    "call_compliance.audio",
    "call_compliance.classical",
    "call_compliance.config",
    "call_compliance.data",
    "call_compliance.llm",
    "call_compliance.metrics",
    "call_compliance.multitask",
    "call_compliance.pipelines",
    "call_compliance.tiny_models",
    "call_compliance.vote",
    "call_compliance.whisper_finetune",
]


@pytest.mark.parametrize("name", MODULES)
def test_import(name: str) -> None:
    importlib.import_module(name)


def test_label_lists_align() -> None:
    from call_compliance import LABEL_COLUMNS, LABEL_NAMES_EN

    assert len(LABEL_COLUMNS) == len(LABEL_NAMES_EN) == 6
