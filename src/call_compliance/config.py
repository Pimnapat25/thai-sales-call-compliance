"""Config loading and seeding."""

import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from transformers import set_seed as hf_set_seed


def load_config(path: str | Path) -> dict[str, Any]:
    """Read a YAML config file into a dict."""
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed: int) -> None:
    """Fix python, numpy, torch and transformers seeds."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    hf_set_seed(seed)
