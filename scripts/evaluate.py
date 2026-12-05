"""Evaluate one approach: python scripts/evaluate.py --config configs/<x>.yaml [--dry-run].

Reads the artefacts that scripts/train.py wrote to `output_dir`. With --dry-run it first
trains a tiny model on synthetic data in a temporary folder, then evaluates that.
"""

import argparse
import json
import tempfile
from pathlib import Path

from call_compliance.config import load_config, set_seed
from call_compliance.pipelines import EVALUATE, TRAIN


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--dry-run", action="store_true", help="synthetic data + tiny model")
    args = parser.parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    if args.dry_run:
        with tempfile.TemporaryDirectory() as tmp:
            TRAIN[cfg["task"]](cfg, True, Path(tmp))
            report = EVALUATE[cfg["task"]](cfg, True, Path(tmp))
    else:
        report = EVALUATE[cfg["task"]](cfg, False, Path(cfg["output_dir"]))
    print(json.dumps(report, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
