"""Train one approach: python scripts/train.py --config configs/<x>.yaml [--dry-run]."""

import argparse
import json
import tempfile
from pathlib import Path

from call_compliance.config import load_config, set_seed
from call_compliance.pipelines import TRAIN


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--dry-run", action="store_true", help="synthetic data + tiny model")
    args = parser.parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    if args.dry_run:
        with tempfile.TemporaryDirectory() as tmp:
            result = TRAIN[cfg["task"]](cfg, True, Path(tmp))
    else:
        result = TRAIN[cfg["task"]](cfg, False, Path(cfg["output_dir"]))
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str)[:4000])


if __name__ == "__main__":
    main()
