"""Majority vote over prediction files: python scripts/vote.py --config configs/vote.yaml."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from call_compliance import LABEL_COLUMNS
from call_compliance.config import load_config, set_seed
from call_compliance.vote import majority_vote


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--dry-run", action="store_true", help="random prediction tables")
    args = parser.parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    if args.dry_run:
        d, rng = cfg["dry_run"], np.random.default_rng(cfg["seed"])
        ids = [f"call-{i:04d}" for i in range(d["n_rows"])]
        frames = [
            pd.DataFrame(
                rng.integers(0, 2, (d["n_rows"], len(LABEL_COLUMNS))).astype(bool),
                columns=LABEL_COLUMNS,
            ).assign(id=ids)
            for _ in range(d["n_files"])
        ]
    else:
        frames = [pd.read_csv(p) for p in cfg["inputs"]]
    voted = majority_vote(frames)
    if args.dry_run:
        print(f"dry run: voted {len(voted)} rows from {len(frames)} files")
        return
    Path(cfg["output_csv"]).parent.mkdir(parents=True, exist_ok=True)
    voted.to_csv(cfg["output_csv"], index=False, encoding="utf-8")
    print(f"wrote {len(voted)} rows to {cfg['output_csv']}")


if __name__ == "__main__":
    main()
