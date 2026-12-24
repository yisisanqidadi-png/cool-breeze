"""Runnable comparison script: B0 Naive vs B2 No-Preempt vs v0.1 (L0) vs v0.2 (Full Cascade)."""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

# Support direct execution without requiring editable .pth decoding on Windows CP936.
REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cool_breeze.cli import format_comparison_table, run_demo  # noqa: E402
from cool_breeze.core.runtime import ReplayConfig, load_replay_config  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Cool Breeze v0.2 Replay Demo")
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "replay_sim.yaml",
        help="Path to YAML replay configuration.",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="Optional override path for RawEvent JSONL trace.",
    )
    args = parser.parse_args()

    cfg = ReplayConfig()
    dataset = REPO_ROOT / "datasets" / "mini_burst_preemption.jsonl"
    if args.config is not None and args.config.exists():
        cfg, cfg_dataset = load_replay_config(args.config)
        if cfg_dataset is not None:
            dataset = cfg_dataset
    if args.dataset is not None:
        dataset = args.dataset

    naive, no_preempt, breeze_v01, full_v02 = asyncio.run(run_demo(dataset, config=cfg))
    print(format_comparison_table(naive, no_preempt, breeze_v01, full_v02, config=cfg))


if __name__ == "__main__":
    main()
