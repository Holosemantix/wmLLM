"""Preflight the closed Sim-CoT snapshot, or validate and append a review."""

import argparse
import json
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from wmllm.dataset.cot.audit.trajectory_pools import review_snapshot
from wmllm.dataset.cot.backfill import backfill_trajectory_pools
from wmllm.paths import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=ROOT / "work")
    parser.add_argument("--apply", action="store_true", help="Publish after preflight")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--review", type=Path, help="One ReviewDecision JSON file")
    mode.add_argument("--validate-reviews", action="store_true")
    args = parser.parse_args()
    if args.review or args.validate_reviews:
        record = json.loads(args.review.read_bytes()) if args.review else None
        rows = review_snapshot(args.work, record, apply=args.apply)
        print("Reviewed trajectories:", sum("review" in row for row in rows))
    else:
        summary = backfill_trajectory_pools(args.work, apply=args.apply)
        print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
