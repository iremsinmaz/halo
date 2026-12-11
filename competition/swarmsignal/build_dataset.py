"""Write a frozen split of ProjectDAG episodes to JSONL.

python -m swarmsignal.build_dataset --split pilot --count 12 --out /tmp/swarmsignal/pilot.jsonl
"""

from __future__ import annotations

import argparse
import json
import logging
import statistics
from pathlib import Path

from swarmsignal.generator import generate

logger = logging.getLogger(__name__)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", required=True, choices=["train", "validation", "eval", "pilot"])
    ap.add_argument("--count", type=int, required=True)
    ap.add_argument("--start-seed", type=int, default=0)
    ap.add_argument(
        "--exclude",
        type=Path,
        nargs="*",
        default=[],
        help="JSONL files whose canonical episodes must not appear in this split",
    )
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    banned = set()
    for path in args.exclude:
        banned.update(json.loads(line)["meta"]["canonical_hash"] for line in path.open())
    episodes = generate(args.split, args.count, args.start_seed)
    clash = [e.id for e in episodes if e.meta["canonical_hash"] in banned]
    if clash:
        raise SystemExit(f"{len(clash)} episodes share a canonical episode with an excluded split: {clash[:5]}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as f:
        for e in episodes:
            f.write(json.dumps(e.to_json()) + "\n")
    logger.info(
        "wrote %d episodes (%d routing batches) to %s; posts/episode %.1f",
        len(episodes),
        sum(len(e.agents) for e in episodes),
        args.out,
        statistics.mean(len(e.posts) for e in episodes),
    )


if __name__ == "__main__":
    main()
