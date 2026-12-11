"""Write a split of SheetProof tasks to JSONL.

python -m sheetproof.build_dataset --split pilot --single 30 --chain 30 --latent 30 --multi 30 --out /tmp/pilot.jsonl
"""

from __future__ import annotations

import argparse
import collections
import json
import logging
from pathlib import Path

from sheetproof.generator import generate

logger = logging.getLogger(__name__)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", required=True, choices=["train", "validation", "eval", "pilot"])
    ap.add_argument("--single", type=int, default=0)
    ap.add_argument("--chain", type=int, default=0)
    ap.add_argument("--latent", type=int, default=0)
    ap.add_argument("--multi", type=int, default=0)
    ap.add_argument("--start-seed", type=int, default=0)
    ap.add_argument(
        "--exclude",
        type=Path,
        nargs="*",
        default=[],
        help="JSONL files whose canonical workbooks must not appear in this split",
    )
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    banned = set()
    for path in args.exclude:
        banned.update(json.loads(line)["canonical_hash"] for line in path.open())
    counts = {"single": args.single, "chain": args.chain, "latent": args.latent, "multi": args.multi}
    tasks = generate(args.split, {k: v for k, v in counts.items() if v}, args.start_seed)
    clash = [t.id for t in tasks if t.canonical_hash in banned]
    if clash:
        raise SystemExit(f"{len(clash)} tasks share a canonical workbook with an excluded split: {clash[:5]}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as f:
        for t in tasks:
            f.write(json.dumps(t.to_json()) + "\n")
    mix = collections.Counter((t.family, t.bucket) for t in tasks)
    kinds = collections.Counter(b.mutation for t in tasks for b in t.bugs)
    logger.info(f"wrote {len(tasks)} tasks to {args.out}")
    logger.info("family x bucket: %s", dict(sorted(mix.items())))
    logger.info("mutations: %s", dict(kinds.most_common()))


if __name__ == "__main__":
    main()
