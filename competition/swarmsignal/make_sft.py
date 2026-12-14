"""Write SFT rows (router prompt -> oracle decisions as direct JSON) from frozen train episodes.

python -m swarmsignal.make_sft --data train.jsonl --limit 600 --out sft.jsonl
"""

from __future__ import annotations

import argparse
import json
import logging
import random
from pathlib import Path

from swarmsignal.environment import broadcast_tokens
from swarmsignal.oracle import label_episode
from swarmsignal.router import build_messages
from swarmsignal.schema import Episode

logger = logging.getLogger(__name__)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    rows = []
    for line in args.data.open():
        ep = Episode.from_json(json.loads(line))
        labels = label_episode(ep)
        budget = int(0.25 * broadcast_tokens(ep))
        for agent in ep.agents:
            lab = labels[agent.name]
            answer = {
                "decisions": [
                    {"post_id": p.id, "action": lab["actions"][p.id], "priority": lab["priority"][p.id]}
                    for p in ep.posts
                ]
            }
            messages = build_messages(ep, agent, budget)
            messages.append({"role": "assistant", "content": json.dumps(answer, separators=(",", ":"))})
            rows.append({"episode": ep.id, "agent": agent.name, "messages": messages})
    # Oracle labels are ~93% drop; keep only rows that carry a notify so the router learns to route.
    rng = random.Random(args.seed)
    routed = [r for r in rows if '"action":"notify"' in r["messages"][-1]["content"]]
    logger.info("%d of %d rows carry a notify", len(routed), len(rows))
    rows = routed
    rng.shuffle(rows)
    if args.limit:
        rows = rows[: args.limit]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    logger.info("wrote %d SFT rows to %s", len(rows), args.out)


if __name__ == "__main__":
    main()
