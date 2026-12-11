"""Run routing arms on frozen ProjectDAG episodes and report task success at fixed worker-communication budgets.

    python -m swarmsignal.evaluate --data eps.jsonl --arms pull,broadcast,lexical,oracle,model \
        --base-url http://localhost:8000/v1 --model openai/gpt-oss-20b --seed 0 --out /tmp/ss-eval

The model sees each agent's routing prompt once, stated with the B25 budget; its decisions are replayed at every
budget. Budgets are fractions of the tokens one agent reads under unbudgeted broadcast, enforced by the environment.
Router inference tokens and latency are reported apart from worker tokens.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import statistics
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from swarmsignal.baselines import broadcast, lexical, pull_only
from swarmsignal.environment import broadcast_tokens, rollout
from swarmsignal.generator import generate
from swarmsignal.oracle import label_episode
from swarmsignal.router import build_messages, parse_decisions
from swarmsignal.schema import Episode

logger = logging.getLogger(__name__)

BUDGETS = (0.10, 0.25, 0.50, 1.00)
PROMPT_BUDGET = 0.25
BASELINES = {"pull": pull_only, "broadcast": broadcast, "lexical": lexical}


def chat(base_url: str, model: str, messages: list, sampling: dict, api_key: str | None, retries: int = 4) -> dict:
    """One chat completion from an OpenAI-compatible endpoint; returns the JSON body or {"error": ...}."""
    body = json.dumps({"model": model, "messages": messages, **sampling}).encode()
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    for attempt in range(retries + 1):
        req = urllib.request.Request(f"{base_url.rstrip('/')}/chat/completions", body, headers)
        try:
            with urllib.request.urlopen(req, timeout=600) as resp:
                return json.load(resp)
        except (urllib.error.URLError, TimeoutError) as err:
            status = getattr(err, "code", None)
            if attempt == retries or (status is not None and status < 500 and status != 429):
                detail = err.read().decode()[:500] if hasattr(err, "read") else ""
                return {"error": f"{err} {detail}".strip()}
            time.sleep(2**attempt)
    raise AssertionError("unreachable")


def _model_decisions(args, episodes: list[Episode]) -> dict:
    """(episode id, agent) -> {"actions", "priority", "error", "usage", "latency"} from the model under test."""
    sampling = {
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "seed": args.seed,
        **json.loads(args.extra_body),
    }
    api_key = os.environ.get(args.api_key_env) if args.api_key_env else None
    if args.api_key_env and not api_key:
        raise SystemExit(f"{args.api_key_env} is not set")
    jobs = [(ep, a) for ep in episodes for a in ep.agents]

    def run(job):
        ep, agent = job
        budget = int(PROMPT_BUDGET * broadcast_tokens(ep))
        started = time.time()
        resp = chat(args.base_url, args.model, build_messages(ep, agent, budget), sampling, api_key)
        latency = time.time() - started
        reply = "" if "error" in resp else (resp["choices"][0]["message"].get("content") or "")
        actions, priority, error = parse_decisions(reply, [p.id for p in ep.posts])
        return (ep.id, agent.name), {
            "actions": actions,
            "priority": priority,
            "error": resp.get("error") or error,
            "api_error": "error" in resp,
            "usage": resp.get("usage", {}),
            "latency": latency,
            "reply": reply,
        }

    out = {}
    with ThreadPoolExecutor(args.workers) as pool:
        for i, (k, v) in enumerate(pool.map(run, jobs), start=1):
            out[k] = v
            if i % 20 == 0 or i == len(jobs):
                bad = sum(bool(x["error"]) for x in out.values())
                logger.info("model: %d/%d batches, invalid %d", i, len(jobs), bad)
    return out


def evaluate(episodes: list[Episode], arms: list[str], model_out: dict | None) -> tuple[dict, list[dict]]:
    """Metrics per arm and budget, plus one row per (episode, agent, arm, budget)."""
    rows = []
    for ep in episodes:
        oracle = label_episode(ep)
        total = broadcast_tokens(ep)
        fact_of = {p.id: p.fact for p in ep.posts}
        for agent in ep.agents:
            lab = oracle[agent.name]
            critical = {f for f, a in lab["facts"].items() if a == "notify"}
            useful = {f for f, a in lab["facts"].items() if a != "drop"}
            for arm in arms:
                error, extra = "", {}
                if arm == "oracle":
                    actions, priority = lab["actions"], lab["priority"]
                elif arm == "model":
                    m = model_out[(ep.id, agent.name)]
                    actions, priority, error = m["actions"], m["priority"], m["error"]
                    extra = {
                        "router_tokens": m["usage"].get("completion_tokens", 0),
                        "router_prompt_tokens": m["usage"].get("prompt_tokens", 0),
                        "latency": m["latency"],
                    }
                else:
                    actions, priority = BASELINES[arm](ep, agent)
                notified = [pid for pid, a in actions.items() if a == "notify"]
                notified_facts = {fact_of[pid] for pid in notified}
                for frac in BUDGETS:
                    o = rollout(ep, agent, actions, priority, frac * total)
                    rows.append(
                        {
                            "episode": ep.id,
                            "agent": agent.name,
                            "arm": arm,
                            "budget": frac,
                            "success": o.success,
                            "worker_tokens": o.tokens / total,
                            "rework": o.rework,
                            "invalid": bool(error),
                            "critical_recall": (len(critical & notified_facts) / len(critical)) if critical else None,
                            "notify_precision": (sum(fact_of[p] in useful for p in notified) / len(notified))
                            if notified
                            else None,
                            "notified": len(notified),
                            **extra,
                        }
                    )
    return _summarise(rows, arms), rows


def _summarise(rows: list[dict], arms: list[str]) -> dict:
    def mean(xs):
        xs = [x for x in xs if x is not None]
        return round(statistics.mean(xs), 4) if xs else None

    out = {}
    for arm in arms:
        out[arm] = {}
        for frac in BUDGETS:
            rs = [r for r in rows if r["arm"] == arm and r["budget"] == frac]
            out[arm][f"B{int(frac * 100)}"] = {
                "success": mean(r["success"] for r in rs),
                "worker_tokens": mean(r["worker_tokens"] for r in rs),
                "critical_recall": mean(r["critical_recall"] for r in rs),
                "notify_precision": mean(r["notify_precision"] for r in rs),
                "rework_per_agent": mean(r["rework"] for r in rs),
                "invalid": mean(r["invalid"] for r in rs),
                "n": len(rs),
            }
        if arm == "model":
            rs = [r for r in rows if r["arm"] == arm and r["budget"] == PROMPT_BUDGET]
            out[arm]["router"] = {
                "completion_tokens": mean(r["router_tokens"] for r in rs),
                "prompt_tokens": mean(r["router_prompt_tokens"] for r in rs),
                "latency_s": mean(r["latency"] for r in rs),
            }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, help="frozen episodes (JSONL); omit with --generate")
    ap.add_argument("--generate", type=int, default=0, help="generate this many pilot episodes instead of --data")
    ap.add_argument("--arms", default="pull,broadcast,lexical,oracle")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--base-url", default="")
    ap.add_argument("--model", default="")
    ap.add_argument("--seed", type=int, default=0, help="model sampling seed; episodes come frozen from --data")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--extra-body", default="{}")
    ap.add_argument("--api-key-env", default="")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    if args.data:
        episodes = [Episode.from_json(json.loads(line)) for line in args.data.open()]
    elif args.generate:
        episodes = generate("pilot", args.generate)
    else:
        raise SystemExit("give --data or --generate")
    arms = args.arms.split(",")
    model_out = None
    if "model" in arms:
        if not (args.base_url and args.model):
            raise SystemExit("the model arm needs --base-url and --model")
        model_out = _model_decisions(args, episodes)
    metrics, rows = evaluate(episodes, arms, model_out)
    metrics["config"] = {
        "episodes": len(episodes),
        "batches": sum(len(e.agents) for e in episodes),
        "model": args.model,
        "seed": args.seed,
        "extra_body": json.loads(args.extra_body),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    with (args.out / "rows.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    if model_out:
        with (args.out / "replies.jsonl").open("w") as f:
            for (eid, agent), v in model_out.items():
                f.write(
                    json.dumps(
                        {
                            "episode": eid,
                            "agent": agent,
                            "reply": v["reply"],
                            "error": v["error"],
                            "usage": v["usage"],
                            "latency": v["latency"],
                        }
                    )
                    + "\n"
                )
    header = f"{'arm':10s} " + " ".join(f"{'B' + str(int(b * 100)):>13s}" for b in BUDGETS)
    logger.info("%s\n%s", "success / worker-token share", header)
    for arm in arms:
        logger.info(
            "%-10s %s",
            arm,
            " ".join(
                f"{metrics[arm][f'B{int(b * 100)}']['success']:>6.3f}/{metrics[arm][f'B{int(b * 100)}']['worker_tokens']:<6.2f}"
                for b in BUDGETS
            ),
        )


if __name__ == "__main__":
    main()
