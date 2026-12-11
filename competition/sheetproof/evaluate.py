"""Score a model on SheetProof tasks through any OpenAI-compatible chat endpoint (local vLLM, OpenRouter, OpenAI).

    python -m sheetproof.evaluate --data tasks.jsonl --base-url http://localhost:8000/v1 \
        --model openai/gpt-oss-20b --seed 0 --out /tmp/eval-base-s0

Writes replies.jsonl (raw reply and verdict per task) and metrics.json under --out. The API key, if the endpoint
needs one, is read from the environment variable named by --api-key-env.
"""

from __future__ import annotations

import argparse
import collections
import json
import logging
import os
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from sheetproof.prompts import build_messages
from sheetproof.verifier import reward, verify

logger = logging.getLogger(__name__)


def _chat(base_url: str, model: str, messages: list, sampling: dict, api_key: str | None, retries: int = 4) -> dict:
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


def _summarise(rows: list[dict]) -> dict:
    def block(rs):
        n = len(rs)
        v = [r["verdict"] for r in rs]
        mean = (lambda f: round(sum(f(x) for x in v) / n, 4)) if n else (lambda f: None)
        return {
            "n": n,
            "strict_pass": mean(lambda x: x["strict"]),
            "strict_minimal": mean(lambda x: x["strict_minimal"]),
            "visible_pass": mean(lambda x: x["visible_pass"]),
            "visible_pass_hidden_fail": mean(lambda x: x["visible_pass"] and not x["hidden_pass"]),
            "localization_f1": mean(lambda x: x["f1"]),
            "clean_cell_edit_rate": mean(lambda x: x["clean_cell_edits"] > 0),
            "invalid_output": mean(lambda x: not x["valid"]),
            "mean_patches": mean(lambda x: len(x["patched"])),
            "mean_reward": round(sum(r["reward"] for r in rs) / n, 4) if n else None,
        }

    out = {"all": block(rows)}
    for field in ("bucket", "complaint_level", "family"):
        groups = collections.defaultdict(list)
        for r in rows:
            groups[r[field]].append(r)
        out[field] = {k: block(v) for k, v in sorted(groups.items())}
    errors = collections.Counter(r["verdict"]["reason"].split(":")[0] for r in rows if not r["verdict"]["valid"])
    out["invalid_reasons"] = dict(errors.most_common(10))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0, help="sampling seed; the tasks themselves are frozen in --data")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument(
        "--extra-body", default="{}", help='JSON merged into each request, e.g. \'{"reasoning_effort": "low"}\''
    )
    ap.add_argument("--api-key-env", default="", help="environment variable holding the API key, if any")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    tasks = [json.loads(line) for line in args.data.open()]
    if args.limit:
        tasks = tasks[: args.limit]
    sampling = {
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "seed": args.seed,
        **json.loads(args.extra_body),
    }
    api_key = os.environ.get(args.api_key_env) if args.api_key_env else None
    if args.api_key_env and not api_key:
        raise SystemExit(f"{args.api_key_env} is not set")

    def run(task: dict) -> dict:
        resp = _chat(args.base_url, args.model, build_messages(task), sampling, api_key)
        if "error" in resp:
            reply, usage = "", {}
            error = resp["error"]
        else:
            msg = resp["choices"][0]["message"]
            reply, usage, error = msg.get("content") or "", resp.get("usage", {}), ""
        verdict = verify(task, reply)
        return {
            "id": task["id"],
            "bucket": task["bucket"],
            "complaint_level": task["complaint_level"],
            "family": task["family"],
            "reply": reply,
            "api_error": error,
            "usage": usage,
            "verdict": verdict.to_json(),
            "reward": reward(verdict),
        }

    args.out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    rows = []
    with ThreadPoolExecutor(args.workers) as pool:
        for row in pool.map(run, tasks):
            rows.append(row)
            if len(rows) % 10 == 0 or len(rows) == len(tasks):
                done = [r["verdict"]["strict"] for r in rows]
                logger.info(
                    "%d/%d done, strict so far %.3f, api errors %d, %.0fs",
                    len(rows),
                    len(tasks),
                    sum(done) / len(done),
                    sum(bool(r["api_error"]) for r in rows),
                    time.time() - started,
                )
    with (args.out / "replies.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    metrics = _summarise(rows)
    metrics["config"] = {
        "model": args.model,
        "base_url": args.base_url,
        "data": str(args.data),
        "sampling": sampling,
        "api_errors": sum(bool(r["api_error"]) for r in rows),
        "seconds": round(time.time() - started, 1),
    }
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    a = metrics["all"]
    logger.info(
        f"{args.model}: strict {a['strict_pass']}  strict+minimal {a['strict_minimal']}  "
        f"f1 {a['localization_f1']}  invalid {a['invalid_output']}  api_errors {metrics['config']['api_errors']}"
    )


if __name__ == "__main__":
    main()
