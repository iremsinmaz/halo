"""Router prompt (what the model may see) and the strict parser for its direct-JSON reply."""

from __future__ import annotations

import json
import re

from swarmsignal.schema import ACTIONS, PULL_STEPS, REWORK_COST, SEARCH_POLL, Agent, Episode

# Coarse post types the router sees; internal and interface changes both read as "update".
VISIBLE_KIND = {
    "contract": "update",
    "internal": "update",
    "deprecation": "deprecation",
    "completion": "completion",
    "fyi": "chatter",
}

SYSTEM = (
    "You route team board posts to one agent in a software team. For every candidate post choose one action:\n"
    "- notify: pushed into the agent's context now (costs its tokens now)\n"
    "- inbox: kept in the agent's personal feed, read when the agent pulls it (costs tokens only when read)\n"
    "- drop: not routed (the agent can still find it by searching the board for a module by exact name)\n"
    "and a priority 0-100 (higher is delivered first when the budget is tight).\n"
    "Reply with one JSON object and nothing else:\n"
    '{"decisions": [{"post_id": "p1", "action": "notify", "priority": 90}, ...]}\n'
    "Give exactly one decision for every candidate post."
)


def render_rules(budget: int) -> str:
    return (
        f"- A change to a module's interface affects every module that depends on it, directly or transitively. "
        f"Internal changes with no interface impact affect nobody.\n"
        f"- Only the newest version of a module's interface matters; an older version's post is superseded.\n"
        f"- The agent integrates one direct dependency per step, in the listed order, one time unit per step. "
        f"Integrating against an outdated interface costs {REWORK_COST} extra time units.\n"
        f"- The agent reads its inbox right before steps {' and '.join(map(str, PULL_STEPS))}. Before integrating a "
        f"dependency it has heard nothing about, it searches the board for that dependency's exact name.\n"
        f"- A blocked agent cannot start until it learns its blocker is complete; while blocked it checks its inbox "
        f"and searches the board every {SEARCH_POLL} time units.\n"
        f"- The agent's communication budget is {budget} tokens; notifications, inbox reads and searches all count."
    )


def build_messages(ep: Episode, agent: Agent, budget: int) -> list[dict]:
    """Chat messages for routing every board post to `agent`. Holds no fact, cluster, version flag or outcome."""
    graph = "\n".join(
        f"- {m.name}" + (f" depends on {', '.join(m.deps)}" if m.deps else " (no dependencies)") for m in ep.modules
    )
    card = (
        f"Name: {agent.name}\nWorking on: {agent.target}\n"
        f"Steps (dependency integrated per step): {', '.join(f'{i}. {d}' for i, d in enumerate(agent.steps, 1))}\n"
        f"Deadline: finish within {agent.deadline} time units (including one release step)\n"
        f"Blocked on: {agent.blocker or 'nothing'}"
    )
    posts = "\n".join(
        f"[{p.id}] ({VISIBLE_KIND[p.kind]}, by {p.author}, {p.tokens} tokens) {p.text}" for p in ep.posts
    )
    user = (
        f"# Project modules\n{graph}\n\n# Rules\n{render_rules(budget)}\n\n# Agent\n{card}\n\n"
        f"# Candidate posts (oldest first)\n{posts}\n\nReturn the JSON decisions object."
    )
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def parse_decisions(reply: str, post_ids: list[str]) -> tuple[dict, dict, str]:
    """(actions, priorities, error). Any schema violation makes the whole batch invalid: every post is dropped."""
    drop = (dict.fromkeys(post_ids, "drop"), dict.fromkeys(post_ids, 0))
    decoder, found = json.JSONDecoder(), None
    for m in re.finditer(r"\{", reply):
        try:
            obj, _ = decoder.raw_decode(reply, m.start())
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and isinstance(obj.get("decisions"), list):
            found = obj["decisions"]
    if found is None:
        return (*drop, "no JSON object with a decisions list")
    actions, priority = {}, {}
    for d in found:
        if not isinstance(d, dict) or not {"post_id", "action"} <= set(d):
            return (*drop, "a decision lacks post_id or action")
        pid, act, pr = d["post_id"], d["action"], d.get("priority", 0)
        if pid not in post_ids:
            return (*drop, f"unknown post id {pid!r}")
        if pid in actions:
            return (*drop, f"duplicate post id {pid!r}")
        if act not in ACTIONS:
            return (*drop, f"unknown action {act!r}")
        if not isinstance(pr, (int, float)) or isinstance(pr, bool) or not 0 <= pr <= 100:
            return (*drop, f"priority out of range for {pid}")
        actions[pid], priority[pid] = act, int(pr)
    missing = [pid for pid in post_ids if pid not in actions]
    if missing:
        return (*drop, f"no decision for {len(missing)} posts")
    return actions, priority, ""
