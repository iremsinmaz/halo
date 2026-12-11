"""Counterfactual oracle: labels each post for each agent by what delivering it changes downstream.

Posts that carry the same fact form one cluster; only its shortest post (the representative) can be worth sending.
For every fact an agent's steps or blocker require, the agent is replayed with every other required fact notified and
this fact notified, put in the inbox, or dropped, with no budget. The cheapest action that keeps the best outcome
wins. Everything else (superseded versions, internal changes, chatter, other agents' news, reposts) is dropped.
"""

from __future__ import annotations

import math

from swarmsignal.environment import Outcome, required_facts, rollout
from swarmsignal.schema import Agent, Episode


def _representatives(ep: Episode) -> dict[str, str]:
    """Fact -> id of its shortest post (earliest on ties)."""
    reps: dict[str, tuple[int, int, str]] = {}
    for p in ep.posts:
        if p.fact:
            key = (p.tokens, int(p.id[1:]), p.id)
            if p.fact not in reps or key < reps[p.fact]:
                reps[p.fact] = key
    return {f: v[2] for f, v in reps.items()}


def required(ep: Episode, agent: Agent) -> set[str]:
    facts = set().union(*(f for _, f in required_facts(ep, agent))) if agent.steps else set()
    if agent.blocker:
        facts.add(f"done:{agent.blocker}")
    return {f for f in facts if any(p.fact == f for p in ep.posts)}


def _score(o: Outcome) -> tuple:
    return (o.success, -o.finish if math.isfinite(o.finish) else -1e9, -o.rework, -o.tokens)


def label_agent(ep: Episode, agent: Agent) -> tuple[dict[str, str], dict[str, int], dict[str, str]]:
    """(actions, priorities, fact label) for one agent; fact label is notify/inbox/drop per required fact."""
    reps = _representatives(ep)
    need = required(ep, agent)
    actions = {p.id: "drop" for p in ep.posts}
    priority = {p.id: 0 for p in ep.posts}
    fact_label: dict[str, str] = {}
    for fact in sorted(need):
        rep = reps[fact]
        base = {reps[f]: "notify" for f in need if f != fact}
        results = {}
        for act in ("notify", "inbox", "drop"):
            trial = dict(base)
            if act != "drop":
                trial[rep] = act
            results[act] = _score(rollout(ep, agent, trial, {}, math.inf))
        best = max(results.values())
        choice = next(a for a in ("drop", "inbox", "notify") if results[a] == best)
        fact_label[fact] = choice
        if choice != "drop":
            actions[rep] = choice
            priority[rep] = 90 if choice == "notify" else 50
    # among notifications, the earlier a fact is needed, the higher its priority
    first_step = {}
    for step, facts in required_facts(ep, agent):
        for f in facts:
            first_step.setdefault(f, step)
    if agent.blocker:
        first_step[f"done:{agent.blocker}"] = 0
    for fact, choice in fact_label.items():
        if choice != "drop":
            priority[reps[fact]] += max(0, 9 - first_step.get(fact, 9))
    return actions, priority, fact_label


def label_episode(ep: Episode) -> dict[str, dict]:
    """Agent name -> {"actions", "priority", "facts"}."""
    out = {}
    for a in ep.agents:
        actions, priority, facts = label_agent(ep, a)
        out[a.name] = {"actions": actions, "priority": priority, "facts": facts}
    return out
