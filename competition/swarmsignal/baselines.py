"""Non-learned routing arms: pull-only, broadcast and a lexical/artifact-overlap router."""

from __future__ import annotations

import re

from swarmsignal.schema import Agent, Episode

_WORD = re.compile(r"[a-z0-9_]+")


def pull_only(ep: Episode, agent: Agent) -> tuple[dict, dict]:
    return {p.id: "drop" for p in ep.posts}, {p.id: 0 for p in ep.posts}


def broadcast(ep: Episode, agent: Agent) -> tuple[dict, dict]:
    """Every post is a notification; under a budget the most recent ones arrive first."""
    return {p.id: "notify" for p in ep.posts}, {p.id: min(100, int(p.id[1:])) for p in ep.posts}


def lexical(ep: Episode, agent: Agent) -> tuple[dict, dict]:
    """Notify posts about a module the agent names (target, steps, blocker); inbox posts sharing a name token with
    them; drop the rest. Priority is the word overlap with the agent's module names."""
    names = {agent.target, *agent.steps, *([agent.blocker] if agent.blocker else [])}
    vocab = {w for n in names for w in n.split("-")} | names
    actions, priority = {}, {}
    for p in ep.posts:
        words = set(_WORD.findall(p.text.lower())) | set(p.module.split("-"))
        overlap = len(vocab & words)
        if p.module in names or any(n in p.text for n in names):
            actions[p.id], priority[p.id] = "notify", min(100, 60 + 5 * overlap)
        elif overlap:
            actions[p.id], priority[p.id] = "inbox", min(59, 20 + 5 * overlap)
        else:
            actions[p.id], priority[p.id] = "drop", 0
    return actions, priority
