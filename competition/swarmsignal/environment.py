"""Deterministic worker rollout for one agent after one routing moment.

Given the router's action and priority for every post, the environment (never the model) enforces the agent's
communication budget, delivers notifications at time 0, serves inbox pulls before PULL_STEPS, runs exact-reference
board searches, and replays the agent's steps: a step that integrates a dependency without the latest interface news
of that dependency's upstream is reworked. The agent succeeds when it finishes by its deadline.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from swarmsignal.schema import PULL_STEPS, REWORK_COST, SEARCH_POLL, Agent, Episode, Post


@dataclass
class Outcome:
    success: bool
    finish: float
    rework: int
    tokens: int  # notification + inbox + search tokens the agent read
    notify_tokens: int = 0
    inbox_tokens: int = 0
    search_tokens: int = 0
    stale_steps: list = field(default_factory=list)  # modules whose news arrived too late


def broadcast_tokens(ep: Episode) -> int:
    """Tokens one agent reads when every post is pushed to it: the reference for budgets."""
    return sum(p.tokens for p in ep.posts)


def required_facts(ep: Episode, agent: Agent) -> list[tuple[int, set[str]]]:
    """For each step (1-based), the facts the agent must know before it: the latest interface fact of every module
    upstream of that step's dependency."""
    latest: dict[str, tuple[int, str]] = {}
    for p in ep.posts:
        if p.interface and p.fact and (p.module not in latest or p.version > latest[p.module][0]):
            latest[p.module] = (p.version, p.fact)
    out = []
    for i, dep in enumerate(agent.steps, start=1):
        out.append((i, {latest[m][1] for m in ep.upstream(dep) if m in latest}))
    return out


def rollout(ep: Episode, agent: Agent, actions: dict[str, str], priority: dict[str, int], budget: float) -> Outcome:
    """Replay one agent. `actions` maps post id to notify/inbox/drop (missing ids count as drop)."""
    posts = {p.id: p for p in ep.posts}
    known: dict[str, float] = {p.fact: 0.0 for p in ep.posts if p.author == agent.name and p.fact}
    spent = 0
    out = Outcome(False, math.inf, 0, 0)

    seen_modules: set[str] = {p.module for p in ep.posts if p.author == agent.name}

    def learn(p: Post, t: float) -> None:
        seen_modules.add(p.module)
        if p.fact and known.get(p.fact, math.inf) > t:
            known[p.fact] = t

    order = sorted(posts, key=lambda pid: (-priority.get(pid, 0), int(pid[1:])))
    inbox = []
    for pid in order:
        act = actions.get(pid, "drop")
        if act == "notify" and spent + posts[pid].tokens <= budget:
            spent += posts[pid].tokens
            out.notify_tokens += posts[pid].tokens
            learn(posts[pid], 0.0)
        elif act in ("notify", "inbox"):  # a notification over budget falls back to the inbox
            inbox.append(pid)

    def pull(t: float) -> None:
        nonlocal spent
        for pid in list(inbox):
            if spent + posts[pid].tokens <= budget:
                spent += posts[pid].tokens
                out.inbox_tokens += posts[pid].tokens
                learn(posts[pid], t)
                inbox.remove(pid)

    def search(module: str, t: float) -> None:
        """Exact-reference board search for `module`: the agent reads every post that names it, if affordable."""
        nonlocal spent
        hits = [p for p in ep.posts if p.module == module]
        cost = sum(p.tokens for p in hits)
        if hits and spent + cost <= budget:
            spent += cost
            out.search_tokens += cost
            for p in hits:
                learn(p, t)

    # blocked start: while waiting, the agent reads its inbox and searches the board for its blocker every
    # SEARCH_POLL units
    t = 0.0
    if agent.blocker:
        done = f"done:{agent.blocker}"
        while known.get(done, math.inf) > t and t < agent.deadline + 4:
            t += SEARCH_POLL
            pull(t)
            search(agent.blocker, t)
        if known.get(done, math.inf) > t:
            out.tokens = spent
            return out
    pulled = set()
    for step, facts in required_facts(ep, agent):
        if step in PULL_STEPS and step not in pulled:
            pulled.add(step)
            pull(t)
        dep = agent.steps[step - 1]
        if dep not in seen_modules:
            search(dep, t)  # with no news on its direct dependency, the agent looks it up by name
        late = [f for f in facts if known.get(f, math.inf) > t]
        if late:
            out.rework += 1
            out.stale_steps.append(dep)
            t += REWORK_COST
            for f in late:  # the failed integration reveals the change
                known[f] = t
        t += 1
    t += 1  # release step
    out.finish = t
    out.success = t <= agent.deadline
    out.tokens = spent
    return out
