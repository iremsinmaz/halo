import json
import math
import re

import pytest
from swarmsignal.baselines import broadcast, lexical, pull_only
from swarmsignal.environment import broadcast_tokens, required_facts, rollout
from swarmsignal.generator import generate, generate_episode
from swarmsignal.oracle import label_agent, required
from swarmsignal.router import build_messages, parse_decisions
from swarmsignal.schema import Episode

EPISODES = generate("pilot", 12)


def test_generation_is_deterministic_and_round_trips():
    a, b = generate_episode(3, "pilot"), generate_episode(3, "pilot")
    assert json.dumps(a.to_json(), sort_keys=True) == json.dumps(b.to_json(), sort_keys=True)
    assert Episode.from_json(json.loads(json.dumps(a.to_json()))).to_json() == a.to_json()


def test_full_information_succeeds_for_every_agent():
    for ep in EPISODES:
        for agent in ep.agents:
            acts, pr = broadcast(ep, agent)
            assert rollout(ep, agent, acts, pr, math.inf).success, (ep.id, agent.name)


def test_oracle_is_counterfactual_dropping_a_notify_fact_hurts():
    checked = 0
    for ep in EPISODES:
        for agent in ep.agents:
            actions, priority, facts = label_agent(ep, agent)
            full = rollout(ep, agent, actions, priority, math.inf)
            assert full.success
            for fact, label in facts.items():
                if label != "notify":
                    continue
                rep = next(
                    pid
                    for pid, a in actions.items()
                    if a == "notify" and next(p for p in ep.posts if p.id == pid).fact == fact
                )
                worse = rollout(ep, agent, {**actions, rep: "drop"}, priority, math.inf)
                assert (worse.success, -worse.finish) < (full.success, -full.finish) or worse.tokens > full.tokens
                checked += 1
    assert checked > 20


def test_oracle_sends_at_most_one_post_per_fact_and_never_a_superseded_one():
    for ep in EPISODES:
        latest = {}
        for p in ep.posts:
            if p.interface:
                latest[p.module] = max(latest.get(p.module, 0), p.version)
        for agent in ep.agents:
            actions, _, _ = label_agent(ep, agent)
            sent = [p for p in ep.posts if actions[p.id] != "drop"]
            assert len({p.fact for p in sent}) == len(sent), "two posts of one fact routed"
            for p in sent:
                assert not (p.interface and p.version < latest[p.module]), "superseded post routed"
                assert p.kind not in ("internal", "fyi")
                assert p.author != agent.name


def test_oracle_beats_every_baseline_at_b25_and_lexical_does_not_close_the_gap():
    def rate(policy):
        wins = []
        for ep in EPISODES:
            for agent in ep.agents:
                acts, pr = policy(ep, agent)
                wins.append(rollout(ep, agent, acts, pr, 0.25 * broadcast_tokens(ep)).success)
        return sum(wins) / len(wins)

    oracle = rate(lambda ep, a: label_agent(ep, a)[:2])
    base = {name: rate(p) for name, p in (("pull", pull_only), ("broadcast", broadcast), ("lexical", lexical))}
    assert all(oracle > v for v in base.values())
    assert oracle - base["lexical"] >= 0.15


def test_budget_is_enforced_by_the_environment():
    ep = EPISODES[0]
    total = broadcast_tokens(ep)
    for agent in ep.agents:
        acts, pr = broadcast(ep, agent)
        for frac in (0.1, 0.25, 0.5):
            assert rollout(ep, agent, acts, pr, frac * total).tokens <= frac * total


def test_prompt_leaks_no_hidden_state():
    markers = ("contract:", "internal:", "done:", "fyi:", "interface=", "version=")
    words = ("fact", "critical", "oracle", "cluster", "redundant")
    for ep in EPISODES[:4]:
        for agent in ep.agents:
            text = "\n".join(m["content"] for m in build_messages(ep, agent, 150)).lower()
            for marker in markers:
                assert marker not in text, marker
            seen = set(re.findall(r"[a-z]+", text))
            for word in words:
                assert word not in seen, word
            for p in ep.posts:
                if p.kind == "internal":
                    assert "(update," in text and "(internal," not in text


def test_required_facts_follow_the_graph_transitively():
    for ep in EPISODES:
        for agent in ep.agents:
            for step, facts in required_facts(ep, agent):
                upstream = ep.upstream(agent.steps[step - 1])
                assert all(f.split(":")[1] in upstream for f in facts)
            assert all(f.startswith(("contract:", "done:")) for f in required(ep, agent))


@pytest.mark.parametrize(
    "reply,error",
    [
        ("nothing", "no JSON"),
        ('{"decisions": [{"post_id": "p999", "action": "drop"}]}', "unknown post id"),
        ('{"decisions": [{"post_id": "p1", "action": "drop"}, {"post_id": "p1", "action": "drop"}]}', "duplicate"),
        ('{"decisions": [{"post_id": "p1", "action": "shout"}]}', "unknown action"),
        ('{"decisions": [{"post_id": "p1", "action": "drop", "priority": 101}]}', "priority"),
        ('{"decisions": [{"post_id": "p1", "action": "drop"}]}', "no decision for"),
    ],
)
def test_invalid_batches_drop_everything(reply, error):
    ids = [p.id for p in EPISODES[0].posts]
    actions, priority, err = parse_decisions(reply, ids)
    assert error in err and set(actions.values()) == {"drop"} and len(actions) == len(ids)


def test_valid_batch_parses():
    ids = [p.id for p in EPISODES[0].posts]
    reply = "ok " + json.dumps({"decisions": [{"post_id": i, "action": "inbox", "priority": 40} for i in ids]})
    actions, priority, err = parse_decisions(reply, ids)
    assert not err and set(actions.values()) == {"inbox"} and set(priority.values()) == {40}


def test_split_hashes_do_not_overlap():
    train = {e.meta["canonical_hash"] for e in generate("train", 60)}
    evals = {e.meta["canonical_hash"] for e in generate("eval", 60)}
    assert len(train) == 60 and not train & evals
