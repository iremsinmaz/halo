"""ProjectDAG episodes: a module graph, the agents working on it and the board posts waiting to be routed.

The graph has three layers (core libraries, services, clients) whose names share domain prefixes, so that a post
about `billing-worker` looks lexically close to an agent working on `billing-ui` while mattering only through the
graph. Posts include interface changes, superseded versions, redundant reposts, internal-only changes, completions
and chatter.
"""

from __future__ import annotations

import hashlib
import json
import random

from swarmsignal.schema import Agent, Episode, Module, Post

DOMAINS = [
    "auth",
    "billing",
    "orders",
    "search",
    "catalog",
    "payments",
    "users",
    "notify",
    "inventory",
    "shipping",
    "pricing",
    "reports",
]
CORE = ["sdk", "schema", "client", "lib"]
SERVICE = ["api", "service", "worker", "gateway"]
CLIENT = ["ui", "app", "dashboard", "portal"]
PEOPLE = [
    "ana",
    "ben",
    "chen",
    "dara",
    "eli",
    "femi",
    "gus",
    "hana",
    "ivo",
    "juno",
    "kai",
    "lena",
    "milo",
    "nia",
    "omar",
    "pia",
    "quinn",
    "rosa",
    "sami",
    "tara",
]
FIELDS = [
    "amount",
    "user_id",
    "currency",
    "status",
    "created_at",
    "sku",
    "region",
    "limit",
    "cursor",
    "token",
    "price",
    "quantity",
    "email",
    "locale",
    "order_id",
    "plan",
]
ENDPOINTS = [
    "/charge",
    "/refund",
    "/lookup",
    "/sessions",
    "/items",
    "/quote",
    "/search",
    "/users",
    "/batch",
    "/status",
    "/events",
    "/export",
]


def _tokens(text: str) -> int:
    return int(len(text.split()) * 1.3) + 12


def _graph(rng: random.Random, split: str) -> list[Module]:
    n_dom = rng.randint(4, 6) if split == "train" else rng.randint(5, 7)
    domains = rng.sample(DOMAINS, n_dom)
    core = [Module(f"{d}-{rng.choice(CORE)}", 0, []) for d in domains]
    services = []
    for i, d in enumerate(domains):
        others = [c.name for j, c in enumerate(core) if j != i]
        deps = [core[i].name, *rng.sample(others, rng.randint(1, 2))]
        services.append(Module(f"{d}-{rng.choice(SERVICE)}", 1, deps))
    # a second service in some domains: a lexical neighbour with unrelated dependencies
    for d in rng.sample(domains, rng.randint(1, 2)):
        name = f"{d}-{rng.choice([s for s in SERVICE if f'{d}-{s}' not in {m.name for m in services}])}"
        services.append(Module(name, 1, rng.sample([c.name for c in core], 2)))
    clients = []
    for d in rng.sample(domains, min(len(domains), rng.randint(3, 5))):
        deps = rng.sample([s.name for s in services], rng.randint(2, 3))
        clients.append(Module(f"{d}-{rng.choice(CLIENT)}", 2, deps))
    return core + services + clients


def _agents(rng: random.Random, modules: list[Module], split: str) -> list[Agent]:
    workable = [m for m in modules if m.layer > 0 and len(m.deps) >= 2]
    n = min(len(workable), rng.randint(8, 12) if split == "train" else rng.randint(9, 14))
    people = rng.sample(PEOPLE, n)
    agents = []
    for person, m in zip(people, rng.sample(workable, n)):  # noqa: B905 -- n <= both lengths
        steps = rng.sample(m.deps, len(m.deps))
        deadline = len(steps) + 1 + rng.choice((0, 1, 1, 2))
        agents.append(Agent(person, m.name, steps, deadline))
    return agents


def _post(posts: list, rng, author, kind, module, text, fact=None, version=0, interface=False):
    posts.append(Post(f"p{len(posts) + 1}", author, kind, module, text, _tokens(text), fact, version, interface))


def _contract_text(rng, module, version):
    f1, f2 = rng.sample(FIELDS, 2)
    ep = rng.choice(ENDPOINTS)
    return rng.choice(
        [
            f"{module} v{version}: {ep} now returns `{f2}` instead of `{f1}`; callers must update their parsing.",
            f"{module} v{version} ships today. Breaking: `{f1}` is required on {ep}. Requests without it get 400.",
            f"Heads up, {module} v{version} renames `{f1}` to `{f2}` in the {ep} payload.",
            f"{module} v{version}: pagination on {ep} switched from offset to `cursor`. Old params are rejected.",
        ]
    )


def _posts(rng: random.Random, modules: list[Module], agents: list[Agent], ep: Episode) -> list[Post]:
    posts: list[Post] = []
    authors = [a.name for a in agents]
    needed = set()
    for a in agents:
        for d in a.steps:
            needed |= ep.upstream(d)
    changeable = [m.name for m in modules if m.layer < 2]
    # interface changes, mostly on modules someone depends on
    picks = rng.sample(sorted(needed & set(changeable)), min(len(needed & set(changeable)), rng.randint(3, 6)))
    picks += rng.sample(sorted(set(changeable) - needed - set(picks)), min(2, len(set(changeable) - needed)))
    for m in picks:
        version = rng.randint(2, 6)
        if rng.random() < 0.35:  # an earlier version still on the board
            _post(
                posts,
                rng,
                rng.choice(authors),
                "contract",
                m,
                _contract_text(rng, m, version - 1),
                f"contract:{m}:{version - 1}",
                version - 1,
                True,
            )
        kind = "deprecation" if rng.random() < 0.2 else "contract"
        text = (
            f"{m}: {rng.choice(ENDPOINTS)} is deprecated as of v{version} and returns 410; move to "
            f"{rng.choice(ENDPOINTS)}."
            if kind == "deprecation"
            else _contract_text(rng, m, version)
        )
        _post(posts, rng, rng.choice(authors), kind, m, text, f"contract:{m}:{version}", version, True)
        if rng.random() < 0.35:  # a repost of the same news
            _post(
                posts,
                rng,
                rng.choice(authors),
                kind,
                m,
                rng.choice(
                    [
                        f"+1 to the {m} v{version} note above, my build broke on it too.",
                        f"Reposting for visibility: {m} v{version} is out, see the earlier post for the "
                        "breaking change.",
                    ]
                ),
                f"contract:{m}:{version}",
                version,
                True,
            )
    # internal changes: lexically identical topics, no interface impact
    for m in rng.sample(changeable, min(len(changeable), rng.randint(3, 6))):
        _post(
            posts,
            rng,
            rng.choice(authors),
            "internal",
            m,
            rng.choice(
                [
                    f"{m}: internal refactor of the retry loop, no API change.",
                    f"Bumped logging verbosity in {m}; behaviour and interface unchanged.",
                    f"{m} now caches config for 30s. Internal only, nothing for callers to do.",
                ]
            ),
            f"internal:{m}",
        )
    # completions: every blocker gets one, plus some nobody waits for
    for m in {a.blocker for a in agents if a.blocker}:
        _post(
            posts,
            rng,
            rng.choice(authors),
            "completion",
            m,
            f"{m} is merged and deployed to staging. Anyone waiting on it can start.",
            f"done:{m}",
        )
    for m in rng.sample([x.name for x in modules], 2):
        if not any(p.fact == f"done:{m}" for p in posts):
            _post(posts, rng, rng.choice(authors), "completion", m, f"Finished my work on {m}, merged.", f"done:{m}")
    # chatter
    for _ in range(rng.randint(3, 6)):
        m = rng.choice([x.name for x in modules])
        _post(
            posts,
            rng,
            rng.choice(authors),
            "fyi",
            m,
            rng.choice(
                [
                    f"Flaky test in {m} again, rerunning CI.",
                    f"Does anyone know who owns the {m} dashboard colours?",
                    f"Reminder: {m} standup moved to 10:30.",
                    f"Wrote some notes on {m} naming conventions in the wiki.",
                ]
            ),
            f"fyi:{len(posts)}",
        )
    rng.shuffle(posts)
    for i, p in enumerate(posts):  # ids in board order
        p.id = f"p{i + 1}"
    return posts


def generate_episode(seed: int, split: str) -> Episode:
    rng = random.Random(f"swarmsignal:{split}:{seed}")
    modules = _graph(rng, split)
    ep = Episode(id=f"{split}-{seed}", split=split, modules=modules, agents=[], posts=[])
    agents = _agents(rng, modules, split)
    # a quarter of the agents wait on a module another agent is finishing
    for a in rng.sample(agents, max(1, len(agents) // 4)):
        choices = [d for d in ep.upstream(a.target) if d != a.target]
        a.blocker = rng.choice(choices)
    ep.agents = agents
    ep.posts = _posts(rng, modules, agents, ep)
    ep.meta = {"canonical_hash": canonical_hash(ep), "n_agents": len(agents), "n_posts": len(ep.posts)}
    return ep


def canonical_hash(ep: Episode) -> str:
    """Structure of an episode with agent and author names erased: graph, tasks and post facts."""
    obj = [
        sorted((m.name, m.layer, sorted(m.deps)) for m in ep.modules),
        sorted((a.target, a.steps, a.deadline, a.blocker or "") for a in ep.agents),
        sorted((p.kind, p.module, p.fact or "", p.version) for p in ep.posts),
    ]
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:16]


def generate(split: str, count: int, start_seed: int = 0) -> list[Episode]:
    eps, seen, seed = [], set(), start_seed
    while len(eps) < count:
        ep = generate_episode(seed, split)
        seed += 1
        if ep.meta["canonical_hash"] not in seen:
            seen.add(ep.meta["canonical_hash"])
            eps.append(ep)
    return eps
