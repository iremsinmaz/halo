"""SwarmSignal data model: modules, agents, board posts and one routing moment (an episode).

Fields the router may see are rendered by router.py; everything else (fact ids, clusters, versions, the worker's
timing) is hidden state for the environment and the oracle only.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

ACTIONS = ("notify", "inbox", "drop")
PULL_STEPS = (2, 4)  # agents read their inbox before these steps; stated in the router's public rules
SEARCH_POLL = 2  # a blocked agent searches the board for its blocker every this many time units
REWORK_COST = 2  # time units lost when a step runs on a stale contract


@dataclass
class Module:
    name: str
    layer: int  # 0 core, 1 service, 2 client
    deps: list[str]  # direct dependencies, public


@dataclass
class Agent:
    name: str
    target: str  # the module the agent is changing
    steps: list[str]  # one direct dependency of `target` integrated per step, in order; public
    deadline: int  # time units; public
    blocker: str | None = None  # a module the agent waits on before step 1; public


@dataclass
class Post:
    id: str
    author: str
    kind: str  # contract, deprecation, internal, completion, fyi
    module: str
    text: str
    tokens: int
    # hidden from the router:
    fact: str | None = None  # the information it carries; posts with the same fact are redundant
    version: int = 0  # contract version, for superseded posts
    interface: bool = False  # changes what dependents must do


@dataclass
class Episode:
    id: str
    split: str
    modules: list[Module]
    agents: list[Agent]
    posts: list[Post]
    family: str = "projectdag"
    meta: dict = field(default_factory=dict)

    def to_json(self) -> dict:
        return asdict(self)

    @classmethod
    def from_json(cls, d: dict) -> Episode:
        return cls(
            id=d["id"],
            split=d["split"],
            modules=[Module(**m) for m in d["modules"]],
            agents=[Agent(**a) for a in d["agents"]],
            posts=[Post(**p) for p in d["posts"]],
            family=d.get("family", "projectdag"),
            meta=d.get("meta", {}),
        )

    def module(self, name: str) -> Module:
        return next(m for m in self.modules if m.name == name)

    def upstream(self, name: str) -> set[str]:
        """`name` and every module it depends on, transitively."""
        out, stack = set(), [name]
        by_name = {m.name: m for m in self.modules}
        while stack:
            n = stack.pop()
            if n not in out:
                out.add(n)
                stack.extend(by_name[n].deps)
        return out
