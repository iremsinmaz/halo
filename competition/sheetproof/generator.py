"""Task generator: golden workbook, input variations, silent bugs and complaint text.

A task carries the buggy workbook the model sees (with its visible inputs), the hidden input sets the verifier
replays, the golden formula of every formula cell and the planted bugs. A bug is accepted only when the buggy
workbook evaluates without an error value on every input set and differs from the golden one on at least one.
"""

from __future__ import annotations

import copy
import hashlib
import json
import random
from dataclasses import asdict, dataclass

from sheetproof.formulas import Binary, Call, Cell, Num, Ref, SheetError, evaluate, is_formula, parse, unparse, walk
from sheetproof.templates import BUILDERS, GoldenWorkbook

HIDDEN_TESTS = 8
COMPLAINT_LEVELS = ("located", "symptom", "none")
_FLIPS = {"<": "<=", "<=": "<", ">": ">=", ">=": ">"}
_SWAPS = {"SUM": "AVERAGE", "AVERAGE": "SUM", "MIN": "MAX", "MAX": "MIN"}


@dataclass
class Bug:
    sheet: str
    cell: str
    golden: str
    buggy: str
    mutation: str


@dataclass
class Task:
    id: str
    split: str
    family: str
    bucket: str
    workbook: dict  # buggy workbook with the visible inputs
    hidden_inputs: list  # list of {"sheet!cell": value}
    golden: dict  # "sheet!cell" -> golden formula, for every formula cell
    bugs: list
    rules: list
    complaint: str
    complaint_level: str
    canonical_hash: str
    task_hash: str

    def to_json(self) -> dict:
        d = asdict(self)
        d["bugs"] = [asdict(b) if not isinstance(b, dict) else b for b in self.bugs]
        return d


def key(sheet: str, cell: str) -> str:
    return f"{sheet}!{cell}"


def split_key(k: str) -> tuple[str, str]:
    sheet, _, cell = k.rpartition("!")
    return sheet, cell


def with_inputs(cells: dict, inputs: dict) -> dict:
    """Copy of a workbook with "sheet!cell" -> value overrides applied."""
    wb = {s: dict(c) for s, c in cells.items()}
    for k, v in inputs.items():
        sheet, cell = split_key(k)
        wb[sheet][cell] = v
    return wb


def formula_cells(cells: dict) -> list[str]:
    return [key(s, c) for s, sc in cells.items() for c, v in sc.items() if is_formula(v)]


# ---------------------------------------------------------------------------------------------------- mutations


def _mutants(formula: str, sheet: str, cells: dict, rng: random.Random) -> list[tuple[str, str]]:
    """Every (mutation, buggy formula) one edit away from `formula`, in random order."""
    base = parse(formula)
    original = "=" + unparse(base)
    out, seen = [], set()
    for i in range(len(list(walk(base)))):
        for kind in ("range_shift", "ref_shift", "func_swap", "cmp_boundary", "if_swap", "lookup_col"):
            n_variants = len(_apply(kind, list(walk(copy.deepcopy(base)))[i], sheet, cells))
            for j in range(n_variants):
                tree = copy.deepcopy(base)
                text = "=" + unparse(_apply(kind, list(walk(tree))[i], sheet, cells)[j](tree))
                if text != original and text not in seen:
                    seen.add(text)
                    out.append((kind, text))
    # Interleave kinds in a random order so that ref_shift, which has the most variants, does not dominate.
    by_kind: dict[str, list[str]] = {}
    for kind, text in out:
        by_kind.setdefault(kind, []).append(text)
    kinds = list(by_kind)
    rng.shuffle(kinds)
    for texts in by_kind.values():
        rng.shuffle(texts)
    interleaved = []
    while any(by_kind.values()):
        for kind in kinds:
            if by_kind[kind]:
                interleaved.append((kind, by_kind[kind].pop()))
    return interleaved


def _apply(kind: str, node, sheet: str, cells: dict):
    """Callables that mutate `node` in place and return the tree root they are given."""

    def edit(fn):
        def run(tree):
            fn()
            return tree

        return run

    if kind == "range_shift" and isinstance(node, Ref) and node.end is not None:
        s, e = node.start, node.end
        vertical = s.col == e.col
        moves = []
        if vertical and e.row > s.row:
            moves += [
                (s, Cell(e.col, e.row - 1, e.col_abs, e.row_abs)),
                (Cell(s.col, s.row + 1, s.col_abs, s.row_abs), e),
            ]
        if not vertical and e.col > s.col:
            moves += [
                (s, Cell(e.col - 1, e.row, e.col_abs, e.row_abs)),
                (Cell(s.col + 1, s.row, s.col_abs, s.row_abs), e),
            ]
        if vertical:
            moves.append((s, Cell(e.col, e.row + 1, e.col_abs, e.row_abs)))
        out = []
        for ns, ne in moves:

            def f(ns=ns, ne=ne):
                node.start, node.end = ns, ne

            out.append(edit(f))
        return out
    if kind == "ref_shift" and isinstance(node, Ref) and node.end is None:
        target_sheet = node.sheet or sheet
        out = []
        for dc, dr in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            c = Cell(node.start.col + dc, node.start.row + dr, node.start.col_abs, node.start.row_abs)
            if c.col >= 1 and c.row >= 1 and cells.get(target_sheet, {}).get(c.name) is not None:

                def f(c=c):
                    node.start = c

                out.append(edit(f))
        return out
    if kind == "func_swap" and isinstance(node, Call) and node.name in _SWAPS:

        def f():
            node.name = _SWAPS[node.name]

        return [edit(f)]
    if kind == "cmp_boundary" and isinstance(node, Binary) and node.op in _FLIPS:

        def f():
            node.op = _FLIPS[node.op]

        return [edit(f)]
    if kind == "if_swap" and isinstance(node, Call) and node.name == "IF" and len(node.args) == 3:

        def f():
            node.args[1], node.args[2] = node.args[2], node.args[1]

        return [edit(f)]
    if kind == "lookup_col" and isinstance(node, Call) and node.name == "VLOOKUP" and isinstance(node.args[2], Num):
        table = node.args[1]
        width = abs(table.end.col - table.start.col) + 1
        out = []
        for col in range(2, width + 1):
            if col != node.args[2].value:

                def f(col=col):
                    node.args[2] = Num(float(col))

                out.append(edit(f))
        return out
    return []


# ---------------------------------------------------------------------------------------------------- tasks


def _sample_inputs(gw: GoldenWorkbook, rng: random.Random) -> dict:
    return {key(s, c): spec.sample(rng) for (s, c), spec in gw.inputs.items()}


def _input_sets(gw: GoldenWorkbook, rng: random.Random) -> tuple[dict, list[dict]]:
    """Visible inputs and the hidden input sets; a third of the hidden sets hit an edge case of the template."""
    visible = _sample_inputs(gw, rng)
    hidden = []
    for i in range(HIDDEN_TESTS):
        inputs = _sample_inputs(gw, rng)
        if gw.edge_cases and i % 3 == 2:
            values = evaluate(with_inputs(gw.cells, inputs))
            by_cell = {(s, c): v for (s, c), v in ((split_key(k), v) for k, v in inputs.items())}
            by_cell = rng.choice(gw.edge_cases)(rng, by_cell, values)
            inputs = {key(s, c): v for (s, c), v in by_cell.items()}
        if i % 4 == 3:  # zeros, where an input allows them
            for (s, c), spec in gw.inputs.items():
                if spec.kind == "int" and spec.low == 0 and rng.random() < 0.3:
                    inputs[key(s, c)] = 0
        hidden.append(inputs)
    return visible, hidden


def _values_ok(values: dict, cells: list[str]) -> bool:
    return all(not isinstance(values[s][c], SheetError) for s, c in map(split_key, cells))


def _differs(a: dict, b: dict, cells: list[str]) -> bool:
    return any(not values_equal(a[s][c], b[s][c]) for s, c in map(split_key, cells))


def values_equal(a, b) -> bool:
    if (
        isinstance(a, (int, float))
        and isinstance(b, (int, float))
        and not isinstance(a, bool)
        and not isinstance(b, bool)
    ):
        return abs(float(a) - float(b)) <= 1e-6 * max(1.0, abs(float(a)), abs(float(b)))
    if isinstance(a, SheetError) or isinstance(b, SheetError):
        return isinstance(a, SheetError) and isinstance(b, SheetError) and str(a) == str(b)
    return a == b


def _downstream(cells: dict) -> dict[str, set[str]]:
    """Formula cell -> every formula cell that depends on it, directly or not."""
    deps: dict[str, set[str]] = {}
    for k in formula_cells(cells):
        sheet, cell = split_key(k)
        for rs, rc in _reads(cells[sheet][cell], sheet):
            deps.setdefault(key(rs, rc), set()).add(k)
    closure = {}
    for k in formula_cells(cells):
        seen, stack = set(), [k]
        while stack:
            for d in deps.get(stack.pop(), ()):
                if d not in seen:
                    seen.add(d)
                    stack.append(d)
        closure[k] = seen
    return closure


def _reads(formula: str, sheet: str) -> set[tuple[str, str]]:
    out = set()
    for n in walk(parse(formula)):
        if isinstance(n, Ref):
            out.update((n.sheet or sheet, c) for c in n.cells())
    return out


def _plant(
    gw: GoldenWorkbook, n_bugs: int, input_sets: list[dict], rng: random.Random, targets: list[str]
) -> list[Bug] | None:
    """Plant `n_bugs` silent bugs in distinct cells chosen from `targets`, or None when none fit."""
    golden_values = [evaluate(with_inputs(gw.cells, inp)) for inp in input_sets]
    all_cells = formula_cells(gw.cells)
    bugs: list[Bug] = []
    for k in rng.sample(targets, len(targets)):
        if len(bugs) == n_bugs:
            break
        sheet, cell = split_key(k)
        for kind, buggy in _mutants(gw.cells[sheet][cell], sheet, gw.cells, rng):
            trial = copy.deepcopy(gw.cells)
            for b in bugs:
                trial[b.sheet][b.cell] = b.buggy
            trial[sheet][cell] = buggy
            single = copy.deepcopy(gw.cells)
            single[sheet][cell] = buggy
            ok = True
            alone_differs = combined_differs = False
            for i, inp in enumerate(input_sets):
                gold = golden_values[i]
                combined = evaluate(with_inputs(trial, inp))
                alone = evaluate(with_inputs(single, inp))
                if not (_values_ok(combined, all_cells) and _values_ok(alone, all_cells)):
                    ok = False
                    break
                alone_differs |= _differs(alone, gold, all_cells)
                combined_differs |= _differs(combined, gold, all_cells)
            if ok and alone_differs and combined_differs:
                bugs.append(Bug(sheet, cell, gw.cells[sheet][cell], buggy, kind))
                break
    return bugs if len(bugs) == n_bugs else None


def _hash(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]


def canonical_hash(gw: GoldenWorkbook) -> str:
    """Identity of a workbook's structure: every non-input cell, ignoring the sampled input values."""
    inputs = {key(s, c) for s, c in gw.inputs}
    skeleton = {key(s, c): v for s, sc in gw.cells.items() for c, v in sc.items() if key(s, c) not in inputs}
    return _hash([gw.family, skeleton])


def generate_task(
    seed: int, split: str, bucket: str, family: str | None = None, level: str | None = None
) -> Task | None:
    """One task, or None when the drawn workbook cannot host the bucket's bugs.

    Buckets: "single" (one bug), "chain" (one bug in a cell other formulas depend on), "multi" (two or three).
    """
    rng = random.Random(f"sheetproof:{split}:{seed}")
    family = family or rng.choice(sorted(BUILDERS))
    gw = BUILDERS[family](rng, split)
    visible, hidden = _input_sets(gw, rng)
    cells_all = formula_cells(gw.cells)
    downstream = _downstream(gw.cells)
    if bucket == "chain":
        targets, n_bugs = [k for k in cells_all if downstream[k]], 1
    elif bucket == "multi":
        targets, n_bugs = cells_all, rng.choice((2, 3))
    else:
        targets, n_bugs = cells_all, 1
    if len(targets) < n_bugs:
        return None
    bugs = _plant(gw, n_bugs, [visible, *hidden], rng, targets)
    if bugs is None:
        return None
    buggy = copy.deepcopy(gw.cells)
    for b in bugs:
        buggy[b.sheet][b.cell] = b.buggy
    level = level or rng.choice(COMPLAINT_LEVELS)
    first = bugs[0]
    if level == "located":
        complaint = f"The {gw.labels[(first.sheet, first.cell)]} looks wrong to me."
    elif level == "symptom":
        complaint = gw.symptom
    else:
        complaint = ""
    golden = {k: gw.cells[split_key(k)[0]][split_key(k)[1]] for k in cells_all}
    canon = canonical_hash(gw)
    task_hash = _hash([canon, sorted((b.sheet, b.cell, b.buggy) for b in bugs)])
    return Task(
        id=f"{split}-{seed}",
        split=split,
        family=family,
        bucket=bucket,
        workbook=with_inputs(buggy, visible),
        hidden_inputs=hidden,
        golden=golden,
        bugs=bugs,
        rules=gw.rules,
        complaint=complaint,
        complaint_level=level,
        canonical_hash=canon,
        task_hash=task_hash,
    )


def generate(split: str, counts: dict[str, int], start_seed: int = 0) -> list[Task]:
    """Tasks for a split, `counts[bucket]` of each, families balanced round-robin, no repeated canonical hash."""
    tasks, seen = [], set()
    families = sorted(BUILDERS)
    seed = start_seed
    for bucket, count in counts.items():
        made, attempts = 0, 0
        while made < count:
            attempts += 1
            if attempts > 50 * count:
                raise RuntimeError(f"could only build {made}/{count} {bucket!r} tasks for split {split!r}")
            task = generate_task(seed, split, bucket, families[made % len(families)])
            seed += 1
            if task is None or task.canonical_hash in seen:
                continue
            seen.add(task.canonical_hash)
            tasks.append(task)
            made += 1
    return tasks
