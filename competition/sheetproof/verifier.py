"""Patch verifier: parses a model reply, applies its patches and replays every input set against the golden workbook.

Strict pass is functional: after the patches, every golden formula cell takes its golden value on the visible
inputs and on every hidden input set. Strict+Minimal also requires that the patched cells are exactly the bug cells.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field

from sheetproof.formulas import FormulaError, Ref, SheetError, evaluate, is_formula, parse, walk
from sheetproof.generator import key, split_key, values_equal, with_inputs

MAX_PATCHES = 12
_CELL_NAME = re.compile(r"[A-Z]{1,3}[1-9]\d*")


@dataclass
class Verdict:
    valid: bool  # the reply parsed and every patch was admissible
    reason: str = ""
    strict: bool = False
    strict_minimal: bool = False
    visible_pass: bool = False
    hidden_pass: bool = False
    bugs_fixed: int = 0  # bug cells whose patch, alone in the golden workbook, is right on every input set
    n_bugs: int = 0
    patched: list = field(default_factory=list)
    clean_cell_edits: int = 0  # patched cells that held no bug
    clean_cells_broken: int = 0  # non-bug cells whose value differs from golden on some input set
    clean_edits_broken: int = 0  # patched non-bug cells whose patch, alone in the golden workbook, is wrong
    precision: float = 0.0
    recall: float = 0.0
    f1: float = 0.0

    def to_json(self) -> dict:
        return asdict(self)


def extract_patches(reply: str) -> list[dict]:
    """The last JSON object with a "patches" list in a reply; raises ValueError when there is none."""
    decoder = json.JSONDecoder()
    found = None
    for m in re.finditer(r"\{", reply):
        try:
            obj, _ = decoder.raw_decode(reply, m.start())
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and isinstance(obj.get("patches"), list):
            found = obj["patches"]
    if found is None:
        raise ValueError("no JSON object with a patches list")
    return found


def _admissible(patches: list, workbook: dict) -> str:
    """Empty string when every patch may be applied, else the reason it may not."""
    if len(patches) > MAX_PATCHES:
        return f"more than {MAX_PATCHES} patches"
    seen = set()
    for p in patches:
        if not isinstance(p, dict) or set(p) != {"sheet", "cell", "formula"}:
            return "a patch is not {sheet, cell, formula}"
        sheet, cell, formula = p["sheet"], p["cell"], p["formula"]
        if not all(isinstance(x, str) for x in (sheet, cell, formula)):
            return "a patch field is not a string"
        if sheet not in workbook or not _CELL_NAME.fullmatch(cell):
            return f"unknown cell {sheet}!{cell}"
        if not is_formula(workbook[sheet].get(cell)):
            return f"{sheet}!{cell} is not a formula cell"
        if (sheet, cell) in seen:
            return f"two patches for {sheet}!{cell}"
        seen.add((sheet, cell))
        if not formula.startswith("="):
            return f"{sheet}!{cell}: formula does not start with '='"
        try:
            tree = parse(formula)
        except FormulaError as err:
            return f"{sheet}!{cell}: {err}"
        if not any(isinstance(n, Ref) for n in walk(tree)):
            return f"{sheet}!{cell}: formula references no cell (a typed constant)"
    return ""


def verify(task: dict, reply: str) -> Verdict:
    """Score one reply to a task (a Task.to_json() dict)."""
    bug_cells = {key(b["sheet"], b["cell"]) for b in task["bugs"]}
    verdict = Verdict(valid=False, n_bugs=len(bug_cells))
    try:
        patches = extract_patches(reply)
    except ValueError as err:
        verdict.reason = str(err)
        return verdict
    workbook = task["workbook"]
    reason = _admissible(patches, workbook)
    if reason:
        verdict.reason = reason
        return verdict
    verdict.valid = True
    patched_wb = {s: dict(c) for s, c in workbook.items()}
    for p in patches:
        patched_wb[p["sheet"]][p["cell"]] = p["formula"]
    golden_wb = {s: dict(c) for s, c in workbook.items()}
    for k, formula in task["golden"].items():
        sheet, cell = split_key(k)
        golden_wb[sheet][cell] = formula

    visible = {k: workbook[split_key(k)[0]][split_key(k)[1]] for k in task["hidden_inputs"][0]}
    cells = list(task["golden"])
    wrong: set[str] = set()
    visible_wrong = hidden_wrong = False
    for i, inputs in enumerate([visible, *task["hidden_inputs"]]):
        got = evaluate(with_inputs(patched_wb, inputs))
        want = evaluate(with_inputs(golden_wb, inputs))
        for k in cells:
            sheet, cell = split_key(k)
            g, w = got[sheet][cell], want[sheet][cell]
            if isinstance(g, SheetError) or not values_equal(g, w):
                wrong.add(k)
                if i == 0:
                    visible_wrong = True
                else:
                    hidden_wrong = True

    patched = {key(p["sheet"], p["cell"]) for p in patches}
    verdict.patched = sorted(patched)
    verdict.visible_pass = not visible_wrong
    verdict.hidden_pass = not hidden_wrong
    verdict.strict = not wrong
    verdict.strict_minimal = verdict.strict and patched == bug_cells
    wrong_alone = _wrong_in_isolation(task, patches)
    verdict.bugs_fixed = len((patched & bug_cells) - wrong_alone)
    verdict.clean_cell_edits = len(patched - bug_cells)
    verdict.clean_cells_broken = len(wrong - bug_cells)
    verdict.clean_edits_broken = len((patched - bug_cells) & wrong_alone)
    hits = len(patched & bug_cells)
    verdict.precision = hits / len(patched) if patched else 0.0
    verdict.recall = hits / len(bug_cells) if bug_cells else 1.0
    pr = verdict.precision + verdict.recall
    verdict.f1 = 2 * verdict.precision * verdict.recall / pr if pr else 0.0
    return verdict


def _wrong_in_isolation(task: dict, patches: list) -> set[str]:
    """Patched cells whose formula, put alone into the golden workbook, gives a wrong value on some input set.

    Judging each patch with everything else golden keeps one bad edit from being blamed on another cell.
    """
    golden_wb = {s: dict(c) for s, c in task["workbook"].items()}
    for k, formula in task["golden"].items():
        sheet, cell = split_key(k)
        golden_wb[sheet][cell] = formula
    input_sets = [{}, *task["hidden_inputs"]]
    wants = [evaluate(with_inputs(golden_wb, inputs)) for inputs in input_sets]
    out = set()
    for p in patches:
        wb = {s: dict(c) for s, c in golden_wb.items()}
        wb[p["sheet"]][p["cell"]] = p["formula"]
        for inputs, want in zip(input_sets, wants):  # noqa: B905  -- equal lengths; strict= needs Python 3.10
            g, w = evaluate(with_inputs(wb, inputs))[p["sheet"]][p["cell"]], want[p["sheet"]][p["cell"]]
            if isinstance(g, SheetError) or not values_equal(g, w):
                out.add(key(p["sheet"], p["cell"]))
                break
    return out


def reward(v: Verdict) -> float:
    """GRPO reward: 1.0 for strict; otherwise up to 0.5 for the share of bugs fixed, minus 0.25 per clean cell the
    reply itself broke. Strict pass stays the reported metric; this only shapes the learning signal."""
    if not v.valid or not v.patched:
        return 0.0
    if v.strict:
        return 1.0
    partial = 0.5 * v.bugs_fixed / max(v.n_bugs, 1)
    return max(0.0, partial - 0.25 * v.clean_edits_broken)
