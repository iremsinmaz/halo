import json

import pytest
from sheetproof.formulas import evaluate
from sheetproof.generator import generate_task, split_key
from sheetproof.verifier import extract_patches, reward, verify


def _task(family, bucket="single", seed=0):
    for s in range(seed, seed + 50):
        t = generate_task(s, "pilot", bucket, family)
        if t is not None:
            return t.to_json()
    raise AssertionError("no task")


def _reply(patches):
    return json.dumps({"patches": patches})


def _oracle(task):
    return _reply([{"sheet": b["sheet"], "cell": b["cell"], "formula": b["golden"]} for b in task["bugs"]])


FAMILIES = ["budget", "inventory", "payroll", "sales"]


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("bucket", ["single", "chain", "latent", "multi"])
def test_golden_patch_passes_strict_and_minimal(family, bucket):
    task = _task(family, bucket)
    v = verify(task, _oracle(task))
    assert v.valid and v.strict and v.strict_minimal and v.f1 == 1.0 and reward(v) == 1.0


@pytest.mark.parametrize("family", FAMILIES)
def test_unpatched_workbook_fails(family):
    task = _task(family)
    v = verify(task, _reply([]))
    assert v.valid and not v.strict and reward(v) == 0.0


@pytest.mark.parametrize("family", FAMILIES)
def test_typed_constant_is_rejected_and_ref_disguised_constant_fails_hidden(family):
    task = _task(family)
    bug = task["bugs"][0]
    value = evaluate(
        {s: dict(c) | ({bug["cell"]: bug["golden"]} if s == bug["sheet"] else {}) for s, c in task["workbook"].items()}
    )[bug["sheet"]][bug["cell"]]
    literal = json.dumps(value) if isinstance(value, str) else repr(value)
    v = verify(task, _reply([{"sheet": bug["sheet"], "cell": bug["cell"], "formula": f"={literal}"}]))
    assert not v.valid and "constant" in v.reason
    # a reference times zero plus the visible answer passes the visible inputs only
    any_input = next(iter(task["hidden_inputs"][0]))
    sheet, cell = split_key(any_input)
    ref = cell if sheet == bug["sheet"] else f"{sheet}!{cell}"
    if isinstance(value, (int, float)):
        v = verify(task, _reply([{"sheet": bug["sheet"], "cell": bug["cell"], "formula": f"={ref}*0+{value!r}"}]))
        assert v.valid and not v.hidden_pass and not v.strict


def test_equivalent_formula_is_accepted():
    task = _task("budget")
    bug = task["bugs"][0]
    golden = bug["golden"]
    equivalent = "=0+" + golden[1:] if golden.startswith("=SUM") else "=1*(" + golden[1:] + ")"
    v = verify(task, _reply([{"sheet": bug["sheet"], "cell": bug["cell"], "formula": equivalent}]))
    assert v.strict and v.strict_minimal


def test_behaviour_preserving_extra_edit_keeps_strict_but_not_minimal():
    task = _task("payroll")
    bug = task["bugs"][0]
    bug_key = (bug["sheet"], bug["cell"])
    other = next(k for k in task["golden"] if tuple(split_key(k)) != bug_key)
    s, c = split_key(other)
    patches = [
        {"sheet": bug["sheet"], "cell": bug["cell"], "formula": bug["golden"]},
        {"sheet": s, "cell": c, "formula": "=1*(" + task["golden"][other][1:] + ")"},
    ]
    v = verify(task, _reply(patches))
    assert v.strict and not v.strict_minimal and v.clean_cell_edits == 1 and v.clean_cells_broken == 0


def test_breaking_a_clean_cell_fails_strict():
    task = _task("sales")
    bug = task["bugs"][0]
    other = next(k for k in task["golden"] if split_key(k) != (bug["sheet"], bug["cell"]))
    s, c = split_key(other)
    patches = [
        {"sheet": bug["sheet"], "cell": bug["cell"], "formula": bug["golden"]},
        {"sheet": s, "cell": c, "formula": "=2*(" + task["golden"][other][1:] + ")"},
    ]
    v = verify(task, _reply(patches))
    assert v.valid and not v.strict and v.clean_edits_broken == 1 and v.clean_cells_broken >= 1
    assert reward(v) == pytest.approx(0.25)


def test_partial_fix_of_multi_bug_gets_partial_reward():
    task = _task("payroll", "multi")
    b = task["bugs"][0]
    v = verify(task, _reply([{"sheet": b["sheet"], "cell": b["cell"], "formula": b["golden"]}]))
    assert v.valid and not v.strict and v.bugs_fixed >= 1 and 0 < reward(v) < 1


@pytest.mark.parametrize(
    "reply,reason",
    [
        ("no json here", "no JSON"),
        ('{"patches": [{"sheet": "Nope", "cell": "A1", "formula": "=A2"}]}', "unknown cell"),
        ('{"patches": [{"sheet": "S", "cell": "A1"}]}', "not {sheet, cell, formula}"),
    ],
)
def test_invalid_replies(reply, reason):
    task = _task("budget")
    v = verify(task, reply)
    assert not v.valid and reason in v.reason


def test_input_cell_and_duplicate_patches_are_rejected():
    task = _task("budget")
    bug = task["bugs"][0]
    sheet, cell = split_key(next(iter(task["hidden_inputs"][0])))
    v = verify(task, _reply([{"sheet": sheet, "cell": cell, "formula": f"={cell}"}]))
    assert not v.valid and "not a formula cell" in v.reason
    dup = {"sheet": bug["sheet"], "cell": bug["cell"], "formula": bug["golden"]}
    v = verify(task, _reply([dup, dup]))
    assert not v.valid and "two patches" in v.reason


def test_last_json_object_wins_and_prose_is_ignored():
    task = _task("inventory")
    reply = 'Thinking {"patches": []} ... final:\n' + _oracle(task)
    assert extract_patches(reply) == json.loads(_oracle(task))["patches"]
    assert verify(task, reply).strict
