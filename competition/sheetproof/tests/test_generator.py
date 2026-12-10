import json

import pytest
from sheetproof.formulas import SheetError, evaluate
from sheetproof.generator import formula_cells, generate, generate_task, split_key, values_equal, with_inputs
from sheetproof.prompts import build_messages

FAMILIES = ["budget", "inventory", "payroll", "sales"]


def test_generation_is_deterministic():
    a = generate_task(7, "pilot", "multi", "sales")
    b = generate_task(7, "pilot", "multi", "sales")
    assert a is not None and json.dumps(a.to_json(), sort_keys=True) == json.dumps(b.to_json(), sort_keys=True)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("bucket", ["single", "chain", "multi"])
def test_bugs_are_silent_and_observable(family, bucket):
    task = next(t for s in range(50) if (t := generate_task(s, "pilot", bucket, family)) is not None).to_json()
    golden_wb = {s: dict(c) for s, c in task["workbook"].items()}
    for k, f in task["golden"].items():
        s, c = split_key(k)
        golden_wb[s][c] = f
    cells = formula_cells(golden_wb)
    differs = False
    for inputs in [{}, *task["hidden_inputs"]]:
        buggy = evaluate(with_inputs(task["workbook"], inputs))
        gold = evaluate(with_inputs(golden_wb, inputs))
        for k in cells:
            s, c = split_key(k)
            assert not isinstance(buggy[s][c], SheetError), f"{k} errors: the bug is not silent"
            assert not isinstance(gold[s][c], SheetError), f"{k} errors in the golden workbook"
            differs |= not values_equal(buggy[s][c], gold[s][c])
    assert differs
    if bucket == "multi":
        assert 2 <= len(task["bugs"]) <= 3


def test_prompt_leaks_no_golden_formula_bug_or_hidden_input():
    for seed in range(40):
        task = generate_task(seed, "pilot", "single")
        if task is None:
            continue
        t = task.to_json()
        text = "\n".join(m["content"] for m in build_messages(t))
        for b in t["bugs"]:
            assert b["golden"] not in text, "the golden formula of a bug cell is in the prompt"
            assert b["mutation"] not in text
        assert "hidden" not in text.lower()


def test_split_hashes_do_not_overlap():
    train = generate("train", {"single": 30, "multi": 10}, start_seed=0)
    evals = generate("eval", {"single": 30, "multi": 10}, start_seed=0)
    assert len({t.canonical_hash for t in train}) == len(train)
    assert not {t.canonical_hash for t in train} & {t.canonical_hash for t in evals}
    assert not {t.task_hash for t in train} & {t.task_hash for t in evals}
