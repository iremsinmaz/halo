"""Prompt rendering: the workbook as the model sees it, the rules, the complaint and the output contract."""

from __future__ import annotations

from sheetproof.formulas import Cell, SheetError, evaluate, is_formula

SYSTEM = (
    "You repair spreadsheet formulas. A workbook may contain silent formula bugs: formulas that compute without "
    "an error but give a wrong result. Find every buggy formula and fix it, changing nothing else.\n"
    "Reply with one JSON object and nothing after it:\n"
    '{"patches": [{"sheet": "<sheet name>", "cell": "<cell, e.g. D7>", "formula": "=<corrected formula>"}]}\n'
    "Rules for patches: only formula cells; one patch per cell; each formula starts with '=' and keeps cell "
    "references, so it stays correct when the inputs change (never type a computed number). Supported "
    'functions: SUM, AVERAGE, MIN, MAX, COUNT, IF, ROUND, VLOOKUP. If nothing is wrong, reply {"patches": []}.'
)


def _show(v) -> str:
    if isinstance(v, SheetError):
        return str(v)
    if isinstance(v, bool):
        return "TRUE" if v else "FALSE"
    if isinstance(v, float):
        return f"{v:.6g}" if abs(v) < 1e6 else f"{v:.2f}"
    if isinstance(v, str):
        return f'"{v}"'
    return str(v)


def render_workbook(workbook: dict) -> str:
    """Every non-empty cell, sheet by sheet in row-major order; formula cells show their current value."""
    values = evaluate(workbook)
    lines = []
    for sheet, cells in workbook.items():
        lines.append(f"## Sheet {sheet}")
        order = sorted(cells, key=lambda c: (Cell.parse(c).row, Cell.parse(c).col))
        for c in order:
            raw = cells[c]
            if raw is None:
                continue
            if is_formula(raw):
                lines.append(f"{c}: {raw}  → {_show(values[sheet][c])}")
            else:
                lines.append(f"{c}: {_show(raw)}")
    return "\n".join(lines)


def build_messages(task: dict) -> list[dict]:
    """Chat messages for a task (a Task.to_json() dict). Holds no golden formula, bug or hidden input."""
    rules = "\n".join(f"- {r}" for r in task["rules"])
    note = task["complaint"] or "No specific complaint: audit the whole workbook against the rules."
    user = (
        f"# Workbook\n{render_workbook(task['workbook'])}\n\n# Business rules\n{rules}\n\n"
        f"# User note\n{note}\n\nReturn the JSON patch object."
    )
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
