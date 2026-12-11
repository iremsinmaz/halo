"""Golden workbook templates: budget, inventory, payroll and sales.

Each builder draws a layout (origin, row count, sheet names) from an RNG and returns a GoldenWorkbook: every
formula is correct, every input cell has a sampling spec, and the business rules that pin down the correct
behaviour are stated in plain words.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from sheetproof.formulas import column_letters

REGIONS = [
    "North",
    "South",
    "East",
    "West",
    "Central",
    "Coast",
    "Valley",
    "Metro",
    "Harbor",
    "Uplands",
    "Lakes",
    "Delta",
    "Plains",
    "Ridge",
    "Bay",
    "Forest",
    "Highlands",
    "Riverside",
    "Midtown",
    "Downtown",
    "Airport",
    "Port",
    "Hills",
    "Islands",
]
PEOPLE = [
    "Ana",
    "Ben",
    "Chen",
    "Dara",
    "Eli",
    "Femi",
    "Gus",
    "Hana",
    "Ivo",
    "Juno",
    "Kai",
    "Lena",
    "Milo",
    "Nia",
    "Omar",
    "Pia",
    "Quinn",
    "Rosa",
    "Sami",
    "Tara",
    "Umut",
    "Vera",
    "Wes",
    "Yara",
]
ITEMS = [
    "Bolts",
    "Nuts",
    "Washers",
    "Hinges",
    "Brackets",
    "Screws",
    "Rivets",
    "Clamps",
    "Springs",
    "Pins",
    "Anchors",
    "Gaskets",
    "Bearings",
    "Couplers",
    "Dowels",
    "Shims",
    "Spacers",
    "Studs",
    "Grommets",
    "Hooks",
    "Latches",
    "Pulleys",
    "Valves",
    "Seals",
]
PRODUCTS = ["Basic", "Plus", "Pro", "Max", "Lite", "Prime", "Core", "Edge"]


@dataclass(frozen=True)
class InputSpec:
    kind: str  # "int", "money", "rate" or "choice"
    low: float = 0
    high: float = 0
    choices: tuple = ()

    def sample(self, rng: random.Random):
        if self.kind == "int":
            return rng.randint(int(self.low), int(self.high))
        if self.kind == "money":
            return round(rng.uniform(self.low, self.high), 2)
        if self.kind == "rate":
            return round(rng.uniform(self.low, self.high), 3)
        return rng.choice(self.choices)


@dataclass
class GoldenWorkbook:
    family: str
    cells: dict[str, dict[str, object]]  # sheet -> cell -> value or "=formula"
    inputs: dict[tuple[str, str], InputSpec]
    rules: list[str]
    labels: dict[tuple[str, str], str]  # formula cell -> what it computes, in words
    symptom: str  # a complaint that names no cell
    edge_cases: list = field(default_factory=list)  # callables (rng, inputs, values) -> inputs


def _a1(col: int, row: int) -> str:
    return f"{column_letters(col)}{row}"


def _origin(rng: random.Random, split: str) -> tuple[int, int]:
    # Eval layouts start further from A1 than train layouts, so coordinates differ between splits.
    if split == "train":
        return rng.randint(1, 2), rng.randint(1, 2)
    return rng.randint(1, 3), rng.randint(2, 4)


def _rows(rng: random.Random, split: str, low: int, high: int) -> int:
    return rng.randint(low, high) if split == "train" else rng.randint(low + 1, high + 2)


def build_budget(rng: random.Random, split: str) -> GoldenWorkbook:
    sheet = rng.choice(["Budget", "Plan", "Spend"])
    c0, r0 = _origin(rng, split)
    n, q = _rows(rng, split, 8, 14), rng.randint(3, 4)
    regions = rng.sample(REGIONS, n)
    s: dict[str, object] = {}
    if r0 > 1:
        s[_a1(c0, r0 - 1)] = f"{sheet} by region"
    tot_col, first, last = c0 + q + 1, r0 + 1, r0 + n
    s[_a1(c0, r0)] = "Region"
    for j in range(q):
        s[_a1(c0 + 1 + j, r0)] = f"Q{j + 1}"
    s[_a1(tot_col, r0)] = "Total"
    inputs, labels = {}, {}
    for i, name in enumerate(regions):
        r = first + i
        s[_a1(c0, r)] = name
        for j in range(q):
            inputs[(sheet, _a1(c0 + 1 + j, r))] = InputSpec("int", 0, 500)
            s[_a1(c0 + 1 + j, r)] = 0
        s[_a1(tot_col, r)] = f"=SUM({_a1(c0 + 1, r)}:{_a1(c0 + q, r)})"
        labels[(sheet, _a1(tot_col, r))] = f"total for {name}"
    tr, ar = last + 1, last + 2
    s[_a1(c0, tr)], s[_a1(c0, ar)] = "Total", "Average"
    for j in range(q + 1):
        col = c0 + 1 + j
        s[_a1(col, tr)] = f"=SUM({_a1(col, first)}:{_a1(col, last)})"
        labels[(sheet, _a1(col, tr))] = "grand total" if col == tot_col else f"Q{j + 1} total"
    for j in range(q):
        col = c0 + 1 + j
        s[_a1(col, ar)] = f"=AVERAGE({_a1(col, first)}:{_a1(col, last)})"
        labels[(sheet, _a1(col, ar))] = f"Q{j + 1} average"
    rules = [
        "Each region's Total is the sum of all of its quarterly values.",
        "The Total row sums every region for each quarter; its last cell is the grand total of all region totals.",
        "The Average row is the mean of every region's value for that quarter.",
    ]
    symptom = rng.choice(
        [
            "The totals do not reconcile with the regional figures.",
            "Finance says some summary numbers in this sheet are off.",
        ]
    )
    return GoldenWorkbook("budget", {sheet: s}, inputs, rules, labels, symptom)


def build_inventory(rng: random.Random, split: str) -> GoldenWorkbook:
    sheet = rng.choice(["Items", "Stock", "Inventory"])
    c0, r0 = _origin(rng, split)
    n = _rows(rng, split, 8, 16)
    names = rng.sample(ITEMS, n)
    cfg = {"A1": "Reorder threshold", "B1": 0}
    s: dict[str, object] = {}
    if r0 > 1:
        s[_a1(c0, r0 - 1)] = "Stock count"
    for j, h in enumerate(["Item", "Qty", "Unit cost", "Value", "Reorder"]):
        s[_a1(c0 + j, r0)] = h
    qty, cost, val, reo = c0 + 1, c0 + 2, c0 + 3, c0 + 4
    first, last = r0 + 1, r0 + n
    inputs = {("Settings", "B1"): InputSpec("int", 5, 20)}
    labels = {}
    for i, name in enumerate(names):
        r = first + i
        s[_a1(c0, r)] = name
        s[_a1(qty, r)], s[_a1(cost, r)] = 0, 0
        inputs[(sheet, _a1(qty, r))] = InputSpec("int", 0, 40)
        inputs[(sheet, _a1(cost, r))] = InputSpec("money", 0.5, 99.99)
        s[_a1(val, r)] = f"={_a1(qty, r)}*{_a1(cost, r)}"
        s[_a1(reo, r)] = f'=IF({_a1(qty, r)}<Settings!$B$1,"YES","NO")'
        labels[(sheet, _a1(val, r))] = f"stock value of {name}"
        labels[(sheet, _a1(reo, r))] = f"reorder flag of {name}"
    tr = last + 1
    s[_a1(c0, tr)] = "Total"
    s[_a1(qty, tr)] = f"=SUM({_a1(qty, first)}:{_a1(qty, last)})"
    s[_a1(cost, tr)] = f"=MAX({_a1(cost, first)}:{_a1(cost, last)})"
    s[_a1(val, tr)] = f"=SUM({_a1(val, first)}:{_a1(val, last)})"
    labels[(sheet, _a1(qty, tr))] = "total quantity"
    labels[(sheet, _a1(cost, tr))] = "highest unit cost"
    labels[(sheet, _a1(val, tr))] = "total stock value"
    rules = [
        "Value is Qty times Unit cost for the same item.",
        "Reorder is YES exactly when Qty is strictly below the reorder threshold in Settings!B1, otherwise NO.",
        "In the Total row, Qty and Value are sums over every item, and Unit cost shows the highest unit cost.",
    ]

    def qty_at_threshold(rng, inputs, values):
        cell = rng.choice([k for k in inputs if k[0] == sheet and k[1].startswith(column_letters(qty))])
        inputs[cell] = inputs[("Settings", "B1")]
        return inputs

    symptom = rng.choice(
        ["The reorder list and stock totals look wrong.", "Purchasing thinks some figures in the stock sheet are off."]
    )
    return GoldenWorkbook("inventory", {sheet: s, "Settings": cfg}, inputs, rules, labels, symptom, [qty_at_threshold])


def build_payroll(rng: random.Random, split: str) -> GoldenWorkbook:
    sheet = rng.choice(["Payroll", "Staff", "Wages"])
    c0, r0 = _origin(rng, split)
    n = _rows(rng, split, 6, 12)
    names = rng.sample(PEOPLE, n)
    cfg = {"A1": "Standard hours", "B1": 0, "A2": "Overtime multiplier", "B2": 0, "A3": "Tax rate", "B3": 0}
    inputs = {
        ("Settings", "B1"): InputSpec("int", 35, 45),
        ("Settings", "B2"): InputSpec("rate", 1.25, 2.0),
        ("Settings", "B3"): InputSpec("rate", 0.1, 0.35),
    }
    s: dict[str, object] = {}
    if r0 > 1:
        s[_a1(c0, r0 - 1)] = "Weekly payroll"
    heads = ["Name", "Hours", "Rate", "Regular", "Overtime", "Gross", "Tax", "Net"]
    for j, h in enumerate(heads):
        s[_a1(c0 + j, r0)] = h
    hrs, rate, reg, ot, gross, tax, net = (c0 + j for j in range(1, 8))
    first, last = r0 + 1, r0 + n
    labels = {}
    for i, name in enumerate(names):
        r = first + i
        h, rt = _a1(hrs, r), _a1(rate, r)
        s[_a1(c0, r)], s[h], s[rt] = name, 0, 0
        inputs[(sheet, h)] = InputSpec("int", 20, 60)
        inputs[(sheet, rt)] = InputSpec("money", 12, 60)
        s[_a1(reg, r)] = f"=MIN({h},Settings!$B$1)*{rt}"
        s[_a1(ot, r)] = f"=IF({h}>Settings!$B$1,({h}-Settings!$B$1)*{rt}*Settings!$B$2,0)"
        s[_a1(gross, r)] = f"={_a1(reg, r)}+{_a1(ot, r)}"
        s[_a1(tax, r)] = f"=ROUND({_a1(gross, r)}*Settings!$B$3,2)"
        s[_a1(net, r)] = f"={_a1(gross, r)}-{_a1(tax, r)}"
        for col, what in (
            (reg, "regular pay"),
            (ot, "overtime pay"),
            (gross, "gross pay"),
            (tax, "tax"),
            (net, "net pay"),
        ):
            labels[(sheet, _a1(col, r))] = f"{what} of {name}"
    tr = last + 1
    s[_a1(c0, tr)] = "Total"
    for col, what in ((gross, "gross"), (tax, "tax"), (net, "net")):
        s[_a1(col, tr)] = f"=SUM({_a1(col, first)}:{_a1(col, last)})"
        labels[(sheet, _a1(col, tr))] = f"total {what}"
    rules = [
        "Regular pay covers hours up to the standard hours in Settings!B1, paid at the person's rate.",
        "Overtime pay applies only to hours strictly above the standard hours, at rate times the multiplier in "
        "Settings!B2; with no extra hours it is 0.",
        "Gross is Regular plus Overtime. Tax is Gross times the tax rate in Settings!B3, rounded to 2 decimals. "
        "Net is Gross minus Tax.",
        "The Total row sums Gross, Tax and Net over every person.",
    ]

    def hours_at_standard(rng, inputs, values):
        cell = rng.choice([k for k in inputs if k[0] == sheet and k[1].startswith(column_letters(hrs))])
        inputs[cell] = inputs[("Settings", "B1")]
        return inputs

    symptom = rng.choice(
        ["Some people say their pay is wrong this week.", "The payroll totals do not match what the bank expects."]
    )
    return GoldenWorkbook("payroll", {sheet: s, "Settings": cfg}, inputs, rules, labels, symptom, [hours_at_standard])


def build_sales(rng: random.Random, split: str) -> GoldenWorkbook:
    sheet = rng.choice(["Sales", "Orders", "Deals"])
    c0, r0 = _origin(rng, split)
    n, k = _rows(rng, split, 8, 16), rng.randint(3, 5)
    products = rng.sample(PRODUCTS, k)
    prices: dict[str, object] = {"A1": "Product", "B1": "Price", "C1": "Cost"}
    inputs: dict[tuple[str, str], InputSpec] = {}
    for i, p in enumerate(products):
        prices[f"A{i + 2}"], prices[f"B{i + 2}"], prices[f"C{i + 2}"] = p, 0, 0
        inputs[("Prices", f"B{i + 2}")] = InputSpec("money", 20, 200)
        inputs[("Prices", f"C{i + 2}")] = InputSpec("money", 5, 19)
    table = f"Prices!$A$2:$C${k + 1}"
    cfg = {"A1": "Commission threshold", "B1": 0, "A2": "Commission rate", "B2": 0}
    inputs[("Settings", "B1")] = InputSpec("int", 300, 1500)
    inputs[("Settings", "B2")] = InputSpec("rate", 0.03, 0.12)
    s: dict[str, object] = {}
    if r0 > 1:
        s[_a1(c0, r0 - 1)] = "Sales log"
    for j, h in enumerate(["Rep", "Product", "Units", "Price", "Revenue", "Margin", "Commission"]):
        s[_a1(c0 + j, r0)] = h
    prod, units, price, rev, margin, comm = (c0 + j for j in range(1, 7))
    first, last = r0 + 1, r0 + n
    reps = rng.sample(PEOPLE, n)
    labels = {}
    for i, rep in enumerate(reps):
        r = first + i
        s[_a1(c0, r)], s[_a1(prod, r)], s[_a1(units, r)] = rep, products[0], 0
        inputs[(sheet, _a1(prod, r))] = InputSpec("choice", choices=tuple(products))
        inputs[(sheet, _a1(units, r))] = InputSpec("int", 1, 30)
        p, u = _a1(prod, r), _a1(units, r)
        s[_a1(price, r)] = f"=VLOOKUP({p},{table},2,FALSE)"
        s[_a1(rev, r)] = f"={u}*{_a1(price, r)}"
        s[_a1(margin, r)] = f"={u}*({_a1(price, r)}-VLOOKUP({p},{table},3,FALSE))"
        s[_a1(comm, r)] = f"=IF({_a1(rev, r)}>=Settings!$B$1,ROUND({_a1(rev, r)}*Settings!$B$2,2),0)"
        for col, what in ((price, "unit price"), (rev, "revenue"), (margin, "margin"), (comm, "commission")):
            labels[(sheet, _a1(col, r))] = f"{what} on {rep}'s order"
    tr, ar = last + 1, last + 2
    s[_a1(c0, tr)], s[_a1(c0, ar)] = "Total", "Average"
    for col, what in ((rev, "revenue"), (margin, "margin"), (comm, "commission")):
        s[_a1(col, tr)] = f"=SUM({_a1(col, first)}:{_a1(col, last)})"
        labels[(sheet, _a1(col, tr))] = f"total {what}"
    s[_a1(rev, ar)] = f"=AVERAGE({_a1(rev, first)}:{_a1(rev, last)})"
    labels[(sheet, _a1(rev, ar))] = "average revenue per order"
    rules = [
        "Price is the list price of the order's product from the Price column of the Prices sheet.",
        "Revenue is Units times Price. Margin is Units times (Price minus the product's Cost from the Prices sheet).",
        "Commission is Revenue times the rate in Settings!B2, rounded to 2 decimals, when Revenue is at or above "
        "the threshold in Settings!B1; otherwise 0.",
        "The Total row sums Revenue, Margin and Commission over every order; the Average row is the mean Revenue.",
    ]

    def revenue_at_threshold(rng, inputs, values):
        cell = rng.choice(
            [
                c
                for (sh, c) in labels
                if sh == sheet and c.startswith(column_letters(rev)) and int(c[len(column_letters(rev)) :]) <= last
            ]
        )
        inputs[("Settings", "B1")] = values[sheet][cell]
        return inputs

    symptom = rng.choice(["Two reps say their commission is wrong.", "The sales totals look off to finance."])
    return GoldenWorkbook(
        "sales", {sheet: s, "Prices": prices, "Settings": cfg}, inputs, rules, labels, symptom, [revenue_at_threshold]
    )


BUILDERS = {"budget": build_budget, "inventory": build_inventory, "payroll": build_payroll, "sales": build_sales}
