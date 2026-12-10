"""Spreadsheet formula parser, printer and evaluator for a small Excel subset.

Supports numbers, strings, booleans, cell references (A1, $A$1, Sheet!A1), ranges, the operators
+ - * / ^ = <> < <= > >= and unary minus, and the functions SUM, AVERAGE, MIN, MAX, COUNT, IF, ROUND
and VLOOKUP. Pure Python, no dependencies.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

FUNCTIONS = ("SUM", "AVERAGE", "MIN", "MAX", "COUNT", "IF", "ROUND", "VLOOKUP")
COMPARISONS = ("=", "<>", "<", "<=", ">", ">=")

_TOKEN = re.compile(
    r"\s*(?:"
    r"(?P<number>\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)"
    r"|(?P<string>\"(?:[^\"]|\"\")*\")"
    r"|(?P<ref>(?:(?P<sheet>[A-Za-z_][A-Za-z0-9_]*)!)?\$?[A-Z]{1,3}\$?\d+(?::\$?[A-Z]{1,3}\$?\d+)?)"
    r"|(?P<name>[A-Z][A-Z0-9_]*)"
    r"|(?P<op><=|>=|<>|[-+*/^=<>(),])"
    r")"
)
_CELL = re.compile(r"(\$?)([A-Z]{1,3})(\$?)(\d+)")


class FormulaError(ValueError):
    """A formula that does not parse."""


class SheetError(Exception):
    """An Excel error value (#DIV/0!, #REF!, #N/A, #VALUE!, #CYCLE!)."""


# ---------------------------------------------------------------------------------------------------- cells


def column_index(letters: str) -> int:
    n = 0
    for ch in letters:
        n = n * 26 + ord(ch) - 64
    return n


def column_letters(index: int) -> str:
    out = ""
    while index:
        index, rem = divmod(index - 1, 26)
        out = chr(65 + rem) + out
    return out


@dataclass(frozen=True)
class Cell:
    col: int
    row: int
    col_abs: bool = False
    row_abs: bool = False

    @classmethod
    def parse(cls, text: str) -> Cell:
        m = _CELL.fullmatch(text)
        if not m:
            raise FormulaError(f"bad cell reference {text!r}")
        return cls(column_index(m[2]), int(m[4]), bool(m[1]), bool(m[3]))

    @property
    def name(self) -> str:
        return f"{column_letters(self.col)}{self.row}"

    def text(self) -> str:
        return f"{'$' if self.col_abs else ''}{column_letters(self.col)}{'$' if self.row_abs else ''}{self.row}"


# ---------------------------------------------------------------------------------------------------- AST


@dataclass
class Num:
    value: float


@dataclass
class Str:
    value: str


@dataclass
class Bool:
    value: bool


@dataclass
class Ref:
    sheet: str | None
    start: Cell
    end: Cell | None = None  # set for a range

    def cells(self) -> list[str]:
        if self.end is None:
            return [self.start.name]
        c0, c1 = sorted((self.start.col, self.end.col))
        r0, r1 = sorted((self.start.row, self.end.row))
        return [f"{column_letters(c)}{r}" for r in range(r0, r1 + 1) for c in range(c0, c1 + 1)]


@dataclass
class Unary:
    op: str
    operand: object


@dataclass
class Binary:
    op: str
    left: object
    right: object


@dataclass
class Call:
    name: str
    args: list = field(default_factory=list)


_PRECEDENCE = {"=": 1, "<>": 1, "<": 1, "<=": 1, ">": 1, ">=": 1, "+": 2, "-": 2, "*": 3, "/": 3, "^": 4}


# ---------------------------------------------------------------------------------------------------- parse


def _tokenize(text: str) -> list[tuple[str, str]]:
    tokens, pos = [], 0
    text = text.rstrip()
    while pos < len(text):
        m = _TOKEN.match(text, pos)
        if not m or m.end() == pos:
            raise FormulaError(f"unexpected text at {text[pos : pos + 10]!r}")
        kind = next(k for k in ("number", "string", "ref", "name", "op") if m.group(k) is not None)
        tokens.append((kind, m.group(kind)))
        pos = m.end()
    return tokens


class _Parser:
    def __init__(self, tokens: list[tuple[str, str]]):
        self.tokens, self.i = tokens, 0

    def peek(self) -> tuple[str, str] | None:
        return self.tokens[self.i] if self.i < len(self.tokens) else None

    def take(self, value: str | None = None) -> tuple[str, str]:
        tok = self.peek()
        if tok is None or (value is not None and tok[1] != value):
            raise FormulaError(f"expected {value or 'a token'}, got {tok and tok[1]!r}")
        self.i += 1
        return tok

    def expression(self, min_prec: int = 1):
        left = self.unary()
        while (tok := self.peek()) and tok[0] == "op" and tok[1] in _PRECEDENCE and _PRECEDENCE[tok[1]] >= min_prec:
            op = self.take()[1]
            # ^ is left-associative in Excel too
            left = Binary(op, left, self.expression(_PRECEDENCE[op] + 1))
        return left

    def unary(self):
        tok = self.peek()
        if tok and tok[1] == "-":
            self.take()
            return Unary("-", self.unary())
        if tok and tok[1] == "+":
            self.take()
            return self.unary()
        return self.primary()

    def primary(self):
        kind, value = self.take()
        if kind == "number":
            return Num(float(value))
        if kind == "string":
            return Str(value[1:-1].replace('""', '"'))
        if kind == "ref":
            sheet, _, cells = value.rpartition("!")
            start, _, end = cells.partition(":")
            return Ref(sheet or None, Cell.parse(start), Cell.parse(end) if end else None)
        if kind == "name":
            if value in ("TRUE", "FALSE"):
                return Bool(value == "TRUE")
            if value not in FUNCTIONS:
                raise FormulaError(f"unsupported function {value}")
            self.take("(")
            args = []
            if self.peek() and self.peek()[1] != ")":
                args.append(self.expression())
                while self.peek() and self.peek()[1] == ",":
                    self.take(",")
                    args.append(self.expression())
            self.take(")")
            return Call(value, args)
        if value == "(":
            inner = self.expression()
            self.take(")")
            return inner
        raise FormulaError(f"unexpected {value!r}")


def parse(formula: str):
    """Parse a formula (with or without the leading '=') into an AST; raises FormulaError."""
    text = formula[1:] if formula.startswith("=") else formula
    parser = _Parser(_tokenize(text))
    node = parser.expression()
    if parser.peek() is not None:
        raise FormulaError(f"trailing text {parser.peek()[1]!r}")
    return node


def unparse(node) -> str:
    """Formula text for an AST, without the leading '='."""
    if isinstance(node, Num):
        v = node.value
        return str(int(v)) if v == int(v) and abs(v) < 1e15 else repr(v)
    if isinstance(node, Str):
        return '"' + node.value.replace('"', '""') + '"'
    if isinstance(node, Bool):
        return "TRUE" if node.value else "FALSE"
    if isinstance(node, Ref):
        prefix = f"{node.sheet}!" if node.sheet else ""
        return prefix + node.start.text() + (f":{node.end.text()}" if node.end else "")
    if isinstance(node, Unary):
        return "-" + _wrap(node.operand, 5)
    if isinstance(node, Binary):
        prec = _PRECEDENCE[node.op]
        return f"{_wrap(node.left, prec)}{node.op}{_wrap(node.right, prec + 1)}"
    if isinstance(node, Call):
        return f"{node.name}({','.join(unparse(a) for a in node.args)})"
    raise TypeError(node)


def _wrap(node, prec: int) -> str:
    text = unparse(node)
    if isinstance(node, Binary) and _PRECEDENCE[node.op] < prec:
        return f"({text})"
    return text


def walk(node):
    """Yield every node of an AST, parents first."""
    yield node
    if isinstance(node, Unary):
        yield from walk(node.operand)
    elif isinstance(node, Binary):
        yield from walk(node.left)
        yield from walk(node.right)
    elif isinstance(node, Call):
        for a in node.args:
            yield from walk(a)


def references(node, default_sheet: str) -> set[tuple[str, str]]:
    """Every (sheet, cell) an AST reads."""
    out = set()
    for n in walk(node):
        if isinstance(n, Ref):
            out.update((n.sheet or default_sheet, c) for c in n.cells())
    return out


# ---------------------------------------------------------------------------------------------------- evaluate

Workbook = dict[str, dict[str, object]]  # sheet -> cell name -> number | str | bool | None | "=formula"


def is_formula(value) -> bool:
    return isinstance(value, str) and value.startswith("=")


class Evaluator:
    """Evaluates every cell of a workbook once, with memoisation and cycle detection."""

    def __init__(self, workbook: Workbook):
        self.workbook = workbook
        self._cache: dict[tuple[str, str], object] = {}
        self._active: set[tuple[str, str]] = set()
        self._parsed: dict[tuple[str, str], object] = {}

    def value(self, sheet: str, cell: str):
        """Value of a cell; an error cell returns its SheetError instance."""
        key = (sheet, cell)
        if key in self._cache:
            return self._cache[key]
        if sheet not in self.workbook:
            return SheetError("#REF!")
        raw = self.workbook[sheet].get(cell)
        if not is_formula(raw):
            return raw
        if key in self._active:
            return SheetError("#CYCLE!")
        self._active.add(key)
        try:
            if key not in self._parsed:
                self._parsed[key] = parse(raw)
            result = self._eval(self._parsed[key], sheet)
            if isinstance(result, float) and not math.isfinite(result):
                result = SheetError("#NUM!")
        except SheetError as err:
            result = err
        except FormulaError:
            result = SheetError("#NAME?")
        finally:
            self._active.discard(key)
        self._cache[key] = result
        return result

    def all_values(self) -> dict[str, dict[str, object]]:
        return {s: {c: self.value(s, c) for c in cells} for s, cells in self.workbook.items()}

    # -- internals

    def _scalar(self, node, sheet: str):
        if isinstance(node, Ref) and node.end is not None:
            raise SheetError("#VALUE!")
        v = self._eval(node, sheet)
        if isinstance(v, SheetError):
            raise v
        return v

    def _number(self, node, sheet: str) -> float:
        v = self._scalar(node, sheet)
        if v is None:
            return 0.0
        if isinstance(v, bool):
            return float(v)
        if isinstance(v, (int, float)):
            return float(v)
        raise SheetError("#VALUE!")

    def _range_values(self, node, sheet: str) -> list:
        """Values an aggregate sees: range cells (numbers only) and scalar arguments."""
        if isinstance(node, Ref):
            out = []
            for c in node.cells():
                v = self.value(node.sheet or sheet, c)
                if isinstance(v, SheetError):
                    raise v
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    out.append(float(v))
            return out
        return [self._number(node, sheet)]

    def _eval(self, node, sheet: str):
        if isinstance(node, (Num, Str, Bool)):
            return node.value
        if isinstance(node, Ref):
            if node.end is not None:
                raise SheetError("#VALUE!")
            v = self.value(node.sheet or sheet, node.start.name)
            if isinstance(v, SheetError):
                raise v
            return v
        if isinstance(node, Unary):
            return -self._number(node.operand, sheet)
        if isinstance(node, Binary):
            return self._binary(node, sheet)
        if isinstance(node, Call):
            return self._call(node, sheet)
        raise TypeError(node)

    def _binary(self, node: Binary, sheet: str):
        if node.op in COMPARISONS:
            a, b = self._scalar(node.left, sheet), self._scalar(node.right, sheet)
            a = 0.0 if a is None else a
            b = 0.0 if b is None else b
            if isinstance(a, str) != isinstance(b, str):
                return node.op == "<>"
            if isinstance(a, str):
                a, b = a.lower(), b.lower()
            return {"=": a == b, "<>": a != b, "<": a < b, "<=": a <= b, ">": a > b, ">=": a >= b}[node.op]
        a, b = self._number(node.left, sheet), self._number(node.right, sheet)
        if node.op == "+":
            return a + b
        if node.op == "-":
            return a - b
        if node.op == "*":
            return a * b
        if node.op == "/":
            if b == 0:
                raise SheetError("#DIV/0!")
            return a / b
        try:
            return float(a**b)
        except (OverflowError, ZeroDivisionError, TypeError) as err:
            raise SheetError("#NUM!") from err

    def _call(self, node: Call, sheet: str):
        name, args = node.name, node.args
        if name in ("SUM", "AVERAGE", "MIN", "MAX", "COUNT"):
            if not args:
                raise SheetError("#VALUE!")
            values = [v for a in args for v in self._range_values(a, sheet)]
            if name == "SUM":
                return sum(values)
            if name == "COUNT":
                return float(len(values))
            if not values:
                if name == "AVERAGE":
                    raise SheetError("#DIV/0!")
                return 0.0
            if name == "AVERAGE":
                return sum(values) / len(values)
            return min(values) if name == "MIN" else max(values)
        if name == "IF":
            if len(args) not in (2, 3):
                raise SheetError("#VALUE!")
            cond = self._scalar(args[0], sheet)
            if isinstance(cond, str):
                raise SheetError("#VALUE!")
            branch = args[1] if cond else (args[2] if len(args) == 3 else Bool(False))
            return self._scalar(branch, sheet)
        if name == "ROUND":
            if len(args) != 2:
                raise SheetError("#VALUE!")
            x, digits = self._number(args[0], sheet), int(self._number(args[1], sheet))
            scale = 10.0**digits
            # Excel rounds half away from zero
            return math.copysign(math.floor(abs(x) * scale + 0.5) / scale, x)
        if name == "VLOOKUP":
            return self._vlookup(args, sheet)
        raise SheetError("#NAME?")

    def _vlookup(self, args: list, sheet: str):
        if len(args) not in (3, 4) or not isinstance(args[1], Ref) or args[1].end is None:
            raise SheetError("#VALUE!")
        key = self._scalar(args[0], sheet)
        col = int(self._number(args[2], sheet))
        exact = len(args) == 3 or not self._scalar(args[3], sheet)
        table = args[1]
        c0 = min(table.start.col, table.end.col)
        c1 = max(table.start.col, table.end.col)
        r0, r1 = sorted((table.start.row, table.end.row))
        if col < 1 or col > c1 - c0 + 1:
            raise SheetError("#REF!")
        tsheet = table.sheet or sheet
        best = None
        for r in range(r0, r1 + 1):
            cand = self.value(tsheet, f"{column_letters(c0)}{r}")
            if isinstance(cand, SheetError):
                raise cand
            if exact:
                if _lookup_equal(cand, key):
                    best = r
                    break
            elif isinstance(cand, (int, float)) and isinstance(key, (int, float)) and cand <= key:
                best = r
        if best is None:
            raise SheetError("#N/A")
        v = self.value(tsheet, f"{column_letters(c0 + col - 1)}{best}")
        if isinstance(v, SheetError):
            raise v
        return v


def _lookup_equal(a, b) -> bool:
    if isinstance(a, str) and isinstance(b, str):
        return a.lower() == b.lower()
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return float(a) == float(b)
    return False


def evaluate(workbook: Workbook) -> dict[str, dict[str, object]]:
    """Value of every cell of a workbook."""
    return Evaluator(workbook).all_values()
