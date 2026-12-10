import pytest
from sheetproof.formulas import FormulaError, SheetError, evaluate, parse, unparse


def _eval(cells: dict, sheets: dict | None = None):
    wb = {"S": cells, **(sheets or {})}
    return evaluate(wb)["S"]


def test_arithmetic_precedence_and_unary():
    v = _eval({"A1": 2, "A2": 3, "B1": "=A1+A2*4", "B2": "=(A1+A2)*4", "B3": "=-A1^2", "B4": "=2^3^2"})
    assert v["B1"] == 14 and v["B2"] == 20
    assert v["B3"] == 4  # Excel negates before ^: =-2^2 is 4
    assert v["B4"] == 64  # left-associative, as in Excel


def test_aggregates_skip_text_and_blanks():
    v = _eval(
        {
            "A1": 1,
            "A2": "x",
            "A3": None,
            "A4": 5,
            "B1": "=SUM(A1:A4)",
            "B2": "=AVERAGE(A1:A4)",
            "B3": "=COUNT(A1:A4)",
            "B4": "=MIN(A1:A4)",
            "B5": "=MAX(A1:A4,10)",
        }
    )
    assert (v["B1"], v["B2"], v["B3"], v["B4"], v["B5"]) == (6, 3, 2, 1, 10)


def test_if_comparisons_and_round_half_away_from_zero():
    v = _eval(
        {"A1": 40, "B1": "=IF(A1>40,1,2)", "B2": "=IF(A1>=40,1,2)", "B3": "=ROUND(2.5,0)", "B4": "=ROUND(-2.5,0)"}
    )
    assert (v["B1"], v["B2"], v["B3"], v["B4"]) == (2, 1, 3, -3)


def test_cross_sheet_vlookup_exact():
    v = _eval(
        {"A1": "pear", "B1": "=VLOOKUP(A1,Prices!A1:B3,2,FALSE)", "B2": '=VLOOKUP("kiwi",Prices!A1:B3,2,FALSE)'},
        {"Prices": {"A1": "apple", "B1": 1.5, "A2": "pear", "B2": 2.25, "A3": "fig", "B3": 3}},
    )
    assert v["B1"] == 2.25
    assert isinstance(v["B2"], SheetError) and str(v["B2"]) == "#N/A"


def test_errors_are_values_not_exceptions():
    v = _eval({"A1": 0, "B1": "=1/A1", "B2": "=B1+1", "C1": "=C2", "C2": "=C1"})
    assert str(v["B1"]) == "#DIV/0!" and str(v["B2"]) == "#DIV/0!"
    assert str(v["C1"]) == "#CYCLE!"


@pytest.mark.parametrize(
    "text",
    [
        "SUM(A1:B2)+Sheet2!$C$3",
        "IF(A1<=B1,A1-B1,-(A1+B1))",
        "ROUND(A1/3,2)*100",
        "VLOOKUP(A2,Prices!$A$2:$C$9,3,FALSE)",
        "(A1-B1)/(C1-D1)",
        '"a""b"',
    ],
)
def test_unparse_roundtrip(text):
    assert unparse(parse(text)) == text
    assert unparse(parse(unparse(parse(text)))) == unparse(parse(text))


@pytest.mark.parametrize("text", ["SUM(A1", "FOO(1)", "1+", "A1 B1"])
def test_parse_errors(text):
    with pytest.raises(FormulaError):
        parse(text)
