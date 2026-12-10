import sys
from fractions import Fraction
from pathlib import Path
import pytest
sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from common import parse_answer
from synthetic import SKILLS, make_problems

@pytest.mark.parametrize("skill", SKILLS)
def test_problems(skill):
    df = make_problems(skill, 200, 42)
    assert len(df) == 200 and df.statement.is_unique
    assert df.equals(make_problems(skill, 200, 42))
    for r in df.itertuples():
        assert parse_answer("Відповідь: " + r.answer, r.statement) == r.answer

def test_rounding_goes_up_at_half():
    for r in make_problems("N-ROUND", 500, 1).itertuples():
        a = int(r.statement.split()[2])
        step = {"десятків.": 10, "сотень.": 100, "тисяч.": 1000}[r.statement.split()[-1]]
        assert int(r.answer) == (a + step // 2) // step * step

@pytest.mark.parametrize("skill", ["N-ADD-MULTI", "N-SUB-MULTI", "N-MUL-MULTI", "N-DIV-MULTI", "D-ADD", "D-SUB", "D-MUL10"])
def test_arithmetic(skill):
    ops = {"+": lambda a, b: a + b, "-": lambda a, b: a - b, "×": lambda a, b: a * b, ":": lambda a, b: a / b}
    for r in make_problems(skill, 200, 7).itertuples():
        a, op, b = r.statement.removeprefix("Обчисли: ").replace(",", ".").split()
        assert ops[op](Fraction(a), Fraction(b)) == Fraction(r.answer)
