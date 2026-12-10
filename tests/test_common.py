import sys
from pathlib import Path
import pytest
sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from common import load_data, parse_answer

@pytest.mark.parametrize("text, statement, expected", [
    ("**Відповідь:** 600 хв", "", "600"),
    ("Відповідь:\n600", "", "600"),
    ("Відповідь: 3\nОй.\nВідповідь: 4", "", "4"),
    ("Відповідь: 1 220 г.", "", "1220"),
    ("Відповідь: 1 000 000", "", "1000000"),
    ("Відповідь: 3,50", "Обчисли: 1,5 + 2", "3.5"),
    ("Відповідь: 0.0010120", "Обчисли: 1,012 : 1000", "0.001012"),
    ("Відповідь: 0.926", "Обчисли: 926 : 1000", "463/500"),
    ("Відповідь: 2 1/2", "", "5/2"),
    (r"Відповідь: $2\frac{1}{2}$", "", "5/2"),
    (r"Відповідь: $\frac{2}{4}$", "", "1/2"),
    (r"Відповідь: $\boxed{17}$", "", "17"),
    ("Відповідь: x = 17", "", "17"),
    ("Відповідь: 54 км/год", "", "54"),
    ("Відповідь: 1/0", "", None),
    ("Відповідь: <число>", "", None),
    ("просто 5", "", None),
])
def test_parse_answer(text, statement, expected):
    assert parse_answer(text, statement) == expected

def test_reference_answers_survive_parsing():
    train, val, _ = load_data()
    for df in (train, val):
        for r in df.itertuples():
            assert parse_answer("Відповідь: " + r.answer.replace(".", ","), r.statement) == r.answer

def test_split():
    train, val, test = load_data()
    assert (len(train), len(val), len(test)) == (1026, 500, 3561)
    assert not set(train.id) & set(val.id)
    assert val.skill.nunique() == 29
