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

import json
from common import build_prompt, read_done

def test_resume_drops_half_written_line(tmp_path):
    p = tmp_path / "run.jsonl"
    good = json.dumps({"id": "a", "sample": 0, "hash": "h", "text": "t", "truncated": False})
    p.write_text(good + "\n" + '{"id": "b", "sam')
    assert set(read_done(p, {"a": "h", "b": "h"})) == {("a", 0)}
    assert p.read_text() == good + "\n"   # next append starts on a clean line

def test_resume_rejects_changed_prompt(tmp_path):
    p = tmp_path / "run.jsonl"
    p.write_text(json.dumps({"id": "a", "sample": 0, "hash": "old", "text": "t", "truncated": False}) + "\n")
    with pytest.raises(ValueError):
        read_done(p, {"a": "new"})

def test_prompts():
    shots = [{"statement": "S1", "solution": "R1"}]
    assert all("ЗАДАЧА" in build_prompt("ЗАДАЧА", s, shots) for s in ("P1", "P2", "P3"))
    assert "R1" in build_prompt("ЗАДАЧА", "P3", shots)
    assert "R1" not in build_prompt("ЗАДАЧА", "P2", shots)

def test_root_when_imported_through_relative_path():
    import importlib.util
    here = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("common_rel", here / "src/experiments/../common.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.ROOT == here
