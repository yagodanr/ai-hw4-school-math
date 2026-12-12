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

import pandas as pd
import common

def test_score_records_one_row_per_run(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "RESULTS", tmp_path / "results.csv")
    _, val, _ = load_data()
    texts = ["Відповідь: " + a for a in val.answer]
    texts[0] = "без відповіді"
    out = pd.DataFrame({"id": val.id.values[::-1], "sample": 0, "text": texts[::-1], "truncated": False})
    scored = common.score("r", "m", "P2", out, 1.0)
    assert scored.correct.sum() == 499 - (val.answer[0] == "0") and scored.pred[0] == "0"
    common.score("r", "m", "P2", out, 2.0)
    res = pd.read_csv(tmp_path / "results.csv")
    assert len(res) == 1 and res.unparsed[0] == 1 and res.minutes[0] == 2.0

from common import ROOT, write_submission

def test_submission_order_and_completeness():
    ids = list(pd.read_csv(ROOT / "data/sample_submission.csv", dtype=str).id)
    path = write_submission({i: "1/2" for i in reversed(ids)}, "_test")
    saved = pd.read_csv(path, dtype=str)
    path.unlink()
    assert list(saved.columns) == ["id", "answer"] and list(saved.id) == ids

def test_submission_rejects_missing_rows():
    with pytest.raises(ValueError):
        write_submission({"d455c8": "1"}, "_test")

from common import vote

def test_vote():
    assert vote(["5", "7", "7"]) == "7"
    assert vote(["5", "7"]) == "5"
    assert vote([None, None, "3"]) == "3"
    assert vote([None]) == "0"

def test_p5_prompt():
    p = build_prompt("ЗАДАЧА", "P5")
    assert p.endswith("Задача: ЗАДАЧА") and "НСК" in p and "Відповідь: <число>" in p

def test_generate_halves_batch_on_oom(tmp_path):
    import torch
    from types import SimpleNamespace
    from transformers import BatchEncoding
    class Tok:
        eos_token_id, pad_token_id = 1, 0
        def apply_chat_template(self, msgs, **kw): return msgs[0]["content"]
        def get_vocab(self): return {}
        def __call__(self, texts, **kw): return BatchEncoding({"input_ids": torch.ones(len(texts), 3, dtype=torch.long)})
        def decode(self, row, **kw): return "Відповідь: 7"
    class Model:
        generation_config, device, sizes = SimpleNamespace(eos_token_id=1), "cpu", []
        def generate(self, input_ids, **kw):
            self.sizes.append(len(input_ids))
            if len(input_ids) > 2: raise torch.OutOfMemoryError("fake")
            return torch.cat([input_ids, torch.tensor([[5, 1]] * len(input_ids))], 1)
    model = Model()
    out = common.generate(model, Tok(), {str(k): f"q{k}" for k in range(5)}, tmp_path / "g.jsonl", batch_size=4)
    assert list(out.id) == [str(k) for k in range(5)] and not out.truncated.any()
    assert max(model.sizes[1:]) <= 2
