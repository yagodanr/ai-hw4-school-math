# HW4 School Math Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task by task. If superpowers is not installed, follow the steps in order. Steps use checkboxes (`- [ ]`).

**Goal:** Fine-tune Gemma-3-4B or MamayLM-4B to solve Ukrainian grade-5 math step by step, beat 84.3%, and cover every graded part.

**Architecture:** `src/common.py` holds everything shared: data, prompts, generation, parsing, scoring. Notebooks in `src/experiments/` run the experiments on the GPU. Qwen3-4B writes training solutions, and only those with the correct answer are kept.

**Tech Stack:** Python, PyTorch ROCm (already in `../.venv`), transformers, peft, accelerate, pandas, scikit-learn, pytest.

**Spec:** `docs/superpowers/specs/2026-12-10-hw4-school-math-design.md`

## Global Constraints

**Deadlines (Kyiv):** Kaggle Sat 12 Dec 23:59. Repo, report and Hugging Face model Sun 13 Dec 23:59. No pushes after Sun 20:00.

**Who runs what**
- The agent writes code and runs CPU tests. **Steps marked [USER] are done by Yagodanr**, who runs notebooks in VS Code with the `../.venv` kernel. The agent stops there and waits for "done", then reads the saved outputs.
- Only one GPU notebook at a time. Restart the kernel before opening the next one.

**Course rules**
- No closed model (including the agent) writes solutions, labels or worked examples. Those come from Qwen3-4B.
- Tune nothing on `test.csv`. Never train on validation rows. Don't use the dataset's public source.
- Code may reformat the model's answer, never compute it.

**Repo rules**
- Never edit `index.html`, `assets/` or `.github/`: any change voids the grade.
- Yagodanr writes `report.md`.
- No `Co-Authored-By` or other attribution lines in commits.
- Run commands from the repo root. Never reinstall or upgrade `torch`.
- Keep code minimal: no unused options or abstractions. Keep notebook output short, because long printouts lose points.

**Fixed values:** seed 42; 500 validation rows; models `google/gemma-3-4b-it`, `INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0`, teacher `Qwen/Qwen3-4B` with `enable_thinking=False`; Kaggle slug `ukrainian-school-math-slm-hw4-ucu-ai-2026`.

## Change 2026-12-11: P5 prompt (agreed with Yagodanr)

- New strategy **P5** in `build_prompt` (exact text in `src/common.py`): explain what the condition means first (counting, НСД, НСК, reducing, fractions, rounding hints), then solve step by step. P1–P3 are unchanged.
- `01_prompting` adds one run, `mamay_P5` (MamayLM, P5, greedy, `max_new_tokens=512`). The other 6 runs are not rerun: finished runs are graded from their saved outputs.
- `02_data`: Qwen3 writes D1 and D2 with P5 and `max_new_tokens=512`. Same answer filter.
- `03_finetune` and `05_final`: training input and all fine-tuned inference use P5 (`max_new_tokens=512`).
- Follow-on (ledgered ruling): P5 prompts are up to 368 tokens, so the training length limit is 1024 instead of 768, and the batch is 2 with accumulation 4 (same effective batch 8) to fit 16 GB at that length.
- P5 counts as a prompting setup when choosing the best prompting run (`_P[1235]`).
- **Revised 2026-12-11 evening (Yagodanr):** `mamay_P5` scored 87.0% (P3 90.2%, P2 85.4%); P5 helps divisibility/rounding but breaks plain subtraction and decimals. D1, D2, training input and all fine-tuned inference therefore use **P3** (P2 + the 3 Qwen worked examples, `max_new_tokens=384`). P3 prompts are up to 499 tokens, so the 1024 length limit and batch 2 × accumulation 4 stay.
- **Order changed:** the first Kaggle submission (Task 4) is postponed; run `02_data` and `03_finetune` first, then `04_submit` and `05_final` in the night after fine-tuning.
- **P4 cut for time** (the plan's first cut if late): the P4 cells moved from `05_final` to `07_vote.ipynb`, which is not queued. `03_finetune` → `04_submit` → `05_final` run automatically after `02_data` (queue log: `outputs/raw/queue.log`). Kaggle submissions and the Hugging Face upload stay manual.

## Review Focus

1. A prompt or setting changes but saved outputs from the old one are reused: must raise an error (Task 2).
2. A power cut leaves a half-written last line: that row is regenerated, nothing else is lost (Task 2).
3. Answers arrive as `1 220`, `2 1/2`, LaTeX or `**Відповідь:**`: parsed correctly (Task 1).
4. LoRA attaches to the image encoder, or validation rows enter training: must stop (Task 6).
5. Submission rows are missing, duplicated or out of order: must stop (Task 4).

## Files

| File | Responsibility | Task |
|---|---|---|
| `src/common.py` | Data, prompts, generation, parsing, scoring | 1, 2, 4 |
| `src/synthetic.py` | New problems with computed answers | 5 |
| `tests/test_common.py`, `tests/test_synthetic.py` | CPU tests | 1, 2, 4, 5 |
| `src/experiments/00_smoke.ipynb` | Does the GPU work? | 2 |
| `src/experiments/01_prompting.ipynb` | P1–P3, error analysis | 3 |
| `src/experiments/02_data.ipynb` | D1, D2 | 5 |
| `src/experiments/03_finetune.ipynb` | F1, F2, upload | 6, 8 |
| `src/experiments/04_submit.ipynb` | Voting, submissions | 4, 7 |
| `splits/val_ids.csv`, `outputs/results.csv` | Tracked results | 1, 3 |

---

### Task 1: Data, split and answer parsing

**Files:** Create `.gitignore`, `requirements.txt`, `src/common.py`, `tests/test_common.py`, `splits/val_ids.csv`

**Produces:**
- `ROOT: Path`, `SEED = 42`, `GEMMA`, `MAMAY`, `QWEN`
- `load_data() -> tuple[DataFrame, DataFrame, DataFrame]`: train (1,026), val (500), test (3,561); all columns read as strings with `keep_default_na=False`
- `canonical(value: Fraction, statement: str) -> str`
- `parse_answer(text: str, statement: str) -> str | None`; `None` means no usable answer

- [ ] **Step 1: Install packages without touching torch**

```bash
../.venv/bin/python -c "import torch; print(torch.__version__, torch.version.hip, torch.cuda.is_available())"
uv pip install --dry-run --python ../.venv/bin/python transformers peft accelerate huggingface_hub pandas scikit-learn pytest jinja2
```

Stop and ask if the dry run would change `torch`. Otherwise repeat without `--dry-run`, rerun the first command, and expect identical output ending in `True`.

- [ ] **Step 2: Set up files**
  - `.gitignore`: `*.zip`, `data/`, `checkpoints/`, `outputs/raw/`, `__pycache__/`, `.ipynb_checkpoints/`
  - `requirements.txt`: the packages above with installed versions, plus the `torch` version as a comment
  - Unzip the dataset into `data/`

- [ ] **Step 3: Write the failing tests** in `tests/test_common.py`

```python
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
    ("Відповідь: 1\u00a0000\u00a0000", "", "1000000"),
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
```

- [ ] **Step 4:** Run `../.venv/bin/python -m pytest tests -q`. Expected: import error.

- [ ] **Step 5: Implement.** Split: `train_test_split(test_size=500, stratify=df.skill, random_state=42)`; write `splits/val_ids.csv` once, and read it on later calls. Use this parser, already checked against all 1,526 train answers:

```python
NUMBER = re.compile(r"-?\d+(?:[.,]\d+)?(?:\s*/\s*\d+)?")

def canonical(value, statement):
    if value.denominator == 1:
        return str(value.numerator)
    rest = value.denominator
    for p in (2, 5):
        while rest % p == 0:
            rest //= p
    # Reference answers are decimals only when the problem itself contains a decimal.
    if rest != 1 or not re.search(r"\d,\d", statement):
        return f"{value.numerator}/{value.denominator}"
    places = 0
    while (value * 10**places).denominator != 1:
        places += 1
    digits = str(abs(int(value * 10**places))).zfill(places + 1)
    return f"{'-' if value < 0 else ''}{digits[:-places]}.{digits[-places:]}"

def parse_answer(text, statement):
    parts = re.split(r"відповідь\W*?:", text, flags=re.I)
    if len(parts) == 1:
        return None
    t = parts[-1].replace("−", "-").replace("{,}", ",")
    t = re.sub(r"\\[dt]?frac\s*\{(\d+)\}\s*\{(\d+)\}", r" \1/\2", t)
    t = re.sub(r"\\[,;:! ]|~", " ", t)
    mixed = re.search(r"(-?)(\d+)\s+(\d+)\s*/\s*(\d+)", t)
    # Join thousands groups: "1 220" -> "1220", but leave "2 100/200" alone.
    t = re.sub(r"(?<![\d.,/])\d{1,3}(?:\s\d{3})+(?![\d/])", lambda m: re.sub(r"\s", "", m[0]), t)
    m = NUMBER.search(t)
    if not m:
        return None
    try:
        if mixed and m[0] == mixed[1] + mixed[2]:
            value = int(mixed[2]) + Fraction(int(mixed[3]), int(mixed[4]))
            return canonical(-value if mixed[1] else value, statement)
        return canonical(Fraction(re.sub(r"\s", "", m[0]).replace(",", ".")), statement)
    except (ZeroDivisionError, ValueError):
        return None
```

- [ ] **Step 6:** Run the tests. Expected: 19 passed.
- [ ] **Step 7:** Commit: `feat: data split and answer parsing` (include `docs/`).

---

### Task 2: Generation and GPU smoke test

**Files:** Modify `src/common.py`, `tests/test_common.py`; create `src/experiments/00_smoke.ipynb`

**Produces:**
- `build_prompt(statement: str, strategy: str, shots: list[dict] = ()) -> str`, with strategy `"P1"`, `"P2"`, `"P3"` or `"P5"`; a shot is `{"statement": str, "solution": str}`
- `load_model(name: str, adapter: str | None = None) -> (model, tokenizer)`
- `read_done(path: Path, hashes: dict[str, str]) -> dict[tuple[str, int], dict]`
- `generate(model, tok, prompts: dict[str, str], path: Path, max_new_tokens=512, batch_size=16, n=1, temperature=None) -> DataFrame` with columns `id, sample, text, truncated`; `temperature=None` means greedy

- [ ] **Step 1: Write the failing tests**

```python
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
```

- [ ] **Step 2:** Run the tests. Expected: import error.

- [ ] **Step 3: Implement prompts, with this exact text.** P3 is P2 with the examples placed before the final `Задача:`, each as `Приклад:\nЗадача: …\nРозв'язок: …`.

```python
P1 = """Розв'яжи задачу з математики. Напиши лише один рядок, без пояснень і одиниць вимірювання:
Відповідь: <число>

Задача: {statement}"""

P2 = """Розв'яжи задачу з математики для 5 класу. Міркуй коротко, крок за кроком, і перевіряй обчислення.
Останній рядок напиши лише так, без одиниць вимірювання:
Відповідь: <число>

Задача: {statement}"""
```

- [ ] **Step 4: Implement `load_model`.** `AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, device_map={"": 0})`; tokenizer `padding_side="left"`. With an adapter, load it through `PeftModel` and call `merge_and_unload()`.

- [ ] **Step 5: Implement `read_done` and `generate`**
  - `hash` is SHA-256 of prompt, `max_new_tokens` and `temperature`.
  - Render each prompt as one user message with `apply_chat_template(..., tokenize=False, add_generation_prompt=True, enable_thinking=False)`, then tokenize with `add_special_tokens=False` (the template already adds the start token).
  - Stop tokens: everything in `model.generation_config.eos_token_id`, plus `tok.eos_token_id`, plus `<end_of_turn>` when the tokenizer has it. `truncated` is true if none was produced.
  - Sort by prompt length. After each batch, append to the JSONL at `path` and flush.

- [ ] **Step 6:** Run the tests. Expected: 22 passed. Commit: `feat: resumable generation`.

- [ ] **Step 7: Write `00_smoke.ipynb`**
  1. MamayLM with P2 on the first 20 validation rows. Print 3 outputs, accuracy, and estimated minutes for 500 rows (time × 25).
  2. 20 LoRA steps at batch 4, using the Task 6 settings on those rows' inputs with dummy target `Відповідь: 0`. Print first and last loss and peak GPU memory. Save nothing.

- [ ] **Step 8 [USER]:** Accept the Gemma licence at https://huggingface.co/google/gemma-3-4b-it, run `../.venv/bin/hf auth login` with a **write** token, then run `00_smoke.ipynb`.

- [ ] **Step 9: Check the gate**

| Check | Pass | If it fails |
|---|---|---|
| Output | Readable Ukrainian | Stop: move everything to Colab |
| Speed | Under 40 min per 500 rows | Try batch 32 and `max_new_tokens=384` once, then Colab |
| Training | Finite loss, no out-of-memory | Try batch 1 with 4× accumulation once, then train on Colab |

Colab means T4 with Unsloth 4-bit. Stop and agree the change with Yagodanr first.

- [ ] **Step 10:** Commit: `test: GPU smoke test`.

---

### Task 3: Prompting experiments

**Files:** Modify `src/common.py`; create `src/experiments/01_prompting.ipynb`, `splits/shots.json`, `outputs/results.csv`

**Produces:**
- `score(run: str, model: str, strategy: str, out: DataFrame, minutes: float) -> DataFrame`: one prediction per validation row, with columns `id, skill, statement, answer, pred, text, correct`. It also adds or replaces the row for `run` in `outputs/results.csv`, with columns `run, model, strategy, n, accuracy, truncated, unparsed, minutes`. A `None` prediction becomes `"0"` and counts as unparsed.
- `splits/shots.json`: 3 shots for P3

- [ ] **Step 1: Implement `score`.**

- [ ] **Step 2: Write the notebook**
  1. **Shots:** Qwen3 solves, with P2 and greedy decoding, the first 5 train-split rows of `N-SUB-MULTI`, `D-ADD` and `F-REDUCE`. Keep the first correct one per skill.
  2. **Runs:** P1, P2, P3 on both models, greedy, plus `mamay_P5` (MamayLM, P5, greedy). Names: `gemma_P1` … `mamay_P3`, `mamay_P5`. Raw outputs go to `outputs/raw/<run>.jsonl`. Use `max_new_tokens=32` for P1, 384 for P2/P3 (speed gate) and 512 for P5. Delete each model and call `torch.cuda.empty_cache()` before loading the next.
  3. **Results:** a table of the 6 runs with ± 95% intervals, and an accuracy heatmap by skill and run saved to `images/skills_prompting.png`.
  4. **Errors:** for the best run, the 8 weakest skills with one wrong output each, cut to 300 characters. Also the share of wrong answers that match a `value` in that row's `typical_errors`.

- [ ] **Step 3 [USER]:** Run `01_prompting.ipynb`.
- [ ] **Step 4:** Check that `results.csv` has 7 rows and no run has more than 5% truncated or unparsed. If one does, read 5 such outputs and fix the cause before going on. `gemma_P2` and `mamay_P2` should be roughly near 81% and 84%; a gap over 8 points suggests a bug.
- [ ] **Step 5:** Commit: `feat: prompting experiments`.

---

### Task 4: First Kaggle submission

**Files:** Modify `src/common.py`, `tests/test_common.py`; create `src/experiments/04_submit.ipynb`

**Produces:** `write_submission(preds: dict[str, str], name: str) -> Path`, writing `outputs/submissions/<name>.csv` in `sample_submission.csv` order

- [ ] **Step 1: Write the failing tests**

```python
import pandas as pd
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
```

- [ ] **Step 2:** Run (expect an import error), implement, run again. Expected: 24 passed.
- [ ] **Step 3:** In `04_submit.ipynb`, run the best prompting setup on the test set and write `prompting_best.csv`.
- [ ] **Step 4 [USER]:** Run the notebook, then submit:

```bash
../.venv/bin/kaggle competitions submit -c ukrainian-school-math-slm-hw4-ucu-ai-2026 -f outputs/submissions/prompting_best.csv -m "best prompting"
```

- [ ] **Step 5:** Commit: `feat: first submission`.

---

### Task 5: Training data

**Files:** Create `src/synthetic.py`, `tests/test_synthetic.py`, `src/experiments/02_data.ipynb`

**Produces:**
- `make_problems(skill: str, n: int, seed: int) -> DataFrame` with columns `id, skill, statement, answer`; ids `syn_<skill>_<k>`; unique statements
- `data/d1.jsonl`, `data/d2.jsonl`: one `{"id", "skill", "statement", "solution"}` per line

Problem formats (inclusive ranges; decimals use a comma):

| Skill | Statement | Numbers |
|---|---|---|
| `N-ADD-MULTI` | `Обчисли: a + b` | 100–9999 |
| `N-SUB-MULTI` | `Обчисли: a - b` | 100–9999, a > b |
| `N-MUL-MULTI` | `Обчисли: a × b` | a 12–999, b 2–99 |
| `N-DIV-MULTI` | `Обчисли: a : b` | b 2–12, exact quotient 12–9999 |
| `D-ADD` | `Обчисли: a + b` | 1–50, 1–2 decimal places each |
| `D-SUB` | `Обчисли: a - b` | same, a > b |
| `D-MUL10` | `Обчисли: a × p` or `Обчисли: a : p` | p ∈ {10, 100, 1000}; a has 1–3 decimal places, or is a 2–3 digit integer when dividing |
| `N-ROUND` | `Округли число a до десятків.` / `сотень.` / `тисяч.` | 1000–999999, half rounds up |
| `F-REDUCE` | `Скороти дріб a/b повністю. Який чисельник має скорочений дріб?`, the same with `знаменник`, or `На яке найбільше число можна скоротити дріб a/b?` | a < b ≤ 220, gcd > 1 |

- [ ] **Step 1: Write the failing tests**

```python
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
```

- [ ] **Step 2:** Run (expect an import error). Implement with `Fraction` and `canonical`, never floats. Run again: all pass.

- [ ] **Step 3: Write `02_data.ipynb`**
  1. **Base model:** the better of `gemma_P2` and `mamay_P2`; MamayLM on a tie.
  2. **D1:** Qwen3, prompt P3, `max_new_tokens=384`, train split, `n=2`, temperature 0.7.
  3. **D2:** skills from the table where the base model's P2 accuracy is below its overall accuracy. Split 2,000 problems evenly. Drop statements found in train, validation or test. Qwen3 solves each once with P3, greedy, `max_new_tokens=384`.
  4. **Filter both:** keep solutions that are correct, not truncated, and contain no Chinese characters (`[\u4e00-\u9fff]`). Cut the text at its last `Відповідь:`, append `Відповідь: <reference answer>`, and remove exact duplicates.
  5. **Print:** rows kept out of rows generated, overall and per skill.

- [ ] **Step 4 [USER]:** Run `02_data.ipynb`.
- [ ] **Step 5:** Expect about 90% or more kept. Show Yagodanr 5 random solutions to read. Commit: `feat: training data`.

---

### Task 6: Fine-tuning F1 and F2

**Files:** Create `src/experiments/03_finetune.ipynb`

**Produces:** adapters in `checkpoints/F1/final` and `checkpoints/F2/final`; runs `F1` and `F2` in `results.csv`

- [ ] **Step 1: Write the training cells.** Use `transformers.Trainer`.

| Setting | Value |
|---|---|
| Data | F1: D1; F2: D1 + D2, shuffled with seed 42 |
| LoRA | rank 16, alpha 32, dropout 0.05 |
| Target modules (regex) | `^(?!.*vision).*\.(q_proj\|k_proj\|v_proj\|o_proj\|gate_proj\|up_proj\|down_proj)$`, with plain `\|` as OR in code |
| Training | 2 epochs, learning rate 1e-4, cosine, 3% warmup, batch 2, accumulation 4, bf16, gradient checkpointing with `use_reentrant=False` |
| Saving | every 100 steps, keep 1, resume automatically if a checkpoint exists |

  - Input: the P3 prompt rendered exactly as in `generate`, then solution + `<end_of_turn>`. Labels are `-100` on the prompt. Drop rows over 1024 tokens.
  - Add `token_type_ids` of zeros: Gemma 3's multimodal class can require them in training.
  - Call `model.enable_input_require_grads()` and set `use_cache=False`.

- [ ] **Step 2: Add guards before training**

```python
assert not set(r["id"] for r in rows) & set(val.id)
assert not set(r["statement"] for r in rows) & (set(val.statement) | set(test.statement))
trainable = [n for n, p in model.named_parameters() if p.requires_grad]
assert trainable and not any("vision" in n for n in trainable)
```

- [ ] **Step 3: Add evaluation.** For each adapter: free the trainer, run `load_model(base, adapter)`, prompt P3, greedy, `max_new_tokens=384`, 500 validation rows, then `score`. Show the final table (best prompting, F1, F2), a per-skill comparison saved to `images/skills_finetune.png`, and the loss curve saved to `images/loss.png`. For F1 vs F2, print how many rows only one of them got right.

- [ ] **Step 4 [USER]:** Start the whole notebook Friday night, with sleep mode off.
- [ ] **Step 5:** If F2 − F1 is under 1.9 points, call it a tie and pick F1. Commit: `feat: fine-tuning`.

---

### Task 7: Voting and final submissions

**Files:** Modify `src/common.py`, `tests/test_common.py`, `src/experiments/04_submit.ipynb`

**Produces:** `vote(preds: list[str | None]) -> str`: the most common non-`None` answer; the earliest wins ties; `"0"` if all are `None`

- [ ] **Step 1: Write the failing test**

```python
from common import vote

def test_vote():
    assert vote(["5", "7", "7"]) == "7"
    assert vote(["5", "7"]) == "5"
    assert vote([None, None, "3"]) == "3"
    assert vote([None]) == "0"
```

- [ ] **Step 2:** Run (expect an import error), implement, run again.
- [ ] **Step 3: Extend `04_submit.ipynb`**
  1. Winner, P3, greedy, on test → `finetuned.csv`.
  2. P4 on validation: 5 samples, temperature 0.7, for the best prompting setup (`P4_prompting`) and the winner with P3 (`P4_finetuned`).
  3. Only if `P4_finetuned` beats greedy: run it on test → `finetuned_vote.csv`.
- [ ] **Step 4 [USER]:** Run the notebook. Submit each file with the Task 4 command. By **Sat 20:00**, select two finals on Kaggle: the two with the best validation accuracy.
- [ ] **Step 5:** Commit: `feat: final submissions`.

**If late:** skip P4 first, then D2/F2. Never skip F1 or the model card.

---

### Task 8: Publish

**Files:** Modify `src/experiments/03_finetune.ipynb`; create `docs/report_facts.md`

- [ ] **Step 1:** Add a final cell that uploads the winning adapter to `<HF user>/<base model>-ukrainian-school-math-lora` as a public model. The user name comes from `HfApi().whoami()["name"]`. The model card states: base model, Gemma licence, training data and how D1 and D2 were made, training settings, validation accuracy with n = 500, and a loading example.
- [ ] **Step 2 [USER]:** Run that cell only.
- [ ] **Step 3:** Write `docs/report_facts.md` for Yagodanr: the results table, failed attempts, final model, submitted file names, run instructions, and links. Facts and numbers only.
- [ ] **Step 4 [USER]:** Write `report.md`: 1–2 pages, header filled in, with the two selected submission files and the Hugging Face link. Extra tables go in an appendix.
- [ ] **Step 5 [USER]:** Make the repo public, set **Settings → Pages → Source** to GitHub Actions, push, and check that the page opens. Submit the repository link to the LMS.
- [ ] **Step 6:** Before **Sun 20:00**, verify:

```bash
../.venv/bin/python -m pytest tests -q
git status --short                                  # empty
git diff $(git rev-list --max-parents=0 HEAD) HEAD --stat -- index.html assets .github   # empty
git log --format=%B | grep -ci "co-authored-by"     # 0
```

Open the GitHub repo, Pages site and Hugging Face model in a private browser window: all three must load.
