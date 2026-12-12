import hashlib
import json
import re
from fractions import Fraction
from pathlib import Path

import pandas as pd
import torch
from peft import PeftModel
from sklearn.model_selection import train_test_split
from transformers import AutoModelForCausalLM, AutoTokenizer
from huggingface_hub.utils import disable_progress_bars
from transformers.utils import logging as hf_logging

disable_progress_bars()  # keep notebook output short
hf_logging.disable_progress_bar()

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
GEMMA = "google/gemma-3-4b-it"
MAMAY = "INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0"
QWEN = "Qwen/Qwen3-4B"
RESULTS = ROOT / "outputs/results.csv"


def load_data():
    read = lambda name: pd.read_csv(ROOT / "data" / name, dtype=str, keep_default_na=False)
    df, test = read("train.csv"), read("test.csv")
    split = ROOT / "splits/val_ids.csv"
    if not split.exists():
        _, val = train_test_split(df, test_size=500, stratify=df.skill, random_state=SEED)
        split.parent.mkdir(exist_ok=True)
        val[["id"]].to_csv(split, index=False)
    is_val = df.id.isin(pd.read_csv(split, dtype=str).id)
    return df[~is_val].reset_index(drop=True), df[is_val].reset_index(drop=True), test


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


P1 = """Розв'яжи задачу з математики. Напиши лише один рядок, без пояснень і одиниць вимірювання:
Відповідь: <число>

Задача: {statement}"""

P2 = """Розв'яжи задачу з математики для 5 класу. Міркуй коротко, крок за кроком, і перевіряй обчислення.
Останній рядок напиши лише так, без одиниць вимірювання:
Відповідь: <число>

Задача: {statement}"""

P5 = """Розв'яжи задачу з математики для 5 класу.
Спочатку коротко поясни, що означає умова і що саме треба знайти. Наприклад:
- «Скільки з чисел …»: треба перевірити кожне число окремо, виписати ті, для яких умова виконується, і порахувати, скільки їх;
- НСД: це число, складене з усіх простих множників, спільних для обох чисел (з урахуванням повторів);
- НСК: це найменше число, яке ділиться на обидва числа;
- «На яке найбільше число можна скоротити дріб»: це НСД чисельника і знаменника;
- дріб: чисельник і знаменник мають бути цілими числами, і дріб уже не можна скоротити;
- округлення: дивимося на цифру одразу праворуч від розряду, до якого округлюємо; якщо вона 5 або більша, округлюємо вгору, інакше вниз.
Потім розв'язуй крок за кроком і перевіряй обчислення.
Останній рядок напиши лише так, без одиниць вимірювання:
Відповідь: <число>

Задача: {statement}"""

# Max new tokens per prompt; P5 asks for an explanation first, so it gets more room.
MAX_NEW_TOKENS = {"P1": 32, "P2": 384, "P3": 384, "P5": 512}


def build_prompt(statement, strategy, shots=()):
    if strategy == "P1":
        return P1.format(statement=statement)
    if strategy == "P2":
        return P2.format(statement=statement)
    if strategy == "P5":
        return P5.format(statement=statement)
    assert strategy == "P3", strategy
    head, task = P2.split("Задача:")
    examples = "".join(f"Приклад:\nЗадача: {s['statement']}\nРозв'язок: {s['solution']}\n\n" for s in shots)
    return head + examples + "Задача:" + task.format(statement=statement)


def load_model(name, adapter=None):
    tok = AutoTokenizer.from_pretrained(name, padding_side="left")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16  # Kaggle's T4 has no bf16
    model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype, device_map={"": 0})
    if adapter:
        model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    return model.eval(), tok


def read_done(path, hashes):
    """Saved outputs keyed by (id, sample). Drops a half-written last line; raises if a prompt changed."""
    if not path.exists():
        return {}
    text = path.read_text()
    whole = text[: text.rfind("\n") + 1]
    if whole != text:
        path.write_text(whole)
    done = {}
    for line in whole.splitlines():
        r = json.loads(line)
        if hashes.get(r["id"], r["hash"]) != r["hash"]:
            raise ValueError(f"{path}: prompt or settings changed for id {r['id']}; delete the file to rerun")
        done[r["id"], r["sample"]] = r
    return done


def render(tok, prompt):
    return tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)


@torch.no_grad()
def generate(model, tok, prompts, path, max_new_tokens=384, batch_size=32, n=1, temperature=None):
    hashes = {i: hashlib.sha256(f"{p}\n{max_new_tokens}\n{temperature}".encode()).hexdigest() for i, p in prompts.items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    done = read_done(path, hashes)
    texts = {i: render(tok, p) for i, p in prompts.items()}
    todo = sorted(((i, s) for i in prompts for s in range(n) if (i, s) not in done), key=lambda k: len(texts[k[0]]))
    eos = model.generation_config.eos_token_id
    stop = set(eos if isinstance(eos, list) else [eos]) | {tok.eos_token_id}
    if "<end_of_turn>" in tok.get_vocab():
        stop.add(tok.convert_tokens_to_ids("<end_of_turn>"))
    stop.discard(None)
    sampling = dict(do_sample=True, temperature=temperature) if temperature else dict(do_sample=False, top_p=None, top_k=None)
    with path.open("a") as f:
        batches = [todo[b : b + batch_size] for b in range(0, len(todo), batch_size)]
        while batches:
            batch = batches.pop(0)
            enc = tok([texts[i] for i, _ in batch], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
            try:
                out = model.generate(**enc, max_new_tokens=max_new_tokens, eos_token_id=list(stop),
                                     pad_token_id=tok.pad_token_id, **sampling)
            except torch.OutOfMemoryError:
                if len(batch) == 1:
                    raise
                out = None
            if out is None:   # out of GPU memory: retry this batch in two halves
                del enc
                torch.cuda.empty_cache()
                batches[:0] = [batch[: len(batch) // 2], batch[len(batch) // 2 :]]
                continue
            for (i, s), row in zip(batch, out[:, enc.input_ids.shape[1]:].tolist()):
                r = {"id": i, "sample": s, "hash": hashes[i], "text": tok.decode(row, skip_special_tokens=True),
                     "truncated": not stop & set(row)}
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                done[i, s] = r
            f.flush()
    rows = [done[i, s] for i in prompts for s in range(n)]
    return pd.DataFrame(rows, columns=["id", "sample", "text", "truncated"])


def grade(out):
    """One prediction per validation row, with `correct`; a None prediction becomes "0"."""
    _, val, _ = load_data()
    df = val[["id", "skill", "statement", "answer"]].merge(out[["id", "text", "truncated"]], on="id", validate="one_to_one")
    assert len(df) == len(val), f"{len(val) - len(df)} validation rows have no output"
    df["pred"] = [parse_answer(t, s) for t, s in zip(df.text, df.statement)]
    df["parsed"] = df.pred.notna()
    df["pred"] = df.pred.fillna("0")
    df["correct"] = df.pred == df.answer
    return df


def score(run, model, strategy, out, minutes):
    """grade(out), and add or replace this run's row in outputs/results.csv."""
    df = grade(out)
    row = dict(run=run, model=model, strategy=strategy, n=len(df), accuracy=round(df.correct.mean(), 4),
               truncated=int(df.truncated.sum()), unparsed=int((~df.parsed).sum()), minutes=round(minutes, 1))
    old = pd.read_csv(RESULTS).to_dict("records") if RESULTS.exists() else []
    RESULTS.parent.mkdir(exist_ok=True)
    pd.DataFrame([r for r in old if r["run"] != run] + [row]).to_csv(RESULTS, index=False)
    return df


def write_submission(preds, name):
    """Write outputs/submissions/<name>.csv in sample_submission order; every test id exactly once."""
    ids = pd.read_csv(ROOT / "data/sample_submission.csv", dtype=str).id
    if set(preds) != set(ids) or any(v is None for v in preds.values()):
        raise ValueError(f"{name}: {len(set(ids) - set(preds))} ids missing, {len(set(preds) - set(ids))} unknown, or a None answer")
    path = ROOT / "outputs/submissions" / f"{name}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"id": ids, "answer": ids.map(preds)}).to_csv(path, index=False)
    return path


def vote(preds):
    """Most common non-None answer; the earliest wins ties; "0" if none parsed."""
    votes = [p for p in preds if p is not None]
    return max(votes, key=votes.count) if votes else "0"
