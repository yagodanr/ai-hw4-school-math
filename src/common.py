import re
from fractions import Fraction
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).parents[1]
SEED = 42
GEMMA = "google/gemma-3-4b-it"
MAMAY = "INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0"
QWEN = "Qwen/Qwen3-4B"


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
