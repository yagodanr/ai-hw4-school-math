"""New problems in the train set's wording, with answers computed exactly (Fraction, never floats)."""
import random
from fractions import Fraction
from math import gcd

import pandas as pd

from common import canonical

SKILLS = ["N-ADD-MULTI", "N-SUB-MULTI", "N-MUL-MULTI", "N-DIV-MULTI", "D-ADD", "D-SUB", "D-MUL10", "N-ROUND", "F-REDUCE"]
OPS = {"+": lambda a, b: a + b, "-": lambda a, b: a - b, "×": lambda a, b: a * b, ":": lambda a, b: a / b}


def num(x):
    """A number as the problems write it: decimal comma, no trailing zeros."""
    return canonical(Fraction(x), "0,1").replace(".", ",")


def decimal(rng, lo, hi, places):
    while True:
        p = 10 ** rng.randint(*places)
        x = Fraction(rng.randint(lo * p, hi * p), p)
        if x.denominator != 1:
            return x


def one(skill, rng):
    """Return (statement, answer value or str)."""
    r = rng.randint
    if skill == "N-ROUND":
        a, (word, step) = r(1000, 999999), rng.choice([("десятків", 10), ("сотень", 100), ("тисяч", 1000)])
        return f"Округли число {a} до {word}.", (a + step // 2) // step * step
    if skill == "F-REDUCE":
        b = r(4, 220)
        a = r(2, b - 1)
        g = gcd(a, b)
        if g == 1:
            return None
        q, ans = rng.choice([("Який чисельник має скорочений дріб?", a // g), ("Який знаменник має скорочений дріб?", b // g), (None, g)])
        return (f"Скороти дріб {a}/{b} повністю. {q}" if q else f"На яке найбільше число можна скоротити дріб {a}/{b}?"), ans
    if skill == "N-ADD-MULTI":
        a, op, b = r(100, 9999), "+", r(100, 9999)
    elif skill == "N-SUB-MULTI":
        a, b = sorted(rng.sample(range(100, 10000), 2), reverse=True)
        op = "-"
    elif skill == "N-MUL-MULTI":
        a, op, b = r(12, 999), "×", r(2, 99)
    elif skill == "N-DIV-MULTI":
        b = r(2, 12)
        a, op = b * r(12, 9999), ":"
    elif skill in ("D-ADD", "D-SUB"):
        a, b = decimal(rng, 1, 50, (1, 2)), decimal(rng, 1, 50, (1, 2))
        if skill == "D-SUB":
            if a == b:
                return None
            a, b = max(a, b), min(a, b)
        op = "+" if skill == "D-ADD" else "-"
    elif skill == "D-MUL10":
        op, b = rng.choice(["×", ":"]), rng.choice([10, 100, 1000])
        a = r(10, 999) if op == ":" and rng.random() < 0.5 else decimal(rng, 0, 999, (1, 3))
    else:
        raise ValueError(skill)
    return f"Обчисли: {num(a)} {op} {num(b)}", OPS[op](Fraction(a), Fraction(b))


def make_problems(skill, n, seed):
    rng = random.Random(seed)
    found = {}
    while len(found) < n:
        p = one(skill, rng)
        if p and p[0] not in found:
            found[p[0]] = canonical(Fraction(p[1]), p[0])
    return pd.DataFrame({"id": [f"syn_{skill}_{k}" for k in range(n)], "skill": skill,
                         "statement": list(found), "answer": list(found.values())})
