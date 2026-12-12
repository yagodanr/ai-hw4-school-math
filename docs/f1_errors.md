# Where F1 fails: error analysis on the validation split

F1 is MamayLM-4B with a LoRA adapter trained on D1 (Qwen3-4B solutions to the train-split problems). It is the model behind `outputs/submissions/finetuned.csv`.
All numbers are from the 500 validation rows, greedy decoding with the P3 prompt (`outputs/raw/F1.jsonl`, `outputs/raw/mamay_P3.jsonl`).

## Summary

- F1 answers **473 of 500** correctly (94.6%), against 451 (90.2%) for MamayLM with the same P3 prompt and no fine-tuning.
- F1 fixes **42** problems MamayLM got wrong and breaks **20** it got right; **7** are wrong for both.
- No answer was truncated or unparseable: every error is a wrong number, not a formatting failure.
- 20 of the 27 errors fall in three skills: multiplication, rounding and divisibility counting.
- The biggest change is a **regression in multiplication (90% → 50%)**, caused by the style of the training solutions (see below).

## Accuracy by skill

Skills where F1 made an error or where accuracy moved by 10 points or more. F1 is 100% on all 17 other skills.

| Skill | Val rows | MamayLM P3 | F1 | F1 wrong |
|---|---|---|---|---|
| N-MUL-MULTI | 20 | 90% | 50% | 10 |
| N-ROUND | 20 | 60% | 75% | 5 |
| N-DIVTEST | 20 | 55% | 80% | 4 |
| P-PCT | 19 | 84% | 84% | 3 |
| N-ADD-MULTI | 20 | 80% | 85% | 3 |
| N-POWER | 14 | 100% | 93% | 1 |
| WORD-2 | 20 | 100% | 95% | 1 |
| F-REDUCE | 18 | 89% | 100% | 0 |
| N-LCM | 14 | 57% | 100% | 0 |
| N-GCD | 17 | 76% | 100% | 0 |
| N-SUB-MULTI | 20 | 85% | 100% | 0 |
| U-MASS | 18 | 83% | 100% | 0 |

Fine-tuning helped most where MamayLM misread the task or the method: N-LCM (57% → 100%), N-DIVTEST (55% → 80%), N-GCD (76% → 100%), N-ROUND (60% → 75%), U-MASS and N-SUB-MULTI.

## Error patterns

### 1. Multiplication done "in one line" (10 errors, N-MUL-MULTI)

Every wrong multiplication has the same shape: the product is stated in one line with no working, followed by a "check" that is never actually carried out.

```text
Задача: Обчисли: 244 × 42          (reference 10248)
Розв'язок: 1. Перемножимо 244 на 42.
2. 244 × 42 = 10468.
3. Перевіряємо: 10468 ÷ 42 = 244.
Відповідь: 10468
```

**Cause: the training data.** All 319 multiplication solutions in D1 and D2 are at most four lines long and 85% contain this pseudo-check. Qwen3 got the products right, so they passed the correctness filter, but a 4B model cannot multiply three-digit by two-digit numbers without intermediate steps. Base MamayLM decomposes the product instead (for example 19 × 99 = 19 × 100 − 19 = 1881), which is why it scored 90% here. F1 saw 63 such solutions; F2 adds 256 more from D2, so F2 is expected to be no better on this skill.

### 2. Rounding to the wrong place (5 errors, N-ROUND)

The model names the right place ("Тисяча — це 1000") and then rounds to the next place up: 21816 → 20000, 37669 → 40000, 48658 → 50000, 599659 to hundreds → 600000. In one case it reasons correctly and still writes the wrong number: "99432 ближче до 100000, ніж до 90000", answer 10000.

### 3. Divisibility: right method, wrong judgement (4 errors, N-DIVTEST)

The digit-sum method is always applied, but single verdicts are wrong ("15 не ділиться на 3", "14 ділиться на 3", "765 — не ділиться на 5"), or the count does not match its own list (three numbers marked divisible by 9, answer 4).

### 4. Addition by place value (3 errors, N-ADD-MULTI)

All three are off by exactly 100. The model rounds one addend up to the next hundred but keeps its remainder as if it had rounded down: 377 + 698 → "300 + 700 = 1000, 77 + 98 = 175", answer 1175 instead of 1075.

### 5. Percentages through a wrong shortcut (3 errors, P-PCT)

75% is computed as 10% × 7 and 25% as 10% × 2; in a reverse problem 130 ÷ 25 is taken as 5 instead of 5.2 (route 500 km instead of 520).

### 6. Single slips (2 errors)

273 + 223 = 516 instead of 496 (WORD-2), and 4⁴ computed with one factor missing, 4 × 4 × 4 = 64 (N-POWER).

## What would fix it

Code may not compute answers, so the fix has to be in the model:

1. **Better multiplication solutions.** Regenerate the N-MUL-MULTI training solutions with Qwen3 using a prompt that requires the column method or a decomposition, and drop solutions with no intermediate step. This targets the largest and only fine-tuning-induced error group.
2. **Remove the pseudo-check.** Filter out "Перевіряємо" lines that restate the result without computing it; they teach the model to claim verification it does not do.
3. **More rounding and divisibility data** with explicit place-value steps (which digit decides, what happens to the digits after it).
4. **Self-consistency voting (P4)** over several sampled solutions would likely recover some of the single slips; it was cut for time (`07_vote.ipynb`).

## All 27 errors

Problem, reference answer, F1's parsed answer and F1's full response, grouped by skill.

### 210611 · N-ADD-MULTI

**Problem:** Обчисли: 377 + 698  
**Reference:** 1075 · **F1 answer:** 1175 · **MamayLM P3:** correct

```text
Розв'язок: 1. Додай цілі частини: 300 + 700 = 1000.  
2. Додай остачі: 77 + 98 = 175.  
3. Додай результати: 1000 + 175 = 1175.
Відповідь: 1175
```

### 498893 · N-ADD-MULTI

**Problem:** Обчисли: 464 + 299  
**Reference:** 763 · **F1 answer:** 863 · **MamayLM P3:** correct

```text
Розв'язок: 1. Додай цілі частини: 400 + 300 = 700.  
2. Додай остачі: 64 + 99 = 163.  
3. Додай результати: 700 + 163 = 863.
Відповідь: 863
```

### 60581c · N-ADD-MULTI

**Problem:** Обчисли: 558 + 495  
**Reference:** 1053 · **F1 answer:** 1153 · **MamayLM P3:** correct

```text
Розв'язок: 1. Додай цілі частини: 500 + 500 = 1000.  
2. Додай остачі: 58 + 95 = 153.  
3. Додай результати: 1000 + 153 = 1153.
Відповідь: 1153
```

### 790edb · N-DIVTEST

**Problem:** Скільки з чисел 707, 612, 817, 268, 334, 427, 106, 324 діляться на 3?  
**Reference:** 2 · **F1 answer:** 3 · **MamayLM P3:** also wrong

```text
Розв'язок: 1. Перевіряємо, які з чисел діляться на 3, додаючи цифри числа.  
2. 707: 7 + 0 + 7 = 14 → 14 ділиться на 3 → ділиться.  
3. 612: 6 + 1 + 2 = 9 → 9 ділиться на 3 → ділиться.  
4. 817: 8 + 1 + 7 = 16 → 16 не ділиться на 3 → не ділиться.  
5. 268: 2 + 6 + 8 = 16 → 16 не ділиться на 3 → не ділиться.  
6. 334: 3 + 3 + 4 = 10 → 10 не ділиться на 3 → не ділиться.  
7. 427: 4 + 2 + 7 = 13 → 13 не ділиться на 3 → не ділиться.  
8. 106: 1 + 0 + 6 = 7 → 7 не ділиться на 3 → не ділиться.  
9. 324: 3 + 2 + 4 = 9 → 9 ділиться на 3 → ділиться.
Відповідь: 3
```

### 98bc7f · N-DIVTEST

**Problem:** Скільки з чисел 574, 979, 548, 434, 407, 450, 765, 520 діляться на 5?  
**Reference:** 3 · **F1 answer:** 2 · **MamayLM P3:** also wrong

```text
Розв'язок: 1. Перевіряємо, які з чисел закінчуються на 0 або 5.  
2. 574 — не ділиться на 5.  
3. 979 — не ділиться на 5.  
4. 548 — не ділиться на 5.  
5. 434 — не ділиться на 5.  
6. 407 — не ділиться на 5.  
7. 450 — ділиться на 5.  
8. 765 — не ділиться на 5.  
9. 520 — ділиться на 5.
Відповідь: 2
```

### e3f899 · N-DIVTEST

**Problem:** Скільки з чисел 989, 243, 186, 114, 738, 370, 439, 617 діляться на 3?  
**Reference:** 4 · **F1 answer:** 3 · **MamayLM P3:** correct

```text
Розв'язок: 1. Перевіряємо, які з чисел діляться на 3, додаючи цифри числа.  
2. 989: 9 + 8 + 9 = 26 → 26 не ділиться на 3 → не ділиться.  
3. 243: 2 + 4 + 3 = 9 → 9 ділиться на 3 → ділиться.  
4. 186: 1 + 8 + 6 = 15 → 15 не ділиться на 3 → не ділиться.  
5. 114: 1 + 1 + 4 = 6 → 6 ділиться на 3 → ділиться.  
6. 738: 7 + 3 + 8 = 18 → 18 ділиться на 3 → ділиться.  
7. 370: 3 + 7 + 0 = 10 → 10 не ділиться на 3 → не ділиться.  
8. 439: 4 + 3 + 9 = 16 → 16 не ділиться на 3 → не ділиться.  
9. 617: 6 + 1 + 7 = 14 → 14 не ділиться на 3 → не ділиться.
Відповідь: 3
```

### f0b2a5 · N-DIVTEST

**Problem:** Скільки з чисел 250, 317, 243, 612, 948, 352, 420, 729 діляться на 9?  
**Reference:** 3 · **F1 answer:** 4 · **MamayLM P3:** also wrong

```text
Розв'язок: 1. Перевіряємо кожне число на ділення на 9, додаючи цифри числа.  
2. 250: 2 + 5 + 0 = 7 → не ділиться.  
3. 317: 3 + 1 + 7 = 11 → не ділиться.  
4. 243: 2 + 4 + 3 = 9 → ділиться.  
5. 612: 6 + 1 + 2 = 9 → ділиться.  
6. 948: 9 + 4 + 8 = 21 → не ділиться.  
7. 352: 3 + 5 + 2 = 10 → не ділиться.  
8. 420: 4 + 2 + 0 = 6 → не ділиться.  
9. 729: 7 + 2 + 9 = 18 → ділиться.
Відповідь: 4
```

### 15e5bc · N-MUL-MULTI

**Problem:** Обчисли: 333 × 58  
**Reference:** 19314 · **F1 answer:** 19224 · **MamayLM P3:** correct

```text
Розв'язок: 1. Перемножимо 333 на 58.  
2. 333 × 58 = 19224.  
3. Перевіряємо: 19224 ÷ 58 = 333.
Відповідь: 19224
```

### 337362 · N-MUL-MULTI

**Problem:** Обчисли: 83 × 63  
**Reference:** 5229 · **F1 answer:** 5279 · **MamayLM P3:** correct

```text
Розв'язок: 1. Перемножимо 83 на 63.  
2. 83 × 63 = 5279.  
3. Перевіряємо: 5279 ÷ 63 = 83.
Відповідь: 5279
```

### 63a362 · N-MUL-MULTI

**Problem:** Обчисли: 244 × 42  
**Reference:** 10248 · **F1 answer:** 10468 · **MamayLM P3:** correct

```text
Розв'язок: 1. Перемножимо 244 на 42.  
2. 244 × 42 = 10468.  
3. Перевіряємо: 10468 ÷ 42 = 244.
Відповідь: 10468
```

### 9297d6 · N-MUL-MULTI

**Problem:** Обчисли: 411 × 56  
**Reference:** 23016 · **F1 answer:** 22976 · **MamayLM P3:** correct

```text
Розв'язок: 1. Перемножимо 411 на 56.  
2. 411 × 56 = 22976.  
3. Перевіряємо: 22976 ÷ 56 = 411.
Відповідь: 22976
```

### a4e03f · N-MUL-MULTI

**Problem:** Обчисли: 169 × 49  
**Reference:** 8281 · **F1 answer:** 8361 · **MamayLM P3:** correct

```text
Розв'язок: 1. Перемножимо 169 на 49.  
2. 169 × 49 = 8361.  
3. Перевіряємо: 8361 ÷ 49 = 169.
Відповідь: 8361
```

### a5dc58 · N-MUL-MULTI

**Problem:** Обчисли: 260 × 96  
**Reference:** 24960 · **F1 answer:** 25440 · **MamayLM P3:** correct

```text
Розв'язок: 1. Перемножимо 260 на 96.  
2. 260 × 96 = 25 440.  
3. Перевіряємо: 25 440 ÷ 96 = 260.
Відповідь: 25440
```

### bcc1a9 · N-MUL-MULTI

**Problem:** Обчисли: 96 × 52  
**Reference:** 4992 · **F1 answer:** 5088 · **MamayLM P3:** correct

```text
Розв'язок: 1. Перемножимо 96 на 52.  
2. 96 × 52 = 5088.  
3. Перевіряємо: 5088 ÷ 52 = 96.
Відповідь: 5088
```

### ca482b · N-MUL-MULTI

**Problem:** Обчисли: 38 × 52  
**Reference:** 1976 · **F1 answer:** 1944 · **MamayLM P3:** correct

```text
Розв'язок: 1. Перемножимо 38 на 52.  
2. 38 × 52 = 1944.  
3. Перевіряємо: 1944 ÷ 52 = 38.
Відповідь: 1944
```

### ed5eeb · N-MUL-MULTI

**Problem:** Обчисли: 97 × 73  
**Reference:** 7081 · **F1 answer:** 7021 · **MamayLM P3:** correct

```text
Розв'язок: 1. Перемножимо 97 на 73.  
2. 97 × 73 = 7021.  
3. Перевіряємо: 7021 ÷ 73 = 97.
Відповідь: 7021
```

### f85e9b · N-MUL-MULTI

**Problem:** Обчисли: 468 × 64  
**Reference:** 29952 · **F1 answer:** 30144 · **MamayLM P3:** also wrong

```text
Розв'язок: 1. Перемножимо 468 на 64.  
2. 468 × 64 = 30144.  
3. Перевіряємо: 30144 ÷ 64 = 468.
Відповідь: 30144
```

### 28c333 · N-POWER

**Problem:** Обчисли: 4⁴ - 15  
**Reference:** 241 · **F1 answer:** 49 · **MamayLM P3:** correct

```text
Розв'язок: 1. Обчислимо 4⁴: 4 × 4 = 16, 16 × 4 = 64.  
2. Віднімемо 15 від 64: 64 - 15 = 49.  
3. Перевіряємо: 49 + 15 = 64.
Відповідь: 49
```

### 11fbec · N-ROUND

**Problem:** Округли число 48658 до тисяч.  
**Reference:** 49000 · **F1 answer:** 50000 · **MamayLM P3:** also wrong

```text
Розв'язок: 1. Округлимо 48658 до тисяч.  
2. Тисяча — це 1000, тому округлюємо 48658 до 50000.  
3. Перевіряємо: 50000 — це найближча тисяча до 48658.
Відповідь: 50000
```

### 8dfe3a · N-ROUND

**Problem:** Округли число 37669 до тисяч.  
**Reference:** 38000 · **F1 answer:** 40000 · **MamayLM P3:** correct

```text
Розв'язок: 1. Округлимо 37669 до тисяч.  
2. Тисяча — це 1000, тому округлюємо 37669 до 40000.  
3. Перевіряємо: 40000 — це найближча тисяча до 37669.
Відповідь: 40000
```

### 8ff59c · N-ROUND

**Problem:** Округли число 599659 до сотень.  
**Reference:** 599700 · **F1 answer:** 600000 · **MamayLM P3:** also wrong

```text
Розв'язок: 1. Округлимо 599659 до сотень.  
2. Сотні — це цифра, яка стоїть на третьому місці від кінця (599659 → 599600).  
3. Округлюємо: 599659 ≈ 600000.
Відповідь: 600000
```

### e58af8 · N-ROUND

**Problem:** Округли число 99432 до тисяч.  
**Reference:** 99000 · **F1 answer:** 10000 · **MamayLM P3:** correct

```text
Розв'язок: 1. Округлимо 99432 до тисяч.  
2. Тисяча — це 1000, тому округлюємо 99432 до 10000.  
3. Перевіряємо: 99432 ближче до 100000, ніж до 90000.
Відповідь: 10000
```

### f4039d · N-ROUND

**Problem:** Округли число 21816 до тисяч.  
**Reference:** 22000 · **F1 answer:** 20000 · **MamayLM P3:** also wrong

```text
Розв'язок: 1. Округлюємо 21816 до тисяч.  
2. Тисяча — це 1000, тому округлюємо 21816 до 20000.  
3. Перевіряємо: 20000 — це найближча тисяча до 21816.
Відповідь: 20000
```

### 3f592f · P-PCT

**Problem:** Знайди 75% від числа 192.  
**Reference:** 144 · **F1 answer:** 672/5 · **MamayLM P3:** correct

```text
Розв'язок: 1. Обчислимо 10% від 192: 192 ÷ 10 = 19,2.  
2. Помножимо на 7: 19,2 × 7 = 134,4.
Відповідь: 134.4
```

### 650f9d · P-PCT

**Problem:** Знайди 25% від числа 552.  
**Reference:** 138 · **F1 answer:** 552/5 · **MamayLM P3:** correct

```text
Розв'язок: 1. Обчислимо 10% від 552: 552 ÷ 10 = 55,2.  
2. Помножимо на 2: 55,2 × 2 = 110,4.
Відповідь: 110.4
```

### 802ed0 · P-PCT

**Problem:** Туристи пройшли 25% маршруту, і це 130 км. Яка довжина всього маршруту в кілометрах?  
**Reference:** 520 · **F1 answer:** 500 · **MamayLM P3:** correct

```text
Розв'язок: 1. 25% від довжини маршруту — це 130 км.  
2. Знайдемо 1% від маршруту: 130 ÷ 25 = 5.  
3. Знайдемо 100%: 5 × 100 = 500.
Відповідь: 500
```

### 452383 · WORD-2

**Problem:** Довжина стрічки 563 см. Спершу відрізали 273 см, а потім ще 223 см. Скільки сантиметрів стрічки лишилося?  
**Reference:** 67 · **F1 answer:** 47 · **MamayLM P3:** correct

```text
Розв'язок: 1. Обчислимо загальну довжину відрізаних частин: 273 + 223 = 516.  
2. Віднімемо відрізані частини від початкової довжини: 563 - 516 = 47.
Відповідь: 47
```
