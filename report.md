---
title: Homework 4 -- Teaching a small model Ukrainian school math
author: Yahoda Mykyta
course: Artificial Intelligence · UCU
date: 2026-12-13
---

## Task and setup

The task is to solve Ukrainian grade-5 math problems (29 skills: long arithmetic, fractions, GCD/LCM, rounding, units, word problems) with a 4B model. The goal was to beat the organisers' 84.3% for MamayLM-4B.

- **Validation.** I set aside 500 of the 1,526 train problems, stratified by skill with seed 42, and never trained on them. All numbers below are on this split. With 500 rows the 95% interval is about ±2 points, so I treat differences under 1.9 points as ties and keep the simpler option.
- **Reading the answer.** The model must end with `Відповідь: <число>`. Code only rewrites the format of that number (a comma becomes a dot, spaces are dropped, a mixed number becomes a fraction) and never computes the answer. One format rule came from the data: a non-integer answer is a decimal if the problem has a decimal, otherwise a reduced fraction.
- **Hardware.** I used an AMD RX 6800 XT (16 GB, ROCm) with plain `transformers` and `peft`. Qwen3 data generation ran on Kaggle (2× T4).

## 1. Prompting

| Prompt | Idea | Gemma-3-4B | MamayLM-4B |
|---|---|---|---|
| P1 | answer only | 73.6% | 72.8% |
| P2 | think step by step, end with `Відповідь:` | 80.2% | 85.4% |
| P3 | P2 + 3 worked examples | 87.8% | **90.2%** |
| P5 | P2 + "first explain the condition" + hints | – | 87.0% |

The P3 examples are train problems solved by Qwen3-4B and checked against the reference answer. Thinking step by step gives the biggest jump, and the examples add about 5 more points. MamayLM beats Gemma with every step-by-step prompt, so I used MamayLM as the base. Extra hints (P5) made things worse: the model got confused by long instructions. P3 is not a strict improvement either. It fixed 55 problems but broke 31, sometimes by copying an example's steps where they did not fit. The weakest skills were divisibility counting (55%), rounding (60%), LCM (57%) and GCD (76%). These are mostly errors of method, not arithmetic.

## 2. Training data (teacher: Qwen3-4B)

All solutions were written by Qwen3-4B, with thinking off and the P3 prompt. I kept a solution only if its final answer matched the reference, it was not cut off, and it had no Chinese characters.

- **D1, distillation.** Qwen3 solved each of the 1,026 train problems twice (temperature 0.7). It was right on 98% of them, leaving **1,600** unique solutions.
- **D2, synthetic data.** My own generator (`src/synthetic.py`, exact fraction arithmetic) made about 2,000 new problems for the 7 skills where the base model was weakest. I dropped any problem that also appears in train or test. Qwen3 solved each once, leaving **1,867** correct solutions.
- **D3, fixed multiplication.** This is D1 + D2, but every multiplication was re-solved with the instruction "multiply by place value and write each partial product". I also removed the "Перевіряємо" (self-check) lines, which leaves **3,464** rows.

## 3. Fine-tuning

I trained a LoRA adapter on MamayLM: rank 16, alpha 32, on the attention and MLP layers of the language model. The settings were 2 epochs, learning rate 1e-4, batch 8, with loss only on the solution. The same P3 prompt and greedy decoding are used at test time.

| Model | Training data | Validation | Multiplication skill |
|---|---|---|---|
| MamayLM + P3 (no training) | – | 90.2% | 90% |
| F1 | D1 | 94.6% | 50% |
| F2 | D1 + D2 | 96.0% | 45% |
| **F3** | D3 | **97.8%** | **100%** |

**What fine-tuning fixed.** F1 learned the methods the base model kept getting wrong. LCM went from 57% to 100%, GCD from 76% to 100%, and divisibility from 55% to 80%. No answer was cut off or unreadable.

**What it broke.** Multiplication fell from 90% to 50%. Qwen3 writes a big product in one line, then adds a "check" that it never really does. The small model copied this style but cannot multiply 4-digit numbers in its head, so it wrote a confident wrong number and a fake check. F3 fixes this with step-by-step multiplication data, and it made no multiplication errors. The lesson: a student model copies the teacher's *style*, including the steps the teacher can skip and the student cannot.

**Synthetic data.** F2 is 1.4 points above F1. It was right on 10 problems that F1 got wrong, and wrong on 3 that F1 got right. That is positive but within noise by my rule, so synthetic data alone did not clearly help. Together with the multiplication fix (F3) the gain is 3.2 points over F1, which is significant.

**What still fails (F3, 11 errors).** These are 5 divisibility-counting problems (e.g. "how many numbers from 1 to N divide by 7"), 3 additions off by exactly 100 (a lost carry), one rounding to 100,000 and two percent/power slips. These are reasoning slips, not format problems.

## 4. Kaggle and the published model

| Submission | Model | Public LB |
|---|---|---|
| `prompting_best.csv` | MamayLM + P3 | 0.889 |
| `finetuned.csv` | F1 | 0.949 |
| `finetuned_mul_from_prompting.csv` | F1, but multiplication problems answered by MamayLM + P3 | 0.963 |
| `finetuned_F3.csv` (after the deadline) | F3 | **0.977** (private 0.977) |

**The best submission combines two models.** F1 was much worse than the plain MamayLM + P3 at multiplication (50% vs 90% on validation) and better at almost everything else. So I used the test file's skill column to answer the 139 multiplication problems with MamayLM + P3, and everything else with F1. This changed 82 answers. On validation the same mix scores 96.2% (F1 alone: 94.6%), and on Kaggle it gained 1.4 points over F1 alone. The routing was decided on validation only. Every answer still comes from a model: code only picks which model's answer to use, by skill.

F3 was finished after the Kaggle deadline, so its score is a late submission and does not count on the leaderboard. It scores 0.977 on both the public and private test sets, which matches its 97.8% on validation and beats every submission made in time. It is the model I published: **[huggingface.co/yagodanr/ai-hw4-yahoda](https://huggingface.co/yagodanr/ai-hw4-yahoda)** (LoRA adapter, model card with data, training settings and usage code).

## Conclusion

Three simple things gave most of the gain: step-by-step prompting (+13 points over answer-only), a few worked examples (+5), and fine-tuning on a stronger open model's checked solutions (+7.6 over the best prompt). The surprise was that distillation can *hurt* a skill when the teacher skips steps. Looking at the errors one by one found this, and fixing the data fixed it. On the test set, F3 reached 0.977, against 0.889 for the best prompt alone. Not done for lack of time: self-consistency voting (the code is in `src/experiments/07_vote.ipynb`).

Code: `src/common.py` (prompts, parsing, generation), `src/synthetic.py`, notebooks `src/experiments/01–06`. Error analysis: `docs/f1_errors.md`.
