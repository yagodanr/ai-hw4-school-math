# HW4 design: Ukrainian school math with Gemma / MamayLM

Status: waiting for Yagodanr's approval. Times are Kyiv time.

## Intent
Beat the 84.3% MamayLM reference, cover every graded part, and finish on time with little code.

**Deadlines:** Kaggle Sat 12 Dec 23:59. Repo, report and Hugging Face model Sun 13 Dec 23:59. A commit pushed after the deadline makes the work late (−50%).

**Goals**
- Final Kaggle answers produced by fine-tuned Gemma-3-4B or MamayLM-4B.
- Both models and at least three prompting strategies compared on one validation split.
- Two fine-tuned models compared; the better one published on Hugging Face.
- Bonus: distillation from Qwen3-4B, and synthetic data with its effect measured.

**Non-goals:** GRPO, DPO, tool use, vLLM, new serving tools.

**Failure even if it runs:** a broken course rule, or code Yagodanr can't explain at the defense.

## Approaches
| | Trade-off |
|---|---|
| A. Model writes Python | Exact arithmetic, but tests problem translation more than calculation |
| **B. Model calculates step by step (picked by Yagodanr)** | Closest to the reference setup; arithmetic slips can remain |
| C. Both, then vote | Two trainings; too much for two days |

## Constraints
- **Hardware:** RX 6800 XT, 16 GB, shared ROCm venv `../.venv`. Kaggle GPU is unavailable. Colab T4 is the fallback.
- **Closed models:** Claude may help with code and prompts, but must not write solutions, labels or worked examples. Those come from Qwen3-4B.
- **Test data:** nothing is tuned on it. Synthetic problems use our own wording and the train split only. The public source of the dataset is not used.
- **Template:** `index.html`, `assets/` and `.github/` are never edited. The template README allows changes only to `report.md` and `images/`, while the homework asks for code in the same repo; we add code in new folders and leave the site files alone.
- **Interruptions:** predictions are saved per batch and training checkpoints regularly, so a power cut loses little.

## Design

### 1. Validation split
500 of the 1,526 train rows, stratified by skill, seed 42, saved to `splits/val_ids.csv`. The other 1,026 rows are the train split. Near 95% accuracy the 95% interval is about ±1.9 points, so smaller differences count as ties and the simpler option wins.

### 2. Answer parsing and format
Take the number after the last `Відповідь:`. If there is none, the prediction is `0`. Then:
- decimal comma becomes a dot, trailing zeros go: `3,50` → `3.5`
- thousands spaces go: `1 220` → `1220`
- a mixed number becomes an improper fraction: `2 1/2` → `5/2` (never `21/2`)
- a non-integer is a decimal if the problem contains a decimal, otherwise a reduced fraction. This holds for all 160 non-integer train answers; example: `926 : 1000` → `463/500`.

This only rewrites the model's number; it never computes an answer.

### 3. Prompting experiments (500 validation rows, both models)
| ID | Strategy |
|---|---|
| P1 | Answer only |
| P2 | Step by step, ending in `Відповідь: <число>` |
| P3 | P2 plus 3 worked examples: train-split problems with Qwen3 solutions checked against the answer |
| P4 | Self-consistency: 5 sampled answers, majority vote; only for the best model and prompt |
| P5 | P2, but first explain what the condition means, with hints for counting, НСД, НСК, reducing, fractions and rounding (MamayLM only; added 2026-12-11) |

P1–P3 and P5 use greedy decoding. Report accuracy overall and per skill, plus an error analysis of the best run. Truncated outputs are counted.

### 4. Training data
- **D1, distillation:** Qwen3-4B (thinking off) solves the 1,026 train-split problems with the P3 prompt, 2 samples each. Keep solutions whose answer equals the reference.
- **D2, synthetic:** our own code generates about 2,000 new problems for the weakest skills from section 3 and computes their answers. Qwen3 writes solutions with P3; keep the correct ones. Drop any problem whose text appears in train or test.

Every kept solution ends with `Відповідь:` and the answer in canonical format.

### 5. Fine-tuning
Base: the better model under P2. LoRA on the language layers: rank 16, alpha 32, learning rate 1e-4, 2 epochs, bf16, loss only on the solution. Training and inference both use the P3 prompt (changed from P2 on 2026-12-11: P3 was the best prompting result, 90.2%; P5 was tried and scored 87.0%).

| ID | Training data |
|---|---|
| F1 | D1 |
| F2 | D1 + D2 |

F2 − F1 is the synthetic-data effect. The winner is compared with the best prompting result, then also tested with P4 voting. Validation rows are never trained on, so the reported accuracy stays honest.

### 6. Submission
1. The best prompting result, as an early safe submission.
2. The fine-tuned winner, greedy.
3. The fine-tuned winner with voting, if time allows.

The two finals are chosen by validation accuracy, not leaderboard position.

### 7. Files
```
src/common.py                        split, prompts, generation, parsing, scoring, small self-check
src/experiments/01_prompting.ipynb   sections 3 and error analysis
src/experiments/02_data.ipynb        section 4
src/experiments/03_finetune.ipynb    section 5 and Hugging Face upload
src/experiments/04_submit.ipynb      section 6
splits/val_ids.csv
outputs/results.csv                  one row per experiment
requirements.txt
.gitignore                           data zip, weights, checkpoints
```

## Smoke test (first step)
On the RX 6800 XT, all of these must pass:
1. 20 validation problems give readable Ukrainian output.
2. 20 LoRA steps run without NaN loss or running out of memory.
3. Measured speed puts one 500-row run under 40 minutes.

If 1 or 3 fails, reduce the batch or output length once, then move to Colab T4 with Unsloth. If only 2 fails, move only training to Colab.

## Schedule
| When | Done by then |
|---|---|
| Thu night | Gemma licence accepted on Hugging Face, models downloading (roughly 25 GB), smoke test |
| Fri 16:00 | P1–P3 done, first submission |
| Fri 23:00 | D1 and D2 ready, F1 and F2 queued overnight |
| Sat 14:00 | F1 and F2 evaluated and submitted |
| Sat 20:00 | Two finals selected |
| Sun 20:00 | Report (1–2 pages), model card and Pages live; no pushes after this |

**If late, cut in this order:** P4, then D2/F2. F1 and the model card are never cut: they carry the 3 fine-tuning points.

## Grading coverage
| Part | Points | Covered by |
|---|---|---|
| Leaderboard | 2 | 6 |
| Prompting | 2 | 3 |
| Fine-tuning | 3 | 5 and Hugging Face |
| Report and defense | 3 | Yagodanr writes the report; notebooks supply tables |
| Bonus | +3 | Qwen3 distillation (D1), synthetic data (D2) |

## Left to the builder
Batch sizes, output token limits, the exact Gemma 3 loading class, and P4 sampling temperature.
