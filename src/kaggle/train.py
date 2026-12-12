# Kaggle helper for 03_finetune/05_final, one adapter per GPU: train it, then save its validation and test outputs.
# Back home, 03_finetune and 05_final find the adapters and outputs and only score them.
import sys, nbformat
name = sys.argv[1]
cells = [c.source for c in nbformat.read("03_finetune.ipynb", 4).cells if c.cell_type == "code"]
exec(cells[0])  # imports, data
train_cell = cells[1].split("for name, rows in data.items():")[0]
# T4 has 14.5 GB: batch 1 x 8 steps instead of 2 x 4, the same effective batch of 8
assert "per_device_train_batch_size=2, gradient_accumulation_steps=4" in train_cell
exec(train_cell.replace("per_device_train_batch_size=2, gradient_accumulation_steps=4", "per_device_train_batch_size=1, gradient_accumulation_steps=8"))
train_adapter(name, data[name])
model, tok = load_model(BASE, str(ROOT / "checkpoints" / name / "final"))
for rows, path in ((val, f"outputs/raw/{name}.jsonl"), (test, f"outputs/raw/test_{name}.jsonl")):
    generate(model, tok, {r.id: build_prompt(r.statement, "P3", shots) for r in rows.itertuples()}, ROOT / path,
             max_new_tokens=MAX_NEW_TOKENS["P3"])
    print(name, path, "done", flush=True)
