# Kaggle helper for 02_data: GPU 0 finishes D1 and half of D2, GPU 1 the other half of D2 (own file, merged by run.py).
import sys, nbformat
gpu = int(sys.argv[1])
cells = [c.source for c in nbformat.read("02_data.ipynb", 4).cells if c.cell_type == "code"]
exec(cells[0]); exec(cells[1])  # imports, data, shots, weak skills
known = set(train.statement) | set(val.statement) | set(test.statement)  # same D2 problems as cell 3
per = 2000 // len(weak)
syn = pd.concat([make_problems(s, 2 * per, SEED).query("statement not in @known").head(per) for s in weak])
model, tok = load_model(QWEN)
p3 = lambda df: {r.id: build_prompt(r.statement, "P3", shots) for r in df.itertuples()}
if gpu == 0:
    generate(model, tok, p3(train), ROOT / "outputs/raw/d1_qwen.jsonl", n=2, temperature=0.7, max_new_tokens=MAX_NEW_TOKENS["P3"])
    generate(model, tok, p3(syn.iloc[::2]), ROOT / "outputs/raw/d2_qwen.jsonl", max_new_tokens=MAX_NEW_TOKENS["P3"])
else:
    generate(model, tok, p3(syn.iloc[1::2]), ROOT / "outputs/raw/d2_qwen_b.jsonl", max_new_tokens=MAX_NEW_TOKENS["P3"])
