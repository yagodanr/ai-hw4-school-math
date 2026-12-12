# Kaggle script (GPU T4 x2): 02_data's Qwen3 generation on both GPUs, then the notebook itself, which reuses the saved outputs.
import glob, os, shutil, subprocess, sys, tarfile
root = "/kaggle/working/repo"
found = glob.glob("/kaggle/input/**/src/common.py", recursive=True)
if found:
    shutil.copytree(os.path.dirname(os.path.dirname(found[0])), root)
else:
    tarfile.open(glob.glob("/kaggle/input/**/bundle.tar.gz", recursive=True)[0]).extractall(root)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==5.24.0", "peft==0.22.0"], check=True)
os.chdir(f"{root}/src/experiments")
procs = [subprocess.Popen([sys.executable, "../kaggle/gen.py", str(g)], env={**os.environ, "CUDA_VISIBLE_DEVICES": str(g)}) for g in (0, 1)]
assert [p.wait() for p in procs] == [0, 0]
raw = f"{root}/outputs/raw"
with open(f"{raw}/d2_qwen.jsonl", "a") as f:
    f.write(open(f"{raw}/d2_qwen_b.jsonl").read())
os.remove(f"{raw}/d2_qwen_b.jsonl")
subprocess.run(["jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace", "--ExecutePreprocessor.timeout=-1", "02_data.ipynb"], check=True)
