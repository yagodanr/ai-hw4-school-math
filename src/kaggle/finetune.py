# Kaggle script (GPU T4 x2): F1 on GPU 0 and F2 on GPU 1, each trained then run on validation and test (see train.py).
import glob, os, shutil, subprocess, sys, tarfile, time
root = "/kaggle/working/repo"
found = glob.glob("/kaggle/input/**/src/common.py", recursive=True)
if found:
    shutil.copytree(os.path.dirname(os.path.dirname(found[0])), root)
else:
    tarfile.open(glob.glob("/kaggle/input/**/bundle.tar.gz", recursive=True)[0]).extractall(root)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==5.24.0", "peft==0.22.0", "accelerate==1.16.0"], check=True)
os.chdir(f"{root}/src/experiments")
procs = {n: subprocess.Popen([sys.executable, "../kaggle/train.py", n], env={**os.environ, "CUDA_VISIBLE_DEVICES": str(g), "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
         for g, n in enumerate(("F1", "F2"))}
end = time.time() + 11 * 3600  # stop before Kaggle's 12-hour limit so the outputs are saved
while time.time() < end and any(p.poll() is None for p in procs.values()):
    time.sleep(60)
for n, p in procs.items():
    if p.poll() is None:
        p.kill()
    print(n, "exit code", p.poll(), flush=True)
