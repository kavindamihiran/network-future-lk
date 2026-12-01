"""Kaggle kernel: run the Network Future LK training on Kaggle's machines.

The private Kaggle dataset "network-future-lk-inputs" holds the project's source code (src/*.py) and the
processed data. This script rebuilds the project layout in /kaggle/working, installs the same library
versions used locally (so the saved models load in the app), runs src/train.py, and leaves models/ and
report/ in /kaggle/working as the kernel output. kaggle/run_on_kaggle.sh downloads them back.
"""
import glob
import os
import shutil
import subprocess
import sys

W = "/kaggle/working"
PROJECT = os.path.join(W, "project")

# find the attached inputs dataset, wherever Kaggle mounts it
hits = glob.glob("/kaggle/input/**/train.py", recursive=True)
assert hits, "inputs dataset not attached: expected src/train.py under /kaggle/input"
INP = os.path.dirname(hits[0])
print("inputs found in", INP, flush=True)

os.makedirs(os.path.join(PROJECT, "src"), exist_ok=True)
os.makedirs(os.path.join(PROJECT, "data", "processed"), exist_ok=True)
for f in glob.glob(os.path.join(INP, "*")):
    name = os.path.basename(f)
    if name.endswith(".py"):
        shutil.copy(f, os.path.join(PROJECT, "src", name))
    elif name.endswith(".parquet"):
        shutil.copy(f, os.path.join(PROJECT, "data", "processed", name))

# same versions as requirements.txt, so the scikit-learn pickles and model files match the app
pins = ["scikit-learn==1.9.1", "lightgbm==4.7.0", "catboost==1.2.10", "optuna==5.1.0", "joblib==1.6.0"]
subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pins], check=True)
print(subprocess.run([sys.executable, "-c", "import sys, sklearn, lightgbm, catboost, pandas, numpy; "
                      "print(sys.version.split()[0], sklearn.__version__, lightgbm.__version__, catboost.__version__, "
                      "pandas.__version__, numpy.__version__)"], capture_output=True, text=True).stdout, flush=True)

args = [a for a in os.environ.get("TRAIN_ARGS", "").split() if a]
subprocess.run([sys.executable, "-u", "src/train.py", *args], cwd=PROJECT, check=True)

# keep only the results as kernel output
for d in ("models", "report"):
    shutil.copytree(os.path.join(PROJECT, d), os.path.join(W, d), dirs_exist_ok=True)
shutil.rmtree(PROJECT)
print("done: models/ and report/ are in the kernel output", flush=True)
