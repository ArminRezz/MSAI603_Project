"""Shared setup for every notebook: `import setup_notebook` in the first cell.

Finds the project folder, makes src/ importable, sets the same environment variables as run_all.sh and
moves the working directory to the project folder, so data/ and outputs/ are the same ones the scripts use.
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = Path.cwd().resolve()
while not (ROOT / "run_all.sh").exists():
    if ROOT.parent == ROOT:
        raise RuntimeError("Start Jupyter from inside the MSAI603_Project folder")
    ROOT = ROOT.parent

if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
os.chdir(ROOT)
print(f"Project folder: {ROOT}")
