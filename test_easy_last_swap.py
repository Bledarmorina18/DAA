import json
import math
import sys
import time
from pathlib import Path
import numpy as np
import tempfile
import pykep as pk

project_root = Path(r"C:\Users\Bledar\Projects\keplerian-tomato-tsp")
sys.path.insert(0, str(project_root))

from src.official_utils import TomatoProblem
from src.timing_optimizer import TimingOptimizer

def load_problem_adapted(problem_file: Path, max_revs: int = 20) -> TomatoProblem:
    header_lines = open(problem_file).readlines()
    with tempfile.NamedTemporaryFile("w", suffix=".kttsp", delete=False) as f:
        temp_path = Path(f.name)
        for l in header_lines:
            if l.strip().startswith("p "):
                f.write("p kttsp 0.0 0.001 200.0 100.0\n")
            else:
                f.write(l)
    problem = TomatoProblem(str(temp_path), max_revs=max_revs)
    temp_path.unlink()
    return problem

easy_path = project_root / "problems" / "easy.kttsp"
prob = load_problem_adapted(easy_path, max_revs=20)
opt = TimingOptimizer(prob, max_revs=20)

vec = json.load(open(project_root / "results" / "easy_5exc_bottleneck_relieved.json"))
n = 49
seq = [int(x) for x in vec[2*(n-1):]]

print("Original finish in easy_5exc_bottleneck_relieved: 125.0354 days")
print("Original last 3:", seq[-3:])

# Test swapping last 3:
cand1 = seq[:-3] + [16, 27, 32]
cand2 = seq[:-3] + [32, 27, 16]
cand3 = seq[:-3] + [27, 16, 32]

for idx, cand in enumerate([cand1, cand2, cand3]):
    # Note: leg 29 was the 5th exception leg!
    # In cand, leg 29 is the same (in high shell).
    try:
        res = opt.optimize_sequence(cand, max_exceptions=5)
        print(f"Candidate {idx+1} ({cand[-3:]}): finish = {res['finish_day']:.4f} days, exc={res['exceptions_used']}/5")
    except Exception as e:
        print(f"Candidate {idx+1} error: {e}")
