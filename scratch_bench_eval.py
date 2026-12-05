import time
import numpy as np
import tempfile
from pathlib import Path
from src.official_utils import TomatoProblem

project_root = Path(r"C:\Users\Bledar\Projects\keplerian-tomato-tsp")
header_lines = open(project_root / "problems" / "easy.kttsp").readlines()
with tempfile.NamedTemporaryFile("w", suffix=".kttsp", delete=False) as f:
    temp_path = Path(f.name)
    for l in header_lines:
        if l.strip().startswith("p "):
            f.write("p kttsp 0.0 0.001 200.0 100.0\n")
        else:
            f.write(l)
problem = TomatoProblem(str(temp_path), max_revs=20)
temp_path.unlink()

t0 = time.time()
N = 1000
for i in range(N):
    tof = 0.5 + (i % 50) * 0.1
    dep = 10.0 + (i // 50) * 0.1
    dv = problem.compute_transfer(16, 27, dep, tof)

elapsed = time.time() - t0
print(f"Evaluated {N} transfers in {elapsed:.3f}s: {N/elapsed:.1f} evals/sec")
