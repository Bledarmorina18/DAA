import json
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

chrom = json.load(open(project_root / "results" / "trial_small_tuned.json"))
n = 49
deps = np.array(chrom[:n-1], dtype=float)
tofs = np.array(chrom[n-1:2*(n-1)], dtype=float)
seq = [int(x) for x in chrom[2*(n-1):]]

print("Exception legs in trial_small_tuned.json:")
for k in range(n-1):
    u, v = seq[k], seq[k+1]
    dv = float(problem.compute_transfer(u, v, deps[k], tofs[k]))
    a_u = problem.tomato_orbital_parameters[u][0] / 1e3
    a_v = problem.tomato_orbital_parameters[v][0] / 1e3
    is_exc = dv > 100.0
    if is_exc or abs(a_u - a_v) > 5000:
        tag = "*** EXCEPTION ***" if is_exc else "INTER-SHELL"
        print(f"Leg {k:2d}: {u:2d} (a={a_u:6.0f}km) -> {v:2d} (a={a_v:6.0f}km) | dep={deps[k]:7.3f}, tof={tofs[k]:6.3f}, arr={deps[k]+tofs[k]:7.3f}, dv={dv:6.2f} {tag}")
