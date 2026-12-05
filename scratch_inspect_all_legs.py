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

print(f"{'Leg':3s} {'From->To':8s} {'Wait':7s} {'TOF':7s} {'arr':8s} {'dv':7s} {'Shell':10s}")
total_wait = 0.0
total_tof = 0.0
for k in range(n-1):
    u, v = seq[k], seq[k+1]
    wait = deps[0] if k == 0 else deps[k] - (deps[k-1] + tofs[k-1])
    total_wait += wait
    total_tof += tofs[k]
    dv = float(problem.compute_transfer(u, v, deps[k], tofs[k]))
    a_u = problem.tomato_orbital_parameters[u][0] / 1e3
    a_v = problem.tomato_orbital_parameters[v][0] / 1e3
    shell = f"{'Low' if a_u < 5000 else 'High'}->{'Low' if a_v < 5000 else 'High'}"
    print(f"{k:2d}  {u:2d}->{v:2d}    {wait:7.3f} {tofs[k]:7.3f} {deps[k]+tofs[k]:8.3f} {dv:7.2f} {shell}")

print(f"Total wait: {total_wait:.3f} days, Total TOF: {total_tof:.3f} days, Total finish: {deps[-1]+tofs[-1]:.3f} days")
