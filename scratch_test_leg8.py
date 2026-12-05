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

# Let's test leg 8: 21 -> 26
# In baseline: dep=14.901, tof=6.376, arr=21.277, dv=99.87
# But wait! At what departure can 21->26 be transferred?
# Let's search from dep = 14.607 (arrival of leg 7) to 20.0, with tof from 0.05 to 5.0
print("Scanning leg 8: 21 -> 26 starting at ready_t = 14.607...")
ready_t = deps[7] + tofs[7]
print(f"Ready time: {ready_t:.4f}")

found = []
for wait in np.linspace(0.0, 3.0, 61):
    dep = ready_t + wait
    for tof in np.linspace(0.05, 4.0, 80):
        dv = problem.compute_transfer(21, 26, dep, tof)
        if dv <= 100.0:
            found.append((dep + tof, dep, tof, dv))

if found:
    found.sort()
    print(f"Baseline: arr={deps[8]+tofs[8]:.4f}, dep={deps[8]:.4f}, tof={tofs[8]:.4f}, dv=99.87")
    print(f"Found {len(found)} valid transfers!")
    for item in found[:5]:
        print(f"  arr={item[0]:.4f}, dep={item[1]:.4f}, tof={item[2]:.4f}, dv={item[3]:.2f}")
else:
    print("No transfers <= 100 m/s found in window [0, 3] wait, [0.05, 4.0] tof!")
