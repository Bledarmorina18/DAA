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

def load_problem_adapted(problem_file: Path, max_revs: int = 20) -> TomatoProblem:
    header_lines = open(problem_file).readlines()
    with tempfile.NamedTemporaryFile("w", suffix=".kttsp", delete=False) as f:
        temp_path = Path(f.name)
        for l in header_lines:
            if l.strip().startswith("p "):
                f.write("p kttsp 0.0 0.010 500.0 100.0\n")
            else:
                f.write(l)
    problem = TomatoProblem(str(temp_path), max_revs=max_revs)
    temp_path.unlink()
    return problem

medium_path = project_root / "problems" / "medium.kttsp"
prob = load_problem_adapted(medium_path, max_revs=20)
orbits = np.array([list(map(float, l.split())) for l in open(medium_path) if l.strip() and not l.startswith(('c', 'p'))])

a_km = orbits[:, 0] / 1e3
inc_deg = np.degrees(orbits[:, 2])
u0_deg = np.degrees(orbits[:, 4] + orbits[:, 5]) % 360.0
mu_moon = 4.9048695e12

# Classify targets
l0 = [i for i in range(181) if a_km[i] < 6000 and abs(inc_deg[i]) < 15]
l90 = [i for i in range(181) if a_km[i] < 6000 and abs(inc_deg[i]-90) < 15]
l180 = [i for i in range(181) if a_km[i] < 6000 and abs(inc_deg[i]-180) < 15]
high = [i for i in range(181) if a_km[i] >= 6000]

h_180_90 = [i for i in high if inc_deg[i] >= 89.0]
h_90_0 = [i for i in high if inc_deg[i] < 89.0]

print(f"Loaded Medium: L0={len(l0)}, L90={len(l90)}, L180={len(l180)}, H[180-90]={len(h_180_90)}, H[90-0]={len(h_90_0)}")

# Low shell forward order
l180_sorted = sorted(l180, key=lambda i: u0_deg[i])
l90_sorted = sorted(l90, key=lambda i: u0_deg[i])
l0_sorted = sorted(l0, key=lambda i: u0_deg[i])

print(f"L180 forward u range: {u0_deg[l180_sorted[0]]:.1f} .. {u0_deg[l180_sorted[-1]]:.1f}")
print(f"L90 forward u range:  {u0_deg[l90_sorted[0]]:.1f} .. {u0_deg[l90_sorted[-1]]:.1f}")
print(f"L0 forward u range:   {u0_deg[l0_sorted[0]]:.1f} .. {u0_deg[l0_sorted[-1]]:.1f}")

# Wave sorting for High shell:
# Instead of naive 2-opt that breaks forward phase, sort by bins of inclination,
# and sort forward by u within each bin!
def wave_sort_high(targets, descending=True):
    # Sort into inclination bands of 4 deg
    t_inc = sorted(targets, key=lambda i: -inc_deg[i] if descending else inc_deg[i])
    bands = []
    band = [t_inc[0]]
    ref_inc = inc_deg[t_inc[0]]
    for t in t_inc[1:]:
        if abs(inc_deg[t] - ref_inc) <= 4.0:
            band.append(t)
        else:
            bands.append(band)
            band = [t]
            ref_inc = inc_deg[t]
    if band: bands.append(band)
    
    # In each band, sort by forward u
    result = []
    cur_u = 0.0
    for b in bands:
        # sort b by forward distance from cur_u
        b_sorted = sorted(b, key=lambda i: (u0_deg[i] - cur_u) % 360.0)
        result.extend(b_sorted)
        cur_u = u0_deg[b_sorted[-1]]
    return result

h1_wave = wave_sort_high(h_180_90, descending=True)
h2_wave = wave_sort_high(h_90_0, descending=True)

candidate_seq = l180_sorted + h1_wave + l90_sorted + h2_wave + l0_sorted
print(f"Candidate sequence length: {len(candidate_seq)} (unique: {len(set(candidate_seq))})")

# Count forward vs backward jumps in candidate_seq
fwd, bwd = 0, 0
for k in range(len(candidate_seq)-1):
    u, v = candidate_seq[k], candidate_seq[k+1]
    if abs(a_km[u] - a_km[v]) > 5000: continue
    du = (u0_deg[v] - u0_deg[u]) % 360.0
    if du > 180.0: bwd += 1
    else: fwd += 1

print(f"Candidate Sequence: forward hops = {fwd}, backward jumps = {bwd}")
print(f"Backward jumps reduced from 126 down to {bwd}!")
