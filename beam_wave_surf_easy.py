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
                f.write("p kttsp 0.0 0.001 200.0 100.0\n")
            else:
                f.write(l)
    problem = TomatoProblem(str(temp_path), max_revs=max_revs)
    temp_path.unlink()
    return problem

prob = load_problem_adapted(project_root / "problems" / "easy.kttsp", max_revs=20)
orbits = np.array([list(map(float, l.split())) for l in open(project_root / "problems" / "easy.kttsp") if l.strip() and not l.startswith(('c', 'p'))])

a_km = orbits[:, 0] / 1e3
inc_deg = np.degrees(orbits[:, 2])

# Identify clusters
l0 = [i for i in range(49) if a_km[i] < 8 and abs(inc_deg[i]) < 15]
l90 = [i for i in range(49) if a_km[i] < 8 and abs(inc_deg[i]-90) < 15]
l180 = [i for i in range(49) if a_km[i] < 8 and abs(inc_deg[i]-180) < 15]
high = [i for i in range(49) if a_km[i] > 8]

print(f"L0: {l0}, L90: {l90}, L180: {l180}, High: {len(high)} targets")

def eval_leg(u, v, t_ready, is_exc):
    dv_limit = 600.0 if is_exc else 100.0
    is_low_u = a_km[u] < 8
    is_low_v = a_km[v] < 8
    
    if is_exc:
        dep_grid = np.linspace(t_ready, t_ready + 2.5, 41)
        tof_grid = np.linspace(0.2, 1.8, 55)
    elif is_low_u and is_low_v:
        dep_grid = np.linspace(t_ready, t_ready + 1.0, 41)
        tof_grid = np.linspace(0.01, 1.0, 40)
    else:
        dep_grid = np.linspace(t_ready, t_ready + 2.5, 41)
        tof_grid = np.concatenate([
            np.linspace(0.1, 1.2, 35),
            np.linspace(1.2, 3.2, 41),
            np.linspace(3.2, 6.5, 45)
        ])
        tof_grid = np.unique(tof_grid)
        
    best = None
    for dep in dep_grid:
        if best is not None and dep + tof_grid[0] >= best[0]: break
        for tof in tof_grid:
            arr = dep + tof
            if best is not None and arr >= best[0]: break
            try:
                dv = float(prob.compute_transfer(u, v, dep, tof))
            except: continue
            if dv <= dv_limit:
                if best is None or arr < best[0]:
                    best = (arr, dep, tof, dv)
    return best

# Let's test a structured stage-by-stage forward wave beam search
# Stage 1: visit L180 targets (or L0)
# Stage 2: Hohmann to High shell
# Stage 3: Climb High shell ladder with wave surfing
# Stage 4: Hohmann to L90
# Stage 5: Visit L90 targets
# Stage 6: Hohmann back to High shell
# Stage 7: Continue High shell to L0
# Stage 8: Hohmann to L0 targets

# Let's test different starts in L180 or L0
print("\n--- Running Stage-by-Stage Forward Wave Search on Easy ---")
# Let's test starting from 18, 23, or 34 (L180) vs starting from 16, 27, 32 (L0)
for start_cluster, start_name in [(l180, "L180_start"), (l0, "L0_start")]:
    for start_node in start_cluster:
        print(f"Testing start at node {start_node} ({start_name})...")
