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

easy_path = project_root / "problems" / "easy.kttsp"
prob = load_problem_adapted(easy_path, max_revs=20)
orbits = np.array([list(map(float, l.split())) for l in open(easy_path) if l.strip() and not l.startswith(('c', 'p'))])

a_km = orbits[:, 0] / 1e3
inc_deg = np.degrees(orbits[:, 2])
u0_deg = np.degrees(orbits[:, 4] + orbits[:, 5]) % 360.0
mu_moon = 4.9048695e12

# Partition targets
l0 = [i for i in range(49) if a_km[i] < 6000 and abs(inc_deg[i]) < 15]
l90 = [i for i in range(49) if a_km[i] < 6000 and abs(inc_deg[i]-90) < 15]
l180 = [i for i in range(49) if a_km[i] < 6000 and abs(inc_deg[i]-180) < 15]
high = [i for i in range(49) if a_km[i] >= 6000]

h_180_90 = [i for i in high if inc_deg[i] >= 89.0]
h_90_0 = [i for i in high if inc_deg[i] < 89.0]

print(f"L180: {l180}, H_180_90: {len(h_180_90)}, L90: {l90}, H_90_0: {len(h_90_0)}, L0: {l0}")

# Fast Lambert evaluator
def eval_leg(u, v, t_ready, is_exc):
    dv_limit = 600.0 if is_exc else 100.0
    tomato_u = prob.tomatoes[u]
    tomato_v = prob.tomatoes[v]
    
    is_low_u = a_km[u] < 6000
    is_low_v = a_km[v] < 6000
    
    if is_exc:
        dep_grid = np.linspace(t_ready, t_ready + 2.0, 31)
        tof_grid = np.linspace(0.2, 1.8, 45)
    elif is_low_u and is_low_v:
        dep_grid = np.linspace(t_ready, t_ready + 0.8, 35)
        tof_grid = np.linspace(0.01, 0.8, 35)
    else:
        # High shell intra-leg: fine grid around forward phase
        dep_grid = np.linspace(t_ready, t_ready + 2.5, 35)
        tof_grid = np.concatenate([
            np.linspace(0.1, 1.2, 35),
            np.linspace(1.2, 3.2, 35),
            np.linspace(3.2, 5.5, 35)
        ])
        tof_grid = np.unique(tof_grid)
        
    best = None
    for dep in dep_grid:
        if best is not None and dep + tof_grid[0] >= best[0]:
            break
        r_i, v_i = tomato_u.eph(dep)
        for tof in tof_grid:
            arr = dep + tof
            if best is not None and arr >= best[0]:
                break
            r_j, v_j = tomato_v.eph(arr)
            tof_sec = tof * 86400.0
            best_dv = float('inf')
            for cw in (False, True):
                try:
                    lp = pk.lambert_problem(r_i, r_j, tof_sec, mu_moon, cw, 20)
                    for v1, v2 in zip(lp.get_v1(), lp.get_v2()):
                        dv = math.sqrt(sum((a-b)**2 for a,b in zip(v1, v_i))) + math.sqrt(sum((a-b)**2 for a,b in zip(v2, v_j)))
                        if dv < best_dv: best_dv = dv
                except: pass
            if best_dv <= dv_limit:
                if best is None or arr < best[0]:
                    best = (arr, dep, tof, best_dv)
    return best

# Let's test ordering each stage:
# In Low clusters, test all permutations of 3 nodes (only 6 permutations each)
# In High shell, we use Beam Search with beam width W=30

def solve_full_sequence(sequence, exception_legs):
    t_curr = 0.0
    deps, tofs, dvs = [], [], []
    for k in range(len(sequence)-1):
        u, v = sequence[k], sequence[k+1]
        is_exc = (k in exception_legs)
        leg_res = eval_leg(u, v, t_curr, is_exc)
        if leg_res is None:
            return None
        arr, dep, tof, dv = leg_res
        deps.append(dep)
        tofs.append(tof)
        dvs.append(dv)
        t_curr = arr
    return {
        "finish_day": t_curr,
        "deps": deps,
        "tofs": tofs,
        "dvs": dvs,
        "sequence": sequence,
        "chromosome": deps + tofs + sequence
    }

print("Loaded wave beam search module.")
