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

# Fast Lambert cache
def eval_transfer(u, v, dep, tof):
    r_i, v_i = prob.tomatoes[u].eph(dep)
    r_j, v_j = prob.tomatoes[v].eph(dep + tof)
    best_dv = float('inf')
    tof_sec = tof * 86400.0
    for cw in (False, True):
        try:
            lp = pk.lambert_problem(r_i, r_j, tof_sec, mu_moon, cw, 20)
            for v1, v2 in zip(lp.get_v1(), lp.get_v2()):
                dv = math.sqrt(sum((a-b)**2 for a,b in zip(v1, v_i))) + math.sqrt(sum((a-b)**2 for a,b in zip(v2, v_j)))
                if dv < best_dv: best_dv = dv
        except: pass
    return best_dv

# Let's test optimizing candidate permutations using a multi-directional beam search:
# We know the optimal cluster stages:
# Macro-Path: L_180 -> H[180 -> 90] -> L_90 -> H[90 -> 0] -> L_0
# Let's test generating 50 alternative permutations within the high-shell segments using randomized nearest neighbor + 2-opt + forward wave priority!

l0 = [i for i in range(49) if a_km[i] < 8 and abs(inc_deg[i]) < 15]
l90 = [i for i in range(49) if a_km[i] < 8 and abs(inc_deg[i]-90) < 15]
l180 = [i for i in range(49) if a_km[i] < 8 and abs(inc_deg[i]-180) < 15]

h_180_90 = [i for i in range(49) if a_km[i] > 8 and inc_deg[i] >= 89.0]
h_90_0 = [i for i in range(49) if a_km[i] > 8 and inc_deg[i] < 89.0]

print(f"L180: {l180}, H_180_90: {len(h_180_90)}, L90: {l90}, H_90_0: {len(h_90_0)}, L0: {l0}")

# Evaluate timing for a complete sequence
def solve_sequence_timing(sequence, max_exceptions=5):
    crossings = {k for k in range(len(sequence)-1) if abs(a_km[sequence[k]] - a_km[sequence[k+1]]) > 5000}
    t_curr = 0.0
    deps = []
    tofs = []
    dvs = []
    exc_used = 0
    
    for k in range(len(sequence)-1):
        u, v = sequence[k], sequence[k+1]
        is_cross = (k in crossings)
        can_exc = is_cross or (exc_used < max_exceptions)
        
        is_low = a_km[u] < 8 and a_km[v] < 8
        if is_cross:
            dep_grid = np.linspace(t_curr, t_curr + 2.0, 31)
            tof_grid = np.linspace(0.2, 1.8, 45)
        elif is_low:
            dep_grid = np.linspace(t_curr, t_curr + 1.0, 31)
            tof_grid = np.linspace(0.01, 1.0, 35)
        else:
            dep_grid = np.linspace(t_curr, t_curr + 2.5, 35)
            tof_grid = np.concatenate([
                np.linspace(0.1, 1.2, 31),
                np.linspace(1.2, 3.2, 35),
                np.linspace(3.2, 6.5, 35)
            ])
            tof_grid = np.unique(tof_grid)
            
        best = None
        # Try normal limit first
        for dep in dep_grid:
            if best is not None and dep + tof_grid[0] >= best[0]: break
            for tof in tof_grid:
                arr = dep + tof
                if best is not None and arr >= best[0]: break
                dv = eval_transfer(u, v, dep, tof)
                if dv <= 100.0:
                    if best is None or arr < best[0]:
                        best = (arr, dep, tof, dv, False)
                        
        if best is None and can_exc:
            for dep in dep_grid:
                if best is not None and dep + tof_grid[0] >= best[0]: break
                for tof in tof_grid:
                    arr = dep + tof
                    if best is not None and arr >= best[0]: break
                    dv = eval_transfer(u, v, dep, tof)
                    if dv <= 600.0:
                        if best is None or arr < best[0]:
                            best = (arr, dep, tof, dv, True)
                            
        if best is None:
            return None
            
        arr, dep, tof, dv, is_exc = best
        if dv > 100.0:
            exc_used += 1
            if exc_used > max_exceptions:
                return None
        deps.append(dep)
        tofs.append(tof)
        dvs.append(dv)
        t_curr = arr
        
    return {
        "finish_day": t_curr,
        "exceptions_used": exc_used,
        "chromosome": deps + tofs + sequence,
        "departures": deps,
        "tofs": tofs,
        "dvs": dvs,
        "sequence": sequence
    }

# Load current best
best_file = project_root / "results" / "easy_best_oropt.json"
best_chrom = json.load(open(best_file))
best_seq = [int(x) for x in best_chrom[2*(49-1):]]
res_current = solve_sequence_timing(best_seq, max_exceptions=5)
best_finish = res_current["finish_day"] if res_current else 127.0148
print(f"Current best: {best_finish:.4f} days")

# Test stochastic permutations within H_180_90 and H_90_0 segments
import random
rng = random.Random(42)

seg1_nodes = [x for x in best_seq if x in h_180_90]
seg2_nodes = [x for x in best_seq if x in h_90_0]

print("\nRunning stochastic permutation search on High segments...")
for trial in range(1, 101):
    # Perturb seg1 or seg2 by swapping adjacent or shifting elements with small inc delta
    s1 = list(seg1_nodes)
    s2 = list(seg2_nodes)
    
    # 2 random swaps of nearby elements in s1 or s2
    for s in (s1, s2):
        if rng.random() < 0.6:
            idx = rng.randint(0, len(s)-2)
            if abs(inc_deg[s[idx]] - inc_deg[s[idx+1]]) <= 7.0:
                s[idx], s[idx+1] = s[idx+1], s[idx]
        if rng.random() < 0.4:
            # 3-cycle or insertion
            i = rng.randint(0, len(s)-1)
            j = max(0, min(len(s)-1, i + rng.choice([-2, -1, 1, 2])))
            val = s.pop(i)
            s.insert(j, val)
            
    # Check max inc delta along segments
    valid_perm = True
    for s in (s1, s2):
        for k in range(len(s)-1):
            if abs(inc_deg[s[k]] - inc_deg[s[k+1]]) > 7.0:
                valid_perm = False
                break
    if not valid_perm:
        continue
        
    cand_seq = [34, 23, 18] + s1 + [4, 17, 11] + s2 + [16, 32, 27]
    res = solve_sequence_timing(cand_seq, max_exceptions=5)
    if res is not None and res["finish_day"] < best_finish - 0.05:
        delta = best_finish - res["finish_day"]
        best_finish = res["finish_day"]
        seg1_nodes = list(s1)
        seg2_nodes = list(s2)
        print(f"Trial {trial:3d}: New Best Finish = {best_finish:.4f} days (saved {delta:.3f}d, exc={res['exceptions_used']}/5)!")
        
        # Save solution
        out_f = project_root / "results" / "easy_sota_push.json"
        out_f.write_text(json.dumps(res["chromosome"]))

print(f"\nFinal Best Finish on Easy: {best_finish:.4f} days!")
