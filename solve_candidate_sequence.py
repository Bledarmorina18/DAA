import json
import math
import sys
import time
from pathlib import Path
import numpy as np
import tempfile

project_root = Path(r"C:\Users\Bledar\Projects\keplerian-tomato-tsp")
sys.path.insert(0, str(project_root))

from src.official_utils import TomatoProblem

# Load instance
header_lines = open(project_root / "problems" / "easy.kttsp").readlines()
with tempfile.NamedTemporaryFile("w", suffix=".kttsp", delete=False) as f:
    temp_path = Path(f.name)
    for l in header_lines:
        if l.strip().startswith("p "):
            f.write(f"p kttsp 0.0 0.001 200.0 100.0\n")
        else:
            f.write(l)

problem = TomatoProblem(str(temp_path), max_revs=20)
temp_path.unlink()

# Load orbits
data = [list(map(float, l.split())) for l in header_lines if l.strip() and not l.startswith(('c', 'p'))]
orbits = np.array(data)

# Load candidate permutation
perm_data = json.load(open(project_root / "permutations" / "easy_forward_4exc.json"))
seq = perm_data["sequence"]
n = len(seq)
print(f"Loaded candidate sequence {perm_data['name']}: {n} targets")

# Identify crossing legs where |delta_a| > 5000 km
crossing_legs = set()
for k in range(n-1):
    u, v = seq[k], seq[k+1]
    if abs(orbits[u][0] - orbits[v][0]) > 5000e3:
        crossing_legs.add(k)
        print(f"Inter-shell crossing leg {k:2d}: {u:2d} (a={orbits[u][0]/1e3:.1f}k) -> {v:2d} (a={orbits[v][0]/1e3:.1f}k)")

print(f"Total crossing legs: {len(crossing_legs)} (Budget: 5)")

def solve_timing(sequence, crossings):
    t_curr = 0.0
    deps = []
    tofs = []
    dvs = []
    exc_used = 0
    
    for k in range(len(sequence)-1):
        u, v = sequence[k], sequence[k+1]
        is_crossing = (k in crossings)
        dv_limit = 600.0 if is_crossing else 100.0
        
        # Grid selection based on physics
        if is_crossing:
            # Hohmann transfer: theoretical TOF is ~11.31h = 0.471d
            # Search wait up to 4.0d, TOF around 0.4 to 1.5d
            dep_grid = np.linspace(t_curr, t_curr + 4.0, 81)
            tof_grid = np.linspace(0.40, 1.5, 56)
        elif orbits[u][0] < 5000e3:
            # Low shell: orbital period is 5.7h = 0.238d
            # Fast phasing: check waits up to 1.5d, TOF from 0.02 to 1.0d
            dep_grid = np.linspace(t_curr, t_curr + 1.5, 61)
            tof_grid = np.linspace(0.02, 1.0, 50)
        else:
            # High shell: orbital period is 45.8h = 1.91d
            # Wait up to 3.0d, TOF from 0.2 to 4.5d
            dep_grid = np.linspace(t_curr, t_curr + 3.0, 61)
            tof_grid = np.linspace(0.2, 4.5, 87)
            
        best = None
        for dep in dep_grid:
            for tof in tof_grid:
                try:
                    dv = float(problem.compute_transfer(u, v, dep, tof))
                except Exception:
                    continue
                
                if dv <= dv_limit:
                    arr = dep + tof
                    if best is None or arr < best[0] - 1e-6:
                        best = (arr, dep, tof, dv, dv > 100.0)
                    elif abs(arr - best[0]) <= 1e-6 and dv < best[3]:
                        best = (arr, dep, tof, dv, dv > 100.0)
        
        if best is None:
            # Expand search if tight grid missed a window
            print(f"Expanding search for leg {k} ({u}->{v})...")
            dep_grid_wide = np.linspace(t_curr, t_curr + 8.0, 81)
            tof_grid_wide = np.linspace(0.5, 8.0, 76)
            for dep in dep_grid_wide:
                for tof in tof_grid_wide:
                    try:
                        dv = float(problem.compute_transfer(u, v, dep, tof))
                    except Exception:
                        continue
                    if dv <= dv_limit:
                        arr = dep + tof
                        if best is None or arr < best[0] - 1e-6:
                            best = (arr, dep, tof, dv, dv > 100.0)
        
        if best is None:
            raise RuntimeError(f"Could not find valid transfer for leg {k}: {u} -> {v} at t={t_curr}")
            
        arr, dep, tof, dv, is_exc = best
        if is_exc:
            exc_used += 1
        deps.append(dep)
        tofs.append(tof)
        dvs.append(dv)
        t_curr = arr
        exc_tag = f" [EXC #{exc_used}]" if is_exc else ""
        print(f"Leg {k:2d}: {u:2d}->{v:2d} | dep={dep:7.3f}, tof={tof:5.3f}d, arr={arr:7.3f}d, dv={dv:6.2f} m/s{exc_tag}")
        
    return deps, tofs, dvs, exc_used

t0_start = time.time()
deps, tofs, dvs, exc_used = solve_timing(seq, crossing_legs)
elapsed = time.time() - t0_start

score = deps[-1] + tofs[-1]
print("\n" + "="*50)
print(f"Solved in {elapsed:.2f}s")
print(f"Total mission finish: {score:.4f} days")
print(f"Exceptions used:      {exc_used}/5")
print(f"Max Delta-V:          {max(dvs):.2f} m/s")
print(f"Total Delta-V:        {sum(dvs):.2f} m/s")
print("="*50)

# Save solution
out_file = project_root / "results" / "easy_sota_4exc_solution.json"
payload = {
    "instance": "easy",
    "finish_day": score,
    "exceptions_used": exc_used,
    "total_dv_m_s": float(sum(dvs)),
    "max_dv_m_s": float(max(dvs)),
    "sequence": seq,
    "departures": deps,
    "tofs": tofs,
    "decision_vector": deps + tofs + seq
}
out_file.write_text(json.dumps(payload, indent=2))
print(f"Saved solution to {out_file}!")
