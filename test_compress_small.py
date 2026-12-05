import json
import math
import sys
import time
from pathlib import Path
import numpy as np

project_root = Path(r"C:\Users\Bledar\Projects\keplerian-tomato-tsp")
sys.path.insert(0, str(project_root))

from src.official_utils import TomatoProblem
import tempfile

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

chrom = json.load(open(project_root / "results" / "trial_small_tuned.json"))
n = 49
old_deps = np.array(chrom[:n-1], dtype=float)
old_tofs = np.array(chrom[n-1:2*(n-1)], dtype=float)
seq = [int(x) for x in chrom[2*(n-1):]]

print(f"Original finish: {old_deps[-1] + old_tofs[-1]:.4f} days")

# Fast 1D / 2D fine grid search for each leg
def optimize_sequence_timing(sequence, max_exceptions=5):
    t_curr = 0.0
    exceptions_used = 0
    new_deps = []
    new_tofs = []
    new_dvs = []
    
    # Pre-identify exception legs in original solution:
    # legs 2 (32->33), 20 (30->29?), 21 (29->11), 24 (4->15), 43 (10->23)
    for k in range(len(sequence) - 1):
        u, v = sequence[k], sequence[k+1]
        best_leg = None
        
        # Test departures starting immediately from t_curr with small steps
        # Wait window up to 2.5 days (steps of 0.05 days = 1.2 hours)
        dep_grid = np.linspace(t_curr, t_curr + 2.5, 51)
        
        # TOF grid: dense between 0.05 and 3.0 days
        tof_grid = np.concatenate([
            np.linspace(0.005, 0.5, 40),
            np.linspace(0.5, 2.5, 40),
            np.linspace(2.5, 5.0, 20)
        ])
        
        for dep in dep_grid:
            for tof in tof_grid:
                try:
                    dv = float(problem.compute_transfer(u, v, dep, tof))
                except Exception:
                    continue
                
                is_exc = (dv > 100.0)
                if is_exc and (exceptions_used >= max_exceptions or dv > 600.0):
                    continue
                
                arr = dep + tof
                # Preference: minimize arrival time
                if best_leg is None:
                    best_leg = (arr, dep, tof, dv, is_exc)
                else:
                    if arr < best_leg[0] - 1e-5:
                        best_leg = (arr, dep, tof, dv, is_exc)
                    elif abs(arr - best_leg[0]) <= 1e-5 and dv < best_leg[3]:
                        best_leg = (arr, dep, tof, dv, is_exc)
        
        if best_leg is None:
            print(f"Failed to find transfer for leg {k}: {u} -> {v} after t={t_curr:.3f}")
            # Fallback to old leg shifted
            old_dep = max(t_curr, old_deps[k])
            old_tof = old_tofs[k]
            dv = float(problem.compute_transfer(u, v, old_dep, old_tof))
            is_exc = dv > 100.0
            best_leg = (old_dep + old_tof, old_dep, old_tof, dv, is_exc)
        
        arr, dep, tof, dv, is_exc = best_leg
        if is_exc:
            exceptions_used += 1
        new_deps.append(dep)
        new_tofs.append(tof)
        new_dvs.append(dv)
        t_curr = arr
        print(f"Leg {k:2d}: {u:2d}->{v:2d} | dep={dep:7.3f}, tof={tof:6.3f}, arr={arr:7.3f}, dv={dv:6.2f} (exc={exceptions_used})")
    
    return new_deps, new_tofs, new_dvs, exceptions_used

print("Starting sequence timing compression...")
t0_wall = time.time()
new_deps, new_tofs, new_dvs, exc = optimize_sequence_timing(seq)
print(f"Finished in {time.time()-t0_wall:.2f}s")
print(f"Compressed finish: {new_deps[-1] + new_tofs[-1]:.4f} days (was {old_deps[-1] + old_tofs[-1]:.4f} days)")
print(f"Total exceptions: {exc}/5, max_dv: {max(new_dvs):.2f}")
