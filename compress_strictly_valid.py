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

chrom = json.load(open(project_root / "results" / "trial_small_tuned.json"))
n = 49
old_deps = np.array(chrom[:n-1], dtype=float)
old_tofs = np.array(chrom[n-1:2*(n-1)], dtype=float)
seq = [int(x) for x in chrom[2*(n-1):]]

print(f"Original baseline finish: {old_deps[-1] + old_tofs[-1]:.4f} days")

# Load orbits
data = [list(map(float, l.split())) for l in header_lines if l.strip() and not l.startswith(('c', 'p'))]
orbits = np.array(data)

# Identify which legs in the original tour were inter-shell jumps
inter_shell_legs = set()
for k in range(n-1):
    u, v = seq[k], seq[k+1]
    if abs(orbits[u][0] - orbits[v][0]) > 5000e3:
        inter_shell_legs.add(k)
        print(f"Identified inter-shell exception leg {k}: {u} (a={orbits[u][0]/1e3:.1f}) -> {v} (a={orbits[v][0]/1e3:.1f})")

print(f"Total inter-shell exception legs required: {len(inter_shell_legs)}")

def compress_schedule():
    t_curr = 0.0
    new_deps = []
    new_tofs = []
    new_dvs = []
    exceptions_used = 0
    
    for k in range(n-1):
        u, v = seq[k], seq[k+1]
        is_allowed_exception = (k in inter_shell_legs) or (exceptions_used < 5 and abs(orbits[u][0] - orbits[v][0]) > 2000e3)
        dv_cap = 600.0 if is_allowed_exception else 100.0
        
        # Determine appropriate search window
        # For low-shell intra transfers (a ~ 3,745 km): orbital period ~ 5.7 hours = 0.238 days
        # For high-shell intra transfers (a ~ 15,000 km): orbital period ~ 45.8 hours = 1.91 days
        # For Hohmann transfers: TOF is ~ 0.471 days (11.3 hours)
        
        if is_allowed_exception:
            dep_grid = np.linspace(t_curr, t_curr + 4.0, 81)
            tof_grid = np.linspace(0.40, 1.2, 51)
        elif orbits[u][0] < 5000e3: # low-altitude
            dep_grid = np.linspace(t_curr, t_curr + 1.5, 61)
            tof_grid = np.linspace(0.01, 1.5, 61)
        else: # high-altitude
            dep_grid = np.linspace(t_curr, t_curr + 3.0, 61)
            tof_grid = np.linspace(0.2, 3.5, 61)
            
        best_leg = None
        
        for dep in dep_grid:
            for tof in tof_grid:
                try:
                    dv = float(problem.compute_transfer(u, v, dep, tof))
                except Exception:
                    continue
                
                if dv <= dv_cap:
                    arr = dep + tof
                    if best_leg is None or arr < best_leg[0] - 1e-6:
                        best_leg = (arr, dep, tof, dv, dv > 100.0)
                    elif abs(arr - best_leg[0]) <= 1e-6 and dv < best_leg[3]:
                        best_leg = (arr, dep, tof, dv, dv > 100.0)
        
        if best_leg is None:
            # Fallback to wider window or original leg timing shifted
            print(f"Warning: Leg {k} ({u}->{v}) not found with tight grid. Shifting baseline leg.")
            old_wait = 0.0 if k == 0 else old_deps[k] - (old_deps[k-1] + old_tofs[k-1])
            dep = t_curr + max(0.001, old_wait)
            tof = old_tofs[k]
            dv = float(problem.compute_transfer(u, v, dep, tof))
            if dv > dv_cap:
                # If shifted time violates dv, keep original absolute time
                dep = max(t_curr, old_deps[k])
                dv = float(problem.compute_transfer(u, v, dep, tof))
            best_leg = (dep + tof, dep, tof, dv, dv > 100.0)
            
        arr, dep, tof, dv, is_exc = best_leg
        if is_exc:
            exceptions_used += 1
        new_deps.append(dep)
        new_tofs.append(tof)
        new_dvs.append(dv)
        t_curr = arr
        exc_str = f" [EXCEPTION #{exceptions_used}]" if is_exc else ""
        print(f"Leg {k:2d}: {u:2d}->{v:2d} | dep={dep:7.3f}, wait={dep-(0.0 if k==0 else new_deps[-2]+new_tofs[-2]):5.3f}d, tof={tof:5.3f}d, arr={arr:7.3f}d, dv={dv:6.2f} m/s{exc_str}")

    return new_deps, new_tofs, new_dvs, exceptions_used

t0_start = time.time()
new_deps, new_tofs, new_dvs, exc = compress_schedule()
t_elapsed = time.time() - t0_start

compressed_score = new_deps[-1] + new_tofs[-1]
print(f"\n==========================================")
print(f"Compression completed in {t_elapsed:.2f}s")
print(f"Original score:   {old_deps[-1] + old_tofs[-1]:.4f} days")
print(f"Compressed score: {compressed_score:.4f} days")
print(f"Improvement:      {old_deps[-1] + old_tofs[-1] - compressed_score:.4f} days saved!")
print(f"Total exceptions: {exc}/5 (Strictly valid: {exc <= 5})")
print(f"Max delta-v:      {max(new_dvs):.2f} m/s (Cap: 600.0)")

# Save if strictly valid
if exc <= 5 and max(new_dvs) <= 600.0 and compressed_score < old_deps[-1] + old_tofs[-1]:
    new_chrom = new_deps + new_tofs + seq
    out_path = project_root / "results" / "small_compressed_best.json"
    summary = {
        "instance": "easy",
        "finish_day": compressed_score,
        "exceptions_used": exc,
        "total_dv": float(sum(new_dvs)),
        "max_dv": float(max(new_dvs)),
        "decision_vector": new_chrom
    }
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"Saved new best solution to {out_path}!")
