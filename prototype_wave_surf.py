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

def load_problem(path):
    lines = open(path).readlines()
    with tempfile.NamedTemporaryFile("w", suffix=".kttsp", delete=False) as f:
        t_path = Path(f.name)
        for l in lines:
            if l.strip().startswith("p "):
                f.write("p kttsp 0.0 0.001 200.0 100.0\n")
            else:
                f.write(l)
    prob = TomatoProblem(str(t_path), max_revs=20)
    t_path.unlink()
    return prob

prob = load_problem(project_root / "problems" / "easy.kttsp")
orbits = np.array([list(map(float, l.split())) for l in open(project_root / "problems" / "easy.kttsp") if l.strip() and not l.startswith(('c', 'p'))])

a = orbits[:, 0]
inc = orbits[:, 2]
inc_deg = np.degrees(inc)
argp = orbits[:, 4]
nu = orbits[:, 5]
u0_deg = np.degrees(argp + nu) % 360.0
mu_moon = 4.9048695e12
mean_motions = np.sqrt(mu_moon / a**3) * 86400.0 # rad / day

def get_u_at_t(idx, t_days):
    # u(t) = (u0 + n*t) in degrees
    n_deg_day = np.degrees(mean_motions[idx])
    return (u0_deg[idx] + n_deg_day * t_days) % 360.0

def eval_lambert(u, v, dep, tof):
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
        except Exception:
            pass
    return best_dv

# Test wave surfing in High shell:
high_targets = [i for i in range(49) if a[i] > 8000e3]
print(f"High shell has {len(high_targets)} targets.")

# Start at target 33 at t = 3.5 days (after first Hohmann jump)
curr = 33
t_curr = 3.5
unvisited = set(high_targets) - {curr}

tour = [curr]
deps = []
tofs = []
dvs = []

print(f"\nStarting Forward Wave Surfing from Target {curr} at t={t_curr:.3f}d (u={get_u_at_t(curr, t_curr):.1f} deg):")

while unvisited:
    u_curr = get_u_at_t(curr, t_curr)
    candidates = []
    
    for cand in unvisited:
        d_inc = abs(inc_deg[cand] - inc_deg[curr])
        if d_inc > 4.5: continue # plane change limit
        
        # Check forward phase angle at current epoch
        u_cand = get_u_at_t(cand, t_curr)
        phase_forward = (u_cand - u_curr) % 360.0
        candidates.append((phase_forward, d_inc, cand))
        
    candidates.sort() # Forward phase angle smallest first (ahead in wave!)
    
    found_leg = None
    # Test top candidates with fast Lambert
    for phase_forward, d_inc, cand in candidates:
        # Check departures with wait up to 1.5 days, TOF around estimated phase time
        # Period is 1.908 days. Est TOF = phase_forward / 360 * 1.908
        est_tof = max(0.1, phase_forward / 360.0 * 1.908)
        
        dep_grid = np.linspace(t_curr, t_curr + 1.2, 25)
        tof_grid = np.linspace(max(0.05, est_tof - 0.2), min(3.5, est_tof + 0.6), 25)
        
        best_cand_leg = None
        for dep in dep_grid:
            for tof in tof_grid:
                dv = eval_lambert(curr, cand, dep, tof)
                if dv <= 100.0:
                    arr = dep + tof
                    if best_cand_leg is None or arr < best_cand_leg[0]:
                        best_cand_leg = (arr, dep, tof, dv, cand)
        
        if best_cand_leg is not None:
            found_leg = best_cand_leg
            break
            
    if found_leg is None:
        # If no immediate forward candidate found, pick any remaining candidate with broader search
        for _, _, cand in sorted([(abs(inc_deg[c] - inc_deg[curr]), 0, c) for c in unvisited]):
            dep_grid = np.linspace(t_curr, t_curr + 4.0, 41)
            tof_grid = np.linspace(0.2, 5.0, 49)
            best_cand_leg = None
            for dep in dep_grid:
                for tof in tof_grid:
                    dv = eval_lambert(curr, cand, dep, tof)
                    if dv <= 100.0:
                        arr = dep + tof
                        if best_cand_leg is None or arr < best_cand_leg[0]:
                            best_cand_leg = (arr, dep, tof, dv, cand)
            if best_cand_leg is not None:
                found_leg = best_cand_leg
                break
                
    if found_leg is None:
        print(f"Failed to find leg from {curr} at t={t_curr:.3f}")
        break
        
    arr, dep, tof, dv, next_target = found_leg
    wait = dep - t_curr
    tour.append(next_target)
    deps.append(dep)
    tofs.append(tof)
    dvs.append(dv)
    unvisited.remove(next_target)
    print(f"Hop {len(tour)-1:2d}: {curr:2d} -> {next_target:2d} (inc={inc_deg[next_target]:5.1f}d) | wait={wait*24:4.1f}h, tof={tof*24:5.1f}h ({tof:4.2f}d), arr={arr:6.2f}d, dv={dv:5.1f} m/s | Rem: {len(unvisited)}")
    curr = next_target
    t_curr = arr

print(f"\nCompleted {len(tour)} targets in High shell in {t_curr - 3.5:.2f} days!")
print(f"Average time per high-shell leg: {(t_curr - 3.5)/(len(tour)-1):.3f} days ({(t_curr - 3.5)/(len(tour)-1)*24:.1f} hours)!")
