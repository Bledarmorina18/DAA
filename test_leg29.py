import json
import math
import sys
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

# Let's inspect leg 29: from 30 to 19
# In easy_reverse_4exc_optimized, arrival at 30 was at t = 81.443d
# Departure from 30 was at t = 81.621d, tof = 6.345d, arrival at 19 was 87.966d!
# Can we transfer from 30 to 19 much faster? Or from 30 to another target?
# What are the orbital elements of 30 and 19?
lines = open(project_root / "problems" / "easy.kttsp").readlines()
data = [list(map(float, l.split())) for l in lines if l.strip() and not l.startswith(('c', 'p'))]
orbits = np.array(data)

print(f"Target 30: inc = {np.degrees(orbits[30][2]):.2f} deg, a = {orbits[30][0]/1e3:.1f} km, u = {np.degrees(orbits[30][4]+orbits[30][5])%360:.2f} deg")
print(f"Target 19: inc = {np.degrees(orbits[19][2]):.2f} deg, a = {orbits[19][0]/1e3:.1f} km, u = {np.degrees(orbits[19][4]+orbits[19][5])%360:.2f} deg")

# Scan departures starting from t = 81.443 over 5 days, TOF from 0.2 to 5.0 days
t_ready = 81.443
feasible_transfers = []

for wait in np.linspace(0.0, 5.0, 51):
    dep = t_ready + wait
    for tof in np.linspace(0.2, 5.0, 97):
        try:
            dv = float(prob.compute_transfer(30, 19, dep, tof))
            if dv <= 100.0:
                feasible_transfers.append((dep + tof, wait, tof, dv))
        except Exception:
            pass

feasible_transfers.sort()
print(f"\nFeasible transfers for 30 -> 19:")
for arr, wait, tof, dv in feasible_transfers[:10]:
    print(f"  Arrival: {arr:.3f}d | Wait: {wait:.3f}d ({wait*24:.1f}h) | TOF: {tof:.3f}d ({tof*24:.1f}h) | Total: {wait+tof:.3f}d | dV: {dv:.2f} m/s")
