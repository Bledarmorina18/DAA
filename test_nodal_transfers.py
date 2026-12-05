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
            if l.strip().startswith("p "): f.write("p kttsp 0.0 0.001 200.0 100.0\n")
            else: f.write(l)
    prob = TomatoProblem(str(t_path), max_revs=20)
    t_path.unlink()
    return prob

prob = load_problem(project_root / "problems" / "easy.kttsp")
orbits = np.array([list(map(float, l.split())) for l in open(project_root / "problems" / "easy.kttsp") if l.strip() and not l.startswith(('c', 'p'))])

# Test 24 -> 6 (which previously took 6.6 days!)
# Target 24 has a ~ 14978.7 km, inc = 36.46 deg.
# Target 6 has a ~ 14976.6 km, inc = 30.48 deg.
# Orbital period T = 1.908 days. Half-period = 0.954 days.
# When does target 24 cross its nodes (u = 0 or u = 180)?

u0_24 = np.degrees(orbits[24, 4] + orbits[24, 5]) % 360.0
n_deg_day = np.degrees(np.sqrt(4.9048695e12 / orbits[24, 0]**3) * 86400.0)

print(f"Target 24: u0 = {u0_24:.2f} deg, n = {n_deg_day:.2f} deg/day")

# Let's find node crossing times starting from t = 0
node_crossings = []
for k in range(20):
    # u(t) = (u0 + n*t) = k*180
    t_node = (k * 180.0 - u0_24) / n_deg_day
    while t_node < 0: t_node += 180.0 / n_deg_day
    node_crossings.append(t_node)

node_crossings.sort()
print(f"First 5 nodal crossing times for Target 24: {[round(t, 3) for t in node_crossings[:5]]}")

# Now test transfers from 24 -> 6 around these nodal crossing times with TOF near 0.954 days!
print("\nTesting nodal transfers 24 -> 6 (TOF ~ 0.954 days):")
found = []
for t_node in node_crossings[:5]:
    for dep in np.linspace(t_node - 0.1, t_node + 0.1, 21):
        for tof in np.linspace(0.85, 1.15, 31):
            try:
                dv = float(prob.compute_transfer(24, 6, dep, tof))
                if dv <= 100.0:
                    found.append((tof, dep, dv))
            except: pass

found.sort()
if found:
    for tof, dep, dv in found[:5]:
        print(f"  Dep: {dep:.3f}d | TOF: {tof:.3f}d ({tof*24:.1f}h) | dV: {dv:.2f} m/s!")
else:
    print("  No transfer with TOF ~ 0.95d, testing TOF ~ 1.91d (1 full rev):")
    for t_node in node_crossings[:5]:
        for dep in np.linspace(t_node - 0.1, t_node + 0.1, 21):
            for tof in np.linspace(1.75, 2.15, 31):
                try:
                    dv = float(prob.compute_transfer(24, 6, dep, tof))
                    if dv <= 100.0:
                        found.append((tof, dep, dv))
                except: pass
    found.sort()
    for tof, dep, dv in found[:5]:
        print(f"  Dep: {dep:.3f}d | TOF: {tof:.3f}d ({tof*24:.1f}h) | dV: {dv:.2f} m/s!")
