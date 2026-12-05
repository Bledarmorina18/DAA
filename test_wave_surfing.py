import json
import math
import sys
from pathlib import Path
import numpy as np

project_root = Path(r"C:\Users\Bledar\Projects\keplerian-tomato-tsp")
sys.path.insert(0, str(project_root))

from src.official_utils import TomatoProblem
import tempfile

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
print("Easy loaded, tomatoes:", prob.n_tomatoes)

# Check target 16 at t=0
r16, v16 = prob.tomatoes[16].eph(0.0)
print(f"Target 16 at t=0: r={np.linalg.norm(r16)/1e3:.1f} km, v={np.linalg.norm(v16):.1f} m/s")

# Let's inspect all 49 targets' orbits
lines = open(project_root / "problems" / "easy.kttsp").readlines()
data = [list(map(float, l.split())) for l in lines if l.strip() and not l.startswith(('c', 'p'))]
orbits = np.array(data)

a = orbits[:, 0]
e = orbits[:, 1]
inc = orbits[:, 2]
raan = orbits[:, 3]
argp = orbits[:, 4]
nu = orbits[:, 5]

u_deg = np.degrees(argp + nu) % 360.0
inc_deg = np.degrees(inc)

print("\nTargets around Low shell (a ~ 3745 km):")
for i in range(49):
    if a[i] < 8000e3:
        print(f"  Target {i:2d}: a={a[i]/1e3:.1f} km, inc={inc_deg[i]:6.2f} deg, u={u_deg[i]:6.2f} deg")

print("\nTargets in High shell (a ~ 15000 km) sorted by inclination:")
high_targets = [i for i in range(49) if a[i] > 8000e3]
high_sorted_by_inc = sorted(high_targets, key=lambda i: inc_deg[i])
for i in high_sorted_by_inc[:10]:
    print(f"  Target {i:2d}: inc={inc_deg[i]:6.2f} deg, u={u_deg[i]:6.2f} deg")
