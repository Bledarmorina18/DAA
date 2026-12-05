import tempfile
import numpy as np
from pathlib import Path
from src.official_utils import TomatoProblem

easy_path = Path("problems/easy.kttsp")
header_lines = open(easy_path).readlines()
with tempfile.NamedTemporaryFile("w", suffix=".kttsp", delete=False) as f:
    temp_path = Path(f.name)
    for l in header_lines:
        if l.strip().startswith("p "):
            f.write("p kttsp 0.0 0.001 200.0 100.0\n")
        else:
            f.write(l)
prob = TomatoProblem(str(temp_path), max_revs=20)
temp_path.unlink()

# Test leg 10: 13 -> 20, t_ready = 22.25
u, v = 13, 20
t_ready = 22.25

print("Searching for ALL (wait, tof) pairs with dv <= 100 m/s for 13 -> 20:")
solutions = []
for wait in np.linspace(0.0, 5.0, 101):
    dep = t_ready + wait
    for tof in np.linspace(0.1, 5.0, 101):
        dv = float(prob.compute_transfer(u, v, dep, tof))
        if dv <= 100.0:
            solutions.append((dep + tof, wait, tof, dv))

solutions.sort(key=lambda x: x[0])
print(f"Total feasible solutions found: {len(solutions)}")
print("Top 10 earliest arrival times:")
print("Arr (d) | Wait (d) | TOF (d) | dV (m/s)")
print("-" * 45)
for s in solutions[:10]:
    print(f"{s[0]:7.3f} | {s[1]:8.3f} | {s[2]:7.3f} | {s[3]:6.2f}")
