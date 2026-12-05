import json
import numpy as np
import tempfile
from pathlib import Path
from src.official_utils import TomatoProblem

project_root = Path(r"C:\Users\Bledar\Projects\keplerian-tomato-tsp")
header_lines = open(project_root / "problems" / "easy.kttsp").readlines()
with tempfile.NamedTemporaryFile("w", suffix=".kttsp", delete=False) as f:
    temp_path = Path(f.name)
    for l in header_lines:
        if l.strip().startswith("p "):
            f.write("p kttsp 0.0 0.001 200.0 100.0\n")
        else:
            f.write(l)
problem = TomatoProblem(str(temp_path), max_revs=20)
temp_path.unlink()

# Inspect tomatoes 21 and 26
t21 = problem.tomato_orbital_parameters[21]
t26 = problem.tomato_orbital_parameters[26]
print("Tomato 21:", t21)
print("Tomato 26:", t26)

# Test TOFs from 0.1 to 10.0 at dep = 14.901
print("\nScanning TOF for 21->26 at dep=14.901:")
for tof in np.linspace(0.1, 10.0, 100):
    dv = problem.compute_transfer(21, 26, 14.901, tof)
    if dv < 200.0:
        print(f"tof={tof:.3f}, dv={dv:.2f}")
