import json
import math
import sys
from pathlib import Path
import numpy as np

project_root = Path(r"C:\Users\Bledar\Projects\keplerian-tomato-tsp")

lines = open(project_root / "problems" / "easy.kttsp").readlines()
data = [list(map(float, l.split())) for l in lines if l.strip() and not l.startswith(('c', 'p'))]
orbits = np.array(data)

a_km = orbits[:, 0] / 1e3
inc_deg = np.degrees(orbits[:, 2])

chrom = json.load(open(project_root / "results" / "easy_reverse_4exc_optimized.json"))
n = 49
deps = np.array(chrom[:n-1], dtype=float)
tofs = np.array(chrom[n-1:2*(n-1)], dtype=float)
seq = [int(x) for x in chrom[2*(n-1):]]

print(f"{'Leg':3s} | {'From':4s} -> {'To':4s} | {'Shell':9s} | {'d_inc':6s} | {'Wait':6s} | {'TOF':6s} | {'Total':6s} | {'Arr':7s}")
print("-" * 65)

for k in range(n-1):
    u, v = seq[k], seq[k+1]
    wait = deps[0] if k == 0 else deps[k] - (deps[k-1] + tofs[k-1])
    tof = tofs[k]
    tot = wait + tof
    d_inc = abs(inc_deg[u] - inc_deg[v])
    sh = "Cross" if abs(a_km[u] - a_km[v]) > 5000 else ("Low" if a_km[u] < 8000 else "High")
    print(f"{k:3d} | {u:4d} -> {v:4d} | {sh:9s} | {d_inc:5.2f}° | {wait:5.3f}d | {tof:5.3f}d | {tot:5.3f}d | {deps[k]+tof:7.3f}d")
