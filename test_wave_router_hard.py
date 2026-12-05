import json
import math
import sys
import time
from pathlib import Path
import numpy as np

project_root = Path(r"C:\Users\Bledar\Projects\keplerian-tomato-tsp")
hard_path = project_root / "problems" / "hard.kttsp"

lines = [l.split() for l in open(hard_path) if l.strip() and not l.startswith(('c', 'p'))]
orbits = np.array(lines, dtype=float)

a_km = orbits[:, 0] / 1e3
inc_deg = np.degrees(orbits[:, 2])
u0_deg = np.degrees(orbits[:, 4] + orbits[:, 5]) % 360.0

l0 = [i for i in range(1051) if a_km[i] < 6000 and abs(inc_deg[i]) < 15]
l90 = [i for i in range(1051) if a_km[i] < 6000 and abs(inc_deg[i]-90) < 15]
l180 = [i for i in range(1051) if a_km[i] < 6000 and abs(inc_deg[i]-180) < 15]
high = [i for i in range(1051) if a_km[i] >= 6000]

h_180_90 = [i for i in high if inc_deg[i] >= 89.0]
h_90_0 = [i for i in high if inc_deg[i] < 89.0]

print(f"Loaded Hard: L0={len(l0)}, L90={len(l90)}, L180={len(l180)}, H[180-90]={len(h_180_90)}, H[90-0]={len(h_90_0)}")

# Check original hard_best.json jumps
best_data = json.load(open(project_root / "results" / "hard_best.json"))
orig_seq = best_data["sequence"]

orig_fwd, orig_bwd = 0, 0
for k in range(len(orig_seq)-1):
    u, v = orig_seq[k], orig_seq[k+1]
    if abs(a_km[u] - a_km[v]) > 5000: continue
    du = (u0_deg[v] - u0_deg[u]) % 360.0
    if du > 180.0: orig_bwd += 1
    else: orig_fwd += 1
print(f"Original hard_best.json: forward hops = {orig_fwd}, backward jumps (>180 deg) = {orig_bwd}")

# Wave sorting for High shell:
def wave_sort_high(targets, descending=True, band_deg=2.0):
    t_inc = sorted(targets, key=lambda i: -inc_deg[i] if descending else inc_deg[i])
    bands = []
    band = [t_inc[0]]
    ref_inc = inc_deg[t_inc[0]]
    for t in t_inc[1:]:
        if abs(inc_deg[t] - ref_inc) <= band_deg:
            band.append(t)
        else:
            bands.append(band)
            band = [t]
            ref_inc = inc_deg[t]
    if band: bands.append(band)
    
    result = []
    cur_u = 0.0
    for b in bands:
        b_sorted = sorted(b, key=lambda i: (u0_deg[i] - cur_u) % 360.0)
        result.extend(b_sorted)
        cur_u = u0_deg[b_sorted[-1]]
    return result

l180_sorted = sorted(l180, key=lambda i: u0_deg[i])
l90_sorted = sorted(l90, key=lambda i: u0_deg[i])
l0_sorted = sorted(l0, key=lambda i: u0_deg[i])

h1_wave = wave_sort_high(h_180_90, descending=True, band_deg=2.0)
h2_wave = wave_sort_high(h_90_0, descending=True, band_deg=2.0)

cand_seq = l180_sorted + h1_wave + l90_sorted + h2_wave + l0_sorted
print(f"Wave Cand sequence length: {len(cand_seq)} (unique: {len(set(cand_seq))})")

cand_fwd, cand_bwd = 0, 0
max_di = 0.0
for k in range(len(cand_seq)-1):
    u, v = cand_seq[k], cand_seq[k+1]
    if abs(a_km[u] - a_km[v]) > 5000: continue
    di = abs(inc_deg[v] - inc_deg[u])
    if di > max_di: max_di = di
    du = (u0_deg[v] - u0_deg[u]) % 360.0
    if du > 180.0: cand_bwd += 1
    else: cand_fwd += 1

print(f"Wave Cand: forward hops = {cand_fwd}, backward jumps = {cand_bwd}, max delta_inc = {max_di:.2f} deg")
print(f"Backward jumps on Hard cut from {orig_bwd} down to {cand_bwd}!")

# Save permutation for hard
out_perm = project_root / "permutations" / "hard_wave_surfing.json"
out_perm.write_text(json.dumps({"sequence": cand_seq}, indent=2))
print(f"Saved candidate permutation to {out_perm}!")
