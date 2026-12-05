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

def build_forward_waves(targets, descending=True, max_band_di=1.2):
    sorted_targets = sorted(targets, key=lambda i: -inc_deg[i] if descending else inc_deg[i])
    bands = []
    current_band = [sorted_targets[0]]
    ref_inc = inc_deg[sorted_targets[0]]
    
    for t in sorted_targets[1:]:
        if abs(inc_deg[t] - ref_inc) <= max_band_di:
            current_band.append(t)
        else:
            bands.append(current_band)
            current_band = [t]
            ref_inc = inc_deg[t]
    if current_band:
        bands.append(current_band)
        
    print(f"Partitioned {len(targets)} targets into {len(bands)} bands (max delta_i in band <= {max_band_di} deg)")
    
    tour = []
    current_u = 0.0
    
    for band in bands:
        # Sort this band by forward angular distance from current_u
        band_sorted = sorted(band, key=lambda i: (u0_deg[i] - current_u) % 360.0)
        
        # Verify transition
        if tour:
            trans_di = abs(inc_deg[band_sorted[0]] - inc_deg[tour[-1]])
            if trans_di > 2.0:
                band_sorted = sorted(band, key=lambda i: abs(inc_deg[i] - inc_deg[tour[-1]]))
                
        tour.extend(band_sorted)
        current_u = u0_deg[tour[-1]]
        
    return tour

print("Building waves for Hard:")
h1_tour = build_forward_waves(h_180_90, descending=True, max_band_di=1.0)
h2_tour = build_forward_waves(h_90_0, descending=True, max_band_di=1.0)

# Check max delta_i in high tours
max_di_h1 = max(abs(inc_deg[h1_tour[k+1]] - inc_deg[h1_tour[k]]) for k in range(len(h1_tour)-1))
max_di_h2 = max(abs(inc_deg[h2_tour[k+1]] - inc_deg[h2_tour[k]]) for k in range(len(h2_tour)-1))
print(f"Max delta_inc in H1: {max_di_h1:.2f} deg, in H2: {max_di_h2:.2f} deg")

# Low clusters: sort monotonically by u
l180_tour = sorted(l180, key=lambda i: u0_deg[i])
l90_tour = sorted(l90, key=lambda i: u0_deg[i])
l0_tour = sorted(l0, key=lambda i: u0_deg[i])

# Full sequence
wave_seq_hard = l180_tour + h1_tour + l90_tour + h2_tour + l0_tour
print(f"Full wave sequence Hard: {len(wave_seq_hard)} targets (unique: {len(set(wave_seq_hard))})")

# Check all intra-shell delta_inc
max_di_all = 0.0
for k in range(len(wave_seq_hard)-1):
    u, v = wave_seq_hard[k], wave_seq_hard[k+1]
    if abs(a_km[u] - a_km[v]) > 5000: continue
    di = abs(inc_deg[v] - inc_deg[u])
    if di > max_di_all: max_di_all = di
print(f"Full Hard Max Intra-Shell delta_inc: {max_di_all:.2f} deg (Must be <= 2.5 deg)")

# Count backward jumps
bwd = sum(1 for k in range(len(wave_seq_hard)-1) if abs(a_km[wave_seq_hard[k]] - a_km[wave_seq_hard[k+1]]) <= 5000 and (u0_deg[wave_seq_hard[k+1]] - u0_deg[wave_seq_hard[k]]) % 360 > 180)
print(f"Total backward jumps in Hard: {bwd}/1046 (was 760+ in hard_best.json!)")

# Save permutation
cand_file = project_root / "permutations" / "hard_wave_clean.json"
cand_file.write_text(json.dumps({"sequence": wave_seq_hard}, indent=2))
print(f"Saved to {cand_file}!")
