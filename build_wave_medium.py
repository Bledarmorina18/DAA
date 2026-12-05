import json
import math
import sys
import time
from pathlib import Path
import numpy as np

project_root = Path(r"C:\Users\Bledar\Projects\keplerian-tomato-tsp")
medium_path = project_root / "problems" / "medium.kttsp"

lines = [l.split() for l in open(medium_path) if l.strip() and not l.startswith(('c', 'p'))]
orbits = np.array(lines, dtype=float)

a_km = orbits[:, 0] / 1e3
inc_deg = np.degrees(orbits[:, 2])
u0_deg = np.degrees(orbits[:, 4] + orbits[:, 5]) % 360.0

l0 = [i for i in range(181) if a_km[i] < 6000 and abs(inc_deg[i]) < 15]
l90 = [i for i in range(181) if a_km[i] < 6000 and abs(inc_deg[i]-90) < 15]
l180 = [i for i in range(181) if a_km[i] < 6000 and abs(inc_deg[i]-180) < 15]
high = [i for i in range(181) if a_km[i] >= 6000]

h_180_90 = [i for i in high if inc_deg[i] >= 89.0]
h_90_0 = [i for i in high if inc_deg[i] < 89.0]

def build_forward_waves(targets, descending=True, max_band_di=3.2):
    # Sort by inclination primary
    sorted_targets = sorted(targets, key=lambda i: -inc_deg[i] if descending else inc_deg[i])
    
    # Split into bands where max inclination difference within each band <= max_band_di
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
    
    # In each band, sort targets by true longitude u so that the spacecraft sweeps forward!
    # To connect smoothly between bands:
    # Band k ends at target E_k with longitude u(E_k).
    # Band k+1 should start at target S_{k+1} whose longitude is >= u(E_k) (or closest forward)!
    tour = []
    current_u = 0.0
    
    for b_idx, band in enumerate(bands):
        # Sort this band by forward angular distance from current_u
        band_sorted = sorted(band, key=lambda i: (u0_deg[i] - current_u) % 360.0)
        
        # Verify max delta_i between consecutive nodes in this band
        # If any step has delta_i > 4.5, sort by a combination of inc and u
        band_max_di = max([abs(inc_deg[band_sorted[k+1]] - inc_deg[band_sorted[k]]) for k in range(len(band_sorted)-1)] or [0.0])
        
        # Check transition from previous band
        if tour:
            trans_di = abs(inc_deg[band_sorted[0]] - inc_deg[tour[-1]])
            if trans_di > 4.5:
                # Pick starting node of band with closest inclination to tour[-1]
                band_sorted = sorted(band, key=lambda i: abs(inc_deg[i] - inc_deg[tour[-1]]))
                
        tour.extend(band_sorted)
        current_u = u0_deg[tour[-1]]
        
    return tour

print("Building waves for Medium:")
h1_tour = build_forward_waves(h_180_90, descending=True, max_band_di=2.5)
h2_tour = build_forward_waves(h_90_0, descending=True, max_band_di=2.5)

# Verify max delta_i along high tours
max_di_h1 = max(abs(inc_deg[h1_tour[k+1]] - inc_deg[h1_tour[k]]) for k in range(len(h1_tour)-1))
max_di_h2 = max(abs(inc_deg[h2_tour[k+1]] - inc_deg[h2_tour[k]]) for k in range(len(h2_tour)-1))
print(f"Max delta_inc in H1: {max_di_h1:.2f} deg, in H2: {max_di_h2:.2f} deg")

# Low clusters: sort monotonically by u
l180_tour = sorted(l180, key=lambda i: u0_deg[i])
l90_tour = sorted(l90, key=lambda i: u0_deg[i])
l0_tour = sorted(l0, key=lambda i: u0_deg[i])

# Full sequence
wave_seq = l180_tour + h1_tour + l90_tour + h2_tour + l0_tour
print(f"Full wave sequence: {len(wave_seq)} targets (unique: {len(set(wave_seq))})")

# Check all intra-shell delta_inc
max_di_all = 0.0
for k in range(len(wave_seq)-1):
    u, v = wave_seq[k], wave_seq[k+1]
    if abs(a_km[u] - a_km[v]) > 5000: continue
    di = abs(inc_deg[v] - inc_deg[u])
    if di > max_di_all: max_di_all = di
print(f"Full Sequence Max Intra-Shell delta_inc: {max_di_all:.2f} deg (Must be <= 4.5 deg)")

# Count backward jumps
bwd = sum(1 for k in range(len(wave_seq)-1) if abs(a_km[wave_seq[k]] - a_km[wave_seq[k+1]]) <= 5000 and (u0_deg[wave_seq[k+1]] - u0_deg[wave_seq[k]]) % 360 > 180)
print(f"Total backward jumps: {bwd}/176 (was 126 in medium_best.json!)")

# Save candidate sequence
cand_file = project_root / "permutations" / "medium_wave_clean.json"
cand_file.write_text(json.dumps({"sequence": wave_seq}, indent=2))
print(f"Saved to {cand_file}!")
