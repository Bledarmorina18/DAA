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

mu = 4.9048695e12
a = orbits[:, 0]
a_km = a / 1e3
inc_deg = np.degrees(orbits[:, 2])
n_rad_s = np.sqrt(mu / a**3)
u0_deg = np.degrees(orbits[:, 4] + orbits[:, 5]) % 360.0

def get_u_at_t(targets, t_days):
    return (u0_deg[targets] + np.degrees(n_rad_s[targets] * t_days * 86400.0)) % 360.0

l0 = [i for i in range(181) if a_km[i] < 6000 and abs(inc_deg[i]) < 15]
l90 = [i for i in range(181) if a_km[i] < 6000 and abs(inc_deg[i]-90) < 15]
l180 = [i for i in range(181) if a_km[i] < 6000 and abs(inc_deg[i]-180) < 15]

h_180_90 = [i for i in range(181) if a_km[i] >= 6000 and inc_deg[i] >= 89.0]
h_90_0 = [i for i in range(181) if a_km[i] >= 6000 and inc_deg[i] < 89.0]

print("Epoch-Adapted Wave Sorter for Medium:")
# Low shell L180: takes ~2.8 days
l180_sorted = sorted(l180, key=lambda i: u0_deg[i])

# High bridge 1: H[180->90] starts at t=3.3 days, finishes at t ~ 100 days
# 70 targets in ~25 bands of 3.5 deg
def sort_epoch_adapted_high(targets, t_start, t_end, descending=True, band_di=3.0):
    sorted_targets = sorted(targets, key=lambda i: -inc_deg[i] if descending else inc_deg[i])
    bands = []
    current_band = [sorted_targets[0]]
    ref_inc = inc_deg[sorted_targets[0]]
    for t in sorted_targets[1:]:
        if abs(inc_deg[t] - ref_inc) <= band_di:
            current_band.append(t)
        else:
            bands.append(current_band)
            current_band = [t]
            ref_inc = inc_deg[t]
    if current_band:
        bands.append(current_band)
        
    print(f"Partitioned {len(targets)} targets into {len(bands)} bands")
    tour = []
    current_u = 0.0
    
    n_bands = len(bands)
    for b_idx, band in enumerate(bands):
        # Estimated epoch for this band
        t_band = t_start + (b_idx / max(1, n_bands - 1)) * (t_end - t_start)
        # Compute real-time u for targets in band at t_band
        u_band = get_u_at_t(band, t_band)
        band_sorted = sorted(band, key=lambda i: (get_u_at_t([i], t_band)[0] - current_u) % 360.0)
        
        # Verify transition delta_inc
        if tour:
            trans_di = abs(inc_deg[band_sorted[0]] - inc_deg[tour[-1]])
            if trans_di > 3.8:
                band_sorted = sorted(band, key=lambda i: abs(inc_deg[i] - inc_deg[tour[-1]]))
                
        tour.extend(band_sorted)
        # update current_u at end of band
        current_u = get_u_at_t([tour[-1]], t_band)[0]
        
    return tour

h1_tour = sort_epoch_adapted_high(h_180_90, t_start=3.3, t_end=110.0, descending=True, band_di=2.8)
h2_tour = sort_epoch_adapted_high(h_90_0, t_start=115.0, t_end=220.0, descending=True, band_di=2.8)

# Check max intra-shell delta_inc
max_di_1 = max(abs(inc_deg[h1_tour[k+1]] - inc_deg[h1_tour[k]]) for k in range(len(h1_tour)-1))
max_di_2 = max(abs(inc_deg[h2_tour[k+1]] - inc_deg[h2_tour[k]]) for k in range(len(h2_tour)-1))
print(f"Max delta_inc in H1: {max_di_1:.2f} deg, in H2: {max_di_2:.2f} deg")

l90_sorted = sorted(l90, key=lambda i: get_u_at_t([i], 112.0)[0])
l0_sorted = sorted(l0, key=lambda i: get_u_at_t([i], 222.0)[0])

full_tour = l180_sorted + h1_tour + l90_sorted + h2_tour + l0_sorted
print(f"Full Tour: len={len(full_tour)}, unique={len(set(full_tour))}")

# Check max delta_inc along the entire sequence
max_di_full = max(abs(inc_deg[full_tour[k+1]] - inc_deg[full_tour[k]]) for k in range(len(full_tour)-1) if abs(a_km[full_tour[k]] - a_km[full_tour[k+1]]) <= 5000)
print(f"Full Sequence Max Intra-Shell delta_inc: {max_di_full:.2f} deg (Must be <= 4.5 deg)")

# Save permutation
out_f = project_root / "permutations" / "medium_epoch_wave.json"
out_f.write_text(json.dumps({"sequence": full_tour}, indent=2))
print(f"Saved to {out_f}!")
