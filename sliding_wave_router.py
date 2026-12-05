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

def sliding_window_route(targets, start_node=None, max_di=4.0):
    unvisited = set(targets)
    if start_node is None:
        # Start at highest inclination
        curr = max(unvisited, key=lambda i: inc_deg[i])
    else:
        curr = start_node
    unvisited.remove(curr)
    tour = [curr]
    
    while unvisited:
        curr_inc = inc_deg[curr]
        curr_u = u0_deg[curr]
        
        # Find candidates within max_di
        # We want descending inclination: inc_deg[v] <= curr_inc + 0.5
        cands = [v for v in unvisited if curr_inc - max_di <= inc_deg[v] <= curr_inc + 0.8]
        if not cands:
            # Expand window slightly if needed
            cands = [v for v in unvisited if inc_deg[v] <= curr_inc + 0.8]
            if not cands:
                cands = list(unvisited)
            # Pick candidate with closest inclination
            cands = sorted(cands, key=lambda v: abs(inc_deg[v] - curr_inc))[:5]
            
        # Among candidates, score by forward phase distance
        # We want delta_u in [0, 360) to be small (forward hop)
        # Also penalize large delta_i
        def score(v):
            du = (u0_deg[v] - curr_u) % 360.0
            di = abs(inc_deg[v] - curr_inc)
            # If du is small (< 120 deg), it can be reached in the same revolution!
            # If du > 180, it's backward, so it requires an extra revolution (360 deg penalty)
            phase_cost = du if du <= 150.0 else du + 360.0
            return phase_cost + 50.0 * di
            
        best_cand = min(cands, key=score)
        tour.append(best_cand)
        unvisited.remove(best_cand)
        curr = best_cand
        
    return tour

print("Testing sliding window route on H_180_90:")
tour1 = sliding_window_route(h_180_90, max_di=3.8)
max_di1 = max(abs(inc_deg[tour1[k+1]] - inc_deg[tour1[k]]) for k in range(len(tour1)-1))
bwd1 = sum(1 for k in range(len(tour1)-1) if (u0_deg[tour1[k+1]] - u0_deg[tour1[k]]) % 360 > 180)
print(f"  Tour 1: len={len(tour1)}, max_di={max_di1:.2f} deg, backward jumps={bwd1}/{len(tour1)-1}")

print("\nTesting sliding window route on H_90_0:")
tour2 = sliding_window_route(h_90_0, max_di=3.8)
max_di2 = max(abs(inc_deg[tour2[k+1]] - inc_deg[tour2[k]]) for k in range(len(tour2)-1))
bwd2 = sum(1 for k in range(len(tour2)-1) if (u0_deg[tour2[k+1]] - u0_deg[tour2[k]]) % 360 > 180)
print(f"  Tour 2: len={len(tour2)}, max_di={max_di2:.2f} deg, backward jumps={bwd2}/{len(tour2)-1}")

# Low clusters
l180_s = sorted(l180, key=lambda i: u0_deg[i])
l90_s = sorted(l90, key=lambda i: u0_deg[i])
l0_s = sorted(l0, key=lambda i: u0_deg[i])

full_seq = l180_s + tour1 + l90_s + tour2 + l0_s
print(f"\nFull Sequence len={len(full_seq)}, unique={len(set(full_seq))}")

# Check total backward jumps and max delta_inc
total_bwd = 0
total_max_di = 0.0
for k in range(len(full_seq)-1):
    u, v = full_seq[k], full_seq[k+1]
    if abs(a_km[u] - a_km[v]) > 5000: continue
    di = abs(inc_deg[v] - inc_deg[u])
    if di > total_max_di: total_max_di = di
    du = (u0_deg[v] - u0_deg[u]) % 360.0
    if du > 180: total_bwd += 1

print(f"Full Sequence: max intra-shell delta_inc = {total_max_di:.2f} deg, backward jumps = {total_bwd}/{len(full_seq)-5}")

# Save permutation
out_p = project_root / "permutations" / "medium_sliding_wave.json"
out_p.write_text(json.dumps({"sequence": full_seq}, indent=2))
print(f"Saved to {out_p}!")
