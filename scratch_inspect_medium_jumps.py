import json
import numpy as np

medium_path = 'problems/medium.kttsp'
lines = [l.split() for l in open(medium_path) if l.strip() and not l.startswith(('c', 'p'))]
orbits = np.array(lines, dtype=float)
a_km = orbits[:, 0] / 1e3
inc_deg = np.degrees(orbits[:, 2])
u0_deg = np.degrees(orbits[:, 4] + orbits[:, 5]) % 360.0

perm_data = json.load(open('permutations/medium_reverse_4exc.json'))
seq = perm_data['sequence']

high_idx = [i for i in range(len(orbits)) if a_km[i] >= 6000]
print(f"Total targets: {len(seq)}, High count: {len(high_idx)}")

# Check delta_u and delta_i along the sequence
backward_jumps = 0
forward_hops = 0
crossings = 0

for k in range(len(seq)-1):
    u, v = seq[k], seq[k+1]
    if abs(a_km[u] - a_km[v]) > 5000:
        crossings += 1
        continue
    di = inc_deg[v] - inc_deg[u]
    du = (u0_deg[v] - u0_deg[u]) % 360.0
    if du > 180.0:
        backward_jumps += 1
    else:
        forward_hops += 1

print(f"Intra-shell legs: forward hops = {forward_hops}, backward jumps (>180 deg) = {backward_jumps}")
