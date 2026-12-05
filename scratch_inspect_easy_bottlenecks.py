import json
import numpy as np

orbits = np.array([l.split() for l in open('problems/easy.kttsp') if l.strip() and not l.startswith(('c', 'p'))], dtype=float)
a_km = orbits[:, 0] / 1e3
inc = np.degrees(orbits[:, 2])
u0 = np.degrees(orbits[:, 4] + orbits[:, 5]) % 360.0

chrom = json.load(open('results/easy_5exc_bottleneck_relieved.json'))
n = 49
deps = np.array(chrom[:n-1])
tofs = np.array(chrom[n-1:2*(n-1)])
seq = [int(x) for x in chrom[2*(n-1):]]

print("EASY 5EXC BOTTLENECK RELIEVED LEGS:")
for k in range(len(deps)):
    u, v = seq[k], seq[k+1]
    wait = deps[k] - (0.0 if k == 0 else deps[k-1] + tofs[k-1])
    tot = wait + tofs[k]
    di = inc[v] - inc[u]
    du = (u0[v] - u0[u]) % 360.0
    if tot > 3.0:
        print(f"Leg {k:2d}: {u:2d} (i={inc[u]:5.1f}, u={u0[u]:5.1f}) -> {v:2d} (i={inc[v]:5.1f}, u={u0[v]:5.1f}) | Total={tot:5.2f}d (Wait={wait:4.2f}d, TOF={tofs[k]:4.2f}d) | di={di:5.1f}, du={du:5.1f}")
