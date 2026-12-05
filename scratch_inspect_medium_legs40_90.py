import json
import numpy as np

data = json.load(open('results/medium_best.json'))
seq = data['sequence']
deps = data['departures']
tofs = data['tofs']
orbits = np.array([list(map(float, l.split())) for l in open('problems/medium.kttsp') if l.strip() and not l.startswith(('c', 'p'))])
inc = np.degrees(orbits[:, 2])

print("Leg | u -> v | inc_u -> inc_v | d_inc | dep (d) | tof (h) | arr (d)")
print("-" * 75)
for k in range(40, 90, 2):
    u, v = seq[k], seq[k+1]
    tof_h = tofs[k] * 24.0
    print(f"{k:2d}  | {u:3d} -> {v:3d} | {inc[u]:5.1f}° -> {inc[v]:5.1f}° | {abs(inc[u]-inc[v]):4.1f}° | {deps[k]:6.2f} | {tof_h:5.1f}h | {deps[k]+tofs[k]:6.2f}")
