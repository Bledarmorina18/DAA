import json
import numpy as np

data = json.load(open('results/medium_best.json'))
seq = data['sequence']
deps = data['departures']
tofs = data['tofs']
orbits = np.array([list(map(float, l.split())) for l in open('problems/medium.kttsp') if l.strip() and not l.startswith(('c', 'p'))])
a_km = orbits[:, 0] / 1e3
inc = np.degrees(orbits[:, 2])
omega = np.degrees(orbits[:, 4])
nu0 = np.degrees(orbits[:, 5])
u0 = (omega + nu0) % 360.0

print("Inspecting first 20 legs of High Bridge 1 (Segment 2) in Medium:")
print("Leg | u -> v | inc_u -> inc_v | d_inc | u0_u -> u0_v | du0 | dep (d) | tof (h) | arr (d)")
print("-" * 85)
for k in range(20, 40):
    u, v = seq[k], seq[k+1]
    du0 = (u0[v] - u0[u]) % 360.0
    tof_h = tofs[k] * 24.0
    print(f"{k:2d}  | {u:3d} -> {v:3d} | {inc[u]:5.1f}° -> {inc[v]:5.1f}° | {abs(inc[u]-inc[v]):4.1f}° | {u0[u]:5.1f}° -> {u0[v]:5.1f}° | {du0:5.1f}° | {deps[k]:6.2f} | {tof_h:5.1f}h | {deps[k]+tofs[k]:6.2f}")
