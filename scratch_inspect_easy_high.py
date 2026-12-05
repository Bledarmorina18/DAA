import json
import numpy as np

data = json.load(open('results/easy_best.json'))
seq = data['sequence']
deps = data['departures']
tofs = data['tofs']
orbits = np.array([list(map(float, l.split())) for l in open('problems/easy.kttsp') if l.strip() and not l.startswith(('c', 'p'))])

print("Leg | u -> v | inc_u -> inc_v | d_inc | dep | tof (d) | tof (rev) | arr")
print("-" * 75)
for k in range(2, 24):
    u, v = seq[k], seq[k+1]
    inc_u = np.degrees(orbits[u, 2])
    inc_v = np.degrees(orbits[v, 2])
    d_inc = abs(inc_u - inc_v)
    dep = deps[k]
    tof = tofs[k]
    revs = tof / 1.91
    arr = dep + tof
    print(f"{k:2d}  | {u:2d} -> {v:2d} | {inc_u:5.1f}° -> {inc_v:5.1f}° | {d_inc:4.1f}° | {dep:6.2f} | {tof:5.2f}d | {revs:4.1f} revs | {arr:6.2f}")
