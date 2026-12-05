import numpy as np
import pykep as pk
import math

mu = 4.9048695e12
easy_lines = [l.split() for l in open('problems/easy.kttsp') if l.strip() and not l.startswith(('c', 'p'))]
orbits = np.array(easy_lines, dtype=float)

u, v = 2, 25
print(f"Target {u}: a={orbits[u,0]/1e3:.1f} km, inc={np.degrees(orbits[u,2]):.1f} deg, u={(np.degrees(orbits[u,4]+orbits[u,5]))%360:.1f} deg")
print(f"Target {v}: a={orbits[v,0]/1e3:.1f} km, inc={np.degrees(orbits[v,2]):.1f} deg, u={(np.degrees(orbits[v,4]+orbits[v,5]))%360:.1f} deg")

# Target 2 and 25 at epoch t0=0
tomato_u = pk.planet.keplerian(pk.epoch(0), list(orbits[u]), mu, 0.0, 0.0, 0.0)
tomato_v = pk.planet.keplerian(pk.epoch(0), list(orbits[v]), mu, 0.0, 0.0, 0.0)

# Scan departure and TOF
print("\nScanning dep in [0, 4] days and TOF in [0.2, 5.0] days for dV <= 100 m/s:")
solutions = []
for dep in np.linspace(0.0, 4.0, 101):
    r_i, v_i = tomato_u.eph(dep)
    for tof in np.linspace(0.2, 5.0, 150):
        arr = dep + tof
        r_j, v_j = tomato_v.eph(arr)
        tof_sec = tof * 86400.0
        best_dv = float('inf')
        for cw in (False, True):
            try:
                lp = pk.lambert_problem(r_i, r_j, tof_sec, mu, cw, 20)
                for v1, v2 in zip(lp.get_v1(), lp.get_v2()):
                    dv = math.sqrt(sum((a-b)**2 for a,b in zip(v1, v_i))) + math.sqrt(sum((a-b)**2 for a,b in zip(v2, v_j)))
                    if dv < best_dv: best_dv = dv
            except: pass
        if best_dv <= 100.0:
            solutions.append((arr, dep, tof, best_dv))

solutions.sort(key=lambda x: x[0])
print(f"Found {len(solutions)} solutions with dV <= 100 m/s!")
print("Top 10 earliest arrival solutions:")
for arr, dep, tof, dv in solutions[:10]:
    print(f"  Arrival = {arr:6.3f}d | dep = {dep:5.2f}d, TOF = {tof:5.2f}d ({tof*24:4.1f}h, {tof/1.908:4.2f} revs) | dV = {dv:5.1f} m/s")
