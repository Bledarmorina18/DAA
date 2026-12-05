import json
import numpy as np

orbits = np.array([l.split() for l in open('problems/hard.kttsp') if l.strip() and not l.startswith(('c', 'p'))], dtype=float)
a_km = orbits[:, 0] / 1e3
inc = np.degrees(orbits[:, 2])
u0 = np.degrees(orbits[:, 4] + orbits[:, 5]) % 360.0

for t in [375, 176]:
    print(f"Target {t}: a={a_km[t]:.1f} km, inc={inc[t]:.2f} deg, u0={u0[t]:.2f} deg")
print(f"Delta inc = {abs(inc[375] - inc[176]):.2f} deg")
