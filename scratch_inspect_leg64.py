import numpy as np

lines = [l.split() for l in open('problems/medium.kttsp') if l.strip() and not l.startswith(('c', 'p'))]
orbits = np.array(lines, dtype=float)

u, v = 167, 176
for t in [u, v]:
    a = orbits[t, 0] / 1e3
    inc = np.degrees(orbits[t, 2])
    raan = np.degrees(orbits[t, 3])
    argp = np.degrees(orbits[t, 4])
    nu = np.degrees(orbits[t, 5])
    print(f"Target {t}: a={a:.1f} km, inc={inc:.2f} deg, raan={raan:.2f} deg, u={(argp+nu)%360:.2f} deg")
print(f"Delta inc = {abs(np.degrees(orbits[u, 2]) - np.degrees(orbits[v, 2])):.2f} deg")
