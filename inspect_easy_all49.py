import numpy as np, math, tempfile
from pathlib import Path
from src.official_utils import TomatoProblem

# Wait: what is the ALL-PAIRS minimum (wait + tof) or minimum tof across ANY departure time in [0, 120]?
# Let's check for Easy (49 nodes) if there is ANY pair (u, v) with di > 7 deg that has dv <= 100 m/s!
# Wait: earlier we computed ideal_dv = 2*v*sin(di/2) for a=15000.
# What if you use an eccentric transfer or bi-elliptic-like or wait... Lambert is ONLY 2-impulse!
# Wait: COULD an exception transfer go L180 -> H(ladder middle) -> ... NO, you'd have to go back and forth!
# Wait: what IS the lower bound on Easy with 100 m/s and 5 exceptions <= 600 m/s?
lines = [l for l in open('problems/easy.kttsp') if l.strip() and not l.startswith(('c', 'p'))]
orbits = np.array([list(map(float, l.split())) for l in lines])
a = orbits[:,0]/1e3
inc = np.degrees(orbits[:,2])
raan = np.degrees(orbits[:,3])
argp = np.degrees(orbits[:,4])
nu = np.degrees(orbits[:,5])
print("RAAN min/max:", raan.min(), raan.max())
print("All 49 Easy orbits:")
for i in range(49):
    print(f"  {i:2d}: a={a[i]:7.1f} e={orbits[i,1]:.5f} i={inc[i]:6.2f} raan={raan[i]:.3f} w={argp[i]:6.1f} nu={nu[i]:6.1f}")
