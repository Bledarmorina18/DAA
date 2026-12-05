import numpy as np

orbits = np.array([list(map(float, l.split())) for l in open('problems/medium.kttsp') if l.strip() and not l.startswith(('c', 'p'))])
a_km = orbits[:, 0] / 1e3
inc = np.degrees(orbits[:, 2])
raan = np.degrees(orbits[:, 3])
omega = np.degrees(orbits[:, 4])
nu = np.degrees(orbits[:, 5])

low = np.where(a_km < 6000)[0]
high = np.where(a_km > 6000)[0]

print(f"Total targets: {len(orbits)}")
print(f"Low shell targets: {len(low)}, High shell targets: {len(high)}")

# Low clusters
l0 = [i for i in low if abs(inc[i]) < 10]
l90 = [i for i in low if abs(inc[i] - 90) < 10]
l180 = [i for i in low if abs(inc[i] - 180) < 10]
print(f"Low shell: L0={len(l0)}, L90={len(l90)}, L180={len(l180)}")

# High clusters / ladder
h0 = [i for i in high if abs(inc[i]) < 5]
h90 = [i for i in high if abs(inc[i] - 90) < 5]
h180 = [i for i in high if abs(inc[i] - 180) < 5]
h_ladder1 = [i for i in high if 5 <= inc[i] <= 85]
h_ladder2 = [i for i in high if 95 <= inc[i] <= 175]

print(f"High shell: H0={len(h0)}, H_ladder1(0->90)={len(h_ladder1)}, H90={len(h90)}, H_ladder2(90->180)={len(h_ladder2)}, H180={len(h180)}")
print(f"Sum High: {len(h0) + len(h_ladder1) + len(h90) + len(h_ladder2) + len(h180)}")
