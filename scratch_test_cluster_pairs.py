import numpy as np

orbits = np.array([l.split() for l in open('problems/easy.kttsp') if l.strip() and not l.startswith(('c', 'p'))], dtype=float)
inc = np.degrees(orbits[:, 2])
u0 = np.degrees(orbits[:, 4] + orbits[:, 5]) % 360.0
v_circ = 571.8

# Check plane change cost for any pair (u, v) in High shell
def plane_dv(u, v):
    di = abs(inc[u] - inc[v])
    return 2 * v_circ * np.sin(np.radians(di) / 2.0)

# High shell targets in Easy near 180 deg
targets = [10, 12, 46, 41, 2, 25, 22, 13]
print("Targets in [156 deg, 181 deg]:")
for t in targets:
    print(f"Target {t:2d}: inc={inc[t]:5.1f} deg, u={u0[t]:5.1f} deg")

print("\nPlane change dV between pairs:")
for i in range(len(targets)):
    for j in range(i+1, len(targets)):
        u, v = targets[i], targets[j]
        dv = plane_dv(u, v)
        du = (u0[v] - u0[u]) % 360.0
        if dv <= 95.0:
            print(f"  {u:2d} -> {v:2d}: dV_plane = {dv:4.1f} m/s, forward du = {du:5.1f} deg (di = {abs(inc[u]-inc[v]):4.1f} deg)")
