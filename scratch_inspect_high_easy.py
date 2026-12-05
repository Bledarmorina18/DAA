import numpy as np

lines = [l.split() for l in open('problems/easy.kttsp') if l.strip() and not l.startswith(('c', 'p'))]
data = np.array(lines, dtype=float)
a_km = data[:, 0] / 1e3
inc_deg = np.degrees(data[:, 2])
u_deg = np.degrees(data[:, 4] + data[:, 5]) % 360.0

high = [i for i in range(49) if a_km[i] > 6000.0]
h_180_90 = sorted([i for i in high if inc_deg[i] >= 89.0], key=lambda i: -inc_deg[i])
h_90_0 = sorted([i for i in high if inc_deg[i] < 89.0], key=lambda i: -inc_deg[i])

print(f"H_180_90 ({len(h_180_90)} targets):")
for t in h_180_90:
    print(f"  Target {t:2d}: inc = {inc_deg[t]:5.1f} deg, u = {u_deg[t]:5.1f} deg")

print(f"\nH_90_0 ({len(h_90_0)} targets):")
for t in h_90_0:
    print(f"  Target {t:2d}: inc = {inc_deg[t]:5.1f} deg, u = {u_deg[t]:5.1f} deg")
