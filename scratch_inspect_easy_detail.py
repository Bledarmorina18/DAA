import numpy as np

lines = [l.split() for l in open('problems/easy.kttsp') if l.strip() and not l.startswith(('c', 'p'))]
data = np.array(lines, dtype=float)
a_km = data[:, 0] / 1e3
inc_deg = np.degrees(data[:, 2])
u_deg = np.degrees(data[:, 4] + data[:, 5]) % 360.0

print("EASY TARGETS:")
l0 = [i for i in range(49) if a_km[i] < 8 and abs(inc_deg[i]) < 15]
l90 = [i for i in range(49) if a_km[i] < 8 and abs(inc_deg[i]-90) < 15]
l180 = [i for i in range(49) if a_km[i] < 8 and abs(inc_deg[i]-180) < 15]
high = [i for i in range(49) if a_km[i] > 8]

print(f"L180 (inc ~ 180): {[(i, f'u={u_deg[i]:.1f}') for i in l180]}")
print(f"L90  (inc ~  90): {[(i, f'u={u_deg[i]:.1f}') for i in l90]}")
print(f"L0   (inc ~   0): {[(i, f'u={u_deg[i]:.1f}') for i in l0]}")

h_180_90 = sorted([i for i in high if inc_deg[i] >= 89.0], key=lambda i: -inc_deg[i])
h_90_0 = sorted([i for i in high if inc_deg[i] < 89.0], key=lambda i: -inc_deg[i])

print(f"\nHigh [180 -> 90] ({len(h_180_90)} targets):")
for t in h_180_90:
    print(f"  Target {t:2d}: inc = {inc_deg[t]:5.1f} deg, u = {u_deg[t]:5.1f} deg")

print(f"\nHigh [90 -> 0] ({len(h_90_0)} targets):")
for t in h_90_0:
    print(f"  Target {t:2d}: inc = {inc_deg[t]:5.1f} deg, u = {u_deg[t]:5.1f} deg")
