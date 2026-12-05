import numpy as np

lines = open(r'C:\Users\Bledar\Projects\keplerian-tomato-tsp\problems\easy.kttsp').readlines()
data = [list(map(float, l.split())) for l in lines if l.strip() and not l.startswith(('c', 'p'))]
orbits = np.array(data)

a_km = orbits[:, 0] / 1e3
inc_deg = np.degrees(orbits[:, 2])
u0_deg = np.degrees(orbits[:, 4] + orbits[:, 5]) % 360.0

print(f"{'ID':2s} | {'Shell':5s} | {'a (km)':7s} | {'inc (deg)':9s} | {'u0 (deg)':9s}")
print("-" * 45)
for i in range(49):
    sh = "Low" if a_km[i] < 8 else "High"
    print(f"{i:2d} | {sh:5s} | {a_km[i]:7.1f} | {inc_deg[i]:9.2f} | {u0_deg[i]:9.2f}")
