import json
import numpy as np

data = json.load(open('results/hard_best.json'))
deps = np.array(data['departures'])
tofs = np.array(data['tofs'])
dvs = np.array(data['dvs'])
seq = data['sequence']

orbits = np.array([l.split() for l in open('problems/hard.kttsp') if l.strip() and not l.startswith(('c', 'p'))], dtype=float)
a_km = orbits[:, 0] / 1e3

legs_time = []
for k in range(len(deps)):
    wait = deps[k] - (0.0 if k == 0 else deps[k-1] + tofs[k-1])
    tot = wait + tofs[k]
    legs_time.append((tot, wait, tofs[k], dvs[k], k, seq[k], seq[k+1]))

legs_time.sort(key=lambda x: -x[0])
print(f"HARD 936d TOTAL FINISH TIME: {deps[-1] + tofs[-1]:.4f} days")
print(f"Total Wait: {sum(x[1] for x in legs_time):.4f} days, Total TOF: {sum(x[2] for x in legs_time):.4f} days")

print("\nTop 10 Largest Bottlenecks in Hard:")
for rank, (tot, wait, tof, dv, k, u, v) in enumerate(legs_time[:10]):
    is_cross = abs(a_km[u] - a_km[v]) > 5000
    tag = "CROSSING" if is_cross else ("LOW" if a_km[u]<6000 else "HIGH")
    print(f"#{rank+1:2d}: Leg {k:4d} [{tag}] ({u:4d} -> {v:4d}): Total = {tot:.3f}d ({tot*24:.1f}h) | Wait={wait:.3f}d, TOF={tof:.3f}d, dV={dv:.1f} m/s")
