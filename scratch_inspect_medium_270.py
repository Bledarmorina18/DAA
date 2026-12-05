import json
import numpy as np

data = json.load(open('results/medium_best.json'))
deps = np.array(data['departures'])
tofs = np.array(data['tofs'])
dvs = np.array(data['dvs'])
seq = data['sequence']

legs_time = []
for k in range(len(deps)):
    wait = deps[k] - (0.0 if k == 0 else deps[k-1] + tofs[k-1])
    tot = wait + tofs[k]
    legs_time.append((tot, wait, tofs[k], dvs[k], k, seq[k], seq[k+1]))

legs_time.sort(key=lambda x: -x[0])
print(f"Total Finish Time: {deps[-1] + tofs[-1]:.4f} days (using {data['exceptions_used']}/5 exceptions)")

print("\nTop 5 Largest Bottlenecks:")
for rank, (tot, wait, tof, dv, k, u, v) in enumerate(legs_time[:5]):
    print(f"#{rank+1:2d}: Leg {k:3d} ({u:3d} -> {v:3d}): Total = {tot:.3f}d ({tot*24:.1f}h) | Wait={wait:.3f}d, TOF={tof:.3f}d, dV={dv:.1f} m/s")
