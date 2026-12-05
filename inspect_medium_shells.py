import json
import numpy as np

data = json.load(open('results/medium_best.json'))
deps = np.array(data['departures'])
tofs = np.array(data['tofs'])
dvs = np.array(data['dvs'])
seq = data['sequence']

orbits = np.array([l.split() for l in open('problems/medium.kttsp') if l.strip() and not l.startswith(('c', 'p'))], dtype=float)
a_km = orbits[:, 0] / 1e3

low_time = 0.0
high_time = 0.0
cross_time = 0.0

low_legs = 0
high_legs = 0
cross_legs = 0

for k in range(len(deps)):
    u, v = seq[k], seq[k+1]
    wait = deps[k] - (0.0 if k == 0 else deps[k-1] + tofs[k-1])
    tot = wait + tofs[k]
    if abs(a_km[u] - a_km[v]) > 5000:
        cross_time += tot
        cross_legs += 1
    elif a_km[u] < 6000:
        low_time += tot
        low_legs += 1
    else:
        high_time += tot
        high_legs += 1

print(f"MEDIUM FINISH TIME: {deps[-1] + tofs[-1]:.4f} days")
print(f"Crossing legs: {cross_legs} legs | {cross_time:.3f} days (mean {cross_time/cross_legs:.3f}d)")
print(f"Low shell:     {low_legs} legs | {low_time:.3f} days (mean {low_time/low_legs*24:.1f}h per leg)")
print(f"High shell:    {high_legs} legs | {high_time:.3f} days (mean {high_time/high_legs*24:.1f}h per leg)")
