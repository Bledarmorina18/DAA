import json
import numpy as np

data = json.load(open('results/medium_best.json'))
seq = data['sequence']
deps = data['departures']
tofs = data['tofs']
dvs = data['dvs']
orbits = np.array([list(map(float, l.split())) for l in open('problems/medium.kttsp') if l.strip() and not l.startswith(('c', 'p'))])
a_km = orbits[:, 0] / 1e3
inc = np.degrees(orbits[:, 2])

print(f"Total legs: {len(deps)}, Finish: {data['finish_day']:.4f} days")
# Find segments
curr_shell = "low" if a_km[seq[0]] < 6000 else "high"
seg_start = 0

for k in range(len(deps)):
    u, v = seq[k], seq[k+1]
    is_cross = abs(a_km[u] - a_km[v]) > 5000
    if is_cross or k == len(deps)-1:
        seg_targets = seq[seg_start:k+1]
        mean_inc = np.mean(inc[seg_targets])
        t_start = deps[seg_start]
        t_end = deps[k] + tofs[k]
        dur = t_end - t_start
        print(f"Segment: {len(seg_targets):3d} targets, shell={curr_shell:4s}, inc={mean_inc:5.1f}°, time: {dur:6.2f}d ({dur/len(seg_targets):5.2f}d/target, {dur/len(seg_targets)*24:5.1f}h/target)")
        if is_cross:
            print(f"  --> CROSSING {u:3d} ({a_km[u]:.0f}km) -> {v:3d} ({a_km[v]:.0f}km): tof={tofs[k]:.3f}d, dv={dvs[k]:.1f} m/s")
            curr_shell = "high" if curr_shell == "low" else "low"
            seg_start = k + 1
