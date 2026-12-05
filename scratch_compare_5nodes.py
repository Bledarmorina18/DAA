import numpy as np
import pykep as pk
import math

mu = 4.9048695e12
easy_lines = [l.split() for l in open('problems/easy.kttsp') if l.strip() and not l.startswith(('c', 'p'))]
orbits = np.array(easy_lines, dtype=float)

tomatoes = [pk.planet.keplerian(pk.epoch(0), list(orbits[i]), mu, 0.0, 0.0, 0.0) for i in range(49)]

def eval_leg(u, v, t_ready):
    tomato_u = tomatoes[u]
    tomato_v = tomatoes[v]
    dep_grid = np.linspace(t_ready, t_ready + 2.5, 41)
    tof_grid = np.concatenate([
        np.linspace(0.1, 1.2, 35),
        np.linspace(1.2, 3.2, 45),
        np.linspace(3.2, 5.5, 45)
    ])
    tof_grid = np.unique(tof_grid)
    best = None
    for dep in dep_grid:
        if best is not None and dep + tof_grid[0] >= best[0]: break
        r_i, v_i = tomato_u.eph(dep)
        for tof in tof_grid:
            arr = dep + tof
            if best is not None and arr >= best[0]: break
            r_j, v_j = tomato_v.eph(arr)
            tof_sec = tof * 86400.0
            best_dv = float('inf')
            for cw in (False, True):
                try:
                    lp = pk.lambert_problem(r_i, r_j, tof_sec, mu, cw, 20)
                    for v1, v2 in zip(lp.get_v1(), lp.get_v2()):
                        dv = math.sqrt(sum((a-b)**2 for a,b in zip(v1, v_i))) + math.sqrt(sum((a-b)**2 for a,b in zip(v2, v_j)))
                        if dv < best_dv: best_dv = dv
                except: pass
            if best_dv <= 100.0:
                if best is None or arr < best[0]:
                    best = (arr, dep, tof, best_dv)
    return best

old_seq = [46, 12, 10, 41, 2]
new_seq = [10, 12, 46, 2, 41]

print("Evaluating old_seq [46, 12, 10, 41, 2]:")
t = 0.0
for u, v in zip(old_seq[:-1], old_seq[1:]):
    res = eval_leg(u, v, t)
    print(f"  {u:2d} -> {v:2d}: arr={res[0]:.3f}d, wait={res[1]-t:.3f}d, tof={res[2]:.3f}d, dv={res[3]:.1f}")
    t = res[0]
print(f"Old seq total time: {t:.3f} days")

print("\nEvaluating new_seq [10, 12, 46, 2, 41]:")
t = 0.0
for u, v in zip(new_seq[:-1], new_seq[1:]):
    res = eval_leg(u, v, t)
    print(f"  {u:2d} -> {v:2d}: arr={res[0]:.3f}d, wait={res[1]-t:.3f}d, tof={res[2]:.3f}d, dv={res[3]:.1f}")
    t = res[0]
print(f"New seq total time: {t:.3f} days")
print(f"Saved: {t - res[0]:.3f} days!")
