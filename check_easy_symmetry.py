import json, numpy as np, tempfile
from pathlib import Path
from src.official_utils import TomatoProblem
from src.timing_optimizer import TimingOptimizer

def load_prob(f, min_tof, max_t):
    lines = open(f).readlines()
    with tempfile.NamedTemporaryFile('w', suffix='.kttsp', delete=False) as tf:
        p = Path(tf.name)
        for l in lines:
            tf.write(f'p kttsp 0.0 {min_tof} {max_t} 100.0\n' if l.startswith('p ') else l)
    pr = TomatoProblem(str(p), max_revs=20)
    p.unlink()
    return pr

pr = load_prob('problems/easy.kttsp', 0.001, 200.0)
opt = TimingOptimizer(pr, max_revs=20)
params = pr.tomato_orbital_parameters
a_km = params[:, 0] / 1e3
inc = np.degrees(params[:, 2])

# Sort high shell targets by inclination
high = sorted([i for i in range(49) if a_km[i] >= 6000], key=lambda i: inc[i])
print(f"High shell targets sorted by inc ({len(high)}):")
for idx, i in enumerate(high):
    print(f"  [{idx:2d}] node {i:2d}: inc={inc[i]:6.2f}, a={a_km[i]:7.1f}, e={params[i,1]:.5f}, M0={np.degrees(params[i,5]+params[i,4]):6.1f}")

def min_pair_dur(u, v):
    tu, tv = pr.tomatoes[u], pr.tomatoes[v]
    best_tof = 1e9
    best_wait = None
    best_dv = None
    # Search across 2-day phase window at t~50d
    for wait in np.arange(0.0, 1.92, 0.04):
        dep = 50.0 + wait
        ri, vi = tu.eph(dep)
        for tof in np.arange(0.2, 8.0, 0.04):
            if tof >= best_tof:
                break
            rj, vj = tv.eph(dep + tof)
            dv = opt.fast_eval_transfer(ri, vi, rj, vj, tof)
            if dv <= 100.0:
                best_tof = tof
                best_wait = wait
                best_dv = dv
                break
    return best_tof

print("\nComparing Forward (i_low -> i_high) vs Backward (i_high -> i_low) for adjacent ladder rungs:")
sum_up, sum_down = 0.0, 0.0
for idx in range(len(high)-1):
    u, v = high[idx], high[idx+1]
    if abs(inc[v] - inc[u]) < 2.5:
        continue
    t_up = min_pair_dur(u, v)
    t_down = min_pair_dur(v, u)
    sum_up += t_up
    sum_down += t_down
    print(f"  {u:2d} ({inc[u]:5.1f}°) <-> {v:2d} ({inc[v]:5.1f}°): UP={t_up:5.2f}d | DOWN={t_down:5.2f}d | diff={t_up-t_down:+5.2f}d", flush=True)
print(f"Total UP (0->180): {sum_up:.2f}d | Total DOWN (180->0): {sum_down:.2f}d")
