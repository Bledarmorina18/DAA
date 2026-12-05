import numpy as np, math, tempfile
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

high = sorted([i for i in range(49) if a_km[i] >= 6000], key=lambda i: inc[i])

# Check for each adjacent ladder rung pair what the best TOF is across epochs t in [0, 105]
# step t by 5 days, wait in [0, 1.92] step 0.06, tof in [0.1, 7.0] step 0.05
print("Scanning best achievable TOF across t in [0, 105]d for Easy ladder pairs:")
tot_best = 0.0
for idx in range(len(high)-1):
    u, v = high[idx], high[idx+1]
    if abs(inc[v] - inc[u]) < 2.5:
        continue
    best_up, best_dn = 1e9, 1e9
    tu, tv = pr.tomatoes[u], pr.tomatoes[v]
    for t_base in np.arange(0.0, 106.0, 7.0):
        for wait in np.arange(0.0, 1.92, 0.06):
            dep = t_base + wait
            ri, vi = tu.eph(dep)
            for tof in np.arange(0.1, min(best_up, 7.0), 0.05):
                rj, vj = tv.eph(dep + tof)
                if opt.fast_eval_transfer(ri, vi, rj, vj, tof) <= 100.0:
                    best_up = tof
                    break
            rj0, vj0 = tv.eph(dep)
            for tof in np.arange(0.1, min(best_dn, 7.0), 0.05):
                ri2, vi2 = tu.eph(dep + tof)
                if opt.fast_eval_transfer(rj0, vj0, ri2, vi2, tof) <= 100.0:
                    best_dn = tof
                    break
    tot_best += min(best_up, best_dn)
    print(f"  {u:2d} ({inc[u]:5.1f}°) <-> {v:2d} ({inc[v]:5.1f}°): best_UP={best_up:4.2f}d | best_DN={best_dn:4.2f}d", flush=True)
print(f"Sum of min(UP, DN) across all epochs: {tot_best:.2f}d")
