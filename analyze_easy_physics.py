import json, numpy as np, tempfile, math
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
data = json.load(open('results/easy_best.json'))
seq, deps, tofs = data['sequence'], data['departures'], data['tofs']

# Check min tof across a full 2-day window of departure times for each Easy ladder leg!
print("Scanning min achievable TOF over 2-day phase window vs actual leg TOF:")
total_actual = 0.0
total_min_possible = 0.0
for k in range(6, 42):
    u, v = seq[k], seq[k+1]
    t_ready = deps[k-1] + tofs[k-1]
    actual_tot = deps[k] + tofs[k] - t_ready
    tu, tv = pr.tomatoes[u], pr.tomatoes[v]
    best_tof = 1e9
    best_wait_from_0 = None
    best_dv = None
    # Sample dep across [t_ready, t_ready + 1.92] with step 0.05
    for wait in np.arange(0.0, 1.92, 0.04):
        dep = t_ready + wait
        ri, vi = tu.eph(dep)
        for tof in np.arange(0.2, 6.8, 0.03):
            if tof >= best_tof:
                break
            rj, vj = tv.eph(dep + tof)
            dv = opt.fast_eval_transfer(ri, vi, rj, vj, tof)
            if dv <= 100.0:
                best_tof = tof
                best_wait_from_0 = wait
                best_dv = dv
                break
    total_actual += actual_tot
    if best_tof < 1e8:
        total_min_possible += best_tof
    print(f"Leg {k:2d} ({u:2d}->{v:2d}): actual={actual_tot:5.2f}d | min_tof_any_phase={best_tof:5.2f}d (at wait={best_wait_from_0:.2f}d, dv={best_dv:.1f})", flush=True)
print(f"Sum actual: {total_actual:.2f}d | Sum min_tof: {total_min_possible:.2f}d")
