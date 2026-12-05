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

for k in [3, 6, 7, 8, 9, 10, 28, 29, 30, 32, 36]:
    u, v = seq[k], seq[k+1]
    t_ready = deps[k-1] + tofs[k-1] if k > 0 else 0.0
    tu, tv = pr.tomatoes[u], pr.tomatoes[v]
    best_arr = 1e9
    best_pt = None
    for wait in np.arange(0.0, 4.0, 0.01):
        dep = t_ready + wait
        if dep + 0.05 >= best_arr:
            break
        ri, vi = tu.eph(dep)
        for tof in np.arange(0.05, 8.0, 0.015):
            arr = dep + tof
            if arr >= best_arr:
                break
            rj, vj = tv.eph(arr)
            dv = opt.fast_eval_transfer(ri, vi, rj, vj, tof)
            if dv <= 100.0:
                best_arr = arr
                best_pt = (round(wait,3), round(tof,3), round(dv,2), round(arr - t_ready,3))
    orig_tot = (deps[k] - t_ready) + tofs[k]
    print(f"Leg {k:2d} ({u:2d}->{v:2d}): orig tot={orig_tot:5.3f}d (wait={deps[k]-t_ready:5.3f}, tof={tofs[k]:5.3f}) | fine best: {best_pt}", flush=True)
