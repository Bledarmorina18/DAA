import numpy as np, math, tempfile
from pathlib import Path
from src.official_utils import TomatoProblem
from src.fast_lambert import FastLambertSolver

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
opt = FastLambertSolver(pr, max_revs=20)
params = pr.tomato_orbital_parameters
a_km = params[:, 0] / 1e3
inc = np.degrees(params[:, 2])

high = sorted([i for i in range(49) if a_km[i] >= 6000], key=lambda i: inc[i])

# Wait: print exact best_UP and best_DN WITH the epoch t_base where it occurs!
sum_up = 0.0
sum_dn = 0.0
print("Epoch-dependent minimum TOF for each Easy ladder rung across t in [0, 105]d:")
for idx in range(len(high)-1):
    u, v = high[idx], high[idx+1]
    if abs(inc[v] - inc[u]) < 2.5:
        continue
    best_up, t_up = 1e9, -1
    best_dn, t_dn = 1e9, -1
    tu, tv = pr.tomatoes[u], pr.tomatoes[v]
    for t_base in np.arange(0.0, 106.0, 5.0):
        for wait in np.arange(0.0, 1.92, 0.08):
            dep = t_base + wait
            ri, vi = tu.eph(dep)
            for tof in np.arange(0.1, min(best_up, 7.0), 0.05):
                rj, vj = tv.eph(dep + tof)
                if opt.fast_eval(ri, vi, rj, vj, tof) <= 100.0:
                    best_up = tof; t_up = dep
                    break
            rj0, vj0 = tv.eph(dep)
            for tof in np.arange(0.1, min(best_dn, 7.0), 0.05):
                ri2, vi2 = tu.eph(dep + tof)
                if opt.fast_eval(rj0, vj0, ri2, vi2, tof) <= 100.0:
                    best_dn = tof; t_dn = dep
                    break
    sum_up += best_up
    sum_dn += best_dn
    print(f"  {u:2d}({inc[u]:5.1f})<->{v:2d}({inc[v]:5.1f}): UP={best_up:4.2f}d(@{t_up:5.1f}) | DN={best_dn:4.2f}d(@{t_dn:5.1f})", flush=True)
print(f"Sum UP={sum_up:.2f}d | Sum DN={sum_dn:.2f}d")
