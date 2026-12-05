import json, math, tempfile
from pathlib import Path
import numpy as np
from src.official_utils import TomatoProblem
from src.fast_lambert import FastLambertSolver

def load_prob(f):
    lines = open(f).readlines()
    with tempfile.NamedTemporaryFile('w', suffix='.kttsp', delete=False) as tf:
        p = Path(tf.name)
        for l in lines: tf.write('p kttsp 0.0 0.001 200.0 100.0\n' if l.startswith('p ') else l)
    pr = TomatoProblem(str(p), max_revs=20); p.unlink()
    return pr

pr = load_prob('problems/easy.kttsp')
opt = FastLambertSolver(pr, max_revs=20)
d = json.load(open('results/easy_best.json'))
seq, deps, tofs, dvs = d['sequence'], d['departures'], d['tofs'], d['dvs']

t = 0.0
print(f"Leg | From(a,inc) -> To(a,inc) | BestTour dt (w+tof) | Min(t in 0..105) SAME_DIR | BestAlt600?")
tot_tour = 0.0
tot_min = 0.0
gaps = []
for k in range(len(seq)-1):
    u, v = seq[k], seq[k+1]
    arr = deps[k] + tofs[k]
    dt = arr - t
    is_ex = dvs[k] > 100.01
    best_t = dt
    best_epoch = t
    if not is_ex and opt.a_km[u] >= 6000 and opt.a_km[v] >= 6000 and abs(opt.inc_deg[u] - opt.inc_deg[v]) > 2.0:
        for te in np.arange(0.0, 106.0, 4.0):
            r = opt.optimize_leg(u, v, float(te), is_exception=False, refine=False, max_dt_cut=best_t)
            if r and (r[0] - te) < best_t:
                best_t = r[0] - te
                best_epoch = te
    tot_tour += dt
    tot_min += best_t
    gaps.append((dt - best_t, k, u, v, dt, best_t, best_epoch))
    print(f" {k:2d} | {u:2d}({opt.a_km[u]:5.0f},{opt.inc_deg[u]:5.1f})->{v:2d}({opt.a_km[v]:5.0f},{opt.inc_deg[v]:5.1f}) | {dt:5.2f}d (w={deps[k]-t:4.2f}, dv={dvs[k]:5.1f}) | {best_t:5.2f}d (@{best_epoch:5.1f}) | gap={dt-best_t:4.2f}d")
    t = arr
print(f"\nSUM tour={tot_tour:.2f}d | SUM min_same_dir_over_epoch={tot_min:.2f}d | Epoch-only gap={tot_tour - tot_min:.2f}d")

# Also check total across Low + Clusters vs Ladders!
low_dt = sum(deps[k]+tofs[k]-(deps[k-1]+tofs[k-1] if k>0 else 0) for k in range(48) if opt.a_km[seq[k]]<6000 and opt.a_km[seq[k+1]]<6000)
ex_dt = sum(deps[k]+tofs[k]-(deps[k-1]+tofs[k-1] if k>0 else 0) for k in range(48) if dvs[k]>100.01)
clust_dt = sum(deps[k]+tofs[k]-(deps[k-1]+tofs[k-1] if k>0 else 0) for k in range(48) if opt.a_km[seq[k]]>=6000 and opt.a_km[seq[k+1]]>=6000 and dvs[k]<=100.01 and abs(opt.inc_deg[seq[k]]-opt.inc_deg[seq[k+1]])<=2.0)
lad_dt = tot_tour - low_dt - ex_dt - clust_dt
print(f"Breakdown: Low={low_dt:.2f}d | Exc={ex_dt:.2f}d | HighClust={clust_dt:.2f}d | HighLad={lad_dt:.2f}d")
