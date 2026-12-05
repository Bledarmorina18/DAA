"""Check Medium (181 targets) leg-by-leg epoch minima and 2-hop (di <= 9 deg) shortcuts."""
import json, math, tempfile
from pathlib import Path
import numpy as np
from src.official_utils import TomatoProblem
from src.fast_lambert import FastLambertSolver

lines = open('problems/medium.kttsp').readlines()
with tempfile.NamedTemporaryFile('w', suffix='.kttsp', delete=False) as tf:
    p = Path(tf.name)
    for l in lines: tf.write('p kttsp 0.0 0.001 400.0 100.0\n' if l.startswith('p ') else l)
pr = TomatoProblem(str(p), max_revs=20); p.unlink()
opt = FastLambertSolver(pr, max_revs=20)

d = json.load(open('results/medium_best.json'))
seq, deps, tofs, dvs = d['sequence'], d['departures'], d['tofs'], d['dvs']

# Break down time by segment in medium_best.json
t = 0.0
low_dt = exc_dt = clust_dt = lad_dt = 0.0
high_bad = []
for k in range(len(seq)-1):
    u, v = seq[k], seq[k+1]
    arr = deps[k] + tofs[k]
    dt = arr - t
    if dvs[k] > 100.01:
        exc_dt += dt
    elif opt.a_km[u] < 6000 and opt.a_km[v] < 6000:
        low_dt += dt
    elif abs(opt.inc_deg[u] - opt.inc_deg[v]) <= 2.2:
        clust_dt += dt
        if dt > 1.5: high_bad.append((dt, k, u, v, opt.inc_deg[u], opt.inc_deg[v]))
    else:
        lad_dt += dt
        if dt > 2.5: high_bad.append((dt, k, u, v, opt.inc_deg[u], opt.inc_deg[v]))
    t = arr
print(f"Medium Best ({d['finish_day']:.2f}d): Low={low_dt:.2f}d | Exc={exc_dt:.2f}d | HighClust={clust_dt:.2f}d | HighLad={lad_dt:.2f}d")

# Check sample of Lad1/Lad2 rungs UP vs DN across t in [0, 150] step 15d!
high = sorted([i for i in range(181) if opt.a_km[i] >= 6000], key=lambda i: opt.inc_deg[i])
lad_nodes = [i for i in high if 3.0 <= opt.inc_deg[i] <= 177.5]
sum_up = sum_dn = sum_min = 0.0
for idx in range(len(lad_nodes)-1):
    u, v = lad_nodes[idx], lad_nodes[idx+1]
    if abs(opt.inc_deg[v] - opt.inc_deg[u]) > 5.0:
        continue
    b_up = b_dn = 99.0
    for te in range(0, 155, 25):
        r1 = opt.optimize_leg(u, v, float(te), is_exception=False, refine=False, max_dt_cut=min(4.8, b_up))
        if r1: b_up = min(b_up, r1[0] - te)
        r2 = opt.optimize_leg(v, u, float(te), is_exception=False, refine=False, max_dt_cut=min(4.8, b_dn))
        if r2: b_dn = min(b_dn, r2[0] - te)
    sum_up += b_up; sum_dn += b_dn; sum_min += min(b_up, b_dn)
print(f"Medium Ladders adjacent rungs (UP={sum_up:.2f}d | DN={sum_dn:.2f}d | MinDir={sum_min:.2f}d)")
