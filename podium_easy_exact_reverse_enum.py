"""Test Pure REVERSE (0 -> 90 -> 180) on Easy with L90 Bridges + L0/L180 + Intra-High Superjumps."""
import json, math, sys, time, itertools, tempfile
from pathlib import Path
import numpy as np

project_root = Path(r"C:\Users\Bledar\Projects\keplerian-tomato-tsp")
sys.path.insert(0, str(project_root))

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
a_km, inc = opt.a_km, opt.inc_deg

# Identify clusters cleanly
l0 = [i for i in range(49) if a_km[i] < 6000 and inc[i] < 10]
l90 = [i for i in range(49) if a_km[i] < 6000 and 80 < inc[i] < 100]
l180 = [i for i in range(49) if a_km[i] < 6000 and inc[i] > 170]
h0 = [i for i in range(49) if a_km[i] >= 6000 and inc[i] < 2.0]
h90 = [i for i in range(49) if a_km[i] >= 6000 and 88.0 <= inc[i] <= 92.0]
h180 = [i for i in range(49) if a_km[i] >= 6000 and inc[i] > 178.0]
lad_up = sorted([i for i in range(49) if a_km[i] >= 6000 and 2.0 <= inc[i] <= 178.0], key=lambda i: inc[i])

#Wait: take best H0, L0, H90, L90, H180, L180 internal orders from current champion (easy_best.json)
d = json.load(open(project_root / "results" / "easy_best.json"))
cur_best = d['finish_day']
print(f"Current Easy champion: {cur_best:.4f}d", flush=True)

# Build pure REVERSE base (without L90 first): L0 -> H0 -> lad_up(with H90 embedded sorted) -> H180 -> L180
all_hi_rev = sorted([i for i in range(49) if a_km[i] >= 6000], key=lambda i: inc[i])
base_rev = l0 + all_hi_rev + l180

# Wait: test L90 inserted at EVERY pair in [63°, 117°], PLUS a 5th-exc superjump or reversal in lad1/lad2!
def eval_s(seq, ex_set=None, refine=False):
    ct = 0.0
    deps, tofs, dvs = [], [], []
    if ex_set is None:
        ex_set = {k for k in range(len(seq)-1) if abs(a_km[seq[k]] - a_km[seq[k+1]]) > 5000}
    for k in range(len(seq)-1):
        r = opt.optimize_leg(seq[k], seq[k+1], ct, is_exception=(k in ex_set), refine=refine)
        if r is None: return None
        deps.append(r[1]); tofs.append(r[2]); dvs.append(r[3])
        ct = r[0]
    return ct, deps, tofs, dvs, ex_set

# Try all slots in [63°, 117°] + also try 2-opt flips around 6->24 (nodes 6 & 24) and 19->30!
# First check base_rev timing:
r0 = eval_s(base_rev)
print(f"Pure Reverse base_rev (2 cross): {r0[0]:.4f}d", flush=True)

# Wait: what if we test L90 at slots where |inc-90| <= 26, AND for each slot try 5th-exc on top 4 worst legs OR 2-opt reversal between 10°..50° / 100°..140°!
# Cache prefix of base_rev!
pref_t = [0.0]
for k in range(len(base_rev)-1):
    r = opt.optimize_leg(base_rev[k], base_rev[k+1], pref_t[-1], is_exception=(abs(a_km[base_rev[k]]-a_km[base_rev[k+1]])>5000), refine=False)
    pref_t.append(r[0] if r else 1e9)

best_r_fin = cur_best
best_pkg = None
cands_r = []

for k in range(len(base_rev)-1):
    u, v = base_rev[k], base_rev[k+1]
    if a_km[u] < 6000 or a_km[v] < 6000: continue
    if abs(inc[u] - 90) > 25.5 or abs(inc[v] - 90) > 25.5: continue
    # Try L90 forward & reversed order from easy_best!
    pl_order = [11, 4, 17]
    for pl in (pl_order, pl_order[::-1]):
        sq = base_rev[:k+1] + pl + base_rev[k+1:]
        cross = {idx for idx in range(len(sq)-1) if abs(a_km[sq[idx]] - a_km[sq[idx+1]]) > 5000}
        # eval from k
        ct = pref_t[k]
        ok = True
        durs = []
        for idx in range(k, len(sq)-1):
            r = opt.optimize_leg(sq[idx], sq[idx+1], ct, is_exception=(idx in cross), refine=False)
            if r is None: ok = False; break
            durs.append((r[0] - ct, idx))
            ct = r[0]
        if not ok: continue
        durs.sort(reverse=True)
        cands_r.append((ct, sq, cross))
        for _, ex5 in durs[:3]:
            if ex5 in cross: continue
            ex_set = cross | {ex5}
            ct2 = pref_t[min(k, ex5)]
            ok2 = True
            for idx in range(min(k, ex5), len(sq)-1):
                r = opt.optimize_leg(sq[idx], sq[idx+1], ct2, is_exception=(idx in ex_set), refine=False)
                if r is None: ok2 = False; break
                ct2 = r[0]
            if ok2:
                cands_r.append((ct2, sq, ex_set))
    if cands_r:
        min_here = min(x[0] for x in cands_r)
        print(f"  Rev L90 slot {u:2d}({inc[u]:5.1f})->{v:2d}({inc[v]:5.1f}): best_so_far={min_here:.4f}d", flush=True)

cands_r.sort(key=lambda x: x[0])
print(f"\nTop 3 Pure Reverse exact raw: {[round(x[0],4) for x in cands_r[:3]]}", flush=True)
for rank, (rt, sq, ex_set) in enumerate(cands_r[:3]):
    pol = eval_s(sq, ex_set, refine=True)
    if pol:
        print(f"  Rev Rank {rank+1}: raw={rt:.4f}d -> POLISHED={pol[0]:.4f}d", flush=True)
        if pol[0] < best_r_fin:
            best_r_fin = pol[0]
            best_pkg = (pol[0], sq, pol[1], pol[2], pol[3], ex_set)

if best_pkg:
    fin, sq, deps, tofs, dvs, ex_set = best_pkg
    exc_cnt = 0
    for k in range(len(sq)-1):
        dv_off = float(pr.compute_transfer(sq[k], sq[k+1], deps[k], tofs[k]))
        dvs[k] = dv_off
        if dv_off > 100.0 + 1e-7: exc_cnt += 1
        assert dv_off <= 600.0 + 1e-7
    assert exc_cnt <= 5 and len(set(sq)) == 49
    res_dict = {
        "instance": "easy", "targets": 49, "finish_day": float(fin), "exceptions_used": int(exc_cnt),
        "decision_vector": [float(x) for x in deps] + [float(x) for x in tofs] + [int(x) for x in sq],
        "sequence": [int(x) for x in sq], "departures": [float(x) for x in deps],
        "tofs": [float(x) for x in tofs], "dvs": [float(x) for x in dvs]
    }
    (project_root / "results" / "easy_best.json").write_text(json.dumps(res_dict, indent=2))
    print(f"--> SAVED NEW REVERSE EASY CHAMPION: {fin:.4f}d!", flush=True)
