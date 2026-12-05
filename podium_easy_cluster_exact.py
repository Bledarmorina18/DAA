"""Exact Exhaustive Cluster Permutation & Local Timing Search on Easy Champion (111.7566d).
Tests ALL 24 permutations of H180, H90, H0 + ALL 6 of L180, L90, L0 directly in FastLambertSolver!
"""
import json, itertools, sys, time, tempfile
from pathlib import Path
import numpy as np

project_root = Path(r"C:\Users\Bledar\Projects\keplerian-tomato-tsp")
sys.path.insert(0, str(project_root))

from src.official_utils import TomatoProblem
from src.fast_lambert import FastLambertSolver

lines = open('problems/easy.kttsp').readlines()
with tempfile.NamedTemporaryFile('w', suffix='.kttsp', delete=False) as tf:
    p = Path(tf.name)
    for l in lines: tf.write('p kttsp 0.0 0.001 200.0 100.0\n' if l.startswith('p ') else l)
pr = TomatoProblem(str(p), max_revs=20); p.unlink()
opt = FastLambertSolver(pr, max_revs=20)

data = json.load(open(project_root / "results" / "easy_best.json"))
seq = list(data['sequence'])
cur_fin = data['finish_day']
exc_legs = {k for k in range(len(seq)-1) if data['dvs'][k] > 100.01}
print(f"Starting from Easy champion: {cur_fin:.4f}d (exc={sorted(exc_legs)})", flush=True)

# Cluster index slices inside 111.7566d:
# Wait: inspect exact slice indices cleanly!
# L180: 0..3, H180: 3..7, H90: 20..24, L90: 27..30, H0: 42..46, L0: 46..49
a_km, inc = opt.a_km, opt.inc_deg
slices = [
    ("L180", [k for k, n in enumerate(seq) if a_km[n] < 6000 and inc[n] > 170]),
    ("H180", [k for k, n in enumerate(seq) if a_km[n] >= 6000 and inc[n] > 176]),
    ("H90",  [k for k, n in enumerate(seq) if a_km[n] >= 6000 and 86 < inc[n] < 94]),
    ("L90",  [k for k, n in enumerate(seq) if a_km[n] < 6000 and 80 < inc[n] < 100]),
    ("H0",   [k for k, n in enumerate(seq) if a_km[n] >= 6000 and inc[n] < 4]),
    ("L0",   [k for k, n in enumerate(seq) if a_km[n] < 6000 and inc[n] < 10]),
]

def eval_from(sq, k0, t0, refine=False):
    ct = t0
    for k in range(k0, len(sq)-1):
        r = opt.optimize_leg(sq[k], sq[k+1], ct, is_exception=(k in exc_legs), refine=refine)
        if r is None: return None
        ct = r[0]
    return ct

# Coordinate descent over the 6 clusters (2 passes)
for pass_id in range(2):
    improved = False
    for name, idxs in slices:
        lo, hi = idxs[0], idxs[-1]
        assert idxs == list(range(lo, hi + 1)), f"{name} not contiguous: {idxs}"
        nodes = seq[lo:hi+1]
        # Compute prefix time right before lo
        t0 = 0.0
        for k in range(max(0, lo - 1)):
            r = opt.optimize_leg(seq[k], seq[k+1], t0, is_exception=(k in exc_legs), refine=False)
            t0 = r[0]
        k_eval = max(0, lo - 1)
        best_local = None
        for perm in itertools.permutations(nodes):
            cand = seq[:lo] + list(perm) + seq[hi+1:]
            # Quick check cluster + exit leg first
            ct_c = t0
            ok = True
            for k in range(k_eval, min(len(cand)-1, hi + 2)):
                r = opt.optimize_leg(cand[k], cand[k+1], ct_c, is_exception=(k in exc_legs), refine=False)
                if r is None: ok = False; break
                ct_c = r[0]
            if not ok: continue
            fin = eval_from(cand, min(len(cand)-1, hi + 2), ct_c, refine=False)
            if fin is not None and (best_local is None or fin < best_local[0]):
                best_local = (fin, cand)
        if best_local:
            print(f"  Pass {pass_id+1} [{name:4s}] best raw={best_local[0]:.4f}d", flush=True)
            if best_local[1] != seq:
                seq = best_local[1]
                improved = True
    if not improved:
        break

# Final 0.001d polish + verification!
ct = 0.0
deps, tofs, dvs = [], [], []
for k in range(len(seq)-1):
    r = opt.optimize_leg(seq[k], seq[k+1], ct, is_exception=(k in exc_legs), refine=True)
    deps.append(r[1]); tofs.append(r[2]); dvs.append(r[3])
    ct = r[0]

print(f"\nCluster Exhaustive 0.001d Polished: {ct:.4f}d (was {cur_fin:.4f}d)", flush=True)
if ct < cur_fin - 1e-6:
    exc_cnt = 0
    for k in range(len(seq)-1):
        dv_off = float(pr.compute_transfer(seq[k], seq[k+1], deps[k], tofs[k]))
        dvs[k] = dv_off
        if dv_off > 100.0 + 1e-7: exc_cnt += 1
        assert dv_off <= 600.0 + 1e-7
    assert exc_cnt <= 5 and len(set(seq)) == 49
    res_dict = {
        "instance": "easy", "targets": 49, "finish_day": float(ct), "exceptions_used": int(exc_cnt),
        "decision_vector": [float(x) for x in deps] + [float(x) for x in tofs] + [int(x) for x in seq],
        "sequence": [int(x) for x in seq], "departures": [float(x) for x in deps],
        "tofs": [float(x) for x in tofs], "dvs": [float(x) for x in dvs]
    }
    (project_root / "results" / "easy_best.json").write_text(json.dumps(res_dict, indent=2))
    print(f"--> SAVED NEW EASY CHAMPION: {ct:.4f}d!", flush=True)
