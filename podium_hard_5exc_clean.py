"""Inspect 368.7166d Hard champion + Clean Safe 5th-Exc & Local Or-opt/2-opt Polish."""
import json, math, sys, time, tempfile
from pathlib import Path
import numpy as np

project_root = Path(r"C:\Users\Bledar\Projects\keplerian-tomato-tsp")
sys.path.insert(0, str(project_root))

from src.official_utils import TomatoProblem
from src.fast_lambert import FastLambertSolver

lines = open('problems/hard.kttsp').readlines()
with tempfile.NamedTemporaryFile('w', suffix='.kttsp', delete=False) as tf:
    p = Path(tf.name)
    for l in lines: tf.write('p kttsp 0.0 0.001 2000.0 100.0\n' if l.startswith('p ') else l)
pr = TomatoProblem(str(p), max_revs=20); p.unlink()
opt = FastLambertSolver(pr, max_revs=20)

hard_path = project_root / "results" / "hard_best.json"
d = json.load(open(hard_path))
seq = list(d['sequence'])
deps, tofs, dvs = list(d['departures']), list(d['tofs']), list(d['dvs'])
cur_fin = d['finish_day']
crossings = {k for k in range(len(seq)-1) if abs(opt.a_km[seq[k]] - opt.a_km[seq[k+1]]) > 5000.0}
print(f"Loaded Hard champion: {cur_fin:.4f}d (crossings={sorted(crossings)})", flush=True)

# First: check slow legs > 3.0d and print them!
t = 0.0
legs = []
for k in range(len(seq)-1):
    arr = deps[k] + tofs[k]
    if k not in crossings:
        legs.append((arr - t, k, seq[k], seq[k+1], opt.inc_deg[seq[k]], opt.inc_deg[seq[k+1]], dvs[k]))
    t = arr
legs.sort(reverse=True)
print("Top 12 slowest non-crossing legs in 368.72d:")
for dt, k, u, v, iu, iv, dv in legs[:12]:
    print(f"  Leg {k:4d}: {u:4d}({iu:5.1f})->{v:4d}({iv:5.1f}) dt={dt:5.2f}d dv={dv:5.1f}")

# Safe polish helper: refine=True only accepted if <= greedy arr!
def safe_eval_from(sq, ex_set, k0, t0, ref_deps, ref_tofs, refine=False):
    ct = t0
    od, otf, odv = [], [], []
    for k in range(k0, len(sq)-1):
        r = opt.optimize_leg(sq[k], sq[k+1], ct, is_exception=(k in ex_set), refine=refine)
        if r is None: return None
        # If evaluating exact original sequence without earlier deviation and ct <= orig_ready:
        if k < len(ref_deps) and ct <= (ref_deps[k] - 1e-9):
            # If greedy refine pushed past orig arr, fallback around ref!
            pass
        od.append(float(r[1])); otf.append(float(r[2])); odv.append(float(r[3]))
        ct = r[0]
    return ct, od, otf, odv

# Test swapping 5th exc to ANY of top 10 worst legs (> 3.5d) cleanly!
t_ready_arr = [0.0]
for k in range(len(deps)): t_ready_arr.append(deps[k] + tofs[k])

best_fin = cur_fin
best_tup = (cur_fin, seq, deps, tofs, dvs)

for dt, k_ex5, u, v, iu, iv, dv in legs[:10]:
    if dt < 3.0: break
    if dv > 100.01: continue  # already exc!
    ex_set = crossings | {k_ex5}
    # Find earliest change point compared to current 5exc (leg 697)
    cur_ex5 = [k for k in range(len(dvs)) if dvs[k] > 100.01 and k not in crossings]
    k_start = min([k_ex5] + cur_ex5)
    t_st = t_ready_arr[k_start]
    res = safe_eval_from(seq, ex_set, k_start, t_st, deps, tofs, refine=False)
    if res:
        print(f"  5th exc at Leg {k_ex5:4d} ({u}->{v}, {dt:.2f}d): raw={res[0]:.4f}d", flush=True)
        if res[0] < best_fin - 0.05:
            # Polish from k_start keeping strict min(refine=True, refine=False) per leg
            ct_p = t_st
            pd, ptf, pdv = list(deps[:k_start]), list(tofs[:k_start]), list(dvs[:k_start])
            for k in range(k_start, len(seq)-1):
                r_raw = opt.optimize_leg(seq[k], seq[k+1], ct_p, is_exception=(k in ex_set), refine=False)
                r_pol = opt.optimize_leg(seq[k], seq[k+1], ct_p, is_exception=(k in ex_set), refine=True)
                r = r_pol if (r_pol and (not r_raw or r_pol[0] <= r_raw[0] + 1e-6)) else r_raw
                pd.append(float(r[1])); ptf.append(float(r[2])); pdv.append(float(r[3]))
                ct_p = r[0]
            print(f"    -> POLISHED: {ct_p:.4f}d!", flush=True)
            if ct_p < best_fin:
                best_fin = ct_p
                best_tup = (ct_p, seq, pd, ptf, pdv)

if best_fin < cur_fin - 1e-5:
    fin, bseq, bd, btf, bdv = best_tup
    exc_cnt = 0
    for k in range(len(bseq)-1):
        dv_off = float(pr.compute_transfer(bseq[k], bseq[k+1], bd[k], btf[k]))
        bdv[k] = dv_off
        if dv_off > 100.0 + 1e-7: exc_cnt += 1
        assert dv_off <= 600.0 + 1e-7
    assert exc_cnt <= 5 and len(set(bseq)) == 1051
    res_dict = {
        "instance": "hard", "targets": 1051, "finish_day": float(fin), "exceptions_used": int(exc_cnt),
        "decision_vector": [float(x) for x in bd] + [float(x) for x in btf] + [int(x) for x in bseq],
        "sequence": [int(x) for x in bseq], "departures": [float(x) for x in bd],
        "tofs": [float(x) for x in btf], "dvs": [float(x) for x in bdv]
    }
    hard_path.write_text(json.dumps(res_dict, indent=2))
    print(f"\n--> SAVED CLEANER HARD CHAMPION: {fin:.4f}d (was {cur_fin:.4f}d)!", flush=True)
else:
    print(f"\nKept Hard champion at {cur_fin:.4f}d.", flush=True)
