"""Test L90 Long-Range Hohmann Bridge Teleportation (di <= 26.6 deg) on Easy (49 targets)."""
import json, math, sys, time, itertools, tempfile
from pathlib import Path
import numpy as np

project_root = Path(r"C:\Users\Bledar\Projects\keplerian-tomato-tsp")
sys.path.insert(0, str(project_root))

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
data = json.load(open(project_root / "results" / "easy_best.json"))
orig_seq = list(data['sequence'])
inc = opt.inc_deg
a_km = opt.a_km

print(f"Loaded Easy champion: {data['finish_day']:.4f} days")
for k, n in enumerate(orig_seq):
    print(f"  [{k:2d}] node {n:2d}: a={a_km[n]:6.0f} inc={inc[n]:6.2f}", end="")
    if k % 3 == 2: print()
print()

# Notice where L90 sits in orig_seq! Let's relocate L90 (nodes 4, 11, 17, currently at indices 25,26,27)
# to bridge ANY adjacent pair (u, v) in the High shell where |inc[u]-90| <= 26 and |inc[v]-90| <= 26!
l90_nodes = [i for i in orig_seq if a_km[i] < 6000 and abs(inc[i] - 90) < 5]
base_without_l90 = [i for i in orig_seq if i not in l90_nodes]

# Candidate pairs (idx k -> k+1 in base_without_l90) in [63°, 117°]
cands = []
for k in range(len(base_without_l90) - 1):
    u, v = base_without_l90[k], base_without_l90[k + 1]
    if a_km[u] >= 6000 and a_km[v] >= 6000:
        if abs(inc[u] - 90) <= 25.0 and abs(inc[v] - 90) <= 25.0:
            cands.append((k, u, v))

print(f"Found {len(cands)} L90 teleportation slots in [65°, 115°]!")

best_fin = data['finish_day']
best_res = None

for k, u, v in cands:
    # Try best L90 permutation quickly
    best_s = None
    for pl in itertools.permutations(l90_nodes):
        seq = base_without_l90[:k+1] + list(pl) + base_without_l90[k+1:]
        crossings = {idx for idx in range(len(seq)-1) if abs(a_km[seq[idx]] - a_km[seq[idx+1]]) > 5000}
        # Quick timing check without refine first
        ct = 0.0
        ok = True
        durs = []
        for idx in range(len(seq)-1):
            r = opt.optimize_leg(seq[idx], seq[idx+1], ct, is_exception=(idx in crossings), refine=False)
            if r is None: ok = False; break
            durs.append((r[0] - ct, idx))
            ct = r[0]
        if ok:
            # Find worst intra-shell leg for 5th exc!
            durs_intra = sorted([x for x in durs if x[1] not in crossings], reverse=True)
            for _, ex5 in durs_intra[:2]:
                ct2 = 0.0
                ok2 = True
                deps, tofs, dvs = [], [], []
                ex_set = crossings | {ex5}
                for idx in range(len(seq)-1):
                    r = opt.optimize_leg(seq[idx], seq[idx+1], ct2, is_exception=(idx in ex_set), refine=False)
                    if r is None: ok2 = False; break
                    deps.append(r[1]); tofs.append(r[2]); dvs.append(r[3])
                    ct2 = r[0]
                if ok2 and (best_s is None or ct2 < best_s[0]):
                    best_s = (ct2, seq, ex_set)
    if best_s:
        print(f"  Bridge ({u:2d} [{inc[u]:5.1f}°] -> L90 -> {v:2d} [{inc[v]:5.1f}°]): raw_5exc = {best_s[0]:.4f}d", flush=True)
        if best_s[0] < best_fin + 1.5:
            # Polish at 0.001d!
            ct_p = 0.0
            deps_p, tofs_p, dvs_p = [], [], []
            ok_p = True
            for idx in range(len(best_s[1])-1):
                r = opt.optimize_leg(best_s[1][idx], best_s[1][idx+1], ct_p, is_exception=(idx in best_s[2]), refine=True)
                if r is None: ok_p = False; break
                deps_p.append(r[1]); tofs_p.append(r[2]); dvs_p.append(r[3])
                ct_p = r[0]
            if ok_p:
                print(f"    -> POLISHED: {ct_p:.4f}d!", flush=True)
                if ct_p < best_fin:
                    best_fin = ct_p
                    best_res = (ct_p, best_s[1], deps_p, tofs_p, dvs_p)

if best_res:
    fin, seq, deps, tofs, dvs = best_res
    exc_cnt = 0
    for idx in range(len(seq)-1):
        dv_off = float(pr.compute_transfer(seq[idx], seq[idx+1], deps[idx], tofs[idx]))
        dvs[idx] = dv_off
        if dv_off > 100.0 + 1e-7: exc_cnt += 1
        assert dv_off <= 600.0 + 1e-7
    assert exc_cnt <= 5 and len(set(seq)) == 49
    cur_best = json.load(open(project_root / "results" / "easy_best.json"))['finish_day']
    if fin < cur_best:
        res_dict = {
            "instance": "easy", "targets": 49, "finish_day": float(fin), "exceptions_used": int(exc_cnt),
            "decision_vector": [float(x) for x in deps] + [float(x) for x in tofs] + [int(x) for x in seq],
            "sequence": [int(x) for x in seq], "departures": [float(x) for x in deps],
            "tofs": [float(x) for x in tofs], "dvs": [float(x) for x in dvs]
        }
        (project_root / "results" / "easy_best.json").write_text(json.dumps(res_dict, indent=2))
        print(f"\n--> UPDATED EASY CHAMPION VIA L90 TELEPORTATION: {fin:.4f} days!")
