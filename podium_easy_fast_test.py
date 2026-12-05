"""Fast prefix-cached L90 teleportation + 5th-exc scan on Easy (49 targets)."""
import json, math, sys, time, itertools, tempfile
from pathlib import Path
import numpy as np

project_root = Path(r"C:\Users\Bledar\Projects\keplerian-tomato-tsp")
sys.path.insert(0, str(project_root))

from src.official_utils import TomatoProblem
from src.fast_lambert import FastLambertSolver

def load_prob(f, min_tof=0.001, max_t=200.0):
    lines = open(f).readlines()
    with tempfile.NamedTemporaryFile('w', suffix='.kttsp', delete=False) as tf:
        p = Path(tf.name)
        for l in lines:
            tf.write(f'p kttsp 0.0 {min_tof} {max_t} 100.0\n' if l.startswith('p ') else l)
    pr = TomatoProblem(str(p), max_revs=20)
    p.unlink()
    return pr

pr = load_prob('problems/easy.kttsp')
opt = FastLambertSolver(pr, max_revs=20)
inc = opt.inc_deg
a_km = opt.a_km

data = json.load(open(project_root / "results" / "easy_best.json"))
orig_seq = list(data['sequence'])
print(f"Loaded Easy champion: {data['finish_day']:.4f}d")

def eval_suffix(seq, start_idx, t_start, exc_set, refine=False):
    ct = t_start
    deps, tofs, dvs = [], [], []
    for idx in range(start_idx, len(seq) - 1):
        r = opt.optimize_leg(seq[idx], seq[idx+1], ct, is_exception=(idx in exc_set), refine=refine)
        if r is None:
            return None
        deps.append(r[1]); tofs.append(r[2]); dvs.append(r[3])
        ct = r[0]
    return ct, deps, tofs, dvs

# Cache prefix times/legs on base_without_l90!
l90_nodes = [i for i in orig_seq if a_km[i] < 6000 and abs(inc[i] - 90) < 5]
base = [i for i in orig_seq if i not in l90_nodes]
base_cross = {k for k in range(len(base)-1) if abs(a_km[base[k]] - a_km[base[k+1]]) > 5000}

prefix_t = [0.0]
prefix_deps, prefix_tofs, prefix_dvs = [], [], []
ct = 0.0
for k in range(len(base) - 1):
    r = opt.optimize_leg(base[k], base[k+1], ct, is_exception=(k in base_cross), refine=False)
    if r is None:
        print(f"Base leg {k} ({base[k]}->{base[k+1]}) failed!")
        prefix_t.append(1e9); break
    prefix_deps.append(r[1]); prefix_tofs.append(r[2]); prefix_dvs.append(r[3])
    ct = r[0]
    prefix_t.append(ct)
print(f"Base-without-L90 (2 crossings only) = {prefix_t[-1]:.4f}d", flush=True)

best_fin = data['finish_day']
best_sol = None
slot_results = []

for k in range(len(base) - 1):
    u, v = base[k], base[k+1]
    if a_km[u] < 6000 or a_km[v] < 6000:
        continue
    if abs(inc[u] - 90) > 25.5 or abs(inc[v] - 90) > 25.5:
        continue
    t_u = prefix_t[k]
    t0 = time.time()
    best_pls = []
    for pl in itertools.permutations(l90_nodes):
        seg = [u] + list(pl) + [v]
        ct_s = t_u
        ok = True
        s_deps, s_tofs, s_dvs = [], [], []
        for i in range(4):
            cut = 3.2 if i in (0, 3) else 1.5
            r = opt.optimize_leg(seg[i], seg[i+1], ct_s, is_exception=(i in (0, 3)), refine=False, max_dt_cut=cut)
            if r is None: ok = False; break
            s_deps.append(r[1]); s_tofs.append(r[2]); s_dvs.append(r[3])
            ct_s = r[0]
        if ok:
            best_pls.append((ct_s, list(pl), s_deps, s_tofs, s_dvs))
    best_pls.sort(key=lambda x: x[0])

    best_slot = None
    for ct_s, pl, s_deps, s_tofs, s_dvs in best_pls[:2]:
        seq_new = base[:k+1] + pl + base[k+1:]
        crossings = {idx for idx in range(len(seq_new)-1) if abs(a_km[seq_new[idx]] - a_km[seq_new[idx+1]]) > 5000}
        suf = eval_suffix(seq_new, k + 4, ct_s, crossings, refine=False)
        if suf is None:
            continue
        fin4 = suf[0]
        if best_slot is None or fin4 < best_slot[0]:
            best_slot = (fin4, seq_new, crossings, None)
        all_deps = prefix_deps[:k] + s_deps + suf[1]
        all_tofs = prefix_tofs[:k] + s_tofs + suf[2]
        durs = []
        t_tmp = 0.0
        for idx in range(len(seq_new)-1):
            arr = all_deps[idx] + all_tofs[idx]
            if idx not in crossings:
                durs.append((arr - t_tmp, idx))
            t_tmp = arr
        durs.sort(reverse=True)
        for _, ex5 in durs[:3]:
            ex_set = crossings | {ex5}
            if ex5 < k:
                suf5 = eval_suffix(seq_new, ex5, prefix_t[ex5], ex_set, refine=False)
            elif ex5 >= k + 4:
                idx_suf = ex5 - (k + 4)
                t_ready_ex5 = ct_s if idx_suf == 0 else (suf[1][idx_suf-1] + suf[2][idx_suf-1])
                suf5 = eval_suffix(seq_new, ex5, t_ready_ex5, ex_set, refine=False)
            else:
                continue
            if suf5 and suf5[0] < best_slot[0]:
                best_slot = (suf5[0], seq_new, ex_set, ex5)

    dt_wall = time.time() - t0
    if best_slot:
        fin, seq_new, ex_set, ex5 = best_slot
        print(f"  Slot k={k:2d} ({u:2d}[{inc[u]:5.1f}]->L90->{v:2d}[{inc[v]:5.1f}]): raw={fin:.4f}d (ex5={ex5}) [{dt_wall:.1f}s]", flush=True)
        slot_results.append((fin, seq_new, ex_set, u, v))
    else:
        print(f"  Slot k={k:2d} ({u:2d}[{inc[u]:5.1f}]->L90->{v:2d}[{inc[v]:5.1f}]): no feasible L90 bridge [{dt_wall:.1f}s]", flush=True)

slot_results.sort(key=lambda x: x[0])
for fin, seq_new, ex_set, u, v in slot_results[:3]:
    pol = eval_suffix(seq_new, 0, 0.0, ex_set, refine=True)
    if pol:
        print(f"  -> POLISHED 0.001d ({u}->L90->{v}): {pol[0]:.4f}d!", flush=True)
        if pol[0] < best_fin:
            best_fin = pol[0]
            best_sol = (pol[0], seq_new, pol[1], pol[2], pol[3], ex_set)

if best_sol:
    fin, seq, deps, tofs, dvs, ex_set = best_sol
    exc_cnt = 0
    for k in range(len(seq)-1):
        dv_off = float(pr.compute_transfer(seq[k], seq[k+1], deps[k], tofs[k]))
        dvs[k] = dv_off
        if dv_off > 100.0 + 1e-7: exc_cnt += 1
        assert dv_off <= 600.0 + 1e-7
    assert exc_cnt <= 5 and len(set(seq)) == 49
    res_dict = {
        "instance": "easy", "targets": 49, "finish_day": float(fin), "exceptions_used": int(exc_cnt),
        "decision_vector": [float(x) for x in deps] + [float(x) for x in tofs] + [int(x) for x in seq],
        "sequence": [int(x) for x in seq], "departures": [float(x) for x in deps],
        "tofs": [float(x) for x in tofs], "dvs": [float(x) for x in dvs]
    }
    (project_root / "results" / "easy_best.json").write_text(json.dumps(res_dict, indent=2))
    print(f"\nSAVED NEW EASY CHAMPION (L90 TELEPORT): {fin:.4f} days!")
