"""Targeted Local Search (Swap, Or-opt 1-2, short 2-opt) + Phase-Wait DP on Medium Champion."""
import json
import sys
import time
import tempfile
from pathlib import Path
import numpy as np

project_root = Path(r"C:\Users\Bledar\Projects\keplerian-tomato-tsp")
sys.path.insert(0, str(project_root))

from src.official_utils import TomatoProblem
from src.fast_lambert import FastLambertSolver


def load_prob(f, min_tof=0.010, max_t=500.0):
    lines = open(f).readlines()
    with tempfile.NamedTemporaryFile("w", suffix=".kttsp", delete=False) as tf:
        p = Path(tf.name)
        for l in lines:
            tf.write(f"p kttsp 0.0 {min_tof} {max_t} 100.0\n" if l.startswith("p ") else l)
    pr = TomatoProblem(str(p), max_revs=20)
    p.unlink()
    return pr


def eval_from(opt, seq, exc_legs, start_k, t_start, best_cut=1e9):
    ct = t_start
    for k in range(start_k, len(seq) - 1):
        r = opt.optimize_leg(seq[k], seq[k + 1], ct, is_exception=(k in exc_legs), refine=False)
        if r is None:
            return None
        ct = r[0]
        if ct > best_cut:
            return None
    return ct


def polish_full(opt, pr, seq, exc_legs):
    ct = 0.0
    deps, tofs, dvs = [], [], []
    for k in range(len(seq) - 1):
        r = opt.optimize_leg(seq[k], seq[k + 1], ct, is_exception=(k in exc_legs), refine=True)
        if r is None:
            return None
        deps.append(r[1])
        tofs.append(r[2])
        dvs.append(r[3])
        ct = r[0]
    exc_cnt = 0
    for k in range(len(seq) - 1):
        dv_off = float(pr.compute_transfer(seq[k], seq[k + 1], deps[k], tofs[k]))
        dvs[k] = dv_off
        if dv_off > 100.0 + 1e-7:
            exc_cnt += 1
        if dv_off > 600.0 + 1e-7:
            return None
    if exc_cnt > 5 or len(set(seq)) != len(seq):
        return None
    return ct, deps, tofs, dvs, exc_cnt


def main():
    t0 = time.time()
    pr = load_prob(project_root / "problems" / "medium.kttsp")
    opt = FastLambertSolver(pr, max_revs=20)
    med_file = project_root / "results" / "medium_best.json"
    d = json.load(open(med_file))
    seq = list(d["sequence"])
    cur_fin = float(d["finish_day"])
    dvs = list(d["dvs"])
    exc_legs = {k for k in range(len(seq) - 1) if dvs[k] > 100.01}
    print(f"Loaded Medium champion: {cur_fin:.4f}d (exc_legs={sorted(exc_legs)})", flush=True)

    # Identify crossing boundaries so we never cross shell transitions unintentionally
    cross_set = {k for k in range(len(seq) - 1) if abs(opt.a_km[seq[k]] - opt.a_km[seq[k + 1]]) > 5000}

    # Recompute greedy unrefined baseline & ready times to avoid refine mismatch
    def get_ready(s, ex):
        rt = [0.0]
        ct = 0.0
        dts = []
        for k in range(len(s) - 1):
            r = opt.optimize_leg(s[k], s[k + 1], ct, is_exception=(k in ex), refine=False)
            if r is None:
                return None, None
            dts.append(r[0] - ct)
            ct = r[0]
            rt.append(ct)
        return rt, dts

    rt, dts = get_ready(seq, exc_legs)
    raw_fin = rt[-1]
    print(f"Unrefined baseline: {raw_fin:.4f}d", flush=True)

    # Hill-climb using local window screening around bottleneck legs (dt > 1.3d)
    # Keep candidate permutations that keep exc_legs indices exact (don't move exc endpoints!)
    locked_nodes = set()
    for ek in exc_legs | cross_set:
        locked_nodes.add(ek)
        locked_nodes.add(ek + 1)

    improved = True
    pass_num = 0
    while improved and time.time() - t0 < 120.0:
        improved = False
        pass_num += 1
        # Collect bottleneck indices sorted by dt desc
        bn = sorted([k for k in range(len(seq) - 1) if dts[k] > 1.2], key=lambda k: -dts[k])
        candidates = []
        seen_moves = set()

        for k in bn[:30]:
            lo = max(1, k - 3)
            hi = min(len(seq) - 2, k + 4)
            # 1. Adjacent/near swaps and single-node shifts inside same shell segment
            for i in range(lo, hi + 1):
                if i in locked_nodes:
                    continue
                for j in range(max(1, i - 4), min(len(seq) - 1, i + 5)):
                    if i == j or j in locked_nodes:
                        continue
                    # Ensure no crossing or exception leg lies between min(i,j)-1 and max(i,j)
                    a, b = min(i, j), max(i, j)
                    if any(m in (exc_legs | cross_set) for m in range(a - 1, b + 1)):
                        continue
                    # Local window score [a-1 .. b+1]
                    key = ("shift", i, j)
                    if key in seen_moves:
                        continue
                    seen_moves.add(key)
                    cand = list(seq)
                    val = cand.pop(i)
                    cand.insert(j, val)
                    # Evaluate [a-1 .. b+1]
                    ct = rt[a - 1]
                    ok = True
                    for m in range(a - 1, b + 1):
                        r = opt.optimize_leg(cand[m], cand[m + 1], ct, is_exception=(m in exc_legs), refine=False)
                        if r is None:
                            ok = False
                            break
                        ct = r[0]
                    if ok:
                        delta = ct - rt[b + 1]
                        if delta < -0.15:
                            candidates.append((delta, a - 1, cand))

                    # Also 2-opt reverse [a..b] if b - a >= 2
                    if b - a >= 2:
                        key2 = ("rev", a, b)
                        if key2 not in seen_moves:
                            seen_moves.add(key2)
                            cand2 = seq[:a] + seq[a : b + 1][::-1] + seq[b + 1 :]
                            ct2 = rt[a - 1]
                            ok2 = True
                            for m in range(a - 1, b + 1):
                                r = opt.optimize_leg(cand2[m], cand2[m + 1], ct2, is_exception=(m in exc_legs), refine=False)
                                if r is None:
                                    ok2 = False
                                    break
                                ct2 = r[0]
                            if ok2:
                                delta2 = ct2 - rt[b + 1]
                                if delta2 < -0.15:
                                    candidates.append((delta2, a - 1, cand2))

        candidates.sort(key=lambda x: x[0])
        print(f"Pass {pass_num}: {len(candidates)} promising local moves (top delta={candidates[0][0]:.3f}d)" if candidates else f"Pass {pass_num}: 0 promising local moves", flush=True)

        for delta, start_m, cand in candidates[:25]:
            fin_c = eval_from(opt, cand, exc_legs, start_m, rt[start_m], best_cut=raw_fin - 0.02)
            if fin_c is not None and fin_c < raw_fin - 0.02:
                print(f"  [ACCEPT] raw_fin: {raw_fin:.4f}d -> {fin_c:.4f}d (local delta={delta:.3f}d)", flush=True)
                seq = cand
                rt, dts = get_ready(seq, exc_legs)
                raw_fin = rt[-1]
                improved = True
                break

    # Phase-Wait DP on final sequence
    print(f"\nRunning Phase-Wait DP on {raw_fin:.4f}d sequence...", flush=True)
    offsets = [0.0, 0.04, 0.15, 0.45]
    beam = [(0.0, [], [], [])]
    beam_w = 10
    for k in range(len(seq) - 1):
        u, v = seq[k], seq[k + 1]
        is_ex = k in exc_legs
        nxt = []
        best_arr_k = 1e9
        for t_ready, deps_b, tofs_b, dvs_b in beam:
            for dw in offsets:
                tq = t_ready + dw
                if tq > best_arr_k + 1.6:
                    continue
                r = opt.optimize_leg(
                    u, v, tq, is_exception=is_ex, refine=False,
                    max_dt_cut=None if len(nxt) < 3 else (best_arr_k + 2.0 - tq),
                )
                if r is not None:
                    arr, dep, tof, dv = r
                    if arr < best_arr_k:
                        best_arr_k = arr
                    nxt.append((arr, deps_b + [dep], tofs_b + [tof], dvs_b + [dv]))
        nxt.sort(key=lambda x: x[0])
        kept = []
        buckets = set()
        for st in nxt:
            b = round(st[0] / 0.15)
            if b not in buckets:
                buckets.add(b)
                kept.append(st)
                if len(kept) >= beam_w:
                    break
        if kept:
            beam = kept
    print(f"Phase-Wait DP top 3 raw finishes: {[round(b[0], 4) for b in beam[:3]]}", flush=True)

    # Polish direct refined sequence AND best DP beam states!
    best_verified = None
    best_fin = cur_fin

    res_direct = polish_full(opt, pr, seq, exc_legs)
    if res_direct is not None:
        print(f"Direct 0.001d polish finish: {res_direct[0]:.4f}d (exc={res_direct[4]})", flush=True)
        if res_direct[0] < best_fin:
            best_fin = res_direct[0]
            best_verified = res_direct

    # Check DP winner with constrained neighborhood polish around DP departures
    for rank, (raw_dp, deps0, tofs0, dvs0) in enumerate(beam[:2]):
        cur_t = 0.0
        fdeps, ftofs, fdvs = [], [], []
        ok = True
        for k in range(len(seq) - 1):
            is_ex = k in exc_legs
            dv_lim = 600.0 if is_ex else 100.0
            tq0 = max(cur_t, deps0[k] - 0.04)
            best_r = None
            for off in (0.0, 0.015, 0.03, 0.045, 0.06, 0.08):
                tq = tq0 + off
                if tq < cur_t:
                    continue
                r = opt.optimize_leg(seq[k], seq[k + 1], tq, is_exception=is_ex, refine=True)
                if r is not None and (best_r is None or r[0] < best_r[0]):
                    best_r = r
            if best_r is None:
                best_r = opt.optimize_leg(seq[k], seq[k + 1], cur_t, is_exception=is_ex, refine=True)
            if best_r is None:
                ok = False
                break
            fdeps.append(best_r[1])
            ftofs.append(best_r[2])
            fdvs.append(best_r[3])
            cur_t = best_r[0]
        if ok:
            exc_cnt = 0
            valid = True
            for k in range(len(seq) - 1):
                dv_off = float(pr.compute_transfer(seq[k], seq[k + 1], fdeps[k], ftofs[k]))
                fdvs[k] = dv_off
                if dv_off > 100.0 + 1e-7:
                    exc_cnt += 1
                if dv_off > 600.0 + 1e-7:
                    valid = False
                    break
            if valid and exc_cnt <= 5:
                print(f"DP rank {rank} 0.001d polish finish: {cur_t:.4f}d (exc={exc_cnt})", flush=True)
                if cur_t < best_fin:
                    best_fin = cur_t
                    best_verified = (cur_t, fdeps, ftofs, fdvs, exc_cnt)

    if best_verified is not None:
        fin_v, fdeps, ftofs, fdvs, exc_cnt = best_verified
        res_dict = {
            "instance": "medium",
            "targets": 181,
            "finish_day": float(fin_v),
            "exceptions_used": int(exc_cnt),
            "decision_vector": [float(x) for x in fdeps] + [float(x) for x in ftofs] + [int(x) for x in seq],
            "sequence": [int(x) for x in seq],
            "departures": [float(x) for x in fdeps],
            "tofs": [float(x) for x in ftofs],
            "dvs": [float(x) for x in fdvs],
        }
        med_file.write_text(json.dumps(res_dict, indent=2))
        print(f"--> SAVED NEW MEDIUM CHAMPION: {fin_v:.4f}d (was {cur_fin:.4f}d) in {time.time()-t0:.1f}s!", flush=True)
    else:
        print(f"No improvement over {cur_fin:.4f}d in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
