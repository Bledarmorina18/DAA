"""Phase-Wait Dynamic Programming + 0.001d Polish on Easy Champion (111.7566d).
Explores deliberate wait offsets [+0.0, +0.02, +0.08, +0.25, +0.60, +1.10] at each leg
to hit downstream synodic minima (1.5-rev / 0.5-rev instead of 2.5-rev transfers).
"""
import json, sys, time, tempfile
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


def main():
    t0 = time.time()
    pr = load_prob('problems/easy.kttsp')
    opt = FastLambertSolver(pr, max_revs=20)
    data = json.load(open(project_root / "results" / "easy_best.json"))
    seq = list(data['sequence'])
    orig_fin = data['finish_day']
    exc_legs = {k for k in range(len(seq)-1) if data['dvs'][k] > 100.01}
    print(f"Loaded Easy champion: {orig_fin:.4f}d (exc_legs={sorted(exc_legs)})", flush=True)

    # Beam DP over time offsets!
    # At each leg k: from each state (t_ready, deps, tofs, dvs), try query at t_ready + dw for dw in offsets!
    offsets = [0.0, 0.03, 0.12, 0.35, 0.80]
    beam = [(0.0, [], [], [])]  # (t_ready, deps, tofs, dvs)
    beam_w = 14

    for k in range(len(seq) - 1):
        u, v = seq[k], seq[k+1]
        is_ex = k in exc_legs
        nxt = []
        # Deduplicate states with nearly identical ready time (within 0.04d)
        best_arr_k = 1e9
        for t_ready, deps, tofs, dvs in beam:
            for dw in offsets:
                tq = t_ready + dw
                # Skip huge waits if already well behind best arrival
                if tq > best_arr_k + 1.8:
                    continue
                r = opt.optimize_leg(u, v, tq, is_exception=is_ex, refine=False,
                                     max_dt_cut=None if len(nxt) < 3 else (best_arr_k + 2.2 - tq))
                if r is not None:
                    arr, dep, tof, dv = r
                    if arr < best_arr_k:
                        best_arr_k = arr
                    nxt.append((arr, deps + [dep], tofs + [tof], dvs + [dv]))
        nxt.sort(key=lambda x: x[0])
        # Keep diverse phases across [best_arr_k .. best_arr_k + 2.2d]!
        kept = []
        buckets = set()
        for st in nxt:
            b = round(st[0] / 0.12)
            if b not in buckets:
                buckets.add(b)
                kept.append(st)
                if len(kept) >= beam_w:
                    break
        beam = kept
        if k in (6, 17, 25, 35, 47):
            print(f"  Step {k:2d} ({u:2d}->{v:2d}): best_arr={beam[0][0]:.4f}d (spread={beam[-1][0]-beam[0][0]:.2f}d)", flush=True)

    print(f"\nPhase-Wait DP complete in {time.time()-t0:.1f}s! Top 5 raw finishes: {[round(b[0],4) for b in beam[:5]]}", flush=True)

    # Now polish top 3 DP states locally around DP's chosen departures!
    best_pol = None
    best_fin = orig_fin

    for rank, (raw_t, deps0, tofs0, dvs0) in enumerate(beam[:3]):
        # Refine each leg k around max(prev_arr, deps0[k] - 0.04) with +-0.04d local polish!
        cur_t = 0.0
        fdeps, ftofs, fdvs = [], [], []
        ok = True
        for k in range(len(seq) - 1):
            is_ex = k in exc_legs
            dv_lim = 600.0 if is_ex else 100.0
            # Search tight neighborhood around (deps0[k], tofs0[k]) AND greedy earliest from cur_t!
            t_target_arr = deps0[k] + tofs0[k]
            cand_r = opt.optimize_leg(seq[k], seq[k+1], max(cur_t, deps0[k] - 0.04), is_exception=is_ex, refine=True)
            # Also check if strict earliest cur_t is faster without breaking phase
            if cand_r is None:
                cand_r = opt.optimize_leg(seq[k], seq[k+1], cur_t, is_exception=is_ex, refine=True)
            if cand_r is None:
                ok = False; break
            fdeps.append(cand_r[1]); ftofs.append(cand_r[2]); fdvs.append(cand_r[3])
            cur_t = cand_r[0]
        if ok:
            print(f"  Rank {rank+1} DP->Polish: {raw_t:.4f}d -> {cur_t:.4f}d", flush=True)
            if cur_t < best_fin:
                best_fin = cur_t
                best_pol = (cur_t, fdeps, ftofs, fdvs)

    # Also test greedy 0.001d polish from DP state's departures directly via 0.008d tight local scan
    for rank, (raw_t, deps0, tofs0, dvs0) in enumerate(beam[:3]):
        cur_t = 0.0
        fdeps, ftofs, fdvs = [], [], []
        ok = True
        for k in range(len(seq) - 1):
            is_ex = k in exc_legs
            dv_lim = 600.0 if is_ex else 100.0
            u, v = seq[k], seq[k+1]
            tu, tv = opt.tomatoes[u], opt.tomatoes[v]
            best_c = (deps0[k] + tofs0[k], deps0[k], tofs0[k], dvs0[k])
            if deps0[k] < cur_t:
                r = opt.optimize_leg(u, v, cur_t, is_exception=is_ex, refine=True)
                if r is None: ok = False; break
                best_c = r
            else:
                # 0.001d polish strictly preserving target arrival window!
                d_lo = max(cur_t, deps0[k] - 0.010)
                for d in np.arange(d_lo, deps0[k] + 0.006, 0.001):
                    ri, vi = tu.eph(float(d))
                    for tf in np.arange(max(0.001, tofs0[k] - 0.010), tofs0[k] + 0.006, 0.001):
                        arr = float(d) + float(tf)
                        if arr >= best_c[0]: break
                        rj, vj = tv.eph(arr)
                        dv = opt.fast_eval(ri, vi, rj, vj, float(tf))
                        if dv <= dv_lim:
                            dv_o = float(pr.compute_transfer(u, v, float(d), float(tf)))
                            if dv_o <= dv_lim:
                                best_c = (arr, float(d), float(tf), dv_o)
            fdeps.append(best_c[1]); ftofs.append(best_c[2]); fdvs.append(best_c[3])
            cur_t = best_c[0]
        if ok:
            print(f"  Rank {rank+1} Strict-Window Polish: {cur_t:.4f}d", flush=True)
            if cur_t < best_fin:
                best_fin = cur_t
                best_pol = (cur_t, fdeps, ftofs, fdvs)

    if best_pol:
        fin, fdeps, ftofs, fdvs = best_pol
        exc_cnt = 0
        t_chk = 0.0
        for k in range(len(seq) - 1):
            assert fdeps[k] >= t_chk - 1e-12
            dv_off = float(pr.compute_transfer(seq[k], seq[k+1], fdeps[k], ftofs[k]))
            fdvs[k] = dv_off
            if dv_off > 100.0 + 1e-7: exc_cnt += 1
            assert dv_off <= 600.0 + 1e-7
            t_chk = fdeps[k] + ftofs[k]
        assert exc_cnt <= 5 and len(set(seq)) == 49
        res_dict = {
            "instance": "easy", "targets": 49, "finish_day": float(fin), "exceptions_used": int(exc_cnt),
            "decision_vector": [float(x) for x in fdeps] + [float(x) for x in ftofs] + [int(x) for x in seq],
            "sequence": [int(x) for x in seq], "departures": [float(x) for x in fdeps],
            "tofs": [float(x) for x in ftofs], "dvs": [float(x) for x in fdvs]
        }
        (project_root / "results" / "easy_best.json").write_text(json.dumps(res_dict, indent=2))
        print(f"\n--> SAVED NEW EASY PHASE-DP CHAMPION: {fin:.4f}d (was {orig_fin:.4f}d)!", flush=True)
    else:
        print(f"\nDid not beat {orig_fin:.4f}d.", flush=True)


if __name__ == "__main__":
    main()
