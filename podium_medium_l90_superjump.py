"""Test Easy-style 25-40 deg Intra-High Superjump + L90 Reversal Loop on Medium champion."""
import json, math, sys, time, tempfile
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
        for l in lines: tf.write('p kttsp 0.0 0.001 400.0 100.0\n' if l.startswith('p ') else l)
    pr = TomatoProblem(str(p), max_revs=20); p.unlink()
    return pr


def main():
    t0 = time.time()
    pr = load_prob('problems/medium.kttsp')
    opt = FastLambertSolver(pr, max_revs=20)
    a_km, inc = opt.a_km, opt.inc_deg

    med_file = project_root / "results" / "medium_best.json"
    d = json.load(open(med_file))
    orig_seq = list(d['sequence'])
    cur_fin = d['finish_day']
    orig_deps, orig_tofs, orig_dvs = d['departures'], d['tofs'], d['dvs']
    print(f"Loaded Medium champion: {cur_fin:.4f}d", flush=True)

    # Find crossing indices in orig_seq:
    cross_all = [k for k in range(len(orig_seq)-1) if abs(a_km[orig_seq[k]] - a_km[orig_seq[k+1]]) > 5000]
    assert len(cross_all) == 4, f"Expected 4 crossings, got {cross_all}"
    # Identify L90 block: between cross_all[1]+1 and cross_all[2] (inclusive)!
    c_in, c_out = cross_all[1], cross_all[2]
    l90_block = orig_seq[c_in+1 : c_out+1]
    assert all(a_km[x] < 6000 and 80 < inc[x] < 100 for x in l90_block)

    # Remove L90 -> get continuous High chain mid-section!
    base_no_l90 = orig_seq[:c_in+1] + orig_seq[c_out+1:]
    # Find High window [i_lo .. i_hi] around 90 deg (|inc - 90| <= 24 deg)
    # In base_no_l90, High nodes go monotonically (either 0->180 or 180->0) around L90!
    idx_66 = [k for k, nd in enumerate(base_no_l90) if a_km[nd] >= 6000 and 65.0 <= inc[nd] <= 115.0]
    lo_band, hi_band = min(idx_66), max(idx_66)
    print(f"Medium [65..115 deg] High window in base_no_l90: [{lo_band}..{hi_band}] ({hi_band-lo_band+1} nodes)", flush=True)

    # Map ready times in orig_seq up to lo_band:
    # Since lo_band <= c_in, ready time at base_no_l90[k] == orig ready time for k <= c_in!
    t_ready = [0.0]
    for k in range(c_in + 1):
        t_ready.append(orig_deps[k] + orig_tofs[k])

    # Try superjump: enter reversed segment [i_a .. i_b] inside [lo_band .. hi_band]
    # Tour segment: ... -> u_before(i_a-1) -> [5th exc: jump to i_b] -> reversed(i_b .. i_a) -> [cross IN L90] -> L90 -> [cross OUT L90] -> v_after(i_b+1) ...
    # Valid when |inc[i_a-1] - inc[i_b]| <= 45 deg, |inc[i_a] - 90| <= 23 deg, |inc[i_b+1] - 90| <= 23 deg!
    best_cand = None
    best_raw = cur_fin

    # Also test: standard reversal without moving outside c_in! Just scan key offsets!
    for i_a in range(lo_band + 2, c_in - 1, 2):
        u_pre = base_no_l90[i_a - 1]
        if abs(inc[base_no_l90[i_a]] - 90.0) > 22.0:
            continue
        for i_b in range(c_in + 2, hi_band, 2):
            v_post = base_no_l90[i_b + 1]
            if abs(inc[v_post] - 90.0) > 22.0:
                continue
            if abs(inc[u_pre] - inc[base_no_l90[i_b]]) > 45.0:
                continue
            cand_sq = base_no_l90[:i_a] + base_no_l90[i_a:i_b+1][::-1] + l90_block + base_no_l90[i_b+1:]
            # Crossings in cand_sq + 5th exc at (i_a - 1):
            c_idx = {k for k in range(len(cand_sq)-1) if abs(a_km[cand_sq[k]] - a_km[cand_sq[k+1]]) > 5000}
            ex_set = c_idx | {i_a - 1}
            if len(ex_set) > 5:
                continue
            ct = t_ready[i_a - 1]
            ok = True
            # First test just up to v_post + 3 legs (prune fast!)
            end_probe = min(len(cand_sq) - 1, i_b + 1 + len(l90_block) + 3)
            for k in range(i_a - 1, end_probe):
                r = opt.optimize_leg(cand_sq[k], cand_sq[k+1], ct, is_exception=(k in ex_set), refine=False, max_dt_cut=4.8)
                if r is None: ok = False; break
                ct = r[0]
            if not ok: continue
            # Compare against orig time at cand_sq[end_probe]!
            # Full suffix eval if promising
            for k in range(end_probe, len(cand_sq) - 1):
                r = opt.optimize_leg(cand_sq[k], cand_sq[k+1], ct, is_exception=(k in ex_set), refine=False)
                if r is None: ok = False; break
                ct = r[0]
                if ct >= best_raw + 1.5: ok = False; break
            if ok:
                print(f"  Superjump ({i_a-1}->rev->{i_b}->L90->{i_b+1}): raw={ct:.4f}d", flush=True)
                if ct < best_raw:
                    best_raw = ct
                    best_cand = (ct, cand_sq, ex_set)

    if best_cand:
        raw_t, cand_sq, ex_set = best_cand
        print(f"\nPolishing winning Superjump (raw={raw_t:.4f}d) at 0.001d...", flush=True)
        ct = 0.0
        fdeps, ftofs, fdvs = [], [], []
        for k in range(len(cand_sq) - 1):
            r = opt.optimize_leg(cand_sq[k], cand_sq[k+1], ct, is_exception=(k in ex_set), refine=True)
            fdeps.append(r[1]); ftofs.append(r[2]); fdvs.append(r[3])
            ct = r[0]
        if ct < cur_fin:
            exc_cnt = 0
            for k in range(len(cand_sq) - 1):
                dv_off = float(pr.compute_transfer(cand_sq[k], cand_sq[k+1], fdeps[k], ftofs[k]))
                fdvs[k] = dv_off
                if dv_off > 100.0 + 1e-7: exc_cnt += 1
                assert dv_off <= 600.0 + 1e-7
            assert exc_cnt <= 5 and len(set(cand_sq)) == 181
            res_dict = {
                "instance": "medium", "targets": 181, "finish_day": float(ct), "exceptions_used": int(exc_cnt),
                "decision_vector": [float(x) for x in fdeps] + [float(x) for x in ftofs] + [int(x) for x in cand_sq],
                "sequence": [int(x) for x in cand_sq], "departures": [float(x) for x in fdeps],
                "tofs": [float(x) for x in ftofs], "dvs": [float(x) for x in fdvs]
            }
            med_file.write_text(json.dumps(res_dict, indent=2))
            print(f"--> SAVED NEW MEDIUM SUPERJUMP CHAMPION: {ct:.4f}d (was {cur_fin:.4f}d) in {time.time()-t0:.1f}s!", flush=True)
    else:
        print(f"No superjump beat {cur_fin:.4f}d in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
