"""Phase 2 Medium Constrained Global SA V2 (using cached medium_tables.npz + nearest-finite fallback, 0s table load)."""
import json, math, random, sys, time, tempfile
from pathlib import Path
import numpy as np

project_root = Path(r"C:\Users\Bledar\Projects\keplerian-tomato-tsp")
sys.path.insert(0, str(project_root))

from src.official_utils import TomatoProblem
from src.fast_lambert import FastLambertSolver
from podium_medium_sa import load_prob, run_medium_sa, eval_exact_seq


def patch_finite_fallback(S, E_eff):
    S2 = np.array(S, dtype=np.float64)
    E2 = np.array(E_eff, dtype=np.float64)
    for mat in (S2, E2):
        # Where some epochs are finite and some are inf, fill inf with finite median + 0.35d!
        fin_mask = mat < 1e8
        any_fin = np.any(fin_mask, axis=2)
        all_fin = np.all(fin_mask, axis=2)
        u_idx, v_idx = np.where(any_fin & (~all_fin))
        for u, v in zip(u_idx, v_idx):
            vals = mat[u, v, fin_mask[u, v]]
            fill = float(np.median(vals)) + 0.35
            mat[u, v, ~fin_mask[u, v]] = fill
    return S2, E2


def make_medium_forward_seed(opt: FastLambertSolver, base_seq):
    a_km, inc = opt.a_km, opt.inc_deg
    l0 = [i for i in base_seq if a_km[i] < 6000 and inc[i] < 10]
    l90 = [i for i in base_seq if a_km[i] < 6000 and 80 < inc[i] < 100]
    l180 = [i for i in base_seq if a_km[i] < 6000 and inc[i] > 170]
    high = sorted([i for i in range(opt.n) if a_km[i] >= 6000], key=lambda i: inc[i], reverse=True)
    h180 = [i for i in high if inc[i] >= 177.5]
    lad2 = [i for i in high if 92.5 < inc[i] < 177.5]
    h90  = [i for i in high if 88.0 <= inc[i] <= 92.5]
    lad1 = [i for i in high if 2.5 < inc[i] < 88.0]
    h0   = [i for i in high if inc[i] <= 2.5]
    return l180 + h180 + lad2 + h90[:10] + l90 + h90[10:] + lad1 + h0 + l0


def main():
    t0 = time.time()
    print("=== PHASE 2 MEDIUM V2 FAST CONSTRAINED SA (181 TARGETS) ===", flush=True)
    tmp_p = load_prob('problems/medium.kttsp')
    try:
        pr = TomatoProblem(str(tmp_p), max_revs=20)
        opt = FastLambertSolver(pr, max_revs=20)
    finally:
        if tmp_p.exists(): tmp_p.unlink()

    d = np.load(project_root / "scratch" / "medium_tables.npz")
    S, E_eff = patch_finite_fallback(d['S'], d['E_eff'])
    print(f"Loaded & patched medium_tables.npz in {time.time()-t0:.1f}s!", flush=True)

    data = json.load(open(project_root / "results" / "medium_best.json"))
    orig_seq = list(data['sequence'])
    fwd_seed = make_medium_forward_seed(opt, orig_seq)

    from podium_medium_sa import score_tour
    for idx_s, s in enumerate([orig_seq, orig_seq[::-1], fwd_seed]):
        sc, mn = score_tour(s, S, E_eff, opt.ideal_dv_lb)
        print(f"  Seed #{idx_s}: table={sc:.2f}d (mand={mn})", flush=True)

    # Also test SA from orig_seq (REVERSE) and fwd_seed separately!
    pool = run_medium_sa(opt, S, E_eff, [orig_seq, orig_seq[::-1], fwd_seed], n_chains=20, steps=25000)

    print(f"\nEvaluating top {min(12, len(pool))} Medium SA tours with EXACT FastLambertSolver...", flush=True)
    exact_cands = []
    for idx, (tab_s, seq) in enumerate(pool[:12]):
        mand_ex = set()
        ct = 0.0
        ok = True
        durs = []
        for k in range(len(seq) - 1):
            r = opt.optimize_leg(seq[k], seq[k+1], ct, is_exception=False, refine=False)
            if r is None:
                r = opt.optimize_leg(seq[k], seq[k+1], ct, is_exception=True, refine=False)
                if r is None:
                    ok = False; break
                mand_ex.add(k)
            durs.append((r[0] - ct, k))
            ct = r[0]
        if not ok or len(mand_ex) > 5:
            continue
        rem = 5 - len(mand_ex)
        if rem == 0:
            exact_cands.append((ct, seq, mand_ex))
            print(f"  Cand #{idx+1:2d} (table={tab_s:.2f}d): exact={ct:.4f}d (5 mand)", flush=True)
        else:
            durs_free = sorted([x for x in durs if x[1] not in mand_ex], reverse=True)
            best_sub = (ct, mand_ex)
            for _, ex5 in durs_free[:3]:
                ex_set = mand_ex | {ex5}
                r5 = eval_exact_seq(opt, seq, ex_set, refine=False)
                if r5 and r5[0] < best_sub[0]:
                    best_sub = (r5[0], ex_set)
            exact_cands.append((best_sub[0], seq, best_sub[1]))
            print(f"  Cand #{idx+1:2d} (table={tab_s:.2f}d): exact={best_sub[0]:.4f}d (exc={sorted(best_sub[1])})", flush=True)

    exact_cands.sort(key=lambda x: x[0])
    cur_champ_path = project_root / "results" / "medium_best.json"
    cur_best = json.load(open(cur_champ_path))['finish_day']
    best_pol = None

    print(f"\nPolishing top 4 at 0.001d...", flush=True)
    for rank, (raw_t, seq, ex_set) in enumerate(exact_cands[:4]):
        pol = eval_exact_seq(opt, seq, ex_set, refine=True)
        if pol:
            print(f"  Rank {rank+1}: raw={raw_t:.4f}d -> POLISHED={pol[0]:.4f}d", flush=True)
            if pol[0] < cur_best:
                cur_best = pol[0]
                best_pol = (pol[0], seq, pol[1], pol[2], pol[3], ex_set)

    if best_pol:
        fin, seq, deps, tofs, dvs, ex_set = best_pol
        exc_cnt = 0
        for k in range(len(seq) - 1):
            dv_off = float(pr.compute_transfer(seq[k], seq[k+1], deps[k], tofs[k]))
            dvs[k] = dv_off
            if dv_off > 100.0 + 1e-7: exc_cnt += 1
            assert dv_off <= 600.0 + 1e-7
        assert exc_cnt <= 5 and len(set(seq)) == 181
        res_dict = {
            "instance": "medium", "targets": 181, "finish_day": float(fin), "exceptions_used": int(exc_cnt),
            "decision_vector": [float(x) for x in deps] + [float(x) for x in tofs] + [int(x) for x in seq],
            "sequence": [int(x) for x in seq], "departures": [float(x) for x in deps],
            "tofs": [float(x) for x in tofs], "dvs": [float(x) for x in dvs]
        }
        cur_champ_path.write_text(json.dumps(res_dict, indent=2))
        print(f"\n--> SAVED NEW MEDIUM SA V2 CHAMPION: {fin:.4f}d in {time.time()-t0:.1f}s!", flush=True)
    else:
        print(f"\nBest did not beat {cur_best:.4f}d in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
