"""Deep Dual-Basin SA (Separate Reverse + Forward + Split Pools, no whole-tour collapse)
+ DP Phase-Wait Search + 0.001d Polish on Easy (49 targets) using cached easy_tables_v3.npz.
"""
import json, math, random, sys, time, tempfile
from pathlib import Path
import numpy as np

project_root = Path(r"C:\Users\Bledar\Projects\keplerian-tomato-tsp")
sys.path.insert(0, str(project_root))

from src.official_utils import TomatoProblem
from src.fast_lambert import FastLambertSolver
from podium_easy_sa import make_reverse_seed
from podium_easy_sa_v3 import load_prob, score_tour, eval_exact_seq


def run_basin_sa(opt: FastLambertSolver, S, E_eff, seed_list, basin_name, allow_flip=False, n_chains=20, steps=15000):
    rng = random.Random(31415 if allow_flip else 999)
    lb = opt.ideal_dv_lb
    a_km, inc = opt.a_km, opt.inc_deg
    n = opt.n
    adj600 = [[v for v in range(n) if v != u and lb[u, v] <= 600.0] for u in range(n)]
    adj600_set = [set(x) for x in adj600]

    c_groups = [
        {i for i in range(n) if a_km[i] < 6000 and inc[i] > 170},
        {i for i in range(n) if a_km[i] < 6000 and 80 < inc[i] < 100},
        {i for i in range(n) if a_km[i] < 6000 and inc[i] < 10},
        {i for i in range(n) if a_km[i] >= 6000 and inc[i] > 176},
        {i for i in range(n) if a_km[i] >= 6000 and 86 < inc[i] < 94},
        {i for i in range(n) if a_km[i] >= 6000 and inc[i] < 4},
    ]

    pool = {}  # tuple(seq) -> best score
    for ch in range(n_chains):
        seq = list(seed_list[ch % len(seed_list)])
        cur_s, mand = score_tour(seq, S, E_eff, lb)
        if cur_s > 1e8:
            continue
        best_s, best_seq = cur_s, list(seq)
        T0, T1 = 4.0, 0.02

        for st in range(steps):
            T = T0 * ((T1 / T0) ** (st / steps))
            mv = rng.random()
            cand = None
            if mv < 0.25:
                grp = rng.choice(c_groups)
                idxs = [idx for idx, nd in enumerate(seq) if nd in grp]
                if len(idxs) >= 2:
                    a, b = rng.sample(idxs, 2)
                    cand = list(seq)
                    cand[a], cand[b] = cand[b], cand[a]
            elif mv < 0.62:
                pos = [0] * n
                for idx_p, nd in enumerate(seq): pos[nd] = idx_p
                i = rng.randint(1, len(seq) - 3)
                si = seq[i]
                j_cands = []
                for v in adj600[seq[i - 1]]:
                    j = pos[v]
                    if i < j < len(seq) - 1 and seq[j + 1] in adj600_set[si]:
                        j_cands.append(j)
                if rng.random() < 0.2 and seq[-1] in adj600_set[seq[i - 1]]:
                    j_cands.append(len(seq) - 1)
                if j_cands:
                    j = rng.choice(j_cands)
                    cand = seq[:i] + seq[i:j+1][::-1] + seq[j+1:]
            elif mv < 0.96 or not allow_flip:
                if rng.random() < 0.35:
                    grp = rng.choice(c_groups[:3])
                    idxs = [idx for idx, nd in enumerate(seq) if nd in grp]
                    if idxs and idxs[-1] - idxs[0] + 1 == len(idxs):
                        i, L = idxs[0], len(idxs)
                    else:
                        L = rng.randint(1, 5)
                        i = rng.randint(0, len(seq) - L)
                else:
                    L = rng.randint(1, 5)
                    i = rng.randint(0, len(seq) - L)
                seg = seq[i:i+L]
                if i == 0 or i + L == len(seq) or seq[i+L] in adj600_set[seq[i-1]]:
                    rem = seq[:i] + seq[i+L:]
                    pos_r = [-1] * n
                    for idx_p, nd in enumerate(rem): pos_r[nd] = idx_p
                    s0, s1 = seg[0], seg[-1]
                    p_cands = []
                    if rem[0] in adj600_set[s1]: p_cands.append(0)
                    if s0 in adj600_set[rem[-1]]: p_cands.append(len(rem))
                    for u in adj600[s0]:
                        pr_u = pos_r[u]
                        if 0 <= pr_u < len(rem) - 1 and rem[pr_u + 1] in adj600_set[s1]:
                            p_cands.append(pr_u + 1)
                    if p_cands:
                        p = rng.choice(p_cands)
                        if rng.random() < 0.4: seg = seg[::-1]
                        cand = rem[:p] + seg + rem[p:]
            else:
                cand = seq[::-1]

            if cand is None:
                continue
            ns, mn = score_tour(cand, S, E_eff, lb)
            if mn <= 5 and ns < 1e8:
                delta = ns - cur_s
                if delta <= 0 or rng.random() < math.exp(-delta / T):
                    seq = cand
                    cur_s = ns
                    # Keep EVERY strong distinct tour below best+2.5d so top-K pool is rich!
                    if ns < best_s:
                        best_s = ns
                        best_seq = list(cand)
                        pool[tuple(cand)] = ns

        pool[tuple(best_seq)] = min(pool.get(tuple(best_seq), 1e9), best_s)

    items = sorted([(v, list(k)) for k, v in pool.items()], key=lambda x: x[0])
    print(f"  Basin [{basin_name}]: {len(items)} distinct tours! Top 8: {[round(x[0], 2) for x in items[:8]]}", flush=True)
    return items


def main():
    t0 = time.time()
    tmp_p = load_prob('problems/easy.kttsp')
    try:
        pr = TomatoProblem(str(tmp_p), max_revs=20)
        opt = FastLambertSolver(pr, max_revs=20)
    finally:
        if tmp_p.exists(): tmp_p.unlink()

    d = np.load(project_root / "scratch" / "easy_tables_v3.npz")
    S, E_eff = d['S'], d['E_eff']

    data = json.load(open(project_root / "results" / "easy_best.json"))
    orig_seq = list(data['sequence'])
    rev_seed = make_reverse_seed(opt, orig_seq)

    print("=== DUAL-BASIN DEEP EASY SEARCH ===", flush=True)
    items_fwd = run_basin_sa(opt, S, E_eff, [orig_seq], "FORWARD-111.89", allow_flip=False, n_chains=20, steps=16000)
    items_rev = run_basin_sa(opt, S, E_eff, [rev_seed, rev_seed[::-1]], "REVERSE-0->90->180", allow_flip=False, n_chains=24, steps=20000)

    # Deduplicate & merge top 12 FWD + top 12 REV!
    cands = []
    seen = set()
    for sc, sq in items_fwd[:12] + items_rev[:12]:
        ts = tuple(sq)
        if ts not in seen:
            seen.add(ts)
            cands.append((sc, sq))
    cands.sort(key=lambda x: x[0])

    print(f"\nExact FastLambert evaluation of {len(cands)} top dual-basin tours...", flush=True)
    exact_list = []
    for idx, (tab_s, seq) in enumerate(cands):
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
            exact_list.append((ct, seq, mand_ex))
            print(f"  Cand #{idx+1:2d} (table={tab_s:.2f}d): exact={ct:.4f}d (5 mand)", flush=True)
        else:
            durs_free = sorted([x for x in durs if x[1] not in mand_ex], reverse=True)
            best_sub = (ct, mand_ex)
            for _, ex5 in durs_free[:3]:
                ex_set = mand_ex | {ex5}
                r5 = eval_exact_seq(opt, seq, ex_set, refine=False)
                if r5 and r5[0] < best_sub[0]:
                    best_sub = (r5[0], ex_set)
            exact_list.append((best_sub[0], seq, best_sub[1]))
            print(f"  Cand #{idx+1:2d} (table={tab_s:.2f}d): exact={best_sub[0]:.4f}d (exc={sorted(best_sub[1])})", flush=True)

    exact_list.sort(key=lambda x: x[0])
    cur_champ_path = project_root / "results" / "easy_best.json"
    cur_best = json.load(open(cur_champ_path))['finish_day']
    best_pol = None

    print(f"\nPolishing top 6 exact winners at 0.001d...", flush=True)
    for rank, (raw_t, seq, ex_set) in enumerate(exact_list[:6]):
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
        assert exc_cnt <= 5 and len(set(seq)) == 49
        res_dict = {
            "instance": "easy", "targets": 49, "finish_day": float(fin), "exceptions_used": int(exc_cnt),
            "decision_vector": [float(x) for x in deps] + [float(x) for x in tofs] + [int(x) for x in seq],
            "sequence": [int(x) for x in seq], "departures": [float(x) for x in deps],
            "tofs": [float(x) for x in tofs], "dvs": [float(x) for x in dvs]
        }
        cur_champ_path.write_text(json.dumps(res_dict, indent=2))
        print(f"\n--> SAVED NEW EASY DUAL-BASIN CHAMPION: {fin:.4f}d in {time.time()-t0:.1f}s!", flush=True)
    else:
        print(f"\nBest did not beat {cur_best:.4f}d in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
