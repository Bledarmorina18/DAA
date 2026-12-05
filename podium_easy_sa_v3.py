"""Phase 1 Easy V3: Fix 6.0d cap in cached easy_tables_v2.npz + 1.2M fast adj600-indexed valid SA + 0.001d Polish."""
import json, math, multiprocessing as mp, random, sys, time, tempfile
from pathlib import Path
import numpy as np

project_root = Path(r"C:\Users\Bledar\Projects\keplerian-tomato-tsp")
sys.path.insert(0, str(project_root))

from src.official_utils import TomatoProblem
from src.fast_lambert import FastLambertSolver
from podium_easy_sa import make_reverse_seed

_G_OPT = None

def _init_w(prob_path):
    global _G_OPT
    pr = TomatoProblem(prob_path, max_revs=20)
    _G_OPT = FastLambertSolver(pr, max_revs=20)

def _worker_rung(args):
    u, v, std_epochs = args
    opt = _G_OPT
    out = []
    for ei, te in enumerate(std_epochs):
        r = opt.optimize_leg(u, v, float(te), is_exception=False, refine=False, max_dt_cut=None)
        out.append((ei, (r[0] - float(te)) if r is not None else np.inf))
    return u, v, out


def load_prob(f, min_tof=0.001, max_t=250.0):
    lines = open(f).readlines()
    with tempfile.NamedTemporaryFile('w', suffix='.kttsp', delete=False) as tf:
        p = Path(tf.name)
        for l in lines:
            tf.write(f'p kttsp 0.0 {min_tof} {max_t} 100.0\n' if l.startswith('p ') else l)
    return p


def load_or_patch_tables(opt: FastLambertSolver, tmp_prob_path: str):
    v3_path = project_root / "scratch" / "easy_tables_v3.npz"
    if v3_path.exists():
        d = np.load(v3_path)
        print("Loaded cached easy_tables_v3.npz!", flush=True)
        return d['S'], d['E_eff'], d['std_epochs'], d['exc_epochs']

    v2_path = project_root / "scratch" / "easy_tables_v2.npz"
    d = np.load(v2_path)
    S = np.array(d['S'], dtype=np.float64)
    E_eff = np.array(d['E_eff'], dtype=np.float64)
    std_epochs = np.array(d['std_epochs'], dtype=np.float64)
    exc_epochs = np.array(d['exc_epochs'], dtype=np.float64)

    # Recompute ALL High-High std pairs with cap=None so 6.5-8.5d legs are NEVER pruned to inf!
    patch_pairs = [(u, v, std_epochs) for u in range(opt.n) for v in range(opt.n)
                   if u != v and opt.ideal_dv_lb[u, v] <= 100.0 and opt.a_km[u] >= 6000 and opt.a_km[v] >= 6000]
    t0 = time.time()
    print(f"Patching {len(patch_pairs)} High-High std pairs with cap=None (4 cores)...", flush=True)
    with mp.Pool(processes=4, initializer=_init_w, initargs=(tmp_prob_path,)) as pool:
        for u, v, out in pool.imap_unordered(_worker_rung, patch_pairs, chunksize=4):
            for ei, val in out:
                S[u, v, ei] = val
    E_eff = np.minimum(E_eff, np.stack([S[:, :, 0], S[:, :, 4], S[:, :, 7], S[:, :, 11]], axis=2))
    np.savez_compressed(v3_path, S=S, E_eff=E_eff, std_epochs=std_epochs, exc_epochs=exc_epochs)
    print(f"Saved easy_tables_v3.npz in {time.time()-t0:.1f}s!", flush=True)
    return S, E_eff, std_epochs, exc_epochs


def score_tour(seq, S, E_eff, lb_mat):
    n_legs = len(seq) - 1
    t = 0.0
    std_dts = [0.0] * n_legs
    exc_dts = [0.0] * n_legs
    mand = 0
    for k in range(n_legs):
        u, v = seq[k], seq[k+1]
        if lb_mat[u, v] > 600.0:
            return 1e9, 99
        bs = min(11, int(t * 0.1 + 0.5))
        be = min(3, int(t * 0.0285 + 0.5))
        ds = S[u, v, bs]
        de = E_eff[u, v, be]
        if ds > 1e8:
            if de > 1e8:
                return 1e9, 99
            mand += 1
            if mand > 5:
                return 1e9, mand
            std_dts[k] = de
            exc_dts[k] = de
            t += de
        else:
            std_dts[k] = ds
            exc_dts[k] = de
            t += ds
    free = 5 - mand
    saved = 0.0
    if free > 0:
        gains = sorted((std_dts[k] - exc_dts[k] for k in range(n_legs)
                        if std_dts[k] < 1e8 and exc_dts[k] < std_dts[k]), reverse=True)
        saved = sum(gains[:free])
    return t - saved, mand


def run_fast_sa(opt: FastLambertSolver, S, E_eff, seeds, n_chains=40, steps=30000):
    rng = random.Random(2026)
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

    for idx_s, s in enumerate(seeds):
        sc, mn = score_tour(s, S, E_eff, lb)
        print(f"  Seed #{idx_s}: table_score={sc:.2f}d (mand={mn})", flush=True)

    pool = []
    seen = set()

    for ch in range(n_chains):
        seq = list(seeds[ch % len(seeds)])
        cur_s, _ = score_tour(seq, S, E_eff, lb)
        if cur_s > 1e8:
            seq = list(seeds[0])
            cur_s, _ = score_tour(seq, S, E_eff, lb)
        best_s, best_seq = cur_s, list(seq)

        T0, T1 = 3.5, 0.02
        for st in range(steps):
            T = T0 * ((T1 / T0) ** (st / steps))
            mv = rng.random()
            cand = None

            if mv < 0.28:
                grp = rng.choice(c_groups)
                idxs = [idx for idx, nd in enumerate(seq) if nd in grp]
                if len(idxs) >= 2:
                    a, b = rng.sample(idxs, 2)
                    cand = list(seq)
                    cand[a], cand[b] = cand[b], cand[a]
            elif mv < 0.65:
                pos = [0] * n
                for idx_p, nd in enumerate(seq):
                    pos[nd] = idx_p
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
            elif mv < 0.94:
                if rng.random() < 0.3:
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
                    for idx_p, nd in enumerate(rem):
                        pos_r[nd] = idx_p
                    s0, s1 = seg[0], seg[-1]
                    p_cands = []
                    if rem[0] in adj600_set[s1]:
                        p_cands.append(0)
                    if s0 in adj600_set[rem[-1]]:
                        p_cands.append(len(rem))
                    for u in adj600[s0]:
                        pr_u = pos_r[u]
                        if 0 <= pr_u < len(rem) - 1 and rem[pr_u + 1] in adj600_set[s1]:
                            p_cands.append(pr_u + 1)
                    if p_cands:
                        p = rng.choice(p_cands)
                        if rng.random() < 0.4:
                            seg = seg[::-1]
                        cand = rem[:p] + seg + rem[p:]
            else:
                cand = seq[::-1]

            if cand is None:
                continue
            ns, mand = score_tour(cand, S, E_eff, lb)
            if mand <= 5 and ns < 1e8:
                delta = ns - cur_s
                if delta <= 0 or rng.random() < math.exp(-delta / T):
                    seq = cand
                    cur_s = ns
                    if ns < best_s:
                        best_s = ns
                        best_seq = list(cand)

        if best_s < 1e8:
            t_s = tuple(best_seq)
            if t_s not in seen:
                seen.add(t_s)
                pool.append((best_s, best_seq))

    pool.sort(key=lambda x: x[0])
    print(f"SA complete ({n_chains*steps:,} steps): {len(pool)} distinct valid tours! Top 12: {[round(x[0], 2) for x in pool[:12]]}", flush=True)
    return pool


def eval_exact_seq(opt: FastLambertSolver, seq, exc_set, refine=False):
    ct = 0.0
    deps, tofs, dvs = [], [], []
    for k in range(len(seq) - 1):
        r = opt.optimize_leg(seq[k], seq[k+1], ct, is_exception=(k in exc_set), refine=refine)
        if r is None:
            return None
        deps.append(r[1]); tofs.append(r[2]); dvs.append(r[3])
        ct = r[0]
    return ct, deps, tofs, dvs


def main():
    t_wall0 = time.time()
    print("=== PHASE 1 EASY V3 FAST CONSTRAINED SA (49 TARGETS) ===", flush=True)
    tmp_p = load_prob('problems/easy.kttsp')
    try:
        pr = TomatoProblem(str(tmp_p), max_revs=20)
        opt = FastLambertSolver(pr, max_revs=20)
        data = json.load(open(project_root / "results" / "easy_best.json"))
        orig_seq = list(data['sequence'])
        S, E_eff, _, _ = load_or_patch_tables(opt, str(tmp_p))
    finally:
        if tmp_p.exists():
            tmp_p.unlink()

    rev_seed = make_reverse_seed(opt, orig_seq)
    seeds = [orig_seq, orig_seq[::-1], rev_seed, rev_seed[::-1]]
    pool = run_fast_sa(opt, S, E_eff, seeds, n_chains=40, steps=30000)

    print(f"\nEvaluating top {min(25, len(pool))} SA discoveries with EXACT FastLambertSolver...", flush=True)
    exact_cands = []
    for idx, (tab_s, seq) in enumerate(pool[:25]):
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
            for _, ex5 in durs_free[:4]:
                ex_set = mand_ex | {ex5}
                r5 = eval_exact_seq(opt, seq, ex_set, refine=False)
                if r5 and r5[0] < best_sub[0]:
                    best_sub = (r5[0], ex_set)
            exact_cands.append((best_sub[0], seq, best_sub[1]))
            print(f"  Cand #{idx+1:2d} (table={tab_s:.2f}d): exact={best_sub[0]:.4f}d (exc={sorted(best_sub[1])})", flush=True)

    exact_cands.sort(key=lambda x: x[0])
    cur_champ_path = project_root / "results" / "easy_best.json"
    cur_best = json.load(open(cur_champ_path))['finish_day']
    best_pol = None

    print(f"\nPolishing top 8 at 0.001d...", flush=True)
    for rank, (raw_t, seq, ex_set) in enumerate(exact_cands[:8]):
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
        print(f"\n--> SAVED NEW EASY V3 CHAMPION: {fin:.4f}d in {time.time()-t_wall0:.1f}s!", flush=True)
    else:
        print(f"\nBest did not beat {cur_best:.4f}d in {time.time()-t_wall0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
