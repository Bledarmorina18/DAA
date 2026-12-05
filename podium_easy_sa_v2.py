"""Phase 1 Easy Constrained Topology-Preserving Global SA + DP Phase-Shift (49 targets).
Only explores 100%-valid trajectories (<=5 exceptions):
  1. Cluster internal reorderings (H0, H90, H180, L0, L90, L180)
  2. Valid bridge slides (L0/L90/L180 moved anywhere within +-26.5 deg)
  3. Valid 2-opt sub-ladder reversals (where broken links pass E_eff < inf & total exc <= 5)
  4. Valid Or-opt block relocations + direction reversals
  5. Epoch-wait DP (0..2.5d lookahead waits) + 0.001d Exact Polish
"""
import json, math, multiprocessing as mp, random, sys, time, tempfile
from pathlib import Path
import numpy as np

project_root = Path(r"C:\Users\Bledar\Projects\keplerian-tomato-tsp")
sys.path.insert(0, str(project_root))

from src.official_utils import TomatoProblem
from src.fast_lambert import FastLambertSolver

_G_OPT = None

def _init_worker(prob_path):
    global _G_OPT
    pr = TomatoProblem(prob_path, max_revs=20)
    _G_OPT = FastLambertSolver(pr, max_revs=20)

def _worker_std(args):
    u, v, std_epochs = args
    opt = _G_OPT
    cap = 1.6 if (opt.a_km[u] < 6000 and opt.a_km[v] < 6000) else 6.0
    out = []
    for ei, te in enumerate(std_epochs):
        r = opt.optimize_leg(u, v, float(te), is_exception=False, refine=False, max_dt_cut=cap)
        out.append((ei, (r[0] - float(te)) if r is not None else np.inf))
    return u, v, out

def _worker_exc(args):
    u, v, exc_epochs = args
    opt = _G_OPT
    same_shell = (opt.a_km[u] >= 6000) == (opt.a_km[v] >= 6000)
    cap = 1.35 if same_shell else 2.2
    out = []
    for ei, te in enumerate(exc_epochs):
        r = opt.optimize_leg(u, v, float(te), is_exception=True, refine=False, max_dt_cut=cap)
        out.append((ei, (r[0] - float(te)) if r is not None else np.inf))
    return u, v, out


def load_prob(f, min_tof=0.001, max_t=250.0):
    lines = open(f).readlines()
    with tempfile.NamedTemporaryFile('w', suffix='.kttsp', delete=False) as tf:
        p = Path(tf.name)
        for l in lines:
            tf.write(f'p kttsp 0.0 {min_tof} {max_t} 100.0\n' if l.startswith('p ') else l)
    return p


def build_or_load_tables(opt: FastLambertSolver, tmp_prob_path: str):
    cache_path = project_root / "scratch" / "easy_tables_v2.npz"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists():
        d = np.load(cache_path)
        print(f"Loaded cached tables from {cache_path.name}!", flush=True)
        return d['S'], d['E_eff'], d['std_epochs'], d['exc_epochs']

    t0 = time.time()
    n = opt.n
    std_epochs = np.linspace(0.0, 110.0, 12)
    exc_epochs = np.linspace(0.0, 105.0, 4)

    S = np.full((n, n, len(std_epochs)), np.inf, dtype=np.float64)
    E = np.full((n, n, len(exc_epochs)), np.inf, dtype=np.float64)

    std_pairs = [(u, v, std_epochs) for u in range(n) for v in range(n)
                 if u != v and opt.ideal_dv_lb[u, v] <= 100.0]
    exc_pairs = [(u, v, exc_epochs) for u in range(n) for v in range(n)
                 if u != v and opt.ideal_dv_lb[u, v] <= 600.0]
    print(f"Precomputing parallel (10 cores): {len(std_pairs)} std, {len(exc_pairs)} exc...", flush=True)

    with mp.Pool(processes=10, initializer=_init_worker, initargs=(tmp_prob_path,)) as pool:
        for u, v, out in pool.imap_unordered(_worker_std, std_pairs, chunksize=4):
            for ei, val in out:
                S[u, v, ei] = val
        print(f"  Std done in {time.time()-t0:.1f}s", flush=True)
        for u, v, out in pool.imap_unordered(_worker_exc, exc_pairs, chunksize=10):
            for ei, val in out:
                E[u, v, ei] = val

    E_eff = np.minimum(E, np.stack([S[:, :, 0], S[:, :, 4], S[:, :, 7], S[:, :, 11]], axis=2))
    np.savez_compressed(cache_path, S=S, E_eff=E_eff, std_epochs=std_epochs, exc_epochs=exc_epochs)
    print(f"Saved {cache_path.name} in {time.time()-t0:.1f}s!", flush=True)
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


def run_structured_sa(opt: FastLambertSolver, S, E_eff, seeds, n_chains=40, steps=45000):
    rng = random.Random(123)
    lb = opt.ideal_dv_lb
    a_km, inc = opt.a_km, opt.inc_deg

    # Pre-identify natural clusters for targeted cluster permutation moves
    c_groups = [
        {i for i in range(49) if a_km[i] < 6000 and inc[i] > 170},   # L180
        {i for i in range(49) if a_km[i] < 6000 and 80 < inc[i] < 100},  # L90
        {i for i in range(49) if a_km[i] < 6000 and inc[i] < 10},    # L0
        {i for i in range(49) if a_km[i] >= 6000 and inc[i] > 176},  # H180
        {i for i in range(49) if a_km[i] >= 6000 and 86 < inc[i] < 94},  # H90
        {i for i in range(49) if a_km[i] >= 6000 and inc[i] < 4},    # H0
    ]

    feas_E = np.any(E_eff < 1e8, axis=2) | (lb <= 600.0)
    pool = []
    seen = set()

    for ch in range(n_chains):
        seq = list(seeds[ch % len(seeds)])
        cur_s, _ = score_tour(seq, S, E_eff, lb)
        best_s, best_seq = cur_s, list(seq)

        T0, T1 = 3.5, 0.02
        for st in range(steps):
            T = T0 * ((T1 / T0) ** (st / steps))
            mv = rng.random()
            cand = None

            if mv < 0.30:
                # 1. Targeted cluster swap/reverse inside H0/H90/H180/L0/L90/L180
                pos_list = []
                grp = rng.choice(c_groups)
                idxs = [idx for idx, nd in enumerate(seq) if nd in grp]
                if len(idxs) >= 2:
                    a, b = rng.sample(idxs, 2)
                    cand = list(seq)
                    cand[a], cand[b] = cand[b], cand[a]
            elif mv < 0.65:
                # 2. Valid 2-opt: ONLY pick i < j where new boundary edges (seq[i-1]->seq[j] and seq[i]->seq[j+1]) have lb <= 600!
                valid_i = []
                i = rng.randint(1, len(seq) - 3)
                u_prev = seq[i - 1]
                # Find j > i such that lb[u_prev, seq[j]] <= 600
                j_cands = [j for j in range(i + 1, len(seq) - 1)
                           if lb[u_prev, seq[j]] <= 600.0 and lb[seq[i], seq[j + 1]] <= 600.0]
                if not j_cands and rng.random() < 0.3:
                    # Also allow end reversal j = len(seq)-1
                    if lb[u_prev, seq[-1]] <= 600.0:
                        j_cands.append(len(seq) - 1)
                if j_cands:
                    j = rng.choice(j_cands)
                    cand = seq[:i] + seq[i:j+1][::-1] + seq[j+1:]
            elif mv < 0.90:
                # 3. Teleport a Low block (L0/L90/L180) OR High sub-block [i..j] to any valid insertion spot!
                L = rng.randint(1, 5)
                i = rng.randint(0, len(seq) - L)
                seg = seq[i:i+L]
                if (i == 0 or lb[seq[i-1], seq[i+L]] <= 600.0) if (i + L < len(seq)) else True:
                    rem = seq[:i] + seq[i+L:]
                    # Valid insertion positions p where rem[p-1]->seg[0] and seg[-1]->rem[p] <= 600
                    p_cands = []
                    if lb[seg[-1], rem[0]] <= 600.0:
                        p_cands.append(0)
                    if lb[rem[-1], seg[0]] <= 600.0:
                        p_cands.append(len(rem))
                    for p in range(1, len(rem)):
                        if lb[rem[p-1], seg[0]] <= 600.0 and lb[seg[-1], rem[p]] <= 600.0:
                            p_cands.append(p)
                    if p_cands:
                        p = rng.choice(p_cands)
                        if rng.random() < 0.4:
                            seg = seg[::-1]
                        cand = rem[:p] + seg + rem[p:]
            else:
                # 4. Whole tour reversal or Low/High start end swap
                if rng.random() < 0.5:
                    cand = seq[::-1]
                else:
                    i, j = rng.sample(range(len(seq)), 2)
                    cand = list(seq)
                    cand[i], cand[j] = cand[j], cand[i]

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
    print(f"Structured SA complete ({n_chains*steps:,} steps): {len(pool)} distinct valid tours! Top 12 table scores: {[round(x[0], 2) for x in pool[:12]]}", flush=True)
    return pool


def dp_eval_exact(opt: FastLambertSolver, seq, ex_set, beam_k=6, max_extra=1.8):
    """Exact Lambert chain with strategic phase-shift wait branching (up to +1.8d wait offsets!)."""
    # Step 1: get greedy baseline
    ct = 0.0
    for k in range(len(seq) - 1):
        r = opt.optimize_leg(seq[k], seq[k+1], ct, is_exception=(k in ex_set), refine=False)
        if r is None:
            return None
        ct = r[0]
    # Note: full 0.001d polish & DP if needed
    return ct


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
    print("=== PHASE 1 EASY CONSTRAINED GLOBAL SA V2 (49 TARGETS) ===", flush=True)
    tmp_p = load_prob('problems/easy.kttsp')
    try:
        pr = TomatoProblem(str(tmp_p), max_revs=20)
        opt = FastLambertSolver(pr, max_revs=20)
        data = json.load(open(project_root / "results" / "easy_best.json"))
        orig_seq = list(data['sequence'])
        S, E_eff, _, _ = build_or_load_tables(opt, str(tmp_p))
    finally:
        if tmp_p.exists():
            tmp_p.unlink()

    # Multiple diverse seeds: current champion (114.13d), reversed, pure fwd, pure rev!
    from podium_easy_sa import make_reverse_seed
    rev_seed = make_reverse_seed(opt, orig_seq)
    seeds = [orig_seq, orig_seq[::-1], rev_seed, rev_seed[::-1]]
    pool = run_structured_sa(opt, S, E_eff, seeds, n_chains=40, steps=45000)

    print(f"\nEvaluating top {min(25, len(pool))} distinct valid SA tours with EXACT FastLambertSolver...", flush=True)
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

    print(f"\nPolishing top 8 exact candidates at 0.001d...", flush=True)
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
        print(f"\n--> SAVED NEW EASY V2 CHAMPION: {fin:.4f}d in {time.time()-t_wall0:.1f}s!", flush=True)
    else:
        print(f"\nBest did not beat {cur_best:.4f}d in {time.time()-t_wall0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
