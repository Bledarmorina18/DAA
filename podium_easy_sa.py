"""Phase 1 Global Discovery on Easy (49 targets):
Epoch-binned 49x49 Transfer Tensor + 640,000-move Multi-Start Simulated Annealing
(discovering optimal cluster orderings, L0/L90/L180 teleports, ladder reversals UP/DN, & 5th-exc superjumps)
followed by Exact Multi-Rev Lambert Verification & 0.001d Polish.
Target: <= 103.5 days (WR: 101.21 d).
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
    cap = 1.8 if (opt.a_km[u] < 6000 and opt.a_km[v] < 6000) else 6.8
    out = []
    for ei, te in enumerate(std_epochs):
        r = opt.optimize_leg(u, v, float(te), is_exception=False, refine=False, max_dt_cut=cap)
        out.append((ei, (r[0] - float(te)) if r is not None else np.inf))
    return u, v, out

def _worker_exc(args):
    u, v, exc_epochs = args
    opt = _G_OPT
    same_shell = (opt.a_km[u] >= 6000) == (opt.a_km[v] >= 6000)
    cap = 1.65 if same_shell else 2.5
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


def build_epoch_tables(opt: FastLambertSolver, tmp_prob_path: str):
    t0 = time.time()
    n = opt.n
    std_epochs = np.linspace(0.0, 110.0, 12)
    exc_epochs = np.linspace(0.0, 108.0, 5)

    S = np.full((n, n, len(std_epochs)), np.inf, dtype=np.float64)
    E = np.full((n, n, len(exc_epochs)), np.inf, dtype=np.float64)

    std_pairs = [(u, v, std_epochs) for u in range(n) for v in range(n)
                 if u != v and opt.ideal_dv_lb[u, v] <= 100.0]
    exc_pairs = [(u, v, exc_epochs) for u in range(n) for v in range(n)
                 if u != v and opt.ideal_dv_lb[u, v] <= 600.0]
    print(f"Precomputing parallel (8 cores): {len(std_pairs)} std pairs, {len(exc_pairs)} exc pairs...", flush=True)

    with mp.Pool(processes=8, initializer=_init_worker, initargs=(tmp_prob_path,)) as pool:
        for u, v, out in pool.imap_unordered(_worker_std, std_pairs, chunksize=4):
            for ei, val in out:
                S[u, v, ei] = val
        print(f"  Standard table done in {time.time()-t0:.1f}s!", flush=True)
        for u, v, out in pool.imap_unordered(_worker_exc, exc_pairs, chunksize=8):
            for ei, val in out:
                E[u, v, ei] = val

    E_eff = np.minimum(E, np.stack([S[:, :, 0], S[:, :, 3], S[:, :, 5], S[:, :, 8], S[:, :, 11]], axis=2))
    print(f"All tables built in {time.time()-t0:.1f}s!", flush=True)
    return S, E_eff, std_epochs, exc_epochs


def score_tour_fast(seq, S, E_eff):
    """Fast approximate total time (with best automatic <=5 exceptions placement)."""
    n_legs = len(seq) - 1
    t = 0.0
    std_dts = [0.0] * n_legs
    exc_dts = [0.0] * n_legs
    mandatory = 0
    for k in range(n_legs):
        u, v = seq[k], seq[k+1]
        bs = min(11, int(t * 0.1 + 0.5))
        be = min(4, int(t * 0.037 + 0.5))
        ds = S[u, v, bs]
        de = E_eff[u, v, be]
        if ds > 1e8:
            if de > 1e8:
                return 1e9, 99, None
            mandatory += 1
            if mandatory > 5:
                return 1e9, mandatory, None
            std_dts[k] = de
            exc_dts[k] = de
            t += de
        else:
            std_dts[k] = ds
            exc_dts[k] = de
            t += ds

    free_exc = 5 - mandatory
    if free_exc > 0:
        gains = []
        for k in range(n_legs):
            if std_dts[k] < 1e8 and exc_dts[k] < std_dts[k]:
                gains.append((std_dts[k] - exc_dts[k], k))
        gains.sort(reverse=True)
        saved = sum(g[0] for g in gains[:free_exc])
        ex_set = {g[1] for g in gains[:free_exc]}
    else:
        saved = 0.0
        ex_set = set()
    return t - saved, mandatory, ex_set


def make_reverse_seed(opt: FastLambertSolver, base_seq):
    # Reverse macro topology: L0 -> H0 -> (0->90) -> H90 -> L90 -> (90->180) -> H180 -> L180
    a_km, inc = opt.a_km, opt.inc_deg
    l0 = [i for i in base_seq if a_km[i] < 6000 and inc[i] < 10]
    l90 = [i for i in base_seq if a_km[i] < 6000 and 80 < inc[i] < 100]
    l180 = [i for i in base_seq if a_km[i] < 6000 and inc[i] > 170]
    high = [i for i in range(opt.n) if a_km[i] >= 6000]
    high_sorted = sorted(high, key=lambda i: inc[i])
    mid = [i for i in high_sorted if 88 <= inc[i] <= 92]
    b1 = [i for i in high_sorted if inc[i] < 88]
    b2 = [i for i in high_sorted if inc[i] > 92]
    return l0 + b1 + mid[:2] + l90 + mid[2:] + b2 + l180


def run_sa(opt: FastLambertSolver, S, E_eff, seeds, rng_seed=42, n_chains=24, steps_per_chain=25000):
    rng = random.Random(rng_seed)
    best_pool = []  # list of (score, seq)
    seen_seqs = set()

    for ch in range(n_chains):
        seq = list(seeds[ch % len(seeds)])
        if ch >= len(seeds):
            # Perturb initial tour cleanly (reverse ladder chunks or move Low cluster)
            for _ in range(3):
                m = rng.randint(0, 2)
                if m == 0:
                    i, j = sorted(rng.sample(range(len(seq)), 2))
                    seq[i:j+1] = seq[i:j+1][::-1]
                elif m == 1:
                    i = rng.randint(0, len(seq)-4)
                    seg = seq[i:i+3]
                    rem = seq[:i] + seq[i+3:]
                    p = rng.randint(0, len(rem))
                    seq = rem[:p] + seg + rem[p:]
                else:
                    i, j = rng.sample(range(len(seq)), 2)
                    seq[i], seq[j] = seq[j], seq[i]

        cur_s, _, _ = score_tour_fast(seq, S, E_eff)
        best_ch_s, best_ch_seq = cur_s, list(seq)

        T0 = 4.0
        T1 = 0.03
        for st in range(steps_per_chain):
            frac = st / steps_per_chain
            T = T0 * ((T1 / T0) ** frac)
            r = rng.random()
            cand = list(seq)
            if r < 0.45:
                # 2-opt reversal
                i = rng.randint(0, len(cand) - 2)
                j = rng.randint(i + 1, min(len(cand) - 1, i + 18))
                cand[i:j+1] = cand[i:j+1][::-1]
            elif r < 0.85:
                # Or-opt 1..4 slice relocate (great for moving L90/L0/L180 or cluster nodes!)
                L = rng.randint(1, 4)
                i = rng.randint(0, len(cand) - L)
                seg = cand[i:i+L]
                if rng.random() < 0.35:
                    seg = seg[::-1]
                rem = cand[:i] + cand[i+L:]
                p = rng.randint(0, len(rem))
                cand = rem[:p] + seg + rem[p:]
            else:
                # Swap two nodes
                i, j = rng.sample(range(len(cand)), 2)
                cand[i], cand[j] = cand[j], cand[i]

            ns, mand, _ = score_tour_fast(cand, S, E_eff)
            if mand <= 5 and ns < 1e8:
                delta = ns - cur_s
                if delta <= 0 or (cur_s > 1e8) or rng.random() < math.exp(-delta / T):
                    seq = cand
                    cur_s = ns
                    if ns < best_ch_s:
                        best_ch_s = ns
                        best_ch_seq = list(cand)

        if best_ch_s < 1e8:
            t_seq = tuple(best_ch_seq)
            if t_seq not in seen_seqs:
                seen_seqs.add(t_seq)
                best_pool.append((best_ch_s, best_ch_seq))
        # Also include final state if distinct
        if cur_s < 1e8:
            t_seq = tuple(seq)
            if t_seq not in seen_seqs:
                seen_seqs.add(t_seq)
                best_pool.append((cur_s, list(seq)))

    best_pool.sort(key=lambda x: x[0])
    print(f"SA complete: {len(best_pool)} distinct feasible tours, top table scores: {[round(x[0], 2) for x in best_pool[:8]]}", flush=True)
    return best_pool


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
    print("=== PHASE 1 EASY GLOBAL SA + EXACT POLISH (49 TARGETS) ===", flush=True)
    tmp_p = load_prob('problems/easy.kttsp')
    try:
        pr = TomatoProblem(str(tmp_p), max_revs=20)
        opt = FastLambertSolver(pr, max_revs=20)
        data = json.load(open(project_root / "results" / "easy_best.json"))
        orig_seq = list(data['sequence'])

        S, E_eff, _, _ = build_epoch_tables(opt, str(tmp_p))
    finally:
        if tmp_p.exists():
            tmp_p.unlink()
    rev_seed = make_reverse_seed(opt, orig_seq)
    seeds = [orig_seq, orig_seq[::-1], rev_seed, rev_seed[::-1]]

    pool = run_sa(opt, S, E_eff, seeds, n_chains=28, steps_per_chain=28000)

    print(f"\nEvaluating top {min(20, len(pool))} SA discoveries with EXACT FastLambertSolver...", flush=True)
    exact_cands = []
    for idx, (approx_s, seq) in enumerate(pool[:20]):
        # Identify mandatory exceptions via ideal_dv_lb > 100 or E needed
        # First find which legs CANNOT pass <= 100 m/s!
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
        rem_exc = 5 - len(mand_ex)
        if rem_exc == 0:
            exact_cands.append((ct, seq, mand_ex))
            print(f"  Cand #{idx+1:2d} (table={approx_s:.2f}d): exact_raw={ct:.4f}d (5 mand exc)", flush=True)
        elif rem_exc == 1:
            durs_free = sorted([x for x in durs if x[1] not in mand_ex], reverse=True)
            best_sub = (ct, mand_ex)
            for _, ex5 in durs_free[:4]:
                ex_set = mand_ex | {ex5}
                res5 = eval_exact_seq(opt, seq, ex_set, refine=False)
                if res5 and res5[0] < best_sub[0]:
                    best_sub = (res5[0], ex_set)
            exact_cands.append((best_sub[0], seq, best_sub[1]))
            print(f"  Cand #{idx+1:2d} (table={approx_s:.2f}d): exact_raw={best_sub[0]:.4f}d (exc={sorted(best_sub[1])})", flush=True)
        else:
            # 2+ free exceptions
            durs_free = sorted([x for x in durs if x[1] not in mand_ex], reverse=True)
            ex_set = mand_ex | {x[1] for x in durs_free[:rem_exc]}
            res = eval_exact_seq(opt, seq, ex_set, refine=False)
            if res:
                exact_cands.append((res[0], seq, ex_set))
                print(f"  Cand #{idx+1:2d} (table={approx_s:.2f}d): exact_raw={res[0]:.4f}d (exc={sorted(ex_set)})", flush=True)

    exact_cands.sort(key=lambda x: x[0])
    cur_champ_path = project_root / "results" / "easy_best.json"
    cur_best = json.load(open(cur_champ_path))['finish_day']
    best_pol = None

    print(f"\nPolishing top 5 exact candidates at 0.001d...", flush=True)
    for rank, (raw_t, seq, ex_set) in enumerate(exact_cands[:5]):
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
            if dv_off > 100.0 + 1e-7:
                exc_cnt += 1
            assert dv_off <= 600.0 + 1e-7, f"Leg {k} dv={dv_off}"
        assert exc_cnt <= 5 and len(set(seq)) == 49
        res_dict = {
            "instance": "easy", "targets": 49, "finish_day": float(fin), "exceptions_used": int(exc_cnt),
            "decision_vector": [float(x) for x in deps] + [float(x) for x in tofs] + [int(x) for x in seq],
            "sequence": [int(x) for x in seq], "departures": [float(x) for x in deps],
            "tofs": [float(x) for x in tofs], "dvs": [float(x) for x in dvs]
        }
        cur_champ_path.write_text(json.dumps(res_dict, indent=2))
        print(f"\n--> SAVED NEW VERIFIED EASY CHAMPION: {fin:.4f}d in {time.time()-t_wall0:.1f}s!", flush=True)
    else:
        print(f"\nNo candidate beat {cur_best:.4f}d (finished in {time.time()-t_wall0:.1f}s).", flush=True)


if __name__ == "__main__":
    main()
