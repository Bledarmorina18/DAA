"""Phase 3 Hard Parallel-Segment & Straggler-Elimination Boost (1,051 targets).
Starts from certified 393.3770d Hard champion and boosts H180, Lad1, H90, Lad2, H0
using Wide-Beam (beam=12/18, n_probe=12, bw=9.0deg) + Straggler-Early Penalty + 5th Exc + 0.001d Polish.
"""
import json, math, sys, time, tempfile
from pathlib import Path
import numpy as np

project_root = Path(r"C:\Users\Bledar\Projects\keplerian-tomato-tsp")
sys.path.insert(0, str(project_root))

from src.official_utils import TomatoProblem
from src.fast_lambert import FastLambertSolver
from podium_hard_surgical import get_u, best_crossing


def load_prob(f, min_tof, max_t):
    lines = open(f).readlines()
    with tempfile.NamedTemporaryFile('w', suffix='.kttsp', delete=False) as tf:
        p = Path(tf.name)
        for l in lines:
            tf.write(f'p kttsp 0.0 {min_tof} {max_t} 100.0\n' if l.startswith('p ') else l)
    pr = TomatoProblem(str(p), max_revs=20)
    p.unlink()
    return pr


def boosted_cluster(opt: FastLambertSolver, nodes, start_node, t_start, is_high=True,
                    beam_width=12, branch_k=2, n_probe=12, log_prefix=""):
    unv0 = frozenset(nodes) - {start_node}
    beam = [(float(t_start), float(t_start), [start_node], unv0, [], [], [])]
    n_steps = len(unv0)
    max_di = 5.0 if is_high else 4.2

    for step in range(n_steps):
        nxt = []
        seen = set()
        for _sc, cur_t, tour, unv, deps, tofs, dvs in beam:
            curr = tour[-1]
            u_c = get_u(opt.tomatoes[curr], cur_t)
            ranked = []
            # Prioritize forward u AND slightly pull in extreme inc edges so tails don't get stranded!
            for v in unv:
                di = abs(opt.inc_deg[v] - opt.inc_deg[curr])
                if di > max_di:
                    continue
                du = (get_u(opt.tomatoes[v], cur_t) - u_c) % 360.0
                edge_bias = -15.0 if (is_high and step > n_steps * 0.55 and abs(opt.inc_deg[v] - 90.0) > 1.2) else 0.0
                ranked.append((du + di * 11.0 + edge_bias, v))
            ranked.sort(key=lambda x: x[0])
            cands = [x[1] for x in ranked[:n_probe]]
            if not cands:
                cands = sorted(unv, key=lambda v: abs(opt.inc_deg[v] - opt.inc_deg[curr]))[:6]

            hits = []
            fast_cap = 1.40 if is_high else 0.45
            cur_cut = fast_cap
            for v in cands:
                r = opt.optimize_leg(curr, v, cur_t, is_exception=False, refine=False, max_dt_cut=cur_cut)
                if r is not None:
                    hits.append((r, v))
                    hits.sort(key=lambda h: h[0][0])
                    if len(hits) >= branch_k:
                        cur_cut = min(fast_cap, hits[branch_k - 1][0][0] - cur_t + (0.06 if is_high else 0.02))
            if not hits:
                cur_cut = 5.5 if is_high else 1.5
                for v in cands:
                    r = opt.optimize_leg(curr, v, cur_t, is_exception=False, refine=False, max_dt_cut=cur_cut)
                    if r is not None:
                        hits.append((r, v))
                        hits.sort(key=lambda h: h[0][0])
                        if len(hits) >= branch_k:
                            cur_cut = min(5.5 if is_high else 1.5, hits[branch_k - 1][0][0] - cur_t + 0.08)
            if not hits:
                for v in sorted(unv, key=lambda x: abs(opt.inc_deg[x] - opt.inc_deg[curr]))[:6]:
                    r = opt.optimize_leg(curr, v, cur_t, is_exception=False, refine=False)
                    if r is not None:
                        hits.append((r, v))
                        break

            for (arr, dep, tof, dv), v in hits[:branch_k]:
                nu = unv - {v}
                if nu and is_high:
                    rem_incs = [opt.inc_deg[x] for x in nu]
                    rem_span = max(abs(opt.inc_deg[v] - min(rem_incs)), abs(opt.inc_deg[v] - max(rem_incs)))
                    pen = max(0.0, rem_span - 3.2) * 0.16
                else:
                    pen = 0.0
                sig = (v, len(nu), round(arr, 1))
                if sig not in seen:
                    seen.add(sig)
                    nxt.append((arr + pen, arr, tour + [v], nu, deps + [dep], tofs + [tof], dvs + [dv]))

        nxt.sort(key=lambda x: x[0])
        beam = nxt[:beam_width]
        if log_prefix and ((step + 1) % 50 == 0 or step == n_steps - 1):
            print(f"    {log_prefix} {step+1}/{n_steps}: t={beam[0][1]:.2f}d (seg {beam[0][1]-t_start:.2f}d, {(beam[0][1]-t_start)/(step+1):.3f}d/leg)", flush=True)

    best = min(beam, key=lambda x: x[1])
    return best[1], best[2], best[4], best[5], best[6]


def boosted_ladder(opt: FastLambertSolver, nodes, entry_node, t_start, direction=-1,
                   band_width=9.0, beam_width=18, branch_k=2, log_prefix=""):
    unv0 = frozenset(nodes) - {entry_node}
    beam = [(float(t_start), float(t_start), [entry_node], unv0, [], [], [])]
    n_steps = len(unv0)

    for step in range(n_steps):
        nxt = []
        seen = set()
        for _sc, cur_t, tour, unv, deps, tofs, dvs in beam:
            curr = tour[-1]
            if direction == -1:
                b_inc = max(opt.inc_deg[v] for v in unv)
                cands = [v for v in unv if opt.inc_deg[v] >= b_inc - band_width and abs(opt.inc_deg[v] - opt.inc_deg[curr]) <= 9.2]
            else:
                b_inc = min(opt.inc_deg[v] for v in unv)
                cands = [v for v in unv if opt.inc_deg[v] <= b_inc + band_width and abs(opt.inc_deg[v] - opt.inc_deg[curr]) <= 9.2]
            if not cands:
                cands = sorted(unv, key=lambda v: abs(opt.inc_deg[v] - opt.inc_deg[curr]))[:6]

            u_c = get_u(opt.tomatoes[curr], cur_t)
            cands.sort(key=lambda v: ((get_u(opt.tomatoes[v], cur_t) - u_c) % 360.0) + abs(opt.inc_deg[v] - opt.inc_deg[curr]) * 9.0)

            hits = []
            cur_cut = 1.50
            for v in cands[:8]:
                r = opt.optimize_leg(curr, v, cur_t, is_exception=False, refine=False, max_dt_cut=cur_cut)
                if r is not None:
                    hits.append((r, v))
                    hits.sort(key=lambda h: h[0][0])
                    if len(hits) >= branch_k:
                        cur_cut = min(1.50, hits[branch_k - 1][0][0] - cur_t + 0.08)
            if not hits:
                cur_cut = 5.5
                for v in cands[:8]:
                    r = opt.optimize_leg(curr, v, cur_t, is_exception=False, refine=False, max_dt_cut=cur_cut)
                    if r is not None:
                        hits.append((r, v))
                        hits.sort(key=lambda h: h[0][0])
                        if len(hits) >= branch_k:
                            cur_cut = min(5.5, hits[branch_k - 1][0][0] - cur_t + 0.12)
            if not hits:
                for v in sorted(unv, key=lambda x: abs(opt.inc_deg[x] - opt.inc_deg[curr]))[:5]:
                    r = opt.optimize_leg(curr, v, cur_t, is_exception=False, refine=False)
                    if r is not None:
                        hits.append((r, v))
                        break

            for (arr, dep, tof, dv), v in hits[:branch_k]:
                nu = unv - {v}
                if nu:
                    lag = max(0.0, (max(opt.inc_deg[x] for x in nu) - opt.inc_deg[v]) if direction == -1
                              else (opt.inc_deg[v] - min(opt.inc_deg[x] for x in nu)))
                    pen = lag * 0.14
                else:
                    pen = 0.0
                sig = (v, len(nu), round(arr, 1))
                if sig not in seen:
                    seen.add(sig)
                    nxt.append((arr + pen, arr, tour + [v], nu, deps + [dep], tofs + [tof], dvs + [dv]))
        nxt.sort(key=lambda x: x[0])
        beam = nxt[:beam_width]
        if log_prefix and ((step + 1) % 23 == 0 or step == n_steps - 1):
            print(f"    {log_prefix} {step+1}/{n_steps}: t={beam[0][1]:.2f}d (seg {beam[0][1]-t_start:.2f}d, {(beam[0][1]-t_start)/(step+1):.3f}d/leg)", flush=True)

    best = min(beam, key=lambda x: x[1])
    return best[1], best[2], best[4], best[5], best[6]


def main():
    t_wall0 = time.time()
    print("=== PHASE 3 HARD WIDE-BEAM BOOST (1,051 TARGETS) ===", flush=True)
    pr = load_prob('problems/hard.kttsp', 6.944444444444445e-4, 3000.0)
    opt = FastLambertSolver(pr, max_revs=20)
    a_km, inc = opt.a_km, opt.inc_deg

    cur_data = json.load(open(project_root / "results" / "hard_best.json"))
    cur_champ = cur_data['finish_day']
    orig_seq = list(cur_data['sequence'])
    print(f"Loaded Hard champion: {cur_champ:.4f}d", flush=True)

    low = [i for i in range(1051) if a_km[i] < 6000]
    high = [i for i in range(1051) if a_km[i] >= 6000]
    l180 = [i for i in low if abs(inc[i] - 180) < 5]
    l90 = [i for i in low if abs(inc[i] - 90) < 5]
    l0 = [i for i in low if abs(inc[i]) < 5]
    h180 = [i for i in high if inc[i] > 177.0]
    lad_up2 = [i for i in high if 93.0 <= inc[i] <= 177.0]
    h90 = [i for i in high if 87.0 < inc[i] < 93.0]
    lad_up1 = [i for i in high if 3.0 <= inc[i] <= 87.0]
    h0 = [i for i in high if inc[i] < 3.0]

    # Reuse fast L180 (first 150 nodes) from hard_best! Or boost L180 quickly:
    seq1 = orig_seq[:150]
    d1, tf1, dv1 = list(cur_data['departures'][:149]), list(cur_data['tofs'][:149]), list(cur_data['dvs'][:149])
    t1 = d1[-1] + tf1[-1]
    print(f"  Reusing L180 (150): {t1:.2f}d", flush=True)

    cands_h1 = sorted(h180, key=lambda i: abs(inc[i] - inc[seq1[-1]]))[:6]
    ent1, rc1 = best_crossing(opt, seq1[-1], cands_h1, t1)
    t2, seq2, d2, tf2, dv2 = boosted_cluster(opt, h180, ent1, rc1[0], is_high=True, beam_width=14, branch_k=2, n_probe=12, log_prefix="H180")
    print(f"  Stage 2 (H180): seg={t2-rc1[0]:.2f}d -> t={t2:.2f}d", flush=True)

    ent_l1 = max(lad_up2, key=lambda i: inc[i])
    rl1 = opt.optimize_leg(seq2[-1], ent_l1, t2, is_exception=False, refine=False)
    t3, seq3, d3, tf3, dv3 = boosted_ladder(opt, lad_up2, ent_l1, rl1[0], direction=-1, band_width=9.0, beam_width=18, branch_k=2, log_prefix="Lad1")
    print(f"  Stage 3 (Lad1): seg={t3-t2:.2f}d -> t={t3:.2f}d", flush=True)

    ent_h90 = min(h90, key=lambda i: abs(inc[i] - inc[seq3[-1]]))
    rh90 = opt.optimize_leg(seq3[-1], ent_h90, t3, is_exception=False, refine=False)
    t4, seq4, d4, tf4, dv4 = boosted_cluster(opt, h90, ent_h90, rh90[0], is_high=True, beam_width=14, branch_k=2, n_probe=12, log_prefix="H90")
    print(f"  Stage 4 (H90): seg={t4-t3:.2f}d -> t={t4:.2f}d", flush=True)

    cands_l90 = sorted(l90, key=lambda i: abs(inc[i] - inc[seq4[-1]]))[:6]
    ent_l90, rc2 = best_crossing(opt, seq4[-1], cands_l90, t4)
    t5, seq5, d5, tf5, dv5 = boosted_cluster(opt, l90, ent_l90, rc2[0], is_high=False, beam_width=6, branch_k=2, n_probe=10, log_prefix="L90")
    print(f"  Stage 5 (L90): seg={t5-rc2[0]:.2f}d -> t={t5:.2f}d", flush=True)

    ent_l2 = max(lad_up1, key=lambda i: inc[i])
    rc3 = opt.optimize_leg(seq5[-1], ent_l2, t5, is_exception=True, refine=False)
    t6, seq6, d6, tf6, dv6 = boosted_ladder(opt, lad_up1, ent_l2, rc3[0], direction=-1, band_width=9.0, beam_width=18, branch_k=2, log_prefix="Lad2")
    print(f"  Stage 6 (Lad2): seg={t6-rc3[0]:.2f}d -> t={t6:.2f}d", flush=True)

    ent_h0 = min(h0, key=lambda i: abs(inc[i] - inc[seq6[-1]]))
    rh0 = opt.optimize_leg(seq6[-1], ent_h0, t6, is_exception=False, refine=False)
    t7, seq7, d7, tf7, dv7 = boosted_cluster(opt, h0, ent_h0, rh0[0], is_high=True, beam_width=14, branch_k=2, n_probe=12, log_prefix="H0")
    print(f"  Stage 7 (H0): seg={t7-t6:.2f}d -> t={t7:.2f}d", flush=True)

    cands_l0 = sorted(l0, key=lambda i: abs(inc[i] - inc[seq7[-1]]))[:6]
    ent_l0, rc4 = best_crossing(opt, seq7[-1], cands_l0, t7)
    t8, seq8, d8, tf8, dv8 = boosted_cluster(opt, l0, ent_l0, rc4[0], is_high=False, beam_width=6, branch_k=2, n_probe=10, log_prefix="L0")
    print(f"  Stage 8 (L0): seg={t8-rc4[0]:.2f}d -> t={t8:.2f}d", flush=True)

    seq = seq1 + seq2 + seq3 + seq4 + seq5 + seq6 + seq7 + seq8
    assert len(seq) == 1051 and len(set(seq)) == 1051
    crossings = {k for k in range(len(seq)-1) if abs(a_km[seq[k]] - a_km[seq[k+1]]) > 5000.0}
    print(f"\nBoosted Raw Total: {t8:.4f}d! Running 0.001d Polish...", flush=True)

    cur_t = 0.0
    pdeps, ptofs, pdvs = [], [], []
    for k in range(len(seq)-1):
        r = opt.optimize_leg(seq[k], seq[k+1], cur_t, is_exception=(k in crossings), refine=True)
        pdeps.append(float(r[1])); ptofs.append(float(r[2])); pdvs.append(float(r[3]))
        cur_t = r[0]
    print(f"  Polished (4 exc): {cur_t:.4f}d", flush=True)

    durs = [(pdeps[k] - (pdeps[k-1]+ptofs[k-1] if k>0 else 0.0) + ptofs[k], k) for k in range(len(pdeps)) if k not in crossings]
    durs.sort(reverse=True)
    best_fin, bdeps, btofs, bdvs = cur_t, pdeps, ptofs, pdvs
    for _, b_k in durs[:10]:
        ct_s = pdeps[b_k-1] + ptofs[b_k-1] if b_k > 0 else 0.0
        sd, stf, sdv = [], [], []
        ex_set = crossings | {b_k}
        ok = True
        for k in range(b_k, len(seq)-1):
            r = opt.optimize_leg(seq[k], seq[k+1], ct_s, is_exception=(k in ex_set), refine=True)
            if r is None: ok = False; break
            sd.append(float(r[1])); stf.append(float(r[2])); sdv.append(float(r[3]))
            ct_s = r[0]
        if ok:
            print(f"  5th exc Leg {b_k:4d} ({seq[b_k]:4d}->{seq[b_k+1]:4d}): {ct_s:.4f}d", flush=True)
            if ct_s < best_fin:
                best_fin = ct_s
                bdeps = pdeps[:b_k] + sd
                btofs = ptofs[:b_k] + stf
                bdvs  = pdvs[:b_k] + sdv

    if best_fin < cur_champ:
        exc_cnt = 0
        for k in range(len(seq)-1):
            dv_off = float(pr.compute_transfer(seq[k], seq[k+1], bdeps[k], btofs[k]))
            bdvs[k] = dv_off
            if dv_off > 100.0 + 1e-7: exc_cnt += 1
            assert dv_off <= 600.0 + 1e-7
        assert exc_cnt <= 5
        res_dict = {
            "instance": "hard", "targets": 1051, "finish_day": float(best_fin), "exceptions_used": int(exc_cnt),
            "decision_vector": [float(x) for x in bdeps] + [float(x) for x in btofs] + [int(x) for x in seq],
            "sequence": [int(x) for x in seq], "departures": [float(x) for x in bdeps],
            "tofs": [float(x) for x in btofs], "dvs": [float(x) for x in bdvs]
        }
        (project_root / "results" / "hard_best.json").write_text(json.dumps(res_dict, indent=2))
        print(f"\n--> UPDATED HARD BOOST CHAMPION: {best_fin:.4f}d (was {cur_champ:.4f}d) in {time.time()-t_wall0:.1f}s!", flush=True)
    else:
        print(f"\nBoost ({best_fin:.4f}d) did not beat {cur_champ:.4f}d.", flush=True)


if __name__ == "__main__":
    main()
