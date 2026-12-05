"""Phase 2 Podium-Push on Medium (181 targets):
Dense 0.015d/0.006d FastLambert + wait=0.0 Fast-Path + Wave Beam Clusters & 7.5-deg Ladders + Or-opt/2-opt ILS + L90 Teleport + 5th Exc.
Target: <= 155.0 days (WR: 146.40 d).
"""
import json, math, sys, time, tempfile
from pathlib import Path
import numpy as np

project_root = Path(r"C:\Users\Bledar\Projects\keplerian-tomato-tsp")
sys.path.insert(0, str(project_root))

from src.official_utils import TomatoProblem
from src.fast_lambert import FastLambertSolver


def load_prob(f, min_tof=0.001, max_t=400.0):
    lines = open(f).readlines()
    with tempfile.NamedTemporaryFile('w', suffix='.kttsp', delete=False) as tf:
        p = Path(tf.name)
        for l in lines:
            tf.write(f'p kttsp 0.0 {min_tof} {max_t} 100.0\n' if l.startswith('p ') else l)
    pr = TomatoProblem(str(p), max_revs=20)
    p.unlink()
    return pr


def get_u(tomato, t_days: float) -> float:
    r, v = tomato.eph(t_days)
    h = np.cross(r, v)
    hu = h / np.linalg.norm(h)
    nn = np.cross([0.0, 0.0, 1.0], hu)
    n_norm = np.linalg.norm(nn)
    nu = nn / n_norm if n_norm > 1e-6 else np.array([1.0, 0.0, 0.0])
    pu = np.cross(hu, nu)
    return math.degrees(math.atan2(np.dot(r, pu), np.dot(r, nu)) % (2.0 * math.pi))


def beam_cluster_dense(opt: FastLambertSolver, nodes, start_node, t_start, is_high=True,
                       beam_width=10, branch_k=3, n_probe=10):
    unv0 = frozenset(nodes) - {start_node}
    beam = [(float(t_start), float(t_start), [start_node], unv0, [], [], [])]
    n_steps = len(unv0)
    max_di = 5.0 if is_high else 4.5

    for _step in range(n_steps):
        nxt = []
        seen = set()
        for _sc, cur_t, tour, unv, deps, tofs, dvs in beam:
            curr = tour[-1]
            u_c = get_u(opt.tomatoes[curr], cur_t)
            ranked = []
            for v in unv:
                di = abs(opt.inc_deg[v] - opt.inc_deg[curr])
                if di > max_di:
                    continue
                du = (get_u(opt.tomatoes[v], cur_t) - u_c) % 360.0
                ranked.append((du + di * 10.0, v))
            ranked.sort(key=lambda x: x[0])
            cands = [x[1] for x in ranked[:n_probe]]
            if not cands:
                cands = sorted(unv, key=lambda v: abs(opt.inc_deg[v] - opt.inc_deg[curr]))[:6]

            hits = []
            fast_cap = 1.45 if is_high else 0.75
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
                            cur_cut = min(5.5 if is_high else 1.5, hits[branch_k - 1][0][0] - cur_t + (0.10 if is_high else 0.04))
            if not hits:
                for v in sorted(unv, key=lambda x: abs(opt.inc_deg[x] - opt.inc_deg[curr]))[:6]:
                    r = opt.optimize_leg(curr, v, cur_t, is_exception=False, refine=False)
                    if r is not None:
                        hits.append((r, v))
                        break

            for (arr, dep, tof, dv), v in hits[:branch_k]:
                nu = unv - {v}
                if nu and is_high:
                    rem_span = max(abs(opt.inc_deg[v] - min(opt.inc_deg[x] for x in nu)),
                                   abs(opt.inc_deg[v] - max(opt.inc_deg[x] for x in nu)))
                    pen = max(0.0, rem_span - 3.6) * 0.12
                else:
                    pen = 0.0
                sig = (v, len(nu), round(arr, 1))
                if sig not in seen:
                    seen.add(sig)
                    nxt.append((arr + pen, arr, tour + [v], nu, deps + [dep], tofs + [tof], dvs + [dv]))
        nxt.sort(key=lambda x: x[0])
        beam = nxt[:beam_width]

    best = min(beam, key=lambda x: x[1])
    return best[1], best[2], best[4], best[5], best[6]


def beam_ladder_dense(opt: FastLambertSolver, nodes, entry_node, t_start, direction=-1,
                      band_width=7.5, beam_width=20, branch_k=3):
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
                cands = [v for v in unv if opt.inc_deg[v] >= b_inc - band_width and abs(opt.inc_deg[v] - opt.inc_deg[curr]) <= 7.8]
            else:
                b_inc = min(opt.inc_deg[v] for v in unv)
                cands = [v for v in unv if opt.inc_deg[v] <= b_inc + band_width and abs(opt.inc_deg[v] - opt.inc_deg[curr]) <= 7.8]
            if not cands:
                cands = sorted(unv, key=lambda v: abs(opt.inc_deg[v] - opt.inc_deg[curr]))[:6]

            u_c = get_u(opt.tomatoes[curr], cur_t)
            cands.sort(key=lambda v: ((get_u(opt.tomatoes[v], cur_t) - u_c) % 360.0) + abs(opt.inc_deg[v] - opt.inc_deg[curr]) * 10.0)

            hits = []
            cur_cut = 1.60
            for v in cands[:10]:
                r = opt.optimize_leg(curr, v, cur_t, is_exception=False, refine=False, max_dt_cut=cur_cut)
                if r is not None:
                    hits.append((r, v))
                    hits.sort(key=lambda h: h[0][0])
                    if len(hits) >= branch_k:
                        cur_cut = min(1.60, hits[branch_k - 1][0][0] - cur_t + 0.08)
            if not hits:
                cur_cut = None
                for v in cands[:10]:
                    r = opt.optimize_leg(curr, v, cur_t, is_exception=False, refine=False, max_dt_cut=cur_cut)
                    if r is not None:
                        hits.append((r, v))
                        hits.sort(key=lambda h: h[0][0])
                        if len(hits) >= branch_k:
                            cur_cut = hits[branch_k - 1][0][0] - cur_t + 0.12
            if not hits:
                for v in sorted(unv, key=lambda x: abs(opt.inc_deg[x] - opt.inc_deg[curr]))[:6]:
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

    best = min(beam, key=lambda x: x[1])
    return best[1], best[2], best[4], best[5], best[6]


def best_crossing(opt: FastLambertSolver, u_exit: int, cands: list, t_ready: float):
    best, bv = None, None
    for v in cands:
        r = opt.optimize_leg(u_exit, v, t_ready, is_exception=True, refine=False, max_dt_cut=2.5)
        if r is not None and (best is None or r[0] < best[0]):
            best, bv = r, v
    if bv is None:
        for v in cands:
            r = opt.optimize_leg(u_exit, v, t_ready, is_exception=True, refine=False)
            if r is not None and (best is None or r[0] < best[0]):
                best, bv = r, v
    return bv, best


def eval_seq(opt: FastLambertSolver, seq, exc_legs: set, t0=0.0, refine=False):
    ct = t0
    deps, tofs, dvs = [], [], []
    for k in range(len(seq) - 1):
        r = opt.optimize_leg(seq[k], seq[k+1], ct, is_exception=(k in exc_legs), refine=refine)
        if r is None:
            return None
        deps.append(r[1]); tofs.append(r[2]); dvs.append(r[3])
        ct = r[0]
    return ct, deps, tofs, dvs


def run_medium(opt: FastLambertSolver, reverse: bool = False):
    a_km, inc = opt.a_km, opt.inc_deg
    low = [i for i in range(181) if a_km[i] < 6000]
    high = [i for i in range(181) if a_km[i] >= 6000]

    l0 = [i for i in low if abs(inc[i]) < 5]
    l90 = [i for i in low if abs(inc[i] - 90) < 5]
    l180 = [i for i in low if abs(inc[i] - 180) < 5]

    h0 = [i for i in high if abs(inc[i]) < 2.5]
    h90 = [i for i in high if 88.0 <= inc[i] <= 92.5]
    h180 = [i for i in high if inc[i] >= 178.0]
    lad_0_90 = [i for i in high if 2.5 <= inc[i] < 88.0]
    lad_90_180 = [i for i in high if 92.5 < inc[i] < 178.0]

    if not reverse:
        l_start, h_start = l180, h180
        lad1, lad2, dir1, dir2 = lad_90_180, lad_0_90, -1, -1
        h_end, l_end = h0, l0
        tag = "FORWARD (180 -> 90 -> 0)"
    else:
        l_start, h_start = l0, h0
        lad1, lad2, dir1, dir2 = lad_0_90, lad_90_180, +1, +1
        h_end, l_end = h180, l180
        tag = "REVERSE (0 -> 90 -> 180)"

    print(f"\n--- {tag} ---", flush=True)
    cand = beam_cluster_dense(opt, l_start, l_start[0], 0.0, is_high=False, beam_width=4, branch_k=2, n_probe=6)
    t1, seq1, d1, tf1, dv1 = cand
    print(f"  Stage 1 (Low Start, {len(seq1)}): {t1:.2f}d", flush=True)

    hv1, r_c1 = best_crossing(opt, seq1[-1], h_start, t1)
    t2, seq2, d2, tf2, dv2 = beam_cluster_dense(opt, h_start, hv1, r_c1[0], is_high=True, beam_width=8, branch_k=2, n_probe=8)
    print(f"  Stage 2 (High Start, {len(seq2)}): seg={t2-r_c1[0]:.2f}d -> t={t2:.2f}d", flush=True)

    seq_m1 = seq1 + seq2
    d_m1 = d1 + [r_c1[1]] + d2
    tf_m1 = tf1 + [r_c1[2]] + tf2
    dv_m1 = dv1 + [r_c1[3]] + dv2

    # Transition to Lad1: connect High Start exit into lad1 + run beam_ladder_dense!
    first_lad1 = max(lad1, key=lambda i: inc[i]) if dir1 == -1 else min(lad1, key=lambda i: inc[i])
    r_hl1 = opt.optimize_leg(seq_m1[-1], first_lad1, t2, is_exception=False, refine=False)
    t3, seq3, d3, tf3, dv3 = beam_ladder_dense(opt, lad1, first_lad1, r_hl1[0], direction=dir1, band_width=7.5, beam_width=14, branch_k=2)
    print(f"  Stage 3 (Lad1, {len(seq3)}): seg={t3-t2:.2f}d -> t={t3:.2f}d", flush=True)

    seq_m2 = seq_m1 + seq3
    d_m2 = d_m1 + [r_hl1[1]] + d3
    tf_m2 = tf_m1 + [r_hl1[2]] + tf3
    dv_m2 = dv_m1 + [r_hl1[3]] + dv3

    # Entry into H90
    h90_cands = sorted(h90, key=lambda i: abs(inc[i] - inc[seq_m2[-1]]))[:5]
    best_h90_e = None
    for v in h90_cands:
        r = opt.optimize_leg(seq_m2[-1], v, t3, is_exception=False, refine=False)
        if r is not None and (best_h90_e is None or r[0] < best_h90_e[0][0]):
            best_h90_e = (r, v)
    r_h90, v_h90 = best_h90_e
    t4, seq4, d4, tf4, dv4 = beam_cluster_dense(opt, h90, v_h90, r_h90[0], is_high=True, beam_width=8, branch_k=2, n_probe=8)
    print(f"  Stage 4 (H90, {len(seq4)}): seg={t4-t3:.2f}d -> t={t4:.2f}d", flush=True)

    lv90, r_c2 = best_crossing(opt, seq4[-1], l90, t4)
    t5, seq5, d5, tf5, dv5 = beam_cluster_dense(opt, l90, lv90, r_c2[0], is_high=False, beam_width=4, branch_k=2, n_probe=6)
    print(f"  Stage 5 (L90, {len(seq5)}): seg={t5-t4:.2f}d -> t={t5:.2f}d", flush=True)

    first_lad2 = max(lad2, key=lambda i: inc[i]) if dir2 == -1 else min(lad2, key=lambda i: inc[i])
    hv_lad2, r_c3 = best_crossing(opt, seq5[-1], [first_lad2] + sorted(lad2, key=lambda i: abs(inc[i] - 90.0))[:2], t5)
    t6, seq6, d6, tf6, dv6 = beam_ladder_dense(opt, lad2, hv_lad2, r_c3[0], direction=dir2, band_width=7.5, beam_width=14, branch_k=2)
    print(f"  Stage 6 (Lad2, {len(seq6)}): seg={t6-t5:.2f}d -> t={t6:.2f}d", flush=True)

    h_end_cands = sorted(h_end, key=lambda i: abs(inc[i] - inc[seq6[-1]]))[:5]
    best_hend_e = None
    for v in h_end_cands:
        r = opt.optimize_leg(seq6[-1], v, t6, is_exception=False, refine=False)
        if r is not None and (best_hend_e is None or r[0] < best_hend_e[0][0]):
            best_hend_e = (r, v)
    r_he, v_he = best_hend_e
    t7, seq7, d7, tf7, dv7 = beam_cluster_dense(opt, h_end, v_he, r_he[0], is_high=True, beam_width=8, branch_k=2, n_probe=8)
    print(f"  Stage 7 (High End, {len(seq7)}): seg={t7-t6:.2f}d -> t={t7:.2f}d", flush=True)

    lv_end, r_c4 = best_crossing(opt, seq7[-1], l_end, t7)
    t8, seq8, d8, tf8, dv8 = beam_cluster_dense(opt, l_end, lv_end, r_c4[0], is_high=False, beam_width=4, branch_k=2, n_probe=6)
    print(f"  Stage 8 (Low End, {len(seq8)}): seg={t8-t7:.2f}d -> t={t8:.2f}d", flush=True)

    full_seq = seq_m2 + seq4 + seq5 + seq6 + seq7 + seq8
    full_deps = d_m2 + [r_h90[1]] + d4 + [r_c2[1]] + d5 + [r_c3[1]] + d6 + [r_he[1]] + d7 + [r_c4[1]] + d8
    full_tofs = tf_m2 + [r_h90[2]] + tf4 + [r_c2[2]] + tf5 + [r_c3[2]] + tf6 + [r_he[2]] + tf7 + [r_c4[2]] + tf8
    full_dvs = dv_m2 + [r_h90[3]] + dv4 + [r_c2[3]] + dv5 + [r_c3[3]] + dv6 + [r_he[3]] + dv7 + [r_c4[3]] + dv8
    crossings = {k for k in range(len(full_seq) - 1) if abs(a_km[full_seq[k]] - a_km[full_seq[k+1]]) > 5000}
    print(f"{tag} Raw Total: {t8:.4f}d (crossings={sorted(crossings)})", flush=True)
    return t8, full_seq, full_deps, full_tofs, full_dvs, crossings


def windowed_ils(opt: FastLambertSolver, seq, deps, tofs, dvs, crossings: set):
    """Windowed Or-opt (1..2) + 2-opt on High legs > 1.8d using prefix-cached partial eval."""
    seq = list(seq)
    deps, tofs, dvs = list(deps), list(tofs), list(dvs)
    a_km = opt.a_km

    def recompute_from(s, cur_deps, cur_tofs, cur_dvs, idx_from):
        t0 = 0.0 if idx_from == 0 else (cur_deps[idx_from - 1] + cur_tofs[idx_from - 1])
        res = eval_seq(opt, s[idx_from:], {k - idx_from for k in crossings if k >= idx_from}, t0=t0, refine=False)
        if res is None:
            return None
        return res[0], cur_deps[:idx_from] + res[1], cur_tofs[:idx_from] + res[2], cur_dvs[:idx_from] + res[3]

    for round_id in range(2):
        improved = False
        # Find worst non-crossing High legs
        durs = []
        t = 0.0
        for k in range(len(seq) - 1):
            arr = deps[k] + tofs[k]
            if k not in crossings and a_km[seq[k]] >= 6000 and a_km[seq[k+1]] >= 6000:
                if arr - t > 1.8:
                    durs.append((arr - t, k))
            t = arr
        durs.sort(reverse=True)
        print(f"  ILS round {round_id+1}: testing local moves around {len(durs[:15])} legs > 1.8d...", flush=True)
        tried = set()
        for _dt, k_bad in durs[:15]:
            if any(abs(k_bad - tk) <= 2 for tk in tried):
                continue
            tried.add(k_bad)
            cur_fin = deps[-1] + tofs[-1]
            # Test 2-opt reversals & 1-node relocations in [k_bad-4, k_bad+5], avoiding crossings
            lo = max(1, k_bad - 4)
            hi = min(len(seq) - 2, k_bad + 5)
            # Restrict [lo, hi] not to cross a shell boundary!
            cross_in = [c for c in crossings if lo - 1 <= c <= hi]
            for c in cross_in:
                if c < k_bad: lo = max(lo, c + 1)
                else: hi = min(hi, c)
            if hi - lo < 2:
                continue
            cands_seq = []
            # 2-opt inside [lo, hi]
            for i in range(lo, hi):
                for j in range(i + 1, hi + 1):
                    cands_seq.append(seq[:i] + seq[i:j+1][::-1] + seq[j+1:])
            # 1-node relocate inside [lo, hi]
            for i in range(lo, hi + 1):
                node = seq[i]
                base_s = seq[:i] + seq[i+1:]
                for pos in range(lo, hi + 1):
                    if pos != i:
                        cands_seq.append(base_s[:pos] + [node] + base_s[pos:])
            best_cand = None
            for cs in cands_seq:
                if abs(opt.inc_deg[cs[lo-1]] - opt.inc_deg[cs[lo]]) > 8.5: continue
                if any(abs(opt.inc_deg[cs[idx]] - opt.inc_deg[cs[idx+1]]) > 8.5 for idx in range(lo, hi + 1)): continue
                r = recompute_from(cs, deps, tofs, dvs, lo - 1)
                if r and r[0] < cur_fin - 0.05:
                    if best_cand is None or r[0] < best_cand[0]:
                        best_cand = (r[0], cs, r[1], r[2], r[3])
            if best_cand:
                cur_fin, seq, deps, tofs, dvs = best_cand
                crossings = {idx for idx in range(len(seq)-1) if abs(a_km[seq[idx]] - a_km[seq[idx+1]]) > 5000}
                print(f"    -> ILS move near leg {k_bad} dropped total to {cur_fin:.4f}d!", flush=True)
                improved = True
        if not improved:
            break
    return deps[-1] + tofs[-1], seq, deps, tofs, dvs, crossings


def main():
    t_wall0 = time.time()
    print("=== PHASE 2 PODIUM-PUSH: MEDIUM (181 TARGETS) ===", flush=True)
    pr = load_prob('problems/medium.kttsp')
    opt = FastLambertSolver(pr, max_revs=20)

    fwd = run_medium(opt, reverse=False)
    rev = run_medium(opt, reverse=True)
    raw_fin, seq, deps, tofs, dvs, crossings = fwd if fwd[0] < rev[0] else rev
    print(f"\nWave Beam winner raw: {raw_fin:.4f}d in {time.time()-t_wall0:.1f}s", flush=True)

    ils_fin, seq, deps, tofs, dvs, crossings = windowed_ils(opt, seq, deps, tofs, dvs, crossings)
    print(f"After ILS: {ils_fin:.4f}d", flush=True)

    # Scan top 15 bottlenecks for 5th exception!
    durs = []
    t = 0.0
    for k in range(len(seq) - 1):
        arr = deps[k] + tofs[k]
        if k not in crossings:
            durs.append((arr - t, k))
        t = arr
    durs.sort(reverse=True)

    best_fin, best_pkg = ils_fin, (seq, deps, tofs, dvs, crossings)
    for _, ex5 in durs[:12]:
        ex_set = crossings | {ex5}
        t_start = 0.0 if ex5 == 0 else (deps[ex5-1] + tofs[ex5-1])
        suf = eval_seq(opt, seq[ex5:], {k - ex5 for k in ex_set if k >= ex5}, t0=t_start, refine=False)
        if suf and suf[0] < best_fin:
            best_fin = suf[0]
            best_pkg = (seq, deps[:ex5] + suf[1], tofs[:ex5] + suf[2], dvs[:ex5] + suf[3], ex_set)
            print(f"  5th exc Leg {ex5:3d} ({seq[ex5]}->{seq[ex5+1]}): raw = {best_fin:.4f}d!", flush=True)

    # Final 0.001d polish + TomatoProblem verification!
    fin_seq, _, _, _, fin_ex = best_pkg
    pol = eval_seq(opt, fin_seq, fin_ex, t0=0.0, refine=True)
    fin, fdeps, ftofs, fdvs = pol
    exc_cnt = 0
    for k in range(len(fin_seq) - 1):
        dv_off = float(pr.compute_transfer(fin_seq[k], fin_seq[k+1], fdeps[k], ftofs[k]))
        fdvs[k] = dv_off
        if dv_off > 100.0 + 1e-7:
            exc_cnt += 1
        assert dv_off <= 600.0 + 1e-7, f"Leg {k} dv={dv_off}"
    assert exc_cnt <= 5 and len(set(fin_seq)) == 181
    print(f"\n0.001d POLISHED VERIFIED MEDIUM: {fin:.4f}d (exc={exc_cnt}/5) in {time.time()-t_wall0:.1f}s!", flush=True)

    med_file = project_root / "results" / "medium_best.json"
    cur_med = json.load(open(med_file))['finish_day']
    if fin < cur_med:
        res_dict = {
            "instance": "medium", "targets": 181, "finish_day": float(fin), "exceptions_used": int(exc_cnt),
            "decision_vector": [float(x) for x in fdeps] + [float(x) for x in ftofs] + [int(x) for x in fin_seq],
            "sequence": [int(x) for x in fin_seq], "departures": [float(x) for x in fdeps],
            "tofs": [float(x) for x in ftofs], "dvs": [float(x) for x in fdvs]
        }
        med_file.write_text(json.dumps(res_dict, indent=2))
        print(f"--> SAVED NEW MEDIUM CHAMPION: {fin:.4f}d (was {cur_med:.4f}d)!")
    else:
        print(f"Did not beat current Medium champion ({cur_med:.4f}d).")


if __name__ == '__main__':
    main()
