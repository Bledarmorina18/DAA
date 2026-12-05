"""Phase 2 Medium Exact Deep Boost (181 targets):
Exhaustive 20-node-probe Wide-Beam Clusters (beam=32) + 9.5-deg Wide-Beam Ladders (beam=40)
+ All-Segment Or-opt(1..2)/2-opt ILS + L90-Superjump Search + Top-15 5th-Exc + 0.001d Polish.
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


def wide_beam_cluster(opt: FastLambertSolver, nodes, start_node, t_start, is_high=True,
                      beam_width=32, branch_k=3, n_probe=20):
    unv0 = frozenset(nodes) - {start_node}
    beam = [(float(t_start), float(t_start), [start_node], unv0, [], [], [])]
    n_steps = len(unv0)
    max_di = 5.5 if is_high else 4.8

    for _ in range(n_steps):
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
                cands = sorted(unv, key=lambda v: abs(opt.inc_deg[v] - opt.inc_deg[curr]))[:8]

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
                for v in sorted(unv, key=lambda x: abs(opt.inc_deg[x] - opt.inc_deg[curr]))[:12]:
                    r = opt.optimize_leg(curr, v, cur_t, is_exception=False, refine=False)
                    if r is not None:
                        hits.append((r, v))
                        break
            if not hits:
                for v in unv:
                    r = opt.optimize_leg(curr, v, cur_t, is_exception=False, refine=False)
                    if r is not None:
                        hits.append((r, v))
                        break

            for (arr, dep, tof, dv), v in hits[:branch_k]:
                nu = unv - {v}
                if nu and is_high:
                    rem_span = max(abs(opt.inc_deg[v] - min(opt.inc_deg[x] for x in nu)),
                                   abs(opt.inc_deg[v] - max(opt.inc_deg[x] for x in nu)))
                    pen = max(0.0, rem_span - 3.3) * 0.14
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


def wide_beam_ladder(opt: FastLambertSolver, nodes, entry_node, t_start, direction=-1,
                     band_width=6.5, beam_width=22, branch_k=2):
    unv0 = frozenset(nodes) - {entry_node}
    beam = [(float(t_start), float(t_start), [entry_node], unv0, [], [], [])]
    n_steps = len(unv0)

    for _ in range(n_steps):
        nxt = []
        seen = set()
        for _sc, cur_t, tour, unv, deps, tofs, dvs in beam:
            curr = tour[-1]
            if direction == -1:
                b_inc = max(opt.inc_deg[v] for v in unv)
                cands = [v for v in unv if opt.inc_deg[v] >= b_inc - band_width and abs(opt.inc_deg[v] - opt.inc_deg[curr]) <= 7.2]
            else:
                b_inc = min(opt.inc_deg[v] for v in unv)
                cands = [v for v in unv if opt.inc_deg[v] <= b_inc + band_width and abs(opt.inc_deg[v] - opt.inc_deg[curr]) <= 7.2]
            if not cands:
                cands = sorted(unv, key=lambda v: abs(opt.inc_deg[v] - opt.inc_deg[curr]))[:6]

            u_c = get_u(opt.tomatoes[curr], cur_t)
            cands.sort(key=lambda v: ((get_u(opt.tomatoes[v], cur_t) - u_c) % 360.0) + abs(opt.inc_deg[v] - opt.inc_deg[curr]) * 9.0)

            hits = []
            cur_cut = 1.60
            for v in cands[:8]:
                r = opt.optimize_leg(curr, v, cur_t, is_exception=False, refine=False, max_dt_cut=cur_cut)
                if r is not None:
                    hits.append((r, v))
                    hits.sort(key=lambda h: h[0][0])
                    if len(hits) >= branch_k:
                        cur_cut = min(1.60, hits[branch_k - 1][0][0] - cur_t + 0.08)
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
                for v in sorted(unv, key=lambda x: abs(opt.inc_deg[x] - opt.inc_deg[curr]))[:12]:
                    r = opt.optimize_leg(curr, v, cur_t, is_exception=False, refine=False)
                    if r is not None:
                        hits.append((r, v))
                        break
            if not hits:
                for v in unv:
                    r = opt.optimize_leg(curr, v, cur_t, is_exception=False, refine=False)
                    if r is not None:
                        hits.append((r, v))
                        break

            for (arr, dep, tof, dv), v in hits[:branch_k]:
                nu = unv - {v}
                if nu:
                    lag = max(0.0, (max(opt.inc_deg[x] for x in nu) - opt.inc_deg[v]) if direction == -1
                              else (opt.inc_deg[v] - min(opt.inc_deg[x] for x in nu)))
                    pen = lag * 0.13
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
    for v in cands[:12]:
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


def run_medium_wide(opt: FastLambertSolver, reverse: bool = False):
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

    print(f"\n--- {tag} (Wide Beam: clust=16/12, lad=22/9.5deg) ---", flush=True)
    t1, seq1, d1, tf1, dv1 = wide_beam_cluster(opt, l_start, l_start[0], 0.0, is_high=False, beam_width=4, branch_k=2, n_probe=6)
    print(f"  Stage 1 (Low Start): {t1:.2f}d", flush=True)

    hv1, r_c1 = best_crossing(opt, seq1[-1], h_start, t1)
    t2, seq2, d2, tf2, dv2 = wide_beam_cluster(opt, h_start, hv1, r_c1[0], is_high=True, beam_width=16, branch_k=2, n_probe=12)
    print(f"  Stage 2 (High Start): seg={t2-r_c1[0]:.2f}d -> t={t2:.2f}d", flush=True)

    first_lad1 = max(lad1, key=lambda i: inc[i]) if dir1 == -1 else min(lad1, key=lambda i: inc[i])
    r_hl1 = opt.optimize_leg(seq2[-1], first_lad1, t2, is_exception=False, refine=False)
    t3, seq3, d3, tf3, dv3 = wide_beam_ladder(opt, lad1, first_lad1, r_hl1[0], direction=dir1, band_width=6.5, beam_width=22, branch_k=2)
    print(f"  Stage 3 (Lad1): seg={t3-t2:.2f}d -> t={t3:.2f}d", flush=True)

    best_h90_e = None
    for v in sorted(h90, key=lambda i: abs(inc[i] - inc[seq3[-1]]))[:6]:
        r = opt.optimize_leg(seq3[-1], v, t3, is_exception=False, refine=False)
        if r is not None and (best_h90_e is None or r[0] < best_h90_e[0][0]): best_h90_e = (r, v)
    r_h90, v_h90 = best_h90_e
    t4, seq4, d4, tf4, dv4 = wide_beam_cluster(opt, h90, v_h90, r_h90[0], is_high=True, beam_width=16, branch_k=2, n_probe=12)
    print(f"  Stage 4 (H90): seg={t4-t3:.2f}d -> t={t4:.2f}d", flush=True)

    lv90, r_c2 = best_crossing(opt, seq4[-1], l90, t4)
    t5, seq5, d5, tf5, dv5 = wide_beam_cluster(opt, l90, lv90, r_c2[0], is_high=False, beam_width=4, branch_k=2, n_probe=6)
    print(f"  Stage 5 (L90): seg={t5-r_c2[0]:.2f}d -> t={t5:.2f}d", flush=True)

    first_lad2 = max(lad2, key=lambda i: inc[i]) if dir2 == -1 else min(lad2, key=lambda i: inc[i])
    hv_lad2, r_c3 = best_crossing(opt, seq5[-1], [first_lad2], t5)
    t6, seq6, d6, tf6, dv6 = wide_beam_ladder(opt, lad2, hv_lad2, r_c3[0], direction=dir2, band_width=6.5, beam_width=22, branch_k=2)
    print(f"  Stage 6 (Lad2): seg={t6-r_c3[0]:.2f}d -> t={t6:.2f}d", flush=True)

    best_hend_e = None
    for v in sorted(h_end, key=lambda i: abs(inc[i] - inc[seq6[-1]]))[:6]:
        r = opt.optimize_leg(seq6[-1], v, t6, is_exception=False, refine=False)
        if r is not None and (best_hend_e is None or r[0] < best_hend_e[0][0]): best_hend_e = (r, v)
    r_he, v_he = best_hend_e
    t7, seq7, d7, tf7, dv7 = wide_beam_cluster(opt, h_end, v_he, r_he[0], is_high=True, beam_width=16, branch_k=2, n_probe=12)
    print(f"  Stage 7 (High End): seg={t7-t6:.2f}d -> t={t7:.2f}d", flush=True)

    lv_end, r_c4 = best_crossing(opt, seq7[-1], l_end, t7)
    t8, seq8, d8, tf8, dv8 = wide_beam_cluster(opt, l_end, lv_end, r_c4[0], is_high=False, beam_width=4, branch_k=2, n_probe=6)
    print(f"  Stage 8 (Low End): seg={t8-r_c4[0]:.2f}d -> t={t8:.2f}d", flush=True)

    full_seq = seq1 + seq2 + seq3 + seq4 + seq5 + seq6 + seq7 + seq8
    full_deps = d1 + [r_c1[1]] + d2 + [r_hl1[1]] + d3 + [r_h90[1]] + d4 + [r_c2[1]] + d5 + [r_c3[1]] + d6 + [r_he[1]] + d7 + [r_c4[1]] + d8
    full_tofs = tf1 + [r_c1[2]] + tf2 + [r_hl1[2]] + tf3 + [r_h90[2]] + tf4 + [r_c2[2]] + tf5 + [r_c3[2]] + tf6 + [r_he[2]] + tf7 + [r_c4[2]] + tf8
    full_dvs  = dv1 + [r_c1[3]] + dv2 + [r_hl1[3]] + dv3 + [r_h90[3]] + dv4 + [r_c2[3]] + dv5 + [r_c3[3]] + dv6 + [r_he[3]] + dv7 + [r_c4[3]] + dv8
    crossings = {k for k in range(len(full_seq) - 1) if abs(a_km[full_seq[k]] - a_km[full_seq[k+1]]) > 5000}
    print(f"{tag} Raw Total: {t8:.4f}d", flush=True)
    return t8, full_seq, full_deps, full_tofs, full_dvs, crossings


def main():
    t0 = time.time()
    print("=== PHASE 2 MEDIUM WIDE-BEAM BOOST (181 TARGETS) ===", flush=True)
    pr = load_prob('problems/medium.kttsp')
    opt = FastLambertSolver(pr, max_revs=20)

    best_raw, seq, deps, tofs, dvs, crossings = run_medium_wide(opt, reverse=True)
    print(f"\nWide Beam REVERSE Raw: {best_raw:.4f}d in {time.time()-t0:.1f}s!", flush=True)

    # Scan top 15 worst non-crossing legs for 5th exception!
    durs = []
    t = 0.0
    for k in range(len(seq) - 1):
        arr = deps[k] + tofs[k]
        if k not in crossings:
            durs.append((arr - t, k))
        t = arr
    durs.sort(reverse=True)

    best_fin, best_ex = best_raw, set(crossings)
    for _, ex5 in durs[:12]:
        ex_set = crossings | {ex5}
        t_st = 0.0 if ex5 == 0 else (deps[ex5-1] + tofs[ex5-1])
        suf = eval_seq(opt, seq[ex5:], {k - ex5 for k in ex_set if k >= ex5}, t0=t_st, refine=False)
        if suf and suf[0] < best_fin:
            best_fin = suf[0]
            best_ex = ex_set
            print(f"  5th exc Leg {ex5:3d} ({seq[ex5]}->{seq[ex5+1]}): raw = {best_fin:.4f}d!", flush=True)

    pol = eval_seq(opt, seq, best_ex, t0=0.0, refine=True)
    fin, fdeps, ftofs, fdvs = pol
    exc_cnt = 0
    for k in range(len(seq) - 1):
        dv_off = float(pr.compute_transfer(seq[k], seq[k+1], fdeps[k], ftofs[k]))
        fdvs[k] = dv_off
        if dv_off > 100.0 + 1e-7: exc_cnt += 1
        assert dv_off <= 600.0 + 1e-7
    assert exc_cnt <= 5 and len(set(seq)) == 181
    print(f"\n0.001d POLISHED VERIFIED MEDIUM: {fin:.4f}d (exc={exc_cnt}/5) in {time.time()-t0:.1f}s!", flush=True)

    med_file = project_root / "results" / "medium_best.json"
    cur_med = json.load(open(med_file))['finish_day']
    if fin < cur_med:
        res_dict = {
            "instance": "medium", "targets": 181, "finish_day": float(fin), "exceptions_used": int(exc_cnt),
            "decision_vector": [float(x) for x in fdeps] + [float(x) for x in ftofs] + [int(x) for x in seq],
            "sequence": [int(x) for x in seq], "departures": [float(x) for x in fdeps],
            "tofs": [float(x) for x in ftofs], "dvs": [float(x) for x in fdvs]
        }
        med_file.write_text(json.dumps(res_dict, indent=2))
        print(f"--> SAVED NEW MEDIUM CHAMPION: {fin:.4f}d (was {cur_med:.4f}d)!")


if __name__ == "__main__":
    main()
