"""Phase 3 Surgical Podium Push on Hard (1,051 targets):
Dense 0.015d dt-sorted Lambert + max_dt_cut Beam Search + 7.5° Non-Monotonic Ladder + Reverse vs Forward + Windowed Or-opt + 5th Exc.
"""
import json, math, sys, time, tempfile
from pathlib import Path
import numpy as np

project_root = Path(r"C:\Users\Bledar\Projects\keplerian-tomato-tsp")
sys.path.insert(0, str(project_root))

from src.official_utils import TomatoProblem
from src.fast_lambert import FastLambertSolver


def load_prob(f, min_tof, max_t):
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
                       beam_width=6, branch_k=2, n_probe=7, log_prefix=""):
    unv0 = frozenset(nodes) - {start_node}
    beam = [(float(t_start), float(t_start), [start_node], unv0, [], [], [])]
    n_steps = len(unv0)
    max_di = 4.5 if is_high else 4.0

    for step in range(n_steps):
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
                ranked.append((du + di * 12.0, v))
            ranked.sort(key=lambda x: x[0])
            cands = [x[1] for x in ranked[:n_probe]]
            if not cands:
                cands = sorted(unv, key=lambda v: abs(opt.inc_deg[v] - opt.inc_deg[curr]))[:5]

            hits = []
            # Pass 1: fast dense scan up to 1.40d (High) / 0.40d (Low) across all cands!
            fast_cap = 1.40 if is_high else 0.40
            cur_cut = fast_cap
            for v in cands:
                r = opt.optimize_leg(curr, v, cur_t, is_exception=False, refine=False, max_dt_cut=cur_cut)
                if r is not None:
                    hits.append((r, v))
                    hits.sort(key=lambda h: h[0][0])
                    if len(hits) >= branch_k:
                        cur_cut = min(fast_cap, hits[branch_k - 1][0][0] - cur_t + (0.06 if is_high else 0.02))
            if not hits:
                # Pass 2: wider dense scan only if Pass 1 had zero hits
                cur_cut = None
                for v in cands:
                    r = opt.optimize_leg(curr, v, cur_t, is_exception=False, refine=False, max_dt_cut=cur_cut)
                    if r is not None:
                        hits.append((r, v))
                        hits.sort(key=lambda h: h[0][0])
                        if len(hits) >= branch_k:
                            cur_cut = hits[branch_k - 1][0][0] - cur_t + (0.10 if is_high else 0.04)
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
        if log_prefix and ((step + 1) % 40 == 0 or step == n_steps - 1):
            print(f"    {log_prefix} {step+1}/{n_steps}: t={beam[0][1]:.2f}d (seg {beam[0][1]-t_start:.2f}d, {(beam[0][1]-t_start)/(step+1):.3f}d/leg)", flush=True)

    best = min(beam, key=lambda x: x[1])
    return best[1], best[2], best[4], best[5], best[6]


def beam_ladder_dense(opt: FastLambertSolver, nodes, entry_node, t_start, direction=-1,
                      band_width=7.5, beam_width=8, branch_k=2, log_prefix=""):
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
                cands = sorted(unv, key=lambda v: abs(opt.inc_deg[v] - opt.inc_deg[curr]))[:5]

            u_c = get_u(opt.tomatoes[curr], cur_t)
            cands.sort(key=lambda v: ((get_u(opt.tomatoes[v], cur_t) - u_c) % 360.0) + abs(opt.inc_deg[v] - opt.inc_deg[curr]) * 10.0)

            hits = []
            # Pass 1: fast dense scan up to 1.50d
            cur_cut = 1.50
            for v in cands[:6]:
                r = opt.optimize_leg(curr, v, cur_t, is_exception=False, refine=False, max_dt_cut=cur_cut)
                if r is not None:
                    hits.append((r, v))
                    hits.sort(key=lambda h: h[0][0])
                    if len(hits) >= branch_k:
                        cur_cut = min(1.50, hits[branch_k - 1][0][0] - cur_t + 0.08)
            if not hits:
                cur_cut = 5.5
                for v in cands[:6]:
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
        if log_prefix and ((step + 1) % 20 == 0 or step == n_steps - 1):
            print(f"    {log_prefix} {step+1}/{n_steps}: t={beam[0][1]:.2f}d (seg {beam[0][1]-t_start:.2f}d, {(beam[0][1]-t_start)/(step+1):.3f}d/leg)", flush=True)

    best = min(beam, key=lambda x: x[1])
    return best[1], best[2], best[4], best[5], best[6]


def best_crossing(opt: FastLambertSolver, u_exit: int, cands: list, t_ready: float):
    best, bv = None, None
    for v in cands:
        r = opt.optimize_leg(u_exit, v, t_ready, is_exception=True, refine=False)
        if r is not None and (best is None or r[0] < best[0]):
            best, bv = r, v
    return bv, best


def run_hard(opt: FastLambertSolver, reverse: bool = False):
    a_km, inc = opt.a_km, opt.inc_deg
    low = [i for i in range(1051) if a_km[i] < 6000]
    high = [i for i in range(1051) if a_km[i] >= 6000]

    l180 = [i for i in low if abs(inc[i] - 180) < 5]
    l90 = [i for i in low if abs(inc[i] - 90) < 5]
    l0 = [i for i in low if abs(inc[i]) < 5]

    h180 = [i for i in high if inc[i] > 177.0]
    lad_up1 = [i for i in high if 3.0 <= inc[i] <= 87.0]
    h90 = [i for i in high if 87.0 < inc[i] < 93.0]
    lad_up2 = [i for i in high if 93.0 <= inc[i] <= 177.0]
    h0 = [i for i in high if inc[i] < 3.0]

    if not reverse:
        c_l1, c_h1, lad1, direction = l180, h180, lad_up2, -1
        c_h2, lad2, c_l3 = h0, lad_up1, l0
    else:
        c_l1, c_h1, lad1, direction = l0, h0, lad_up1, +1
        c_h2, lad2, c_l3 = h180, lad_up2, l180

    t1, seq1, deps1, tofs1, dvs1 = beam_cluster_dense(opt, c_l1, c_l1[0], 0.0, is_high=False, beam_width=3, branch_k=2, n_probe=7, log_prefix="L_start")
    print(f"  Stage 1 (Low Start): {t1:.2f}d", flush=True)

    cands_h1 = sorted(c_h1, key=lambda i: abs(inc[i] - inc[seq1[-1]]))[:5]
    ent1, rc1 = best_crossing(opt, seq1[-1], cands_h1, t1)
    t2, seq2, deps2, tofs2, dvs2 = beam_cluster_dense(opt, c_h1, ent1, rc1[0], is_high=True, beam_width=5, branch_k=2, n_probe=7, log_prefix="H1")
    print(f"  Stage 2 (H1): seg={t2-rc1[0]:.2f}d -> t={t2:.2f}d", flush=True)

    ent_l1 = max(lad1, key=lambda i: inc[i]) if direction == -1 else min(lad1, key=lambda i: inc[i])
    rl1 = opt.optimize_leg(seq2[-1], ent_l1, t2, is_exception=False, refine=False)
    t3, seq3, deps3, tofs3, dvs3 = beam_ladder_dense(opt, lad1, ent_l1, rl1[0], direction=direction, band_width=7.2, beam_width=8, branch_k=2, log_prefix="Lad1")
    print(f"  Stage 3 (Lad1): seg={t3-t2:.2f}d -> t={t3:.2f}d", flush=True)

    ent_h90 = min(h90, key=lambda i: abs(inc[i] - inc[seq3[-1]]))
    rh90 = opt.optimize_leg(seq3[-1], ent_h90, t3, is_exception=False, refine=False)
    t4, seq4, deps4, tofs4, dvs4 = beam_cluster_dense(opt, h90, ent_h90, rh90[0], is_high=True, beam_width=5, branch_k=2, n_probe=7, log_prefix="H90")
    print(f"  Stage 4 (H90): seg={t4-t3:.2f}d -> t={t4:.2f}d", flush=True)

    cands_l90 = sorted(l90, key=lambda i: abs(inc[i] - inc[seq4[-1]]))[:6]
    ent_l90, rc2 = best_crossing(opt, seq4[-1], cands_l90, t4)
    t5, seq5, deps5, tofs5, dvs5 = beam_cluster_dense(opt, l90, ent_l90, rc2[0], is_high=False, beam_width=3, branch_k=2, n_probe=7, log_prefix="L90")
    print(f"  Stage 5 (L90): seg={t5-rc2[0]:.2f}d -> t={t5:.2f}d", flush=True)

    ent_l2 = max(lad2, key=lambda i: inc[i]) if direction == -1 else min(lad2, key=lambda i: inc[i])
    rc3 = opt.optimize_leg(seq5[-1], ent_l2, t5, is_exception=True, refine=False)
    t6, seq6, deps6, tofs6, dvs6 = beam_ladder_dense(opt, lad2, ent_l2, rc3[0], direction=direction, band_width=7.2, beam_width=8, branch_k=2, log_prefix="Lad2")
    print(f"  Stage 6 (Lad2): seg={t6-rc3[0]:.2f}d -> t={t6:.2f}d", flush=True)

    ent_h2 = min(c_h2, key=lambda i: abs(inc[i] - inc[seq6[-1]]))
    rh2 = opt.optimize_leg(seq6[-1], ent_h2, t6, is_exception=False, refine=False)
    t7, seq7, deps7, tofs7, dvs7 = beam_cluster_dense(opt, c_h2, ent_h2, rh2[0], is_high=True, beam_width=5, branch_k=2, n_probe=7, log_prefix="H_end")
    print(f"  Stage 7 (H_end): seg={t7-t6:.2f}d -> t={t7:.2f}d", flush=True)

    cands_l3 = sorted(c_l3, key=lambda i: abs(inc[i] - inc[seq7[-1]]))[:6]
    ent_l3, rc4 = best_crossing(opt, seq7[-1], cands_l3, t7)
    t8, seq8, deps8, tofs8, dvs8 = beam_cluster_dense(opt, c_l3, ent_l3, rc4[0], is_high=False, beam_width=3, branch_k=2, n_probe=7, log_prefix="L_end")
    print(f"  Stage 8 (Low End): seg={t8-rc4[0]:.2f}d -> t={t8:.2f}d", flush=True)

    full_seq = seq1 + seq2 + seq3 + seq4 + seq5 + seq6 + seq7 + seq8
    full_deps = deps1 + [rc1[1]] + deps2 + [rl1[1]] + deps3 + [rh90[1]] + deps4 + [rc2[1]] + deps5 + [rc3[1]] + deps6 + [rh2[1]] + deps7 + [rc4[1]] + deps8
    full_tofs = tofs1 + [rc1[2]] + tofs2 + [rl1[2]] + tofs3 + [rh90[2]] + tofs4 + [rc2[2]] + tofs5 + [rc3[2]] + tofs6 + [rh2[2]] + tofs7 + [rc4[2]] + tofs8
    full_dvs  = dvs1 + [rc1[3]] + dvs2 + [rl1[3]] + dvs3 + [rh90[3]] + dvs4 + [rc2[3]] + dvs5 + [rc3[3]] + dvs6 + [rh2[3]] + dvs7 + [rc4[3]] + dvs8
    return t8, full_seq, full_deps, full_tofs, full_dvs


def polish_seq(opt: FastLambertSolver, seq, exc_legs, t0=0.0):
    cur_t = float(t0)
    deps, tofs, dvs = [], [], []
    for k in range(len(seq)-1):
        r = opt.optimize_leg(seq[k], seq[k+1], cur_t, is_exception=(k in exc_legs), refine=True)
        if r is None:
            return None
        deps.append(float(r[1])); tofs.append(float(r[2])); dvs.append(float(r[3]))
        cur_t = r[0]
    return cur_t, deps, tofs, dvs


def main():
    t0 = time.time()
    pr = load_prob('problems/hard.kttsp', 6.944444444444445e-4, 3000.0)
    opt = FastLambertSolver(pr, max_revs=20)
    print("=== PHASE 3 SURGICAL PODIUM PUSH: HARD (1,051 TARGETS) ===", flush=True)

    print("\n--- Testing FORWARD (180 -> 90 -> 0) ---", flush=True)
    ft, fseq, fdeps, ftofs, fdvs = run_hard(opt, reverse=False)
    print(f"FORWARD Raw: {ft:.4f}d", flush=True)

    print("\n--- Testing REVERSE (0 -> 90 -> 180) ---", flush=True)
    rt, rseq, rdeps, rtofs, rdvs = run_hard(opt, reverse=True)
    print(f"REVERSE Raw: {rt:.4f}d", flush=True)

    cur_t, seq, deps, tofs, dvs = (ft, fseq, fdeps, ftofs, fdvs) if ft <= rt else (rt, rseq, rdeps, rtofs, rdvs)
    assert len(seq) == 1051 and len(set(seq)) == 1051
    crossings = {k for k in range(len(seq)-1) if abs(opt.a_km[seq[k]] - opt.a_km[seq[k+1]]) > 5000.0}

    # Windowed Or-opt (1-node) + 2-opt ILS on worst High legs (> 2.2d)
    print(f"\nRunning Windowed ILS on winner (raw={cur_t:.4f}d)...", flush=True)
    for rnd in range(2):
        improved = False
        durs_raw = []
        t_tmp = 0.0
        for k in range(len(seq) - 1):
            arr = deps[k] + tofs[k]
            if k not in crossings and opt.a_km[seq[k]] >= 6000 and opt.a_km[seq[k+1]] >= 6000 and (arr - t_tmp) > 2.2:
                durs_raw.append((arr - t_tmp, k))
            t_tmp = arr
        durs_raw.sort(reverse=True)
        tried = set()
        for _dt, k_bad in durs_raw[:15]:
            if any(abs(k_bad - tk) <= 3 for tk in tried): continue
            tried.add(k_bad)
            lo = max(1, k_bad - 3)
            hi = min(len(seq) - 3, k_bad + 4)
            for c in [c for c in crossings if lo - 1 <= c <= hi + 1]:
                if c < k_bad: lo = max(lo, c + 1)
                else: hi = min(hi, c)
            if hi - lo < 2: continue
            cands_s = []
            for i in range(lo, hi):
                for j in range(i + 1, hi + 1):
                    cands_s.append(seq[:i] + seq[i:j+1][::-1] + seq[j+1:])
            for i in range(lo, hi + 1):
                nd = seq[i]; bs = seq[:i] + seq[i+1:]
                for pos in range(lo, hi + 1):
                    if pos != i: cands_s.append(bs[:pos] + [nd] + bs[pos:])
            t_start = deps[lo - 2] + tofs[lo - 2] if lo >= 2 else 0.0
            cur_sub_end = deps[hi + 1] + tofs[hi + 1]
            best_sub = None
            for cs in cands_s:
                if any(abs(opt.inc_deg[cs[idx]] - opt.inc_deg[cs[idx+1]]) > 8.5 for idx in range(lo - 1, hi + 2)): continue
                ct_s = t_start; ok = True; sd, stf, sdv = [], [], []
                for idx in range(lo - 1, hi + 2):
                    r = opt.optimize_leg(cs[idx], cs[idx+1], ct_s, is_exception=(idx in crossings), refine=False, max_dt_cut=cur_sub_end - ct_s + 0.5)
                    if r is None: ok = False; break
                    sd.append(r[1]); stf.append(r[2]); sdv.append(r[3]); ct_s = r[0]
                    if ct_s >= cur_sub_end - 0.1: ok = False; break
                if ok and (best_sub is None or ct_s < best_sub[0]):
                    best_sub = (ct_s, cs, sd, stf, sdv)
            if best_sub:
                ct_s, cs, sd, stf, sdv = best_sub
                # Verify downstream chain from hi+2 cleanly to end
                ct_d = ct_s; ok_d = True; dd, dtf, ddv = [], [], []
                for idx in range(hi + 2, len(cs) - 1):
                    r = opt.optimize_leg(cs[idx], cs[idx+1], ct_d, is_exception=(idx in crossings), refine=False)
                    if r is None: ok_d = False; break
                    dd.append(r[1]); dtf.append(r[2]); ddv.append(r[3]); ct_d = r[0]
                    if ct_d >= cur_t - 0.05: ok_d = False; break
                if ok_d and ct_d < cur_t - 0.05:
                    cur_t = ct_d
                    seq = cs
                    deps = deps[:lo-1] + sd + dd
                    tofs = tofs[:lo-1] + stf + dtf
                    dvs  = dvs[:lo-1] + sdv + ddv
                    improved = True
                    print(f"  ILS round {rnd+1} leg {k_bad}: dropped to {cur_t:.4f}d!", flush=True)
        if not improved: break

    print(f"\nPolishing winner (raw={cur_t:.4f}d)...", flush=True)
    pol = polish_seq(opt, seq, crossings)
    base_fin, bdeps, btofs, bdvs = pol
    print(f"  Polished (4 exc): {base_fin:.4f}d", flush=True)

    durs = [(bdeps[k] - (bdeps[k-1]+btofs[k-1] if k>0 else 0.0) + btofs[k], k) for k in range(len(bdeps)) if k not in crossings]
    durs.sort(reverse=True)

    best_fin = base_fin
    best_tup = pol
    for _, b_k in durs[:10]:
        t_sk = bdeps[b_k-1] + btofs[b_k-1] if b_k > 0 else 0.0
        sub = polish_seq(opt, seq[b_k:], {0} | {k - b_k for k in crossings if k > b_k}, t0=t_sk)
        if sub:
            print(f"  5th exc Leg {b_k:4d} ({seq[b_k]:4d}->{seq[b_k+1]:4d}): {sub[0]:.4f}d", flush=True)
            if sub[0] < best_fin:
                best_fin = sub[0]
                best_tup = (sub[0], bdeps[:b_k] + sub[1], btofs[:b_k] + sub[2], bdvs[:b_k] + sub[3])

    cur_champ_path = project_root / "results" / "hard_best.json"
    cur_champ = json.load(open(cur_champ_path))['finish_day']
    if best_tup and best_fin < cur_champ:
        fin, df, tf, dvf = best_tup
        exc_cnt = 0
        for k in range(len(seq)-1):
            dv_off = float(pr.compute_transfer(seq[k], seq[k+1], df[k], tf[k]))
            dvf[k] = dv_off
            if dv_off > 100.0 + 1e-7: exc_cnt += 1
            assert dv_off <= 600.0 + 1e-7
        assert exc_cnt <= 5
        res_dict = {
            "instance": "hard", "targets": 1051, "finish_day": float(fin), "exceptions_used": int(exc_cnt),
            "decision_vector": [float(x) for x in df] + [float(x) for x in tf] + [int(x) for x in seq],
            "sequence": [int(x) for x in seq], "departures": [float(x) for x in df],
            "tofs": [float(x) for x in tf], "dvs": [float(x) for x in dvf]
        }
        cur_champ_path.write_text(json.dumps(res_dict, indent=2))
        print(f"\n--> UPDATED HARD CHAMPION: {fin:.4f}d (was {cur_champ:.4f}d) in {time.time()-t0:.1f}s!", flush=True)
    else:
        print(f"\nCurrent Hard champion ({cur_champ:.4f}d) preserved (cand {best_fin:.4f}d).", flush=True)


if __name__ == "__main__":
    main()
