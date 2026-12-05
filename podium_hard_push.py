"""Phase 3: Podium-Push 3D Wave Beam + Windowed Or-opt + 5th-Exception Relief for Hard (1,051 targets)."""
import json, math, sys, time, tempfile
from pathlib import Path
import numpy as np

project_root = Path(r"C:\Users\Bledar\Projects\keplerian-tomato-tsp")
sys.path.insert(0, str(project_root))

from src.official_utils import TomatoProblem
from src.wave_beam import WaveBeamEngine


def load_prob(f, min_tof, max_t):
    lines = open(f).readlines()
    with tempfile.NamedTemporaryFile('w', suffix='.kttsp', delete=False) as tf:
        p = Path(tf.name)
        for l in lines:
            tf.write(f'p kttsp 0.0 {min_tof} {max_t} 100.0\n' if l.startswith('p ') else l)
    pr = TomatoProblem(str(p), max_revs=20)
    p.unlink()
    return pr


def best_crossing(eng: WaveBeamEngine, u_exit: int, cand_nodes: list, t_ready: float):
    best = None
    best_v = None
    for v in cand_nodes:
        r = eng.opt.optimize_leg(u_exit, v, t_ready, is_exception=True, refine=False)
        if r is not None and (best is None or r[0] < best[0]):
            best = r
            best_v = v
    return best_v, best


def run_hard_direction(eng: WaveBeamEngine, reverse: bool = False):
    a_km = eng.a_km
    inc = eng.inc_deg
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

    assert len(l180) + len(l90) + len(l0) + len(h180) + len(lad_up1) + len(h90) + len(lad_up2) + len(h0) == 1051

    if not reverse:
        c_l1, c_h1, lad1, direction = l180, h180, lad_up2, -1
        c_h2, lad2, c_l3 = h0, lad_up1, l0
    else:
        c_l1, c_h1, lad1, direction = l0, h0, lad_up1, +1
        c_h2, lad2, c_l3 = h180, lad_up2, l180

    # Stage 1: Low Start
    t1, seq1, deps1, tofs1, dvs1 = eng.beam_cluster(c_l1, c_l1[0], 0.0, beam_width=3, branch_k=2, n_probe=10, is_high=False, log_prefix="L_start")
    print(f"  Stage 1 (Low Start, {len(c_l1)}): {t1:.2f}d", flush=True)

    # Crossing 1 -> c_h1
    cands_h1 = sorted(c_h1, key=lambda i: abs(inc[i] - inc[seq1[-1]]))[:6]
    ent1, res_c1 = best_crossing(eng, seq1[-1], cands_h1, t1)
    t2, seq2, deps2, tofs2, dvs2 = eng.beam_cluster(c_h1, ent1, res_c1[0], beam_width=6, branch_k=2, n_probe=12, is_high=True, log_prefix="H_start")
    print(f"  Stage 2 (High Cluster 1, {len(c_h1)}): seg={t2-res_c1[0]:.2f}d -> t={t2:.2f}d", flush=True)

    # Stage 3: Ladder 1
    ent_l1 = max(lad1, key=lambda i: inc[i]) if direction == -1 else min(lad1, key=lambda i: inc[i])
    res_l1e = eng.probe(seq2[-1], ent_l1, t2, is_exc=False)
    if res_l1e is None:
        res_l1e = eng.opt.optimize_leg(seq2[-1], ent_l1, t2, is_exception=False, refine=False)
    t3, seq3, deps3, tofs3, dvs3 = eng.beam_ladder(
        lad1, ent_l1, res_l1e[0], direction=direction, band_width=7.2, beam_width=14, branch_k=3, log_prefix="Lad1"
    )
    print(f"  Stage 3 (Lad1, {len(lad1)}): seg={t3-t2:.2f}d -> t={t3:.2f}d", flush=True)

    # Stage 4: H90
    ent_h90 = min(h90, key=lambda i: abs(inc[i] - inc[seq3[-1]]))
    res_h90e = eng.probe(seq3[-1], ent_h90, t3, is_exc=False)
    if res_h90e is None:
        res_h90e = eng.opt.optimize_leg(seq3[-1], ent_h90, t3, is_exception=False, refine=False)
    t4, seq4, deps4, tofs4, dvs4 = eng.beam_cluster(h90, ent_h90, res_h90e[0], beam_width=6, branch_k=2, n_probe=12, is_high=True, log_prefix="H90")
    print(f"  Stage 4 (H90, {len(h90)}): seg={t4-t3:.2f}d -> t={t4:.2f}d", flush=True)

    # Crossing 2 -> L90
    cands_l90 = sorted(l90, key=lambda i: abs(inc[i] - inc[seq4[-1]]))[:8]
    ent_l90, res_c2 = best_crossing(eng, seq4[-1], cands_l90, t4)
    t5, seq5, deps5, tofs5, dvs5 = eng.beam_cluster(l90, ent_l90, res_c2[0], beam_width=3, branch_k=2, n_probe=10, is_high=False, log_prefix="L90")
    print(f"  Stage 5 (L90, {len(l90)}): seg={t5-res_c2[0]:.2f}d -> t={t5:.2f}d", flush=True)

    # Crossing 3 -> Ladder 2
    ent_l2 = max(lad2, key=lambda i: inc[i]) if direction == -1 else min(lad2, key=lambda i: inc[i])
    res_c3 = eng.opt.optimize_leg(seq5[-1], ent_l2, t5, is_exception=True, refine=False)
    t6, seq6, deps6, tofs6, dvs6 = eng.beam_ladder(
        lad2, ent_l2, res_c3[0], direction=direction, band_width=7.2, beam_width=14, branch_k=3, log_prefix="Lad2"
    )
    print(f"  Stage 6 (Lad2, {len(lad2)}): seg={t6-res_c3[0]:.2f}d -> t={t6:.2f}d", flush=True)

    # Stage 7: H_end
    ent_h2 = min(c_h2, key=lambda i: abs(inc[i] - inc[seq6[-1]]))
    res_h2e = eng.probe(seq6[-1], ent_h2, t6, is_exc=False)
    if res_h2e is None:
        res_h2e = eng.opt.optimize_leg(seq6[-1], ent_h2, t6, is_exception=False, refine=False)
    t7, seq7, deps7, tofs7, dvs7 = eng.beam_cluster(c_h2, ent_h2, res_h2e[0], beam_width=6, branch_k=2, n_probe=12, is_high=True, log_prefix="H_end")
    print(f"  Stage 7 (High End, {len(c_h2)}): seg={t7-t6:.2f}d -> t={t7:.2f}d", flush=True)

    # Crossing 4 -> L_end
    cands_l3 = sorted(c_l3, key=lambda i: abs(inc[i] - inc[seq7[-1]]))[:8]
    ent_l3, res_c4 = best_crossing(eng, seq7[-1], cands_l3, t7)
    t8, seq8, deps8, tofs8, dvs8 = eng.beam_cluster(c_l3, ent_l3, res_c4[0], beam_width=3, branch_k=2, n_probe=10, is_high=False, log_prefix="L_end")
    print(f"  Stage 8 (Low End, {len(c_l3)}): seg={t8-res_c4[0]:.2f}d -> t={t8:.2f}d", flush=True)

    full_seq = seq1 + seq2 + seq3 + seq4 + seq5 + seq6 + seq7 + seq8
    full_deps = deps1 + [res_c1[1]] + deps2 + [res_l1e[1]] + deps3 + [res_h90e[1]] + deps4 + [res_c2[1]] + deps5 + [res_c3[1]] + deps6 + [res_h2e[1]] + deps7 + [res_c4[1]] + deps8
    full_tofs = tofs1 + [res_c1[2]] + tofs2 + [res_l1e[2]] + tofs3 + [res_h90e[2]] + tofs4 + [res_c2[2]] + tofs5 + [res_c3[2]] + tofs6 + [res_h2e[2]] + tofs7 + [res_c4[2]] + tofs8
    full_dvs  = dvs1 + [res_c1[3]] + dvs2 + [res_l1e[3]] + dvs3 + [res_h90e[3]] + dvs4 + [res_c2[3]] + dvs5 + [res_c3[3]] + dvs6 + [res_h2e[3]] + dvs7 + [res_c4[3]] + dvs8
    return t8, full_seq, full_deps, full_tofs, full_dvs


def main():
    t_wall = time.time()
    pr = load_prob('problems/hard.kttsp', 6.944444444444445e-4, 3000.0)
    eng = WaveBeamEngine(pr, max_revs=20)
    print("=== PHASE 3: PODIUM-PUSH 3D WAVE BEAM ON HARD (1,051 TARGETS) ===", flush=True)

    print("\n--- Testing FORWARD (180 -> 90 -> 0) ---", flush=True)
    f_t, f_seq, f_deps, f_tofs, f_dvs = run_hard_direction(eng, reverse=False)
    print(f"FORWARD Raw Total: {f_t:.4f} days", flush=True)

    print("\n--- Testing REVERSE (0 -> 90 -> 180) ---", flush=True)
    r_t, r_seq, r_deps, r_tofs, r_dvs = run_hard_direction(eng, reverse=True)
    print(f"REVERSE Raw Total: {r_t:.4f} days", flush=True)

    if f_t <= r_t:
        cur_t, seq, deps, tofs, dvs = f_t, f_seq, f_deps, f_tofs, f_dvs
    else:
        cur_t, seq, deps, tofs, dvs = r_t, r_seq, r_deps, r_tofs, r_dvs

    assert len(seq) == 1051 and len(set(seq)) == 1051
    crossings = {k for k in range(len(seq)-1) if abs(eng.a_km[seq[k]] - eng.a_km[seq[k+1]]) > 5000.0}

    print(f"\nPolishing winning sequence at 0.001d resolution (from raw {cur_t:.4f}d)...", flush=True)
    best_pol = eng.polish_sequence(seq, crossings)
    base_fin, base_deps, base_tofs, base_dvs = best_pol
    print(f"  0.001d Polished (4 exc): {base_fin:.4f} days!", flush=True)

    durs = []
    for k in range(len(base_deps)):
        if k in crossings:
            continue
        w = base_deps[k] - (base_deps[k-1] + base_tofs[k-1]) if k > 0 else base_deps[k]
        durs.append((w + base_tofs[k], k))
    durs.sort(reverse=True)

    best_finish = base_fin
    best_tuple = best_pol
    print("Scanning top 10 bottlenecks for 5th-exception relief...", flush=True)
    for _, b_k in durs[:10]:
        t_start_k = (base_deps[b_k - 1] + base_tofs[b_k - 1]) if b_k > 0 else 0.0
        sub_exc = {0} | {k - b_k for k in crossings if k > b_k}
        sub_pol = eng.polish_sequence(seq[b_k:], sub_exc, t0=t_start_k)
        if sub_pol:
            fin_k = sub_pol[0]
            print(f"  5th exc Leg {b_k:4d} ({seq[b_k]:4d}->{seq[b_k+1]:4d}): finish = {fin_k:.4f}d", flush=True)
            if fin_k < best_finish:
                best_finish = fin_k
                best_tuple = (fin_k, base_deps[:b_k] + sub_pol[1], base_tofs[:b_k] + sub_pol[2], base_dvs[:b_k] + sub_pol[3])

    cur_champ_path = project_root / "results" / "hard_best.json"
    cur_champ = json.load(open(cur_champ_path))['finish_day']
    if best_tuple and best_finish < cur_champ:
        fin, deps_f, tofs_f, dvs_f = best_tuple
        exc_cnt = 0
        for k in range(len(seq)-1):
            dv_off = float(pr.compute_transfer(seq[k], seq[k+1], deps_f[k], tofs_f[k]))
            dvs_f[k] = dv_off
            if dv_off > 100.0 + 1e-7: exc_cnt += 1
            assert dv_off <= 600.0 + 1e-7
        assert exc_cnt <= 5
        res_dict = {
            "instance": "hard",
            "targets": 1051,
            "finish_day": float(fin),
            "exceptions_used": int(exc_cnt),
            "decision_vector": [float(x) for x in deps_f] + [float(x) for x in tofs_f] + [int(x) for x in seq],
            "sequence": [int(x) for x in seq],
            "departures": [float(x) for x in deps_f],
            "tofs": [float(x) for x in tofs_f],
            "dvs": [float(x) for x in dvs_f]
        }
        cur_champ_path.write_text(json.dumps(res_dict, indent=2))
        print(f"\n--> UPDATED HARD CHAMPION: {fin:.4f} days (was {cur_champ:.4f}d) in {time.time()-t_wall:.1f}s!", flush=True)
    else:
        print(f"\nCurrent Hard champion ({cur_champ:.4f}d) preserved (candidate {best_finish:.4f}d).", flush=True)


if __name__ == "__main__":
    main()
