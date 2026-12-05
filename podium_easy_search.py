import json, math, sys, time, itertools, tempfile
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

pr = load_prob('problems/easy.kttsp', 0.001, 200.0)
opt = FastLambertSolver(pr, max_revs=20)
orbits = pr.tomato_orbital_parameters
a_km = orbits[:, 0] / 1e3
inc_deg = np.degrees(orbits[:, 2])

# Fine schedules for Easy (only 49 targets, so accuracy on sharp 99.9 m/s nodal windows is paramount!)
def build_sched(wait_max, wait_step, tofs):
    waits = np.arange(0.0, wait_max + 1e-9, wait_step)
    w_g, t_g = np.meshgrid(waits, tofs, indexing='ij')
    dt = w_g + t_g
    o = np.argsort(dt.ravel(), kind='mergesort')
    return dt.ravel()[o], w_g.ravel()[o], t_g.ravel()[o]

HH_DTS, HH_W, HH_T = build_sched(
    1.90, 0.030,
    np.unique(np.concatenate([
        np.linspace(0.08, 1.2, 28),
        np.linspace(1.2, 3.2, 32),
        np.linspace(3.2, 5.2, 28),
        np.linspace(5.2, 7.0, 22),
    ]))
)
LL_DTS, LL_W, LL_T = build_sched(
    1.0, 0.010,
    np.unique(np.concatenate([
        np.linspace(0.005, 0.35, 40),
        np.linspace(0.35, 1.0, 22),
    ]))
)
EX_DTS, EX_W, EX_T = build_sched(
    1.95, 0.024,
    np.unique(np.concatenate([
        np.linspace(0.10, 0.90, 36),
        np.linspace(0.90, 2.5, 25),
    ]))
)

DP_CACHE = {}

def query_leg_options(u: int, v: int, t_ready: float, is_exc: bool = False, n_opts: int = 3, max_extra: float = 0.6):
    dv_lim = 600.0 if is_exc else 100.0
    if opt.ideal_dv_lb[u, v] > dv_lim:
        return []
    key = (u, v, round(t_ready, 2), is_exc, n_opts)
    if key in DP_CACHE:
        tr0, cached = DP_CACHE[key]
        return [(t_ready + (a - tr0), t_ready + (d - tr0), tf, dv) for (a, d, tf, dv) in cached]
    low_u, low_v = a_km[u] < 8000.0, a_km[v] < 8000.0
    if is_exc:
        dts, ws, ts = EX_DTS, EX_W, EX_T
    elif low_u and low_v:
        dts, ws, ts = LL_DTS, LL_W, LL_T
    else:
        dts, ws, ts = HH_DTS, HH_W, HH_T

    tu, tv = opt.tomatoes[u], opt.tomatoes[v]
    eph_u, eph_v = {}, {}
    hits = []
    first_arr = None
    last_hit_arr = -1e9
    for idx in range(len(dts)):
        dt = float(dts[idx])
        arr = t_ready + dt
        if first_arr is not None and arr > first_arr + max_extra:
            break
        w, t = float(ws[idx]), float(ts[idx])
        if arr - last_hit_arr < 0.25 and len(hits) >= 1:
            continue
        dep = t_ready + w
        if w not in eph_u: eph_u[w] = tu.eph(dep)
        if dt not in eph_v: eph_v[dt] = tv.eph(arr)
        dv = opt.fast_eval(eph_u[w][0], eph_u[w][1], eph_v[dt][0], eph_v[dt][1], t)
        if dv <= dv_lim:
            hits.append((arr, dep, t, dv))
            if first_arr is None:
                first_arr = arr
            last_hit_arr = arr
            if len(hits) >= n_opts:
                break
    DP_CACHE[key] = (t_ready, hits)
    return hits

LEG_CACHE = {}

def query_earliest(u: int, v: int, t_ready: float, is_exc: bool = False):
    key = (u, v, round(t_ready, 2), is_exc)
    if key in LEG_CACHE:
        res = LEG_CACHE[key]
        if res is None:
            return None
        # Adjust cached dep/arr slightly if t_ready changed within 0.005d, or return exact for fast search
        shift = t_ready - round(t_ready, 2)
        if shift <= 0.0:
            return res
    opts = query_leg_options(u, v, t_ready, is_exc=is_exc, n_opts=1, max_extra=0.0)
    res = opts[0] if opts else None
    LEG_CACHE[key] = res
    return res

def dp_eval_chain(seq, t_start, exc_indices_set, beam_k=4, max_extra=0.9):
    states = [(float(t_start), [], [], [])]
    period = 1.9084
    for k in range(len(seq) - 1):
        u, v = seq[k], seq[k+1]
        is_exc = k in exc_indices_set
        buckets = {}
        for cur_t, deps, tofs, dvs in states:
            opts = query_leg_options(u, v, cur_t, is_exc=is_exc, n_opts=3, max_extra=max_extra)
            for arr, dep, tof, dv in opts:
                b = int(((arr % period) / period) * 8) % 8
                if b not in buckets or arr < buckets[b][0]:
                    buckets[b] = (arr, deps + [dep], tofs + [tof], dvs + [dv])
        if not buckets:
            return None
        cand = sorted(buckets.values(), key=lambda x: x[0])
        min_a = cand[0][0]
        states = [c for c in cand if c[0] <= min_a + max_extra][:beam_k]
    return states[0]

def polish_exact_sequence(seq, exc_indices_set):
    """High-precision 0.001d polish + official compute_transfer check."""
    cur_t = 0.0
    deps, tofs, dvs = [], [], []
    for k in range(len(seq) - 1):
        u, v = seq[k], seq[k+1]
        is_exc = k in exc_indices_set
        res = opt.optimize_leg(u, v, cur_t, is_exception=is_exc, refine=True)
        if res is None:
            return None
        arr, dep, tof, dv = res
        deps.append(float(dep)); tofs.append(float(tof)); dvs.append(float(dv))
        cur_t = arr
    return cur_t, deps, tofs, dvs

# Define clusters
low = [i for i in range(49) if a_km[i] < 6000]
high = [i for i in range(49) if a_km[i] >= 6000]
l0 = [i for i in low if abs(inc_deg[i]) < 5]       # [16, 27, 32]
l90 = [i for i in low if abs(inc_deg[i] - 90) < 5] # [4, 11, 17]
l180 = [i for i in low if abs(inc_deg[i] - 180) < 5] # [18, 23, 34]
h0 = [i for i in high if inc_deg[i] < 3.0]         # [3, 14, 33, 42]
lad_up1 = sorted([i for i in high if 3.0 <= inc_deg[i] < 88.0], key=lambda i: inc_deg[i])
h90 = [i for i in high if 88.0 <= inc_deg[i] < 93.0] # [1, 15, 28, 45]
lad_up2 = sorted([i for i in high if 93.0 <= inc_deg[i] < 177.0], key=lambda i: inc_deg[i])
h180 = [i for i in high if inc_deg[i] >= 177.0]    # [10, 12, 41, 46]

print("=== PHASE 1: PODIUM-PUSH GLOBAL SEARCH ON EASY (49 TARGETS) ===", flush=True)

def optimize_direction(reverse=False):
    tag = "REVERSE (0->90->180)" if reverse else "FORWARD (180->90->0)"
    print(f"\n--- Exploring {tag} ---", flush=True)
    if not reverse:
        c_start_low, c_start_high = l180, h180
        lad1, lad2 = list(reversed(lad_up2)), list(reversed(lad_up1))
        c_end_high, c_end_low = h0, l0
    else:
        c_start_low, c_start_high = l0, h0
        lad1, lad2 = list(lad_up1), list(lad_up2)
        c_end_high, c_end_low = h180, l180

    # Step 1: Collect top 12 (start_low + start_high) prefixes entering lad1[0]
    # Keep top 2 L_start orders first so we don't multiply by 6 unnecessarily
    low_starts = []
    for pl in itertools.permutations(c_start_low):
        ct = 0.0; ok = True
        for k in range(len(pl)-1):
            r = query_earliest(pl[k], pl[k+1], ct, False)
            if r is None: ok = False; break
            ct = r[0]
        if ok: low_starts.append((ct, list(pl)))
    low_starts.sort(key=lambda x: x[0])

    prefixes = []
    for ct_l, pl in low_starts[:3]:
        for h_entry in c_start_high:
            r_c1 = query_earliest(pl[-1], h_entry, ct_l, is_exc=True)
            if r_c1 is None: continue
            ct_he = r_c1[0]
            rem_h = [x for x in c_start_high if x != h_entry]
            for ph_tail in itertools.permutations(rem_h):
                ph = [h_entry] + list(ph_tail)
                if abs(inc_deg[ph[-1]] - inc_deg[lad1[0]]) > 7.5:
                    continue
                s = ph + [lad1[0]]
                ct2 = ct_he
                ok2 = True
                for k in range(len(s)-1):
                    r = query_earliest(s[k], s[k+1], ct2, is_exc=False)
                    if r is None or (r[0] - ct2) > 4.5: ok2 = False; break
                    ct2 = r[0]
                if ok2:
                    prefixes.append((ct2, pl + ph))
    prefixes.sort(key=lambda x: x[0])
    sel_prefixes = prefixes[:4]
    print(f"  Best prefix arrival at lad1[0]: {sel_prefixes[0][0]:.3f}d (kept {len(sel_prefixes)} prefixes up to {sel_prefixes[-1][0]:.3f}d)", flush=True)

    # Step 2: Evaluate lad1 across all kept prefixes using DP (try also 0 or 1 extra exc inside lad1!)
    mid_inputs = []
    for t_pre, pre_seq in sel_prefixes:
        r_lad1 = dp_eval_chain([pre_seq[-1]] + lad1, t_pre, set(), beam_k=3, max_extra=0.5)
        if r_lad1:
            mid_inputs.append((r_lad1[0], pre_seq + lad1, None))
            durs = [(r_lad1[1][k] + r_lad1[2][k] - (r_lad1[1][k-1] + r_lad1[2][k-1] if k > 0 else t_pre), k) for k in range(len(lad1))]
            durs.sort(reverse=True)
            for _, b_k in durs[:2]:
                r_exc = dp_eval_chain([pre_seq[-1]] + lad1, t_pre, {b_k}, beam_k=2, max_extra=0.4)
                if r_exc:
                    abs_exc_idx = len(pre_seq) - 1 + b_k
                    mid_inputs.append((r_exc[0], pre_seq + lad1, abs_exc_idx))

    mid_inputs.sort(key=lambda x: x[0])
    kept_mid = mid_inputs[:3]
    print(f"  After lad1: best t={kept_mid[0][0]:.3f}d (exc={kept_mid[0][2]})", flush=True)

    # Step 3: Route H90 + L90 (testing all splits 1..4!) -> lad2[0]
    post_mid = []
    # Pre-find best pl order in L90 once
    best_pls = []
    for pl in itertools.permutations(l90):
        ct_l = kept_mid[0][0] + 1.0
        ok_l = True
        for k in range(len(pl)-1):
            r = query_earliest(pl[k], pl[k+1], ct_l, False)
            if r is None: ok_l = False; break
            ct_l = r[0]
        if ok_l: best_pls.append((ct_l, list(pl)))
    best_pls.sort(key=lambda x: x[0])
    top_pls = [x[1] for x in best_pls[:3]]

    for t_m, seq_m, used_exc in kept_mid:
        best_local_mids = []
        for split in range(1, 5):
            for ph in itertools.permutations(h90):
                if abs(inc_deg[ph[0]] - inc_deg[seq_m[-1]]) > 8.5: continue
                if split < 4 and abs(inc_deg[ph[-1]] - inc_deg[lad2[0]]) > 8.5: continue
                ct_pre = t_m
                ok_pre = True
                pre_nodes = [seq_m[-1]] + list(ph[:split])
                for k in range(len(pre_nodes)-1):
                    r = query_earliest(pre_nodes[k], pre_nodes[k+1], ct_pre, is_exc=False)
                    if r is None or (r[0] - ct_pre) > 4.0: ok_pre = False; break
                    ct_pre = r[0]
                if not ok_pre: continue
                for pl in top_pls:
                    mid_s = [pre_nodes[-1]] + list(pl) + list(ph[split:]) + [lad2[0]]
                    e1, e2 = 0, 3
                    ct = ct_pre
                    ok = True
                    for k in range(len(mid_s)-1):
                        r = query_earliest(mid_s[k], mid_s[k+1], ct, is_exc=(k in (e1, e2)))
                        if r is None or (r[0] - ct) > 4.5: ok = False; break
                        ct = r[0]
                        if len(best_local_mids) >= 3 and ct >= best_local_mids[2][0]:
                            ok = False; break
                    if ok:
                        full_mid = list(ph[:split]) + list(pl) + list(ph[split:])
                        best_local_mids.append((ct, seq_m + full_mid, used_exc))
                        best_local_mids.sort(key=lambda x: x[0])
                        best_local_mids = best_local_mids[:3]
        post_mid.extend(best_local_mids)

    post_mid.sort(key=lambda x: x[0])
    kept_post = post_mid[:6]
    print(f"  After H90+L90 -> lad2[0]: best t={kept_post[0][0]:.3f}d (exc={kept_post[0][2]})", flush=True)

    # Step 4: Route lad2 (testing 5th exc if still free!)
    pre_end = []
    for t_p, seq_p, used_exc in kept_post:
        is_cross_0 = {0} if a_km[seq_p[-1]] < 6000 else set()
        r_lad2 = dp_eval_chain([seq_p[-1]] + lad2, t_p, is_cross_0, beam_k=4, max_extra=0.8)
        if r_lad2:
            pre_end.append((r_lad2[0], seq_p + lad2, used_exc))
            if used_exc is None:
                durs = [(r_lad2[1][k] + r_lad2[2][k] - (r_lad2[1][k-1] + r_lad2[2][k-1] if k > 0 else t_p), k) for k in range(len(lad2)) if k not in is_cross_0]
                durs.sort(reverse=True)
                for _, b_k in durs[:3]:
                    r_exc = dp_eval_chain([seq_p[-1]] + lad2, t_p, is_cross_0 | {b_k}, beam_k=3, max_extra=0.6)
                    if r_exc:
                        pre_end.append((r_exc[0], seq_p + lad2, len(seq_p) - 1 + b_k))

    pre_end.sort(key=lambda x: x[0])
    kept_end = pre_end[:8]
    print(f"  After lad2: best t={kept_end[0][0]:.3f}d (exc={kept_end[0][2]})", flush=True)

    # Step 5: Route H_end + L_end
    candidates = []
    for t_e, seq_e, used_exc in kept_end:
        for ph in itertools.permutations(c_end_high):
            if abs(inc_deg[ph[0]] - inc_deg[seq_e[-1]]) > 8.5: continue
            for pl in itertools.permutations(c_end_low):
                end_s = [seq_e[-1]] + list(ph) + list(pl)
                ex_k = len(ph)
                ct = t_e
                ok = True
                for k in range(len(end_s)-1):
                    r = query_earliest(end_s[k], end_s[k+1], ct, is_exc=(k == ex_k))
                    if r is None: ok = False; break
                    ct = r[0]
                if ok:
                    candidates.append((ct, seq_e + end_s[1:], used_exc))
    if not candidates:
        print(f"  No complete candidates found for {tag}", flush=True)
        return []
    candidates.sort(key=lambda x: x[0])
    print(f"  Raw Best {tag}: {candidates[0][0]:.4f} days!", flush=True)
    return candidates[:5]

t0 = time.time()
fwd_cands = optimize_direction(reverse=False)
rev_cands = optimize_direction(reverse=True)
all_cands = sorted(fwd_cands + rev_cands, key=lambda x: x[0])

print(f"\nSearch complete in {time.time()-t0:.1f}s. Polishing top 5 candidates + scanning ALL 5th exception placements...", flush=True)

best_official = None
cur_best_day = json.load(open(project_root / "results" / "easy_best.json"))['finish_day']

for rank, (raw_t, seq, hint_exc) in enumerate(all_cands[:5]):
    crossings = {k for k in range(len(seq)-1) if abs(a_km[seq[k]] - a_km[seq[k+1]]) > 5000}
    # First evaluate with hint_exc (or DP timing + polish)
    dp_res = dp_eval_chain(seq, 0.0, crossings | ({hint_exc} if hint_exc is not None else set()), beam_k=6, max_extra=1.0)
    if dp_res:
        # Also test top 5 longest legs as 5th exception!
        durs = [(dp_res[1][k] + dp_res[2][k] - (dp_res[1][k-1] + dp_res[2][k-1] if k > 0 else 0.0), k) for k in range(len(seq)-1) if k not in crossings]
        durs.sort(reverse=True)
        exc_trials = ([hint_exc] if hint_exc is not None else []) + [k for _, k in durs[:4]]
        for ex_k in exc_trials:
            # Fine polish from 0 using opt.optimize_leg(refine=True) OR dp?
            # Actually run dp_eval_chain AND polish each leg around DP departures!
            ex_set = crossings | {ex_k}
            # Polish using FastLambertSolver.optimize_leg(refine=True)
            pol = polish_exact_sequence(seq, ex_set)
            if pol and pol[0] < cur_best_day:
                cur_best_day = pol[0]
                best_official = (pol, seq, ex_set)
                print(f"  --> NEW EASY BEST (cand #{rank+1}, 5th exc={ex_k}): {cur_best_day:.4f}d!", flush=True)
            if dp_res[0] < cur_best_day:
                # Verify DP transitions directly!
                print(f"      Note: DP raw got {dp_res[0]:.4f}d vs greedy-refine {pol[0] if pol else 999:.4f}d", flush=True)

if best_official:
    (fin, deps, tofs, dvs), seq, ex_set = best_official
    # Strict verification via TomatoProblem
    exc_cnt = 0
    for k in range(len(seq)-1):
        dv_off = float(pr.compute_transfer(seq[k], seq[k+1], deps[k], tofs[k]))
        dvs[k] = dv_off
        if dv_off > 100.0 + 1e-7: exc_cnt += 1
        assert dv_off <= 600.0 + 1e-7
    assert exc_cnt <= 5 and len(set(seq)) == 49
    res_dict = {
        "instance": "easy",
        "targets": 49,
        "finish_day": float(fin),
        "exceptions_used": int(exc_cnt),
        "decision_vector": [float(x) for x in deps] + [float(x) for x in tofs] + [int(x) for x in seq],
        "sequence": [int(x) for x in seq],
        "departures": [float(x) for x in deps],
        "tofs": [float(x) for x in tofs],
        "dvs": [float(x) for x in dvs]
    }
    (project_root / "results" / "easy_best.json").write_text(json.dumps(res_dict, indent=2))
    print(f"\nSAVED NEW VERIFIED EASY CHAMPION: {fin:.4f} days!")
else:
    print(f"\nBest Easy candidate did not beat current champion ({cur_best_day:.4f}d).")
