"""High-throughput 3D Wave Beam Search, Windowed Or-opt, and Precision Polishing for KTTSP."""
from __future__ import annotations
import math
import time
from typing import List, Tuple, Optional, Set, Dict
import numpy as np

from .fast_lambert import FastLambertSolver


def make_dt_sched(waits: np.ndarray, tofs: np.ndarray, dt_min: float, dt_max: float):
    w_g, t_g = np.meshgrid(waits, tofs, indexing='ij')
    dt = w_g + t_g
    mask = (dt >= dt_min) & (dt <= dt_max)
    dt_m, w_m, t_m = dt[mask], w_g[mask], t_g[mask]
    order = np.argsort(dt_m, kind='mergesort')
    return dt_m[order], w_m[order], t_m[order]


class WaveBeamEngine:
    def __init__(self, problem, max_revs: int = 20):
        self.problem = problem
        self.opt = FastLambertSolver(problem, max_revs=max_revs)
        self.orbits = self.opt.orbits
        self.a_km = self.opt.a_km
        self.inc_deg = self.opt.inc_deg
        self.tomatoes = self.opt.tomatoes

        # High shell 3-tier dt-ascending schedules
        self.h_t1 = make_dt_sched(
            np.array([0.0, 0.03, 0.07, 0.13, 0.21, 0.32, 0.46, 0.64]),
            np.array([0.04, 0.08, 0.13, 0.19, 0.26, 0.34, 0.43, 0.54, 0.66, 0.80, 0.96]),
            0.03, 1.15
        )
        self.h_t2 = make_dt_sched(
            np.arange(0.0, 1.40, 0.04),
            np.arange(0.30, 2.40, 0.05),
            1.15, 2.40
        )
        self.h_t3 = make_dt_sched(
            np.arange(0.0, 2.00, 0.08),
            np.arange(1.20, 6.20, 0.08),
            2.40, 7.50
        )

        # Low shell 2-tier dt-ascending schedules
        self.l_t1 = make_dt_sched(
            np.arange(0.0, 0.18, 0.015),
            np.arange(0.006, 0.26, 0.015),
            0.004, 0.32
        )
        self.l_t2 = make_dt_sched(
            np.arange(0.0, 0.80, 0.025),
            np.arange(0.15, 1.30, 0.030),
            0.32, 1.60
        )

    def get_u(self, idx: int, t_days: float) -> float:
        r, v = self.tomatoes[idx].eph(t_days)
        h = np.cross(r, v)
        hu = h / np.linalg.norm(h)
        nn = np.cross([0.0, 0.0, 1.0], hu)
        n_norm = np.linalg.norm(nn)
        nu = nn / n_norm if n_norm > 1e-6 else np.array([1.0, 0.0, 0.0])
        pu = np.cross(hu, nu)
        return math.degrees(math.atan2(np.dot(r, pu), np.dot(r, nu)) % (2.0 * math.pi))

    def probe(self, u: int, v: int, t_ready: float, is_exc: bool = False,
              tiers=(1, 2, 3), max_dt: float = 1e9) -> Optional[Tuple[float, float, float, float]]:
        if is_exc:
            return self.opt.optimize_leg(u, v, t_ready, is_exception=True, refine=False)
        if self.opt.ideal_dv_lb[u, v] > 100.0:
            return None

        low_u = self.a_km[u] < 8000.0
        low_v = self.a_km[v] < 8000.0
        tu, tv = self.tomatoes[u], self.tomatoes[v]
        eph_u, eph_v = {}, {}

        if low_u and low_v:
            scheds = []
            if 1 in tiers: scheds.append(self.l_t1)
            if 2 in tiers: scheds.append(self.l_t2)
        else:
            scheds = []
            if 1 in tiers: scheds.append(self.h_t1)
            if 2 in tiers: scheds.append(self.h_t2)
            if 3 in tiers: scheds.append(self.h_t3)

        for dts, ws, ts in scheds:
            for idx in range(len(dts)):
                dt = float(dts[idx])
                if dt >= max_dt:
                    return None
                w, t = float(ws[idx]), float(ts[idx])
                dep, arr = t_ready + w, t_ready + dt
                if w not in eph_u:
                    eph_u[w] = tu.eph(dep)
                if dt not in eph_v:
                    eph_v[dt] = tv.eph(arr)
                dv = self.opt.fast_eval(eph_u[w][0], eph_u[w][1], eph_v[dt][0], eph_v[dt][1], t)
                if dv <= 100.0:
                    return (arr, dep, t, dv)
        return None

    def beam_cluster(self, nodes: List[int], start_node: int, t_start: float,
                     beam_width: int = 8, branch_k: int = 2, n_probe: int = 16,
                     is_high: bool = True, log_prefix: str = "") -> Tuple[float, List[int], List[float], List[float], List[float]]:
        """Beam search forward-wave surfing inside an inclination cluster."""
        unv0 = frozenset(nodes) - {start_node}
        beam = [(float(t_start), float(t_start), [start_node], unv0, [], [], [])]
        n_steps = len(unv0)
        max_di = 4.2 if is_high else 4.0

        for step in range(n_steps):
            nxt = []
            seen = set()
            for _sc, cur_t, tour, unv, deps, tofs, dvs in beam:
                curr = tour[-1]
                u_c = self.get_u(curr, cur_t)

                # Edge-of-band protection when remaining targets shrink
                rem_incs = [self.inc_deg[v] for v in unv]
                i_min, i_max = min(rem_incs), max(rem_incs)
                ranked = []
                for v in unv:
                    di = abs(self.inc_deg[v] - self.inc_deg[curr])
                    if di > max_di:
                        continue
                    u_v = self.get_u(v, cur_t)
                    du = (u_v - u_c) % 360.0
                    # Avoid tiny du when di is sizable (1/sin(du) out-of-plane penalty)
                    if is_high and du < 10.0 and di > 0.6:
                        phase_pen = du + 110.0
                    elif not is_high and du < 8.0 and di > 0.8:
                        phase_pen = du + 90.0
                    else:
                        phase_pen = du
                    edge_bonus = -12.0 if (len(unv) <= 25 and (self.inc_deg[v] == i_min or self.inc_deg[v] == i_max)) else 0.0
                    ranked.append((phase_pen + di * 10.0 + edge_bonus, v))
                ranked.sort(key=lambda x: x[0])
                pool = [x[1] for x in ranked[:n_probe]]
                if not pool:
                    pool = sorted(unv, key=lambda v: abs(self.inc_deg[v] - self.inc_deg[curr]))[:6]

                hits = []
                best_dt = 1.15 if is_high else 0.32
                for v in pool:
                    r = self.probe(curr, v, cur_t, tiers=(1,), max_dt=best_dt)
                    if r is not None:
                        hits.append((r, v))
                        if len(hits) >= branch_k:
                            hits.sort(key=lambda h: h[0][0])
                            if hits[branch_k - 1][0][0] - cur_t < (0.16 if is_high else 0.05):
                                break
                if len(hits) < 2:
                    hit_vs = {v for _, v in hits}
                    cur_cut = sorted(hits, key=lambda h: h[0][0])[min(len(hits), branch_k)-1][0][0] - cur_t + 0.5 if hits else 6.0
                    for v in pool[:6]:
                        if v in hit_vs:
                            continue
                        r = self.probe(curr, v, cur_t, tiers=(2, 3), max_dt=cur_cut)
                        if r is not None:
                            hits.append((r, v))
                            if len(hits) >= branch_k:
                                hits.sort(key=lambda h: h[0][0])
                                cur_cut = min(cur_cut, hits[branch_k - 1][0][0] - cur_t + 0.25)
                if not hits:
                    for v in sorted(unv, key=lambda x: abs(self.inc_deg[x] - self.inc_deg[curr]))[:5]:
                        r = self.opt.optimize_leg(curr, v, cur_t, is_exception=False, refine=False)
                        if r is not None:
                            hits.append((r, v))
                            break

                hits.sort(key=lambda x: x[0][0])
                for (arr, dep, tof, dv), v in hits[:branch_k]:
                    nu = unv - {v}
                    # Penalize leaving extreme inclination gap
                    if nu:
                        rem_span = max(abs(self.inc_deg[v] - min(self.inc_deg[x] for x in nu)),
                                       abs(self.inc_deg[v] - max(self.inc_deg[x] for x in nu)))
                        pen = max(0.0, rem_span - 3.2) * 0.15
                    else:
                        pen = 0.0
                    sig = (v, len(nu), round(arr, 1))
                    if sig not in seen:
                        seen.add(sig)
                        nxt.append((arr + pen, arr, tour + [v], nu, deps + [dep], tofs + [tof], dvs + [dv]))

            nxt.sort(key=lambda x: x[0])
            beam = nxt[:beam_width]
            if log_prefix and ((step + 1) % 40 == 0 or step == n_steps - 1):
                print(f"    {log_prefix} step {step+1}/{n_steps}: t={beam[0][1]:.2f}d (seg {(beam[0][1]-t_start):.2f}d, {(beam[0][1]-t_start)/(step+1):.3f}d/leg)", flush=True)

        best = min(beam, key=lambda x: x[1])
        return best[1], best[2], best[4], best[5], best[6]

    def beam_ladder(self, nodes: List[int], entry_node: int, t_start: float,
                    direction: int = -1, band_width: float = 6.5, beam_width: int = 16,
                    branch_k: int = 3, log_prefix: str = "") -> Tuple[float, List[int], List[float], List[float], List[float]]:
        """Beam search with non-monotonic band surfing across inclination ladders."""
        unv0 = frozenset(nodes) - {entry_node}
        beam = [(float(t_start), float(t_start), [entry_node], unv0, [], [], [])]
        n_steps = len(unv0)

        for step in range(n_steps):
            nxt = []
            seen = set()
            for _sc, cur_t, tour, unv, deps, tofs, dvs in beam:
                curr = tour[-1]
                if direction == -1:
                    b_inc = max(self.inc_deg[v] for v in unv)
                    cands = [v for v in unv if self.inc_deg[v] >= b_inc - band_width and abs(self.inc_deg[v] - self.inc_deg[curr]) <= 7.8]
                else:
                    b_inc = min(self.inc_deg[v] for v in unv)
                    cands = [v for v in unv if self.inc_deg[v] <= b_inc + band_width and abs(self.inc_deg[v] - self.inc_deg[curr]) <= 7.8]
                if not cands:
                    cands = sorted(unv, key=lambda v: abs(self.inc_deg[v] - self.inc_deg[curr]))[:5]

                hits = []
                for v in cands:
                    r = self.probe(curr, v, cur_t, tiers=(1,), max_dt=1.15)
                    if r is not None:
                        hits.append((r, v))
                if len(hits) < 2:
                    hit_vs = {v for _, v in hits}
                    cur_cut = 5.5
                    for v in cands:
                        if v in hit_vs:
                            continue
                        r = self.probe(curr, v, cur_t, tiers=(2, 3), max_dt=cur_cut)
                        if r is not None:
                            hits.append((r, v))
                            if len(hits) >= branch_k:
                                hits.sort(key=lambda h: h[0][0])
                                cur_cut = min(cur_cut, hits[branch_k - 1][0][0] - cur_t + 0.3)
                if not hits:
                    for v in sorted(unv, key=lambda x: abs(self.inc_deg[x] - self.inc_deg[curr]))[:5]:
                        r = self.opt.optimize_leg(curr, v, cur_t, is_exception=False, refine=False)
                        if r is not None:
                            hits.append((r, v))
                            break

                hits.sort(key=lambda x: x[0][0])
                for (arr, dep, tof, dv), v in hits[:branch_k]:
                    nu = unv - {v}
                    if nu:
                        if direction == -1:
                            lag = max(0.0, max(self.inc_deg[x] for x in nu) - self.inc_deg[v])
                        else:
                            lag = max(0.0, self.inc_deg[v] - min(self.inc_deg[x] for x in nu))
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
                print(f"    {log_prefix} step {step+1}/{n_steps}: t={beam[0][1]:.2f}d (seg {(beam[0][1]-t_start):.2f}d, {(beam[0][1]-t_start)/(step+1):.3f}d/leg)", flush=True)

        best = min(beam, key=lambda x: x[1])
        return best[1], best[2], best[4], best[5], best[6]

    def polish_sequence(self, seq: List[int], exc_legs: Set[int], t0: float = 0.0) -> Optional[Tuple[float, List[float], List[float], List[float]]]:
        """Fine 0.001d polish + official verification along complete sequence."""
        cur_t = float(t0)
        deps, tofs, dvs = [], [], []
        for k in range(len(seq) - 1):
            u, v = seq[k], seq[k + 1]
            is_exc = k in exc_legs
            res = self.opt.optimize_leg(u, v, cur_t, is_exception=is_exc, refine=True)
            if res is None:
                return None
            arr, dep, tof, dv = res
            deps.append(float(dep))
            tofs.append(float(tof))
            dvs.append(float(dv))
            cur_t = arr
        return cur_t, deps, tofs, dvs
