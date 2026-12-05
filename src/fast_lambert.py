"""Ultra-fast exact multi-rev Lambert transfer solver with 2-level dt-ascending search and eph caching."""
from __future__ import annotations
import math
import numpy as np
import pykep as pk
from typing import Optional, Tuple

class FastLambertSolver:
    def __init__(self, problem, max_revs: int = 20):
        self.problem = problem
        self.max_revs = int(max_revs)
        self.mu = float(getattr(problem, 'mu_moon', 4.9048695e12))
        self.orbits = np.asarray(problem.tomato_orbital_parameters, dtype=np.float64)
        self.n = self.orbits.shape[0]
        self.a_km = self.orbits[:, 0] / 1e3
        self.inc_deg = np.degrees(self.orbits[:, 2])
        self.tomatoes = problem.tomatoes

        # Compute exact plane-change lower bound matrix (ideal_dv)
        a, e, inc, raan, argp, nu = self.orbits.T
        nx = np.sin(inc) * np.sin(raan)
        ny = -np.sin(inc) * np.cos(raan)
        nz = np.cos(inc)
        normals = np.column_stack((nx, ny, nz))
        dots = np.clip(normals @ normals.T, -1.0, 1.0)
        plane = np.arccos(dots)
        rp = np.minimum(a[:, None], a[None, :])
        ra = np.maximum(a[:, None], a[None, :])
        vp_c = np.sqrt(self.mu / rp)
        va_c = np.sqrt(self.mu / ra)
        same_shell = (ra / rp) < 1.3
        vmean = 0.5 * (vp_c + va_c)
        dv_same = 0.95 * np.sqrt((vp_c - va_c)**2 + (2.0 * vmean * np.sin(plane / 2.0))**2)
        vp_t = np.sqrt(2.0 * self.mu * ra / (rp * (rp + ra)))
        va_t = np.sqrt(2.0 * self.mu * rp / (ra * (rp + ra)))
        dv_cross = 0.95 * (np.abs(vp_t - vp_c) + np.sqrt(np.maximum(0.0, va_c**2 + va_t**2 - 2.0 * va_c * va_t * np.cos(plane))))
        self.ideal_dv_lb = np.where(same_shell, dv_same, dv_cross)
        np.fill_diagonal(self.ideal_dv_lb, 0.0)

        # High-accuracy dt-sorted schedules (used with max_dt_cut for fast hits)
        self._ll_sched = self._build_schedule(
            wait_max=0.60, wait_step=0.008,
            tofs=np.unique(np.concatenate([
                np.linspace(0.005, 0.32, 46),
                np.linspace(0.32, 1.4, 24),
                np.linspace(1.4, 2.5, 10),
            ]))
        )
        self._hh_sched = self._build_schedule(
            wait_max=2.05, wait_step=0.024,
            tofs=np.unique(np.concatenate([
                np.linspace(0.05, 1.2, 34),
                np.linspace(1.2, 4.5, 58),
                np.linspace(4.5, 7.5, 30),
                np.linspace(7.5, 9.5, 12),
            ]))
        )
        self._ex_sched = self._build_schedule(
            wait_max=2.05, wait_step=0.025,
            tofs=np.unique(np.concatenate([
                np.linspace(0.10, 0.90, 42),
                np.linspace(0.90, 2.2, 20),
                np.linspace(2.2, 4.0, 10),
            ]))
        )

    @staticmethod
    def _build_schedule(wait_max: float, wait_step: float, tofs: np.ndarray):
        waits = np.arange(0.0, wait_max + 1e-9, wait_step)
        w_grid, t_grid = np.meshgrid(waits, tofs, indexing='ij')
        dt = w_grid + t_grid
        order = np.argsort(dt.ravel(), kind='mergesort')
        return dt.ravel()[order], w_grid.ravel()[order], t_grid.ravel()[order]

    def fast_eval(self, r_i, v_i, r_j, v_j, tof_days: float) -> float:
        tof_sec = tof_days * 86400.0
        n_revs = min(self.max_revs, int(tof_days * 4.5) + 1)
        best_dv = float('inf')
        for cw in (False, True):
            try:
                lp = pk.lambert_problem(r_i, r_j, tof_sec, self.mu, cw, n_revs)
            except Exception:
                continue
            for v1, v2 in zip(lp.get_v1(), lp.get_v2()):
                dv1 = math.sqrt((v1[0] - v_i[0])**2 + (v1[1] - v_i[1])**2 + (v1[2] - v_i[2])**2)
                dv2 = math.sqrt((v2[0] - v_j[0])**2 + (v2[1] - v_j[1])**2 + (v2[2] - v_j[2])**2)
                tot = dv1 + dv2
                if tot < best_dv:
                    best_dv = tot
        return best_dv

    def optimize_leg(self, u: int, v: int, t_ready: float, is_exception: bool = False,
                     refine: bool = True, max_dt_cut: Optional[float] = None) -> Optional[Tuple[float, float, float, float]]:
        dv_limit = 600.0 if is_exception else 100.0
        if self.ideal_dv_lb[u, v] > dv_limit:
            return None

        low_u = self.a_km[u] < 8000.0
        low_v = self.a_km[v] < 8000.0
        if is_exception:
            dts, waits, tofs = self._ex_sched
        elif low_u and low_v:
            dts, waits, tofs = self._ll_sched
        else:
            dts, waits, tofs = self._hh_sched

        tu = self.tomatoes[u]
        tv = self.tomatoes[v]
        eph_u = {}
        eph_v = {}

        best_cand = None
        limit_dt = max_dt_cut if max_dt_cut is not None else 1e9

        # Fast-path at wait = 0.0 (immediate departure) for short arcs!
        if not is_exception:
            ri0, vi0 = tu.eph(t_ready)
            eph_u[0.0] = (ri0, vi0)
            zero_tofs = np.linspace(0.01, 0.30, 22) if (low_u and low_v) else np.linspace(0.06, 0.85, 32)
            for zt in zero_tofs:
                t = float(zt)
                if t >= limit_dt:
                    break
                arr = t_ready + t
                if t not in eph_v:
                    eph_v[t] = tv.eph(arr)
                rj, vj = eph_v[t]
                dv = self.fast_eval(ri0, vi0, rj, vj, t)
                if dv <= dv_limit:
                    best_cand = (arr, t_ready, t, dv)
                    limit_dt = t
                    break

        for idx in range(len(dts)):
            dt = float(dts[idx])
            if dt >= limit_dt:
                break
            w = float(waits[idx])
            t = float(tofs[idx])
            dep = t_ready + w
            arr = t_ready + dt
            if w not in eph_u:
                eph_u[w] = tu.eph(dep)
            if dt not in eph_v:
                eph_v[dt] = tv.eph(arr)
            ri, vi = eph_u[w]
            rj, vj = eph_v[dt]
            dv = self.fast_eval(ri, vi, rj, vj, t)
            if dv <= dv_limit:
                best_cand = (arr, dep, t, dv)
                break

        if best_cand is None:
            return None

        if refine:
            arr0, dep0, tof0, dv0 = best_cand
            best_cand_r = best_cand
            # Medium-to-fine local 2D polish around best coarse hit (can move wait or tof earlier by ~0.06d)
            w_rad = 0.05 if not (low_u and low_v) else 0.015
            t_rad = 0.06 if not (low_u and low_v) else 0.020
            step = 0.004 if not (low_u and low_v) else 0.002
            for d in np.arange(max(t_ready, dep0 - w_rad), dep0 + w_rad * 0.5 + 1e-9, step):
                min_t = max(0.001, tof0 - t_rad)
                if d + min_t >= best_cand_r[0]:
                    break
                ri, vi = tu.eph(d)
                for t in np.arange(min_t, tof0 + t_rad * 0.4 + 1e-9, step):
                    arr = d + t
                    if arr >= best_cand_r[0]:
                        break
                    rj, vj = tv.eph(arr)
                    dv = self.fast_eval(ri, vi, rj, vj, t)
                    if dv <= dv_limit:
                        best_cand_r = (arr, float(d), float(t), dv)
            # Final ultra-fine 0.001d polish around best_cand_r
            arr1, dep1, tof1, _ = best_cand_r
            for d in np.arange(max(t_ready, dep1 - 0.006), dep1 + 0.003, 0.001):
                if d + max(0.001, tof1 - 0.008) >= best_cand_r[0]:
                    break
                ri, vi = tu.eph(d)
                for t in np.arange(max(0.001, tof1 - 0.008), tof1 + 0.003, 0.001):
                    arr = d + t
                    if arr >= best_cand_r[0]:
                        break
                    rj, vj = tv.eph(arr)
                    dv = self.fast_eval(ri, vi, rj, vj, t)
                    if dv <= dv_limit:
                        best_cand_r = (arr, float(d), float(t), dv)

            dv_off = float(self.problem.compute_transfer(u, v, best_cand_r[1], best_cand_r[2]))
            if dv_off <= dv_limit:
                best_cand = (best_cand_r[0], best_cand_r[1], best_cand_r[2], dv_off)
            else:
                dv_off0 = float(self.problem.compute_transfer(u, v, best_cand[1], best_cand[2]))
                if dv_off0 <= dv_limit:
                    best_cand = (best_cand[0], best_cand[1], best_cand[2], dv_off0)
                else:
                    return None

        return best_cand
