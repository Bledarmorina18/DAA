"""Astrodynamics adapter and exact transfer cache for the KTTSP solver.

Exact costs are delegated to ESA's supplied TomatoProblem.compute_transfer.
The inexpensive orbital signatures only rank candidates; they never certify
feasibility.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
from typing import Optional

import numpy as np
try:
    import pykep as pk
except Exception:
    pk = None

try:
    from numba import njit
except Exception:  # numba is an optional acceleration
    def njit(*args, **kwargs):
        if args and callable(args[0]):
            return args[0]
        return lambda fn: fn


@njit(cache=True)
def _angular_distance(a: float, b: float) -> float:
    d = abs(a - b) % (2.0 * math.pi)
    return min(d, 2.0 * math.pi - d)


@njit(cache=True)
def _signature_distance(a, b) -> float:
    # Scale each orbital component into a useful rough neighborhood metric.
    return (abs(a[0] - b[0]) / 1.0e6 + 2.0 * abs(a[1] - b[1])
            + _angular_distance(a[2], b[2]) + _angular_distance(a[3], b[3])
            + _angular_distance(a[4], b[4]))


@dataclass(frozen=True)
class Transfer:
    dv: float
    depart: float
    tof: float


class AstroCore:
    """Caches exact Lambert costs and supplies a safe surrogate ordering."""
    def __init__(self, problem, orbital_parameters, max_revs: int = 20):
        self.problem = problem
        self.orbits = np.asarray(orbital_parameters, dtype=np.float64)
        self.mu = float(getattr(problem,"mu_moon",4.9048695e12))
        self.elements = self.orbits.copy()
        a,e,inc,raan,argp,nu=self.orbits.T
        eccentric=np.sqrt(np.maximum(0.0,(1.0-e)/(1.0+e)))*np.tan(nu/2.0)
        ecc_anomaly=2.0*np.arctan(eccentric)
        self.M0=np.mod(ecc_anomaly-e*np.sin(ecc_anomaly),2.0*np.pi)
        self.mean_motion=np.sqrt(self.mu/(a**3))*86400.0
        # These phase-free quantities are heuristics for ordering and outlier
        # detection. They are not used as hard feasibility lower bounds.
        nx=np.sin(inc)*np.sin(raan); ny=-np.sin(inc)*np.cos(raan); nz=np.cos(inc)
        normals=np.column_stack((nx,ny,nz))
        plane=np.arccos(np.clip(normals@normals.T,-1.0,1.0))
        v=np.sqrt(self.mu/a)
        dv_alt=np.abs(v[:,None]-v[None,:])
        vmean=(v[:,None]+v[None,:])*0.5
        self.ideal_dv=np.sqrt(dv_alt**2+(2.0*vmean*np.sin(plane/2.0))**2)
        np.fill_diagonal(self.ideal_dv,np.inf)
        self.low_dv_degree=np.sum(self.ideal_dv<=100.0,axis=1)
        self.outlier_nodes=np.flatnonzero(self.low_dv_degree<2).tolist()
        self._state=lru_cache(maxsize=100_000)(self._propagate)
        self._screen=lru_cache(maxsize=250_000)(self._screen_uncached)
        self.max_revs = int(max_revs)
        # The official object has its own max_revs setting. Match its evaluator.
        if hasattr(problem, "max_revs"):
            problem.max_revs = self.max_revs
        self._cost = lru_cache(maxsize=250_000)(self._compute)

    def surrogate_distance(self, i: int, j: int) -> float:
        return float(_signature_distance(self.orbits[i], self.orbits[j]))

    def ranked(self, i: int, candidates):
        return sorted(candidates, key=lambda j: (self.ideal_dv[i,j],self.surrogate_distance(i, j)))

    def phase_aligned_launches(self,i:int,j:int,ready:float,horizon:float=25.0):
        """Approximate synodic mean-longitude alignments within a launch window."""
        dn=float(self.mean_motion[j]-self.mean_motion[i])
        if abs(dn)<1e-12:
            return [float(ready)]
        li=self.M0[i]+self.orbits[i,3]+self.orbits[i,4]+self.mean_motion[i]*ready
        lj=self.M0[j]+self.orbits[j,3]+self.orbits[j,4]+self.mean_motion[j]*ready
        delta=(lj-li+np.pi)%(2*np.pi)-np.pi
        end=ready+max(0.0,horizon)
        lo=min(dn*(end-ready),0.0); hi=max(dn*(end-ready),0.0)
        k0=math.floor((delta+lo)/(2*np.pi))-1
        k1=math.ceil((delta+hi)/(2*np.pi))+1
        times=[float(ready)]
        for k in range(k0,k1+1):
            dt=(2*np.pi*k-delta)/dn
            if -1e-9<=dt<=end-ready+1e-9:
                t=ready+dt
                times.extend([max(ready,t-0.25),t,min(end,t+0.25)])
        return sorted(set(round(t,7) for t in times))

    def _propagate(self,i,t):
        r,v=self.problem.tomatoes[i].eph(float(t))
        return np.asarray(r,dtype=np.float64),np.asarray(v,dtype=np.float64)

    def _screen_uncached(self,i,j,depart,tof):
        if pk is None:return math.inf
        try:
            ri,vi=self._state(i,depart); rj,vj=self._state(j,depart+tof)
            best=math.inf
            for cw in (False,True):
                try:
                    lp=pk.lambert_problem(ri.tolist(),rj.tolist(),tof*pk.DAY2SEC,self.mu,cw,0)
                    for v1,v2 in zip(lp.get_v1(),lp.get_v2()):
                        dv=float(np.linalg.norm(np.asarray(v1)-vi)+np.linalg.norm(np.asarray(v2)-vj))
                        if dv<best:best=dv
                except Exception:
                    pass
            return best
        except Exception:
            return math.inf

    def screen_dv(self,i,j,depart,tof):
        return self._screen(int(i),int(j),round(float(depart),6),round(float(tof),6))

    def exact_dv(self, i: int, j: int, depart: float, tof: float) -> float:
        # 1e-7 day quantization coalesces numerically repeated optimizer queries.
        return self._cost(int(i), int(j), round(float(depart), 7), round(float(tof), 7))

    def _compute(self, i: int, j: int, depart: float, tof: float) -> float:
        try:
            value = float(self.problem.compute_transfer(i, j, depart, tof))
            return value if math.isfinite(value) else math.inf
        except Exception:
            return math.inf

    def earliest_transfer(self, i: int, j: int, ready: float, min_tof: float,
                          end_time: float, dv_limit: float, wait_step: float,
                          tof_samples: int = 7, latest_departure: Optional[float] = None,
                          flight_horizon: Optional[float] = None,
                          tof_grid: Optional[np.ndarray] = None,
                          departure_grid: Optional[np.ndarray] = None,
                          exact_candidates: int = 3) -> Optional[Transfer]:
        """Sample departure waits and flight times, retaining the earliest feasible arrival."""
        if i == j or ready + min_tof > end_time:
            return None
        # Search chronologically. Early return is sound only after all flight
        # times at this departure have been considered.
        departure_end = end_time if latest_departure is None else min(end_time, latest_departure)
        base_tofs = np.asarray([0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2,
                                0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0,
                                5.0, 7.0, 10.0, 12.0, 15.0, 20.0, 25.0,
                                30.0, 40.0, 50.0, 75.0, 100.0, 150.0, 200.0])
        if tof_samples <= 5 and tof_grid is None:
            base_tofs = np.asarray([0.001, 0.01, 0.1, 0.5, 1.0, 2.0, 5.0,
                                    10.0, 15.0, 20.0, 30.0])
        if departure_grid is None:
            departures=np.arange(ready,departure_end+1e-10,max(wait_step,1e-6))
        else:
            departures=np.asarray(departure_grid,dtype=np.float64)
            departures=departures[(departures>=ready-1e-10)&(departures<=departure_end+1e-10)]
            departures=np.unique(np.concatenate((np.asarray([ready]),departures)))
        screened=[]
        for dep in departures:
            if dep + min_tof > end_time + 1e-10: continue
            max_tof = end_time - dep
            if flight_horizon is not None:
                max_tof = min(max_tof, flight_horizon)
            if max_tof < min_tof:
                break
            if tof_grid is None:
                vals = base_tofs[(base_tofs >= min_tof) & (base_tofs <= max_tof)]
                vals = np.unique(np.concatenate((np.asarray([min_tof, max_tof]), vals)))
            else:
                vals = np.asarray(tof_grid, dtype=np.float64)
                vals = np.unique(vals[(vals >= min_tof) & (vals <= max_tof)])
                if vals.size == 0 or vals[0] > min_tof:
                    vals = np.unique(np.concatenate((np.asarray([min_tof]), vals)))
            if tof_grid is None and tof_samples > len(vals):
                vals = np.unique(np.concatenate((vals, np.geomspace(max(min_tof, 0.001), max_tof, tof_samples))))
            for tof in vals:
                screen=self.screen_dv(i,j,dep,float(tof))
                arrival=dep+float(tof)
                # Rank by mission arrival with a mild preference for transfers
                # whose zero-revolution screen is comfortably below the limit.
                screened.append((arrival+0.002*screen,arrival,screen,float(dep),float(tof)))
        if not screened:return None
        screened.sort()
        # Add the lowest-screen candidates as a hedge against multi-revolution
        # solutions whose zero-revolution surrogate overestimates their cost.
        earliest=min(screened,key=lambda x:x[1])
        lowest_screen=min(screened,key=lambda x:x[2])
        best_tradeoff=min(screened,key=lambda x:(x[1]+0.002*x[2],x[1]))
        finalists=[earliest,lowest_screen,best_tradeoff]
        unique=[]; seen=set()
        for item in finalists[:max(1,min(3,exact_candidates))]:
            key=(item[3],item[4])
            if key not in seen:unique.append(item);seen.add(key)
        best=None
        for _rank,arrival,screen,dep,tof in unique:
            dv=self.exact_dv(i,j,dep,tof)
            if dv<=dv_limit and (best is None or arrival<best.depart+best.tof):
                best=Transfer(dv,dep,tof)
        return best

