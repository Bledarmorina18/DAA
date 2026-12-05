"""Time-dependent route construction and sequence local search."""
from __future__ import annotations
from dataclasses import dataclass
import math
import random
from typing import List, Optional
import numpy as np

from .astro_core import AstroCore, Transfer


@dataclass
class Route:
    sequence: List[int]
    departures: List[float]
    tofs: List[float]
    dvs: List[float]
    finish: float
    exceptions: int

    def chromosome(self):
        return self.departures + self.tofs + self.sequence


class TimeDependentSearch:
    def __init__(self, core: AstroCore, t0: float, min_tof: float, max_time: float,
                 dv_limit: float, exception_limit: float, exceptions: int,
                 beam_width: int = 500, mode: str = "fast", seed: int = 17):
        self.core, self.t0, self.min_tof, self.max_time = core, t0, min_tof, max_time
        self.dv_limit, self.exception_limit, self.exception_budget = dv_limit, exception_limit, exceptions
        self.beam_width = beam_width
        self.rng = random.Random(seed)
        self.step = (1.0 if mode == "fast" else max(0.1, min(0.5, max_time / 700)))
        self.tof_samples = 5 if mode == "fast" else 11
        self.branch = 4 if mode == "fast" else 16
        self.max_wait = min(max_time, 30.0 if mode == "fast" else 180.0)
        self.flight_horizon = min(max_time, 30.0 if mode == "fast" else 180.0)
        self.target_pace=max(self.min_tof,self.max_time/max(1,core.orbits.shape[0]-1))
        self.last_partial = {"sequence": [], "ready": t0, "exceptions": 0}
        self.isolation = []
        for i in range(core.orbits.shape[0]):
            d = sorted(core.surrogate_distance(i,j) for j in range(core.orbits.shape[0]) if j != i)
            self.isolation.append(sum(d[:3])/max(1,min(3,len(d))))

    def _paced_grid(self, ready, visited_count, total_targets, end):
        remaining_time = max(0.0, end-ready)
        remaining_legs = max(1,total_targets-visited_count)
        avg_dt = remaining_time / remaining_legs
        upper = min(remaining_time, self.flight_horizon, 2.2*avg_dt)
        if upper <= self.min_tof:
            return np.asarray([self.min_tof],dtype=np.float64)
        low = min(0.5, upper)
        grid = np.linspace(low, upper, 19 if upper >= 0.5 else 15)
        extras = [self.min_tof, min(0.1,upper), min(0.25,upper)]
        return np.unique(np.concatenate((grid,np.asarray(extras,dtype=np.float64))))

    def _wait_window(self,ready,visited_count,end):
        total=self.core.orbits.shape[0]
        remaining_legs=max(1,total-visited_count)
        remaining_time=max(0.0,end-ready)
        avg_dt=remaining_time/remaining_legs
        # Widen only near the end, where a longer rendezvous wait can still
        # fit without consuming the schedule margin reserved for remaining legs.
        paced_wait=max(self.max_wait,4.0*avg_dt) if remaining_legs<=10 else self.max_wait
        return min(remaining_time,paced_wait)

    def _departure_grid(self,i,j,ready,latest):
        coarse=np.arange(ready,latest+1e-9,max(2.0,3.0*self.step))
        synodic=self.core.phase_aligned_launches(i,j,ready,min(25.0,latest-ready))
        return np.unique(np.concatenate((coarse,np.asarray(synodic,dtype=np.float64))))

    def _normal_edge(self, i, j, ready, end, visited_count=1):
        remaining_legs=self.core.orbits.shape[0]-visited_count
        if end-ready < remaining_legs*self.min_tof:
            return None
        latest_departure = min(end, ready + self._wait_window(ready,visited_count,end))
        grid=self._paced_grid(ready,visited_count,self.core.orbits.shape[0],end)
        deps=self._departure_grid(i,j,ready,latest_departure)
        transfer=self.core.earliest_transfer(i, j, ready, self.min_tof, end,
                                           self.dv_limit, self.step, self.tof_samples,
                                           latest_departure=latest_departure,
                                           flight_horizon=self.flight_horizon,
                                           tof_grid=grid,departure_grid=deps,exact_candidates=3)
        if transfer is None and remaining_legs<=15:
            fallback=np.asarray([v for v in (0.5,1,2,3,4,5,7,10,15,20,30)
                                 if self.min_tof<=v<=min(end-ready,self.flight_horizon)],dtype=np.float64)
            transfer=self.core.earliest_transfer(i,j,ready,self.min_tof,end,self.dv_limit,
                         self.step,self.tof_samples,latest_departure=latest_departure,
                         flight_horizon=self.flight_horizon,tof_grid=fallback,departure_grid=deps,exact_candidates=3)
        return transfer

    def _edge(self, i, j, ready, end, used, visited_count=1):
        normal = self._normal_edge(i,j,ready,end,visited_count)
        if normal: return normal, used
        allowance=min(self.exception_budget,math.ceil(self.exception_budget*visited_count/self.core.orbits.shape[0]))
        if used < allowance:
            latest_departure = min(end, ready + self._wait_window(ready,visited_count,end))
            grid=self._paced_grid(ready,visited_count,self.core.orbits.shape[0],end)
            deps=self._departure_grid(i,j,ready,latest_departure)
            special = self.core.earliest_transfer(i, j, ready, self.min_tof, end,
                                                  self.exception_limit, self.step, self.tof_samples,
                                                  latest_departure=latest_departure,
                                                  flight_horizon=self.flight_horizon,tof_grid=grid,
                                                  departure_grid=deps,exact_candidates=3)
            if special is None and self.core.orbits.shape[0]-visited_count<=15:
                fallback=np.asarray([v for v in (0.5,1,2,3,4,5,7,10,15,20,30)
                                     if self.min_tof<=v<=min(end-ready,self.flight_horizon)],dtype=np.float64)
                special=self.core.earliest_transfer(i,j,ready,self.min_tof,end,self.exception_limit,
                         self.step,self.tof_samples,latest_departure=latest_departure,
                         flight_horizon=self.flight_horizon,tof_grid=fallback,departure_grid=deps,exact_candidates=3)
            if special: return special, used + 1
        return None, used

    def construct(self, seed_route: Optional[List[int]] = None) -> Optional[Route]:
        n = self.core.orbits.shape[0]
        if seed_route is not None:
            if len(seed_route) != n or len(set(seed_route)) != n:
                return None
            seq = [int(seed_route[0])]; deps=[]; tofs=[]; dvs=[]; ready=self.t0; used=0
            for j in seed_route[1:]:
                tr, used_next = self._edge(seq[-1], int(j), ready, self.t0+self.max_time, used,len(seq))
                if tr is None: return None
                seq.append(int(j)); deps.append(tr.depart); tofs.append(tr.tof); dvs.append(tr.dv)
                ready=tr.depart+tr.tof; used=used_next
            return Route(seq, deps, tofs, dvs, ready, used)
        else:
            # Deterministic starts plus randomized starts for multi-start search.
            if n <= 60:
                starts = sorted(set([0, n//3, 2*n//3, self.rng.randrange(n)]))
            else:
                starts = sorted(set([0, 1, 2, 3, 4, n//4, n//2, 3*n//4, self.rng.randrange(n)]))
        return self._beam_construct(starts)

    def _beam_construct(self, starts):
        """Small diversity-preserving beam over time-dependent partial tours."""
        n = self.core.orbits.shape[0]
        width = 16 if self.step >= 1.0 else 24
        width = min(width, max(3, int(math.sqrt(max(1, self.beam_width)))))
        best = None
        for first in starts:
            beam = [{"seq":[first], "seen":{first}, "deps":[], "tofs":[],
                     "dvs":[], "ready":self.t0, "used":0}]
            for _depth in range(n-1):
                children=[]
                for state in beam:
                    last=state["seq"][-1]
                    remaining=[j for j in range(n) if j not in state["seen"]]
                    ranked=self.core.ranked(last,remaining)
                    near=ranked[:self.branch]
                    options=[]
                    remaining_time=self.t0+self.max_time-state["ready"]
                    remaining_legs=n-len(state["seq"])
                    if remaining_time < remaining_legs*self.min_tof:
                        continue
                    paced=self._paced_grid(state["ready"],len(state["seq"]),n,self.t0+self.max_time)
                    batch_limit=len(ranked) if self.step < 1.0 else min(len(ranked),self.branch*3)
                    for batch_start in range(0,batch_limit,self.branch):
                        batch_options=[]
                        for j in ranked[batch_start:batch_start+self.branch]:
                            tr=self._normal_edge(last,j,state["ready"],self.t0+self.max_time,len(state["seq"]))
                            if tr:
                                batch_options.append((tr.depart+tr.tof-1.5*self.isolation[j],j,tr,state["used"]))
                        if batch_options:
                            options=batch_options
                            break
                    if not options and state["used"] < self.exception_budget:
                        for j in ranked[:max(self.branch*3,24)]:
                            tr=self.core.earliest_transfer(last,j,state["ready"],self.min_tof,
                                  self.t0+self.max_time,self.exception_limit,self.step,
                                  self.tof_samples,latest_departure=min(self.t0+self.max_time,state["ready"]+self._wait_window(state["ready"],len(state["seq"]),self.t0+self.max_time)),
                                  flight_horizon=self.flight_horizon,tof_grid=paced,
                                  departure_grid=self._departure_grid(last,j,state["ready"],min(self.t0+self.max_time,state["ready"]+self._wait_window(state["ready"],len(state["seq"]),self.t0+self.max_time))),exact_candidates=3)
                            if tr is None and remaining_legs<=15:
                                fallback=np.asarray([v for v in (0.5,1,2,3,4,5,7,10,15,20,30)
                                                     if self.min_tof<=v<=min(remaining_time,self.flight_horizon)],dtype=np.float64)
                                tr=self.core.earliest_transfer(last,j,state["ready"],self.min_tof,
                                      self.t0+self.max_time,self.exception_limit,self.step,
                                      self.tof_samples,latest_departure=min(self.t0+self.max_time,state["ready"]+self._wait_window(state["ready"],len(state["seq"]),self.t0+self.max_time)),
                                      flight_horizon=self.flight_horizon,tof_grid=fallback,
                                      departure_grid=self._departure_grid(last,j,state["ready"],min(self.t0+self.max_time,state["ready"]+self._wait_window(state["ready"],len(state["seq"]),self.t0+self.max_time))),exact_candidates=3)
                            if tr:
                                options.append((tr.depart+tr.tof-1.5*self.isolation[j],j,tr,state["used"]+1))
                    # Branch on several feasible continuations so the beam can
                    # retain non-greedy orders that leave scarce targets accessible.
                    for _score,j,tr,new_used in sorted(options,key=lambda x:x[0])[:2]:
                        child={"seq":state["seq"]+[j], "seen":state["seen"]|{j},
                               "deps":state["deps"]+[tr.depart], "tofs":state["tofs"]+[tr.tof],
                               "dvs":state["dvs"]+[tr.dv], "ready":tr.depart+tr.tof, "used":new_used}
                        children.append(child)
                    if len(state["seq"]) > len(self.last_partial["sequence"]):
                        self.last_partial={"sequence":state["seq"].copy(),"ready":state["ready"],"exceptions":state["used"]}
                if not children: break
                # Keep best distinct endings first; this preserves route diversity.
                children.sort(key=lambda s:(s["ready"]+15.0*s["used"]+
                                3.0*max(0.0,(s["ready"]-self.t0)-self.max_time*len(s["seq"])/max(1,n))+
                                2.0*max(0.0,self.target_pace-(self.t0+self.max_time-s["ready"])/max(1,n-len(s["seq"])))*max(1,n-len(s["seq"]))+
                                0.15*min((self.core.surrogate_distance(s["seq"][-1],j)
                                for j in range(n) if j not in s["seen"]),default=0.0)
                                -1.5*sum(sorted((self.isolation[j] for j in range(n) if j not in s["seen"]),reverse=True)[:8]),s["used"]))
                selected=[]; endings=set()
                for child in children:
                    end=child["seq"][-1]
                    if end not in endings:
                        selected.append(child); endings.add(end)
                    if len(selected)>=width: break
                if len(selected)<width:
                    for child in children:
                        if child not in selected:
                            selected.append(child)
                        if len(selected)>=width: break
                beam=selected
            for state in beam:
                if len(state["seq"])==n:
                    route=Route(state["seq"],state["deps"],state["tofs"],state["dvs"],state["ready"],state["used"])
                    if best is None or route.finish<best.finish: best=route
        return best

    def regret2_tour(self, starts=3):
        """Build static regret-2 orders with outliers inserted first, then schedule them."""
        n=self.core.orbits.shape[0]
        outliers=sorted(self.core.outlier_nodes,key=lambda j:(-self.isolation[j],self.core.low_dv_degree[j]))
        pool=outliers or list(range(n))
        seeds=pool[:max(1,min(starts,len(pool)))]
        best=None
        for first in seeds:
            order=[first]
            remaining=set(range(n));remaining.remove(first)
            hard=[j for j in outliers if j in remaining]
            while hard:
                node=max(hard,key=lambda j:self.isolation[j])
                pos=self._best_static_insertion(order,node)
                order.insert(pos,node);remaining.remove(node);hard.remove(node)
            while remaining:
                chosen=None;chosen_pos=None;best_regret=-math.inf
                for node in remaining:
                    costs=sorted((self._insertion_delta(order,node,pos),pos)
                                 for pos in range(len(order)+1))
                    regret=(costs[1][0]-costs[0][0]) if len(costs)>1 else math.inf
                    regret += 1e-3*self.isolation[node]
                    if regret>best_regret:
                        best_regret=regret;chosen=node;chosen_pos=costs[0][1]
                order.insert(chosen_pos,chosen);remaining.remove(chosen)
            route=self.construct(order)
            if route and (best is None or route.finish<best.finish):best=route
        return best

    def _insertion_delta(self,order,node,pos):
        d=self.core.ideal_dv
        if not order:return 0.0
        if len(order)==1:return float(d[order[0],node]+d[node,order[0]])
        if pos==0:return float(d[node,order[0]])
        if pos==len(order):return float(d[order[-1],node])
        a,b=order[pos-1],order[pos]
        return float(d[a,node]+d[node,b]-d[a,b])

    def _best_static_insertion(self,order,node):
        return min(range(len(order)+1),key=lambda p:self._insertion_delta(order,node,p))

    def improve(self, route: Route, attempts: int = 100) -> Route:
        """Rebuild perturbed permutations (swap, relocate, reversal, 3-node shuffle)."""
        best = route
        current = route
        n = len(route.sequence)
        for k in range(attempts):
            order = current.sequence.copy()
            if n < 3: break
            op = self.rng.randrange(4)
            a, b = sorted(self.rng.sample(range(n), 2))
            if op == 0:
                order[a], order[b] = order[b], order[a]
            elif op == 1:
                node = order.pop(a); order.insert(b, node)
            elif op == 2:
                order[a:b+1] = reversed(order[a:b+1])
            else:
                c = min(n-1, b+1)
                if c != b: order[a:b+1], order[b+1:c+1] = order[b+1:c+1], order[a:b+1]
            candidate = self.construct(order)
            if candidate and candidate.finish < best.finish:
                best = candidate
            # Annealing permits exploratory sequence drift; retain global best.
            if candidate:
                temp = max(1e-4, (1-k/max(attempts, 1))*max(0.02, self.max_time*0.01))
                if candidate.finish < current.finish or self.rng.random() < math.exp(min(0.0, (current.finish-candidate.finish)/temp)):
                    current = candidate
        return best

