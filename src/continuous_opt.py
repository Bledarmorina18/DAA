"""Continuous timing refinement for a fixed tomato order.

The search is derivative-free and delegates every objective/constraint sample
to the official transfer routine. Optional pygmo support is used when present;
the deterministic coordinate refiner remains available without it.
"""
from __future__ import annotations
import math
import os
import numpy as np


def refine_route(route, core, t0, min_tof, max_time, dv_limit, exception_limit,
                 exception_budget, rounds=2):
    nlegs = len(route.sequence)-1
    if nlegs <= 0: return route
    deps, tofs = route.departures[:], route.tofs[:]
    best_dvs = route.dvs[:]
    step = max(0.002, min(0.2, max_time/1000.0))
    for _ in range(rounds):
        changed = False
        ready = t0
        used = 0
        for k in range(nlegs):
            i, j = route.sequence[k:k+2]
            end = t0+max_time-sum(tofs[k+1:])
            candidates = []
            for d in sorted(set([max(ready, deps[k]-step), max(ready, deps[k]), max(ready, deps[k]+step)])):
                for t in sorted(set([max(min_tof, tofs[k]-step), tofs[k], tofs[k]+step])):
                    if d+t > end: continue
                    dv = core.exact_dv(i,j,d,t)
                    limit = dv_limit if used >= exception_budget else exception_limit
                    if dv <= limit:
                        candidates.append((d+t, dv, d, t))
            if candidates:
                _, dv, deps[k], tofs[k] = min(candidates)
                changed |= abs(dv-best_dvs[k]) > 1e-8
                best_dvs[k] = dv
                if dv > dv_limit: used += 1
                ready = deps[k]+tofs[k]
        if not changed: break
        step *= 0.5
    route.departures, route.tofs, route.dvs = deps, tofs, best_dvs
    route.finish = deps[-1]+tofs[-1]
    route.exceptions = sum(d > dv_limit for d in best_dvs)
    return route


def pygmo_available():
    try:
        import pygmo  # noqa: F401
        return True
    except Exception:
        return False


class SequenceUDP:
    """PyGMO problem: optimize transfer epochs for one fixed permutation."""
    def __init__(self, route, core, t0, min_tof, max_time, dv_limit,
                 exception_limit, exception_budget):
        self.order = route.sequence[:]
        self.core = core
        self.t0, self.min_tof, self.max_time = t0, min_tof, max_time
        self.dv_limit, self.exception_limit = dv_limit, exception_limit
        self.exception_budget = exception_budget
        self.legs = len(self.order)-1

    def get_nix(self):
        return 0

    def get_nobj(self):
        return 1

    def get_nic(self):
        # Per-leg exception ceiling, inter-leg chronology, mission-time and
        # exception-count inequalities, all in g(x) <= 0 form.
        return self.legs + max(0,self.legs-1) + 2

    def get_c_tol(self):
        return [1e-7] * self.get_nic()

    def get_bounds(self):
        end = self.t0 + self.max_time
        return ([self.t0] * self.legs + [self.min_tof] * self.legs,
                [end] * self.legs + [self.max_time] * self.legs)

    def fitness(self, x):
        dep = x[:self.legs]; tof = x[self.legs:]
        used = 0; dvs = []
        constraints=[]
        for k in range(self.legs):
            dv = self.core.exact_dv(self.order[k], self.order[k+1], dep[k], tof[k])
            dvs.append(dv)
            constraints.append(float(dv-self.exception_limit))
            if dv > self.dv_limit:
                used += 1
        for k in range(1,self.legs):
            constraints.append(float(dep[k-1]+tof[k-1]-dep[k]))
        constraints.append(float(dep[-1]+tof[-1]-(self.t0+self.max_time)))
        constraints.append(float(used-self.exception_budget))
        return [float(dep[-1]+tof[-1])] + constraints

    def is_feasible_x(self,x,tol=1e-6):
        return all(g <= tol for g in self.fitness(x)[1:])


def pygmo_refine(route, core, t0, min_tof, max_time, dv_limit,
                 exception_limit, exception_budget, generations=20):
    """Run mixed-algorithm PyGMO islands, then polish the champion with SLSQP."""
    import pygmo as pg
    from scipy.optimize import minimize
    udp = SequenceUDP(route, core, t0, min_tof, max_time, dv_limit,
                      exception_limit, exception_budget)
    problem = pg.problem(udp)
    workers = max(1, os.cpu_count() or 1)
    island_count = workers
    arch = pg.archipelago()
    for k in range(island_count):
        if k % 3 == 0:
            algo = pg.algorithm(pg.sade(gen=generations, variant=2, seed=101+k))
        elif k % 3 == 1:
            algo = pg.algorithm(pg.cmaes(gen=generations, seed=211+k))
        else:
            algo = pg.algorithm(pg.pso(gen=generations, seed=307+k))
        pop = pg.population(problem, size=max(20, min(100, 4*len(route.departures))), seed=401+k)
        arch.push_back(pg.island(algo=algo, pop=pop))
    arch.evolve(); arch.wait()
    best_x = None; best_f = math.inf
    for island in arch:
        pop = island.get_population()
        fitness = pop.get_f()
        feasible = np.all(fitness[:,1:] <= 1e-7, axis=1)
        if not np.any(feasible):
            continue
        valid_indices = np.flatnonzero(feasible)
        idx = int(valid_indices[np.argmin(fitness[valid_indices,0])])
        if fitness[idx, 0] < best_f:
            best_f = float(fitness[idx, 0]); best_x = np.asarray(pop.get_x()[idx], dtype=float)
    if best_x is None:
        return route
    lo, hi = udp.get_bounds()
    # SLSQP with a penalized exact evaluator; numerical differences are kept
    # coarse so each local iteration does not swamp the Lambert cache.
    x = best_x
    if udp.legs <= 60:
        constraints=[{"type":"ineq","fun":lambda y,idx=idx:-udp.fitness(y)[1+idx]}
                     for idx in range(udp.get_nic())]
        result = minimize(lambda y: udp.fitness(y)[0], best_x, method="SLSQP",
                          bounds=list(zip(lo, hi)), constraints=constraints,
                          options={"maxiter": 40, "ftol": 1e-7})
        if result.success and udp.is_feasible_x(result.x) and udp.fitness(result.x)[0] <= best_f:
            x = result.x
    if not udp.is_feasible_x(x):
        return route
    route.departures = [float(v) for v in x[:udp.legs]]
    route.tofs = [float(v) for v in x[udp.legs:]]
    route.dvs = [core.exact_dv(route.sequence[k], route.sequence[k+1],
                               route.departures[k], route.tofs[k]) for k in range(udp.legs)]
    route.exceptions = sum(v > dv_limit for v in route.dvs)
    route.finish = route.departures[-1] + route.tofs[-1]
    return route

