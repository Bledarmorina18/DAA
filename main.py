"""Run the ESA SpOC 4 Keplerian Tomato TSP solver."""
from __future__ import annotations
import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import sys
import time
import tempfile

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from src.astro_core import AstroCore
from src.combinatorial import TimeDependentSearch
from src.continuous_opt import refine_route, pygmo_available, pygmo_refine


def read_instance(path):
    header = None; rows = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("c"): continue
        if line.startswith("p "):
            parts = line.split()
            if len(parts) < 8 or parts[1].lower() != "kttsp":
                raise ValueError(f"Expected extended 'p kttsp' header in {path}: {line}")
            header = [float(x) for x in parts[2:8]]
        else:
            values = [float(x) for x in line.split()]
            if len(values) != 6: raise ValueError(f"Expected six orbit parameters: {line}")
            rows.append(values)
    if header is None or not rows: raise ValueError(f"Incomplete problem: {path}")
    # The supplied utility parser predates the exception fields and requires
    # exactly four values after 'kttsp'. Its own min_tof conversion is retained.
    t0, min_tof_raw, max_total, dv, _exception_dv, _exceptions = header
    return header, rows


def load_official_problem(instance_path, header):
    """Load the provided TomatoProblem while adapting its legacy header parser."""
    util_path = ROOT / "src" / "official_utils.py"
    spec = importlib.util.spec_from_file_location("kttsp_official_utils", util_path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    # The stock utility rejects today's eight-token header. A sanitized copy
    # changes only the header shape; all orbit rows and evaluator code are exact.
    lines = instance_path.read_text(encoding="utf-8").splitlines()
    t0, min_tof, max_total, dv, _, _ = header
    with tempfile.NamedTemporaryFile("w", suffix=".kttsp", encoding="utf-8", delete=False,
                                     dir=str(ROOT / "work")) as f:
        adapted = Path(f.name)
        for line in lines:
            if line.strip().startswith("p "):
                f.write(f"p kttsp {t0:.17g} {min_tof:.17g} {max_total:.17g} {dv:.17g}\n")
            else: f.write(line + "\n")
    try:
        return module.TomatoProblem(str(adapted), max_revs=20)
    finally:
        adapted.unlink(missing_ok=True)


def validate_route(route, problem, t0, min_tof, max_total, dv, exception_dv, exception_count):
    """Validate chromosome constraints using the supplied exact transfer evaluator."""
    n = problem.n_tomatoes; seq = route.sequence
    if len(seq) != n or sorted(seq) != list(range(n)): raise ValueError("Route is not a full permutation")
    if len(route.departures) != n-1 or len(route.tofs) != n-1: raise ValueError("Wrong chromosome length")
    if route.exceptions > exception_count: raise ValueError("Too many exception transfers")
    search_revs = getattr(problem, "max_revs", 20)
    problem.max_revs = 20
    exact_dvs=[]; exact_exceptions=0
    for k, (dep, tof) in enumerate(zip(route.departures, route.tofs)):
        if dep < t0 - 1e-8 or tof < min_tof - 1e-8 or dep + tof > t0 + max_total + 1e-7:
            raise ValueError(f"Time constraint violated on leg {k}")
        if k and dep < route.departures[k-1] + route.tofs[k-1] - 1e-8:
            raise ValueError(f"Chronology violated on leg {k}")
        exact_dv = problem.compute_transfer(seq[k], seq[k+1], dep, tof)
        exact_dvs.append(float(exact_dv))
        if exact_dv > dv + 1e-7:
            exact_exceptions += 1
        if exact_dv > exception_dv + 1e-7:
            problem.max_revs = search_revs
            raise ValueError(f"Official compute_transfer rejects leg {k}: {exact_dv:.6f} m/s")
    if exact_exceptions > exception_count:
        problem.max_revs = search_revs
        raise ValueError(f"Official compute_transfer requires {exact_exceptions} exception moves; limit is {exception_count}")
    problem.max_revs = search_revs
    finish = route.departures[-1] + route.tofs[-1]
    if finish > t0 + max_total + 1e-7: raise ValueError("Mission exceeds maximum total time")
    return finish, sum(exact_dvs), exact_exceptions


def save_solution(name, route, score, total_dv, exact_exceptions, elapsed, outdir):
    outdir.mkdir(parents=True, exist_ok=True)
    payload = {"instance": name, "objective_days": score, "elapsed_seconds": elapsed,
               "targets_visited": len(route.sequence), "exception_transfers": exact_exceptions,
               "total_delta_v_m_s": total_dv,
               "decision_vector": route.chromosome(), "sequence": route.sequence,
               "departures_days": route.departures, "transfer_times_days": route.tofs,
               "delta_v_m_s": route.dvs}
    tmp = outdir / f"{name}_best.json.tmp"
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8"); tmp.replace(outdir / f"{name}_best.json")
    problem_id = {"easy":"small", "medium":"medium", "hard":"large"}[name]
    submission = [{"decisionVector": route.chromosome(), "problem": problem_id,
                   "challenge": "spoc-4-keplerian-tomato-traveling-salesperson"}]
    (outdir / f"{name}_submission.txt").write_text(json.dumps(submission, indent=2), encoding="utf-8")


def run_one(name, mode, iterations, beam_width, outdir):
    path = ROOT / "problems" / f"{name}.kttsp"
    header, rows = read_instance(path)
    t0, min_raw, max_time, dv, exception_dv, exception_count_f = header
    exception_count = int(exception_count_f)
    problem = load_official_problem(path, header)
    # Follow the supplied official parser's units/conversion for min_tof.
    min_tof = problem.min_tof
    # The search uses a zero-revolution Lambert screen; every saved route is
    # checked again by the official full 20-revolution utility.
    search_revs = 20
    core = AstroCore(problem, rows, max_revs=search_revs)
    search = TimeDependentSearch(core, float(problem.t0.mjd2000), min_tof, max_time,
                                 dv, exception_dv, exception_count, beam_width, mode)
    start = time.monotonic(); best = None
    loops = max(1, iterations)
    for it in range(loops):
        candidate = search.construct()
        if candidate is None:
            print(f"[{name}] beam found no full route; trying regret-2 insertion",flush=True)
            candidate = search.regret2_tour(starts=3)
        if candidate:
            candidate = refine_route(candidate, core, float(problem.t0.mjd2000), min_tof,
                                     max_time, dv, exception_dv, exception_count,
                                     rounds=1 if mode == "fast" else 3)
            if mode == "record" and pygmo_available():
                candidate = pygmo_refine(candidate, core, float(problem.t0.mjd2000), min_tof,
                                         max_time, dv, exception_dv, exception_count,
                                         generations=20)
            if best is None or candidate.finish < best.finish:
                score,total_dv,exact_exceptions = validate_route(candidate, problem, float(problem.t0.mjd2000), min_tof,
                                       max_time, dv, exception_dv, exception_count)
                best = candidate
                elapsed = time.monotonic() - start
                save_solution(name, best, score, total_dv, exact_exceptions, elapsed, outdir)
                print(f"[{name}] iteration={it+1} objective={score:.6f} d, "
                      f"dv={total_dv:.3f} m/s, exceptions={exact_exceptions}, targets={len(best.sequence)}, elapsed={elapsed:.1f}s",
                      flush=True)
                if mode == "record":
                    candidate = search.improve(candidate, attempts=max(10, iterations // 100))
                    if candidate.finish < best.finish:
                        score,total_dv,exact_exceptions = validate_route(candidate, problem, float(problem.t0.mjd2000), min_tof,
                                               max_time, dv, exception_dv, exception_count)
                        best = candidate
                        save_solution(name, best, score, total_dv, exact_exceptions, time.monotonic()-start, outdir)
        else:
            print(f"[{name}] iteration={it+1}: no feasible full route found", flush=True)
    if best is None:
        partial = search.last_partial
        print(f"[{name}] deepest partial route: {len(partial['sequence'])}/{problem.n_tomatoes} targets, "
              f"time={partial['ready']:.4f} d, exceptions={partial['exceptions']}", flush=True)
        raise RuntimeError(f"No feasible full route found for {name}; no submission was saved")
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--problem", choices=["easy", "medium", "hard", "all"], default="easy")
    parser.add_argument("--mode", choices=["fast", "record"], default="fast")
    parser.add_argument("--iterations", type=int, default=None)
    parser.add_argument("--beam-width", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    if args.mode == "fast":
        iterations = args.iterations or 1; beam = args.beam_width or 500
    else:
        iterations = args.iterations or 10000; beam = args.beam_width or 5000
    names = ["easy", "medium", "hard"] if args.problem == "all" else [args.problem]
    for name in names:
        run_one(name, args.mode, iterations, beam, args.output_dir)


if __name__ == "__main__":
    main()
