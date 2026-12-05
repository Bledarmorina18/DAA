import json
import os
import sys
import time
import tempfile
from pathlib import Path
import numpy as np

project_root = Path(r"C:\Users\Bledar\Projects\keplerian-tomato-tsp")
sys.path.insert(0, str(project_root))

from src.official_utils import TomatoProblem
from src.timing_optimizer import TimingOptimizer

def load_problem_adapted(problem_file: Path, max_revs: int = 20) -> TomatoProblem:
    header_lines = open(problem_file).readlines()
    with tempfile.NamedTemporaryFile("w", suffix=".kttsp", delete=False) as f:
        temp_path = Path(f.name)
        for l in header_lines:
            if l.strip().startswith("p "):
                f.write("p kttsp 0.0 0.010 500.0 100.0\n")
            else:
                f.write(l)
    problem = TomatoProblem(str(temp_path), max_revs=max_revs)
    temp_path.unlink()
    return problem

def main():
    print("=" * 75)
    print("KTTSP OPTIMIZATION: MEDIUM INSTANCE (181 TOMATOES)")
    print("=" * 75)

    medium_path = project_root / "problems" / "medium.kttsp"
    print(f"Loading {medium_path}...")
    problem = load_problem_adapted(medium_path, max_revs=20)
    optimizer = TimingOptimizer(problem, max_revs=20)
    print(f"Problem loaded: {problem.n_tomatoes} targets around Moon.\n")

    candidates = [
        ("medium_reverse_4exc.json", project_root / "permutations" / "medium_reverse_4exc.json"),
        ("medium_multistart_best.json", project_root / "permutations" / "medium_multistart_best.json"),
        ("medium_forward_4exc.json", project_root / "permutations" / "medium_forward_4exc.json"),
    ]

    best_overall = None
    best_name = None

    # First, test if baseline file exists and optimize it
    baseline_path = project_root / "results" / "trial_medium_tuned.json"
    if baseline_path.exists():
        print(f"Evaluating Baseline: {baseline_path.name}")
        chrom = json.load(open(baseline_path))
        n = problem.n_tomatoes
        old_deps = np.array(chrom[:n - 1], dtype=float)
        old_tofs = np.array(chrom[n - 1:2 * (n - 1)], dtype=float)
        seq = [int(x) for x in chrom[2 * (n - 1):]]
        old_finish = old_deps[-1] + old_tofs[-1]
        print(f"Original baseline finish: {old_finish:.4f} days")
        
        try:
            t0_b = time.time()
            res_base = optimizer.optimize_sequence(seq, initial_deps=old_deps, initial_tofs=old_tofs, max_exceptions=5)
            print(f"Compressed baseline finish: {res_base['finish_day']:.4f} days in {time.time()-t0_b:.2f}s (Exceptions: {res_base['exceptions_used']}/5)")
            best_overall = res_base
            best_name = "compressed_baseline"
        except Exception as e:
            print(f"Baseline direct compression error: {e}")

    # Now evaluate the topological 4-exception permutations
    for c_name, c_path in candidates:
        if not c_path.exists():
            continue
        print(f"\nOptimizing candidate: {c_name}...")
        perm_data = json.load(open(c_path))
        seq = perm_data["sequence"]
        t0_c = time.time()
        try:
            res = optimizer.optimize_sequence(seq, max_exceptions=5)
            t_elapsed = time.time() - t0_c
            print(f"-> {c_name} finished in {t_elapsed:.2f}s:")
            print(f"   Finish day:      {res['finish_day']:.4f} days")
            print(f"   Exceptions used: {res['exceptions_used']}/5")
            print(f"   Max normal dV:   {res['max_normal_dv']:.2f} m/s")
            print(f"   Max exc dV:      {res['max_exception_dv']:.2f} m/s")
            
            # Save candidate solution
            cand_out = project_root / "results" / f"{Path(c_name).stem}_optimized.json"
            cand_out.write_text(json.dumps(res["chromosome"]))
            
            if best_overall is None or res['finish_day'] < best_overall['finish_day']:
                best_overall = res
                best_name = c_name
        except Exception as e:
            print(f"-> Error optimizing {c_name}: {e}")

    if best_overall is not None:
        print("\n" + "=" * 75)
        print(f"WINNING MEDIUM SOLUTION: {best_name}")
        print(f"Final Objective:  {best_overall['finish_day']:.4f} days")
        print(f"Exceptions Used:  {best_overall['exceptions_used']}/5")
        print(f"Total Legs:       {len(best_overall['sequence'])-1}")
        print("=" * 75)

        # Save official solution
        out_sol = project_root / "results" / "medium_best.json"
        summary = {
            "instance": "medium",
            "targets": problem.n_tomatoes,
            "finish_day": best_overall['finish_day'],
            "exceptions_used": best_overall['exceptions_used'],
            "decision_vector": best_overall['chromosome'],
            "sequence": best_overall['sequence'],
            "departures": best_overall['departures'],
            "tofs": best_overall['tofs'],
            "dvs": best_overall['dvs']
        }
        out_sol.write_text(json.dumps(summary, indent=2))
        print(f"Saved best medium solution to {out_sol}!")

if __name__ == "__main__":
    main()
