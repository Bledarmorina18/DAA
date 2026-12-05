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
                f.write("p kttsp 0.0 0.0006944444444444445 3000.0 100.0\n")
            else:
                f.write(l)
    problem = TomatoProblem(str(temp_path), max_revs=max_revs)
    temp_path.unlink()
    return problem

def main():
    print("=" * 75)
    print("KTTSP OPTIMIZATION: HARD / LARGE INSTANCE (1,051 TOMATOES)")
    print("=" * 75)

    hard_path = project_root / "problems" / "hard.kttsp"
    print(f"Loading {hard_path}...")
    t0_load = time.time()
    problem = load_problem_adapted(hard_path, max_revs=20)
    optimizer = TimingOptimizer(problem, max_revs=20)
    print(f"Problem loaded in {time.time()-t0_load:.2f}s: {problem.n_tomatoes} targets around Moon.\n")

    # 1. Baseline Compression (trial_large_halfday.json)
    baseline_path = project_root / "results" / "trial_large_halfday.json"
    if baseline_path.exists():
        print(f"1. Compressing Baseline: {baseline_path.name}")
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
            t_base_elapsed = time.time() - t0_b
            print(f"-> Compressed baseline: {res_base['finish_day']:.4f} days in {t_base_elapsed:.2f}s")
            print(f"   Time saved:          {old_finish - res_base['finish_day']:.4f} days ({(old_finish - res_base['finish_day'])/old_finish*100:.2f}%)")
            print(f"   Exceptions used:     {res_base['exceptions_used']}/5")
            
            # Save compressed baseline
            out_base = project_root / "results" / "hard_baseline_compressed.json"
            out_base.write_text(json.dumps(res_base["chromosome"]))
        except Exception as e:
            print(f"Baseline compression error: {e}")

    # 2. Optimize Topological Candidate Permutation
    candidate_path = project_root / "permutations" / "hard_reverse_4exc.json"
    if candidate_path.exists():
        print(f"\n2. Optimizing Topological 4-Exception Candidate: {candidate_path.name}")
        perm_data = json.load(open(candidate_path))
        seq = perm_data["sequence"]
        t0_c = time.time()
        try:
            res_cand = optimizer.optimize_sequence(seq, max_exceptions=5)
            t_cand_elapsed = time.time() - t0_c
            print(f"-> Candidate optimized in {t_cand_elapsed:.2f}s:")
            print(f"   Final finish:    {res_cand['finish_day']:.4f} days")
            print(f"   Exceptions used: {res_cand['exceptions_used']}/5")
            print(f"   Max normal dV:   {res_cand['max_normal_dv']:.2f} m/s")
            print(f"   Max exc dV:      {res_cand['max_exception_dv']:.2f} m/s")
            
            out_cand = project_root / "results" / "hard_reverse_4exc_optimized.json"
            out_cand.write_text(json.dumps(res_cand["chromosome"]))
            
            # Save best overall hard solution
            out_best = project_root / "results" / "hard_best.json"
            summary = {
                "instance": "hard",
                "targets": problem.n_tomatoes,
                "finish_day": res_cand['finish_day'],
                "exceptions_used": res_cand['exceptions_used'],
                "decision_vector": res_cand['chromosome'],
                "sequence": res_cand['sequence'],
                "departures": res_cand['departures'],
                "tofs": res_cand['tofs'],
                "dvs": res_cand['dvs']
            }
            out_best.write_text(json.dumps(summary, indent=2))
            print(f"Saved best hard solution to {out_best}!")
        except Exception as e:
            print(f"Candidate optimization error: {e}")

if __name__ == "__main__":
    main()
