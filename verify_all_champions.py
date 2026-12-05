import json
import math
import sys
import time
from pathlib import Path
import numpy as np
import tempfile
import pykep as pk

project_root = Path(r"C:\Users\Bledar\Projects\keplerian-tomato-tsp")
sys.path.insert(0, str(project_root))

from src.official_utils import TomatoProblem

def load_problem_adapted(problem_file: Path, max_revs: int = 20) -> TomatoProblem:
    header_lines = open(problem_file).readlines()
    with tempfile.NamedTemporaryFile("w", suffix=".kttsp", delete=False) as f:
        temp_path = Path(f.name)
        for l in header_lines:
            if l.strip().startswith("p "):
                parts = l.strip().split()
                f.write(f"p kttsp {parts[2]} {parts[3]} {parts[4]} {parts[5]}\n")
            else:
                f.write(l)
    problem = TomatoProblem(str(temp_path), max_revs=max_revs)
    temp_path.unlink()
    return problem

def verify_instance(name: str, problem_file: Path, result_file: Path, max_revs: int = 20):
    print("=" * 80)
    print(f"OFFICIAL STRICT VERIFICATION: {name.upper()}")
    print("=" * 80)
    
    t0_load = time.time()
    prob = load_problem_adapted(problem_file, max_revs=max_revs)
    n = prob.n_tomatoes
    print(f"Problem loaded in {time.time()-t0_load:.2f}s: {n} targets")
    
    data = json.load(open(result_file))
    if isinstance(data, dict):
        chrom = data["decision_vector"]
    else:
        chrom = data
        
    expected_len = 3 * n - 2
    assert len(chrom) == expected_len, f"Invalid chromosome length: {len(chrom)} != {expected_len}"
    
    deps = np.array(chrom[:n-1], dtype=float)
    tofs = np.array(chrom[n-1:2*(n-1)], dtype=float)
    seq = [int(x) for x in chrom[2*(n-1):]]
    
    # 1. Permutation validity
    assert len(seq) == n, f"Sequence length mismatch: {len(seq)} != {n}"
    assert len(set(seq)) == n, f"Sequence contains duplicate targets! Unique={len(set(seq))}"
    assert set(seq) == set(range(n)), f"Sequence does not contain all targets 0..{n-1}!"
    print("  [PASS] Permutation: 100% valid bijection (all targets visited exactly once)")
    
    # 2. Chronological causality
    assert deps[0] >= 0.0, f"Initial departure {deps[0]} < 0.0!"
    for k in range(1, n-1):
        prev_arr = deps[k-1] + tofs[k-1]
        assert deps[k] >= prev_arr - 1e-9, f"Causality violation at leg {k}: dep={deps[k]} < arr={prev_arr}"
    print("  [PASS] Chronological Causality: 100% strictly valid (dep[k] >= arr[k-1])")
    
    # 3. Minimum TOF
    min_tof_req = prob.min_tof
    for k in range(n-1):
        assert tofs[k] >= min_tof_req - 1e-9, f"TOF violation at leg {k}: {tofs[k]} < {min_tof_req}"
    print(f"  [PASS] Minimum TOF: 100% strictly valid (all TOF >= {min_tof_req:.6f}d)")
    
    # 4. Strict Delta-V validation using official TomatoProblem.compute_transfer
    print("  Evaluating exact Delta-V on all legs via official compute_transfer()...", flush=True)
    t0_dv = time.time()
    dvs = []
    exc_legs = []
    normal_max = 0.0
    exc_max = 0.0
    
    for k in range(n-1):
        u, v = seq[k], seq[k+1]
        dv = float(prob.compute_transfer(u, v, deps[k], tofs[k]))
        dvs.append(dv)
        if dv > 100.0:
            exc_legs.append((k, u, v, dv))
            if dv > exc_max: exc_max = dv
        else:
            if dv > normal_max: normal_max = dv
            
    assert len(exc_legs) <= 5, f"EXCEEDED EXCEPTION BUDGET: {len(exc_legs)} exceptions > 5 allowed!"
    for k, u, v, dv in exc_legs:
        assert dv <= 600.0001, f"EXCEPTION VIOLATION at leg {k}: {dv:.2f} m/s > 600.0 m/s!"
    assert normal_max <= 100.0001, f"NORMAL DV VIOLATION: max normal dV = {normal_max:.2f} m/s > 100.0 m/s!"
    
    print(f"  [PASS] Official Delta-V: 100% strictly valid in {time.time()-t0_dv:.2f}s!")
    print(f"         Exceptions used: {len(exc_legs)}/5 (Max Exc dV: {exc_max:.2f} m/s)")
    print(f"         Max Normal dV:   {normal_max:.2f} m/s <= 100.0 m/s")
    
    # Metrics
    finish_day = deps[-1] + tofs[-1]
    waits = [deps[0]] + [deps[k] - (deps[k-1] + tofs[k-1]) for k in range(1, n-1)]
    tot_wait = sum(waits)
    tot_tof = sum(tofs)
    
    orbits = np.array(prob.tomato_orbital_parameters)
    a_km = orbits[:, 0] / 1e3
    
    # Targets per revolution in high and low shell
    high_legs = [k for k in range(n-1) if a_km[seq[k]] >= 6000 and a_km[seq[k+1]] >= 6000]
    low_legs = [k for k in range(n-1) if a_km[seq[k]] < 6000 and a_km[seq[k+1]] < 6000]
    
    high_tot_time = sum(waits[k] + tofs[k] for k in high_legs) if high_legs else 0.0
    low_tot_time = sum(waits[k] + tofs[k] for k in low_legs) if low_legs else 0.0
    
    high_revs = high_tot_time / 1.9084 if high_tot_time > 0 else 1.0
    low_revs = low_tot_time / 0.2380 if low_tot_time > 0 else 1.0
    
    high_targets_per_rev = len(high_legs) / high_revs if high_revs > 0 else 0.0
    low_targets_per_rev = len(low_legs) / low_revs if low_revs > 0 else 0.0
    
    print("\n--- METRICS REPORT ---")
    print(f"  Final Mission Finish: {finish_day:.4f} days")
    print(f"  Total Wait Time:      {tot_wait:.4f} days ({tot_wait/finish_day*100:.1f}%)")
    print(f"  Total TOF Time:       {tot_tof:.4f} days ({tot_tof/finish_day*100:.1f}%)")
    print(f"  High Shell Legs:      {len(high_legs)} legs | {high_tot_time:.2f}d ({high_targets_per_rev:.2f} targets/rev)")
    print(f"  Low Shell Legs:       {len(low_legs)} legs | {low_tot_time:.2f}d ({low_targets_per_rev:.2f} targets/rev)")
    print("=" * 80 + "\n")
    
    return {
        "instance": name,
        "finish_day": finish_day,
        "total_wait": tot_wait,
        "total_tof": tot_tof,
        "exceptions_used": len(exc_legs),
        "max_normal_dv": normal_max,
        "max_exception_dv": exc_max,
        "high_targets_per_rev": high_targets_per_rev,
        "low_targets_per_rev": low_targets_per_rev,
        "total_targets": n
    }

if __name__ == "__main__":
    report_easy = verify_instance("Easy", project_root / "problems" / "easy.kttsp", project_root / "results" / "easy_best.json", max_revs=20)
    report_medium = verify_instance("Medium", project_root / "problems" / "medium.kttsp", project_root / "results" / "medium_best.json", max_revs=20)
    report_hard = verify_instance("Hard", project_root / "problems" / "hard.kttsp", project_root / "results" / "hard_best.json", max_revs=20)
    
    print("\n" + "#" * 80)
    print("OFFICIAL BENCHMARK COMPARISON TABLE (BEFORE vs AFTER vs WORLD RECORD)")
    print("#" * 80)
    print(f"{'Instance':<10} | {'Baseline':<12} | {'New Champion':<14} | {'Saved Time':<12} | {'ESA World Record':<18} | {'Gap to WR':<10}")
    print("-" * 88)
    
    baselines = {"Easy": 153.138, "Medium": 370.527, "Hard": 1871.715}
    wrs = {"Easy": 101.21, "Medium": 146.40, "Hard": 337.65}
    
    for rep in [report_easy, report_medium, report_hard]:
        name = rep["instance"]
        b = baselines[name]
        c = rep["finish_day"]
        w = wrs[name]
        saved = b - c
        gap = c - w
        print(f"{name:<10} | {b:8.2f} days | {c:8.2f} days   | -{saved:6.2f} days | {w:8.2f} days      | +{gap:6.2f}d")
    print("#" * 88)
