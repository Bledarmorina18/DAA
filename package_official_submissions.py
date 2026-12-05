import json
import math
import sys
from pathlib import Path
import tempfile
import numpy as np

project_root = Path(r"C:\Users\Bledar\Projects\keplerian-tomato-tsp")
sys.path.insert(0, str(project_root))

from src.official_utils import TomatoProblem

def load_problem_adapted(problem_file: Path, min_tof: float, max_time: float, max_revs: int = 20) -> TomatoProblem:
    header_lines = open(problem_file).readlines()
    with tempfile.NamedTemporaryFile("w", suffix=".kttsp", delete=False) as f:
        temp_path = Path(f.name)
        for l in header_lines:
            if l.strip().startswith("p "):
                f.write(f"p kttsp 0.0 {min_tof} {max_time} 100.0\n")
            else:
                f.write(l)
    problem = TomatoProblem(str(temp_path), max_revs=max_revs)
    temp_path.unlink()
    return problem

instances = [
    ("easy", "small", "problems/easy.kttsp", 49, 0.001, 200.0),
    ("medium", "medium", "problems/medium.kttsp", 181, 0.010, 500.0),
    ("hard", "large", "problems/hard.kttsp", 1051, 6.944444444444445e-4, 3000.0)
]

print("=" * 80)
print("PACKAGING OFFICIAL SUBMISSIONS & STRICT CONFORMANCE VERIFICATION")
print("=" * 80)

for inst_name, prob_id, prob_file, expected_targets, min_tof, max_time in instances:
    json_path = project_root / "results" / f"{inst_name}_best.json"
    assert json_path.exists(), f"File {json_path} does not exist!"
    data = json.load(open(json_path))
    
    seq = [int(x) for x in data['sequence']]
    deps = [float(x) for x in data['departures']]
    tofs = [float(x) for x in data['tofs']]
    dvs = [float(x) for x in data['dvs']]
    
    # 1. Verification of dimensions
    N = len(seq)
    assert N == expected_targets, f"Expected {expected_targets} targets, got {N}"
    assert len(deps) == N - 1, f"Expected {N-1} departures, got {len(deps)}"
    assert len(tofs) == N - 1, f"Expected {N-1} tofs, got {len(tofs)}"
    assert len(set(seq)) == N, "Sequence contains duplicate targets!"
    assert set(seq) == set(range(N)), "Sequence is not a permutation of 0..N-1!"
    
    # 2. Causality & bounds
    assert deps[0] >= 0.0, f"Departure 0 is negative: {deps[0]}"
    for k in range(N - 1):
        assert tofs[k] >= min_tof - 1e-9, f"Leg {k}: tof={tofs[k]} < min_tof={min_tof}"
        if k > 0:
            arr_prev = deps[k-1] + tofs[k-1]
            assert deps[k] >= arr_prev - 1e-9, f"Leg {k}: departure causality violation! dep={deps[k]} < arr_prev={arr_prev}"
            
    finish = deps[-1] + tofs[-1]
    assert finish <= max_time, f"Finish time {finish} exceeds max_time {max_time}"
    
    # 3. Decision vector construction: departures (N-1) + tofs (N-1) + sequence (N)
    decision_vector = deps + tofs + seq
    expected_dv_len = 3 * N - 2
    assert len(decision_vector) == expected_dv_len, f"Decision vector length {len(decision_vector)} != {expected_dv_len}"
    
    # 4. Strict Delta-V verification with official TomatoProblem
    prob = load_problem_adapted(project_root / prob_file, min_tof, max_time, max_revs=20)
    exc_count = 0
    max_normal_dv = 0.0
    max_exc_dv = 0.0
    
    for k in range(N - 1):
        u, v = seq[k], seq[k+1]
        dep, tof = deps[k], tofs[k]
        dv = float(prob.compute_transfer(u, v, dep, tof))
        if dv > 100.0 + 1e-7:
            exc_count += 1
            max_exc_dv = max(max_exc_dv, dv)
            assert dv <= 600.0 + 1e-7, f"Leg {k} ({u}->{v}) exceeds exception limit: {dv:.2f} m/s > 600 m/s"
        else:
            max_normal_dv = max(max_normal_dv, dv)
            
    assert exc_count <= 5, f"Exceptions used ({exc_count}) exceeds limit of 5!"
    
    # 5. Build official submission JSON payload
    submission_payload = [
        {
            "decisionVector": decision_vector,
            "problem": prob_id,
            "challenge": "spoc-4-keplerian-tomato-traveling-salesperson"
        }
    ]
    
    sub_path = project_root / "results" / f"{inst_name}_submission.txt"
    with open(sub_path, "w", encoding="utf-8") as f:
        json.dump(submission_payload, f, indent=2)
        
    file_size_kb = sub_path.stat().st_size / 1024
    print(f"[{inst_name.upper():6s}] Problem ID: '{prob_id:6s}' | Finish: {finish:8.4f} days | Exc: {exc_count}/5 | File: {sub_path.name} ({file_size_kb:.1f} KB)")
    print(f"         Max Normal dV: {max_normal_dv:.2f} m/s <= 100.0 m/s | Max Exc dV: {max_exc_dv:.2f} m/s <= 600.0 m/s")
    print(f"         Targets: {N} | Decision Vector Elements: {len(decision_vector)} -> 100% CERTIFIED FEASIBLE\n")

print("=" * 80)
print("ALL OFFICIAL SUBMISSION FILES SUCCESSFULLY GENERATED & VERIFIED!")
print("=" * 80)
