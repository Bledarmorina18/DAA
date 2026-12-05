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

medium_path = project_root / "problems" / "medium.kttsp"
prob = load_problem_adapted(medium_path, max_revs=20)
opt = TimingOptimizer(prob, max_revs=20)

cand_data = json.load(open(project_root / "permutations" / "medium_wave_clean.json"))
seq = cand_data["sequence"]

print("=" * 70)
print(f"RUNNING TIMING OPTIMIZER ON MEDIUM WAVE CLEAN ({len(seq)} TARGETS)")
print("=" * 70)
t0 = time.time()
try:
    res = opt.optimize_sequence(seq, max_exceptions=5)
    t_el = time.time() - t0
    print(f"\n==========================================")
    print(f"MEDIUM WAVE CLEAN RESULT:")
    print(f"  Finish day:      {res['finish_day']:.4f} days")
    print(f"  Previous Best:   328.0045 days")
    print(f"  Improvement:     {328.0045 - res['finish_day']:.4f} days")
    print(f"  Exceptions used: {res['exceptions_used']}/5")
    print(f"  Max Normal dV:   {res['max_normal_dv']:.2f} m/s")
    print(f"  Max Exc dV:      {res['max_exception_dv']:.2f} m/s")
    print(f"  Elapsed time:    {t_el:.2f} s")
    print(f"==========================================")
    
    # Save result
    summary = {
        "instance": "medium",
        "targets": len(seq),
        "finish_day": res['finish_day'],
        "exceptions_used": res['exceptions_used'],
        "decision_vector": res['chromosome'],
        "sequence": res['sequence'],
        "departures": res['departures'],
        "tofs": res['tofs'],
        "dvs": res['dvs']
    }
    out_f = project_root / "results" / "medium_wave_best.json"
    out_f.write_text(json.dumps(summary, indent=2))
    print(f"Saved solution to {out_f}!")
    
    # If better than medium_best.json, update medium_best.json
    if res['finish_day'] < 328.0045:
        (project_root / "results" / "medium_best.json").write_text(json.dumps(summary, indent=2))
        print(f"Updated {project_root / 'results' / 'medium_best.json'} as new champion!")
except Exception as e:
    print(f"Optimization error: {e}")
