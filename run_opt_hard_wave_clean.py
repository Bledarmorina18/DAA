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
                f.write("p kttsp 0.0 0.0006944444444444445 3000.0 100.0\n")
            else:
                f.write(l)
    problem = TomatoProblem(str(temp_path), max_revs=max_revs)
    temp_path.unlink()
    return problem

hard_path = project_root / "problems" / "hard.kttsp"
prob = load_problem_adapted(hard_path, max_revs=20)
opt = TimingOptimizer(prob, max_revs=20)

cand_data = json.load(open(project_root / "permutations" / "hard_wave_clean.json"))
seq = cand_data["sequence"]

print("=" * 70)
print(f"RUNNING TIMING OPTIMIZER ON HARD WAVE CLEAN ({len(seq)} TARGETS)")
print("=" * 70)
t0 = time.time()

# Optimize with progress logging
inter_shell = opt.identify_inter_shell_legs(seq)
print(f"Identified {len(inter_shell)} inter-shell crossing legs: {sorted(inter_shell)}", flush=True)

deps, tofs, dvs = [], [], []
cur_t = 0.0
exc_count = 0

for k in range(len(seq)-1):
    u, v = seq[k], seq[k+1]
    is_exc = (k in inter_shell)
    leg_res = opt.optimize_leg(u, v, cur_t, is_exception=is_exc)
    if leg_res is None:
        print(f"Failed at leg {k}: {u} -> {v} at t={cur_t:.3f}", flush=True)
        break
    arr, dep, tof, dv = leg_res
    if dv > 100.0:
        exc_count += 1
    deps.append(dep)
    tofs.append(tof)
    dvs.append(dv)
    cur_t = arr
    if (k + 1) % 100 == 0 or k == len(seq) - 2:
        print(f"Leg {k+1:4d}/{len(seq)-1}: current day = {cur_t:8.2f} d | wait={dep-(deps[-2]+tofs[-2] if len(deps)>1 else 0):.2f}d, tof={tof:.2f}d, dv={dv:.1f} m/s (exc={exc_count}/5)", flush=True)

t_el = time.time() - t0
print(f"\n==========================================")
print(f"HARD WAVE CLEAN RESULT:")
print(f"  Finish day:      {cur_t:.4f} days")
print(f"  Previous Best:   1667.5087 days")
print(f"  Improvement:     {1667.5087 - cur_t:.4f} days")
print(f"  Exceptions used: {exc_count}/5")
print(f"  Elapsed time:    {t_el:.2f} s")
print(f"==========================================")

summary = {
    "instance": "hard",
    "targets": len(seq),
    "finish_day": cur_t,
    "exceptions_used": exc_count,
    "decision_vector": deps + tofs + seq,
    "sequence": seq,
    "departures": deps,
    "tofs": tofs,
    "dvs": dvs
}
out_f = project_root / "results" / "hard_wave_best.json"
out_f.write_text(json.dumps(summary, indent=2))
print(f"Saved solution to {out_f}!")

if cur_t < 1667.5087:
    (project_root / "results" / "hard_best.json").write_text(json.dumps(summary, indent=2))
    print(f"Updated {project_root / 'results' / 'hard_best.json'} as new champion!")
