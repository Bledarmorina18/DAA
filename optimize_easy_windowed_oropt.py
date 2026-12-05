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
                f.write("p kttsp 0.0 0.001 200.0 100.0\n")
            else:
                f.write(l)
    problem = TomatoProblem(str(temp_path), max_revs=max_revs)
    temp_path.unlink()
    return problem

easy_path = project_root / "problems" / "easy.kttsp"
prob = load_problem_adapted(easy_path, max_revs=20)
orbits = np.array([list(map(float, l.split())) for l in open(easy_path) if l.strip() and not l.startswith(('c', 'p'))])

a_km = orbits[:, 0] / 1e3
inc_deg = np.degrees(orbits[:, 2])

# Load baseline sequence
vec = json.load(open(project_root / "results" / "easy_5exc_bottleneck_relieved.json"))
n = 49
curr_seq = [int(x) for x in vec[2*(n-1):]]

def get_crossings(seq):
    return {k for k in range(len(seq)-1) if abs(a_km[seq[k]] - a_km[seq[k+1]]) > 5000}

def eval_sequence(seq):
    # Check max normal delta_inc
    crossings = get_crossings(seq)
    for k in range(len(seq)-1):
        if k not in crossings:
            if abs(inc_deg[seq[k]] - inc_deg[seq[k+1]]) > 6.5: # generous threshold
                return None
                
    t_curr = 0.0
    deps = []
    tofs = []
    dvs = []
    exc_used = 0
    
    # We allow the 4 crossings + 1 intra-shell exception (total 5 exceptions)
    # The intra-shell exception is dynamically used by whatever leg needs it most to stay under 600 m/s
    allowed_exceptions = 5
    
    for k in range(len(seq)-1):
        u, v = seq[k], seq[k+1]
        is_cross = (k in crossings)
        can_use_exc = is_cross or (exc_used < allowed_exceptions)
        
        is_low_u = a_km[u] < 8000
        is_low_v = a_km[v] < 8000
        
        if is_cross:
            dep_grid = np.linspace(t_curr, t_curr + 2.0, 41)
            tof_grid = np.linspace(0.2, 1.8, 55)
            dv_cap = 600.0
        elif is_low_u and is_low_v:
            dep_grid = np.linspace(t_curr, t_curr + 1.0, 51)
            tof_grid = np.linspace(0.01, 1.0, 50)
            dv_cap = 100.0
        else:
            dep_grid = np.linspace(t_curr, t_curr + 2.5, 45)
            tof_grid = np.concatenate([
                np.linspace(0.1, 1.2, 35),
                np.linspace(1.2, 3.2, 41),
                np.linspace(3.2, 6.5, 45)
            ])
            tof_grid = np.unique(tof_grid)
            dv_cap = 100.0
            
        best = None
        # First try normal limit dv <= 100
        for dep in dep_grid:
            if best is not None and dep + tof_grid[0] >= best[0]: break
            for tof in tof_grid:
                arr = dep + tof
                if best is not None and arr >= best[0]: break
                try:
                    dv = float(prob.compute_transfer(u, v, dep, tof))
                except Exception:
                    continue
                if dv <= 100.0:
                    if best is None or arr < best[0]:
                        best = (arr, dep, tof, dv, False)
                        
        # If no normal transfer and can use exception, try dv <= 600
        if best is None and can_use_exc:
            for dep in dep_grid:
                if best is not None and dep + tof_grid[0] >= best[0]: break
                for tof in tof_grid:
                    arr = dep + tof
                    if best is not None and arr >= best[0]: break
                    try:
                        dv = float(prob.compute_transfer(u, v, dep, tof))
                    except Exception:
                        continue
                    if dv <= 600.0:
                        if best is None or arr < best[0]:
                            best = (arr, dep, tof, dv, True)
                            
        if best is None:
            return None
            
        arr, dep, tof, dv, is_exc = best
        if dv > 100.0:
            exc_used += 1
            if exc_used > allowed_exceptions:
                return None
        deps.append(dep)
        tofs.append(tof)
        dvs.append(dv)
        t_curr = arr
        
    return {
        "finish_day": t_curr,
        "exceptions_used": exc_used,
        "departures": deps,
        "tofs": tofs,
        "dvs": dvs,
        "sequence": seq,
        "chromosome": deps + tofs + seq
    }

print("Evaluating initial sequence...")
best_res = eval_sequence(curr_seq)
best_finish = best_res["finish_day"]
print(f"Initial Finish: {best_finish:.4f} days (Exceptions: {best_res['exceptions_used']}/5)")

# Identify the segments between crossings:
# Segment 0: Low 180 (indices 0..2)
# Segment 1: High 180->90 (indices 3..23)
# Segment 2: Low 90 (indices 24..26)
# Segment 3: High 90->0 (indices 27..44)
# Segment 4: Low 0 (indices 45..48)
crossings = sorted(get_crossings(curr_seq))
print(f"Crossing indices: {crossings}")

# Segment 1: high shell targets
# Segment 3: high shell targets
segments = [
    (3, 23, "High 180->90"),
    (28, 44, "High 90->0")
]

improved = True
pass_num = 0

while improved and pass_num < 15:
    improved = False
    pass_num += 1
    print(f"\n=== PASS {pass_num} (Current Best: {best_finish:.4f} days) ===")
    
    for seg_start, seg_end, seg_name in segments:
        print(f"Scanning segment {seg_name} (indices {seg_start}..{seg_end})...")
        
        # 1. Test Windowed Or-opt relocations (move target or pair of targets)
        for i in range(seg_start, seg_end):
            for block_len in [1, 2]:
                if i + block_len > seg_end: continue
                block = curr_seq[i:i+block_len]
                rem = curr_seq[:i] + curr_seq[i+block_len:]
                
                # Test inserting block at positions within the segment
                for ins_pos in range(seg_start, seg_end - block_len + 1):
                    if ins_pos == i: continue
                    cand_seq = rem[:ins_pos] + block + rem[ins_pos:]
                    cand_res = eval_sequence(cand_seq)
                    if cand_res is not None and cand_res["finish_day"] < best_finish - 0.05:
                        delta = best_finish - cand_res["finish_day"]
                        best_finish = cand_res["finish_day"]
                        best_res = cand_res
                        curr_seq = list(cand_seq)
                        improved = True
                        print(f"  -> Or-opt improvement! Moved block {block} to pos {ins_pos}: {best_finish:.4f} days (saved {delta:.3f}d, exc={best_res['exceptions_used']})")
                        break
                if improved: break
            if improved: break
            
        # 2. Test 2-opt reversals within the segment
        if not improved:
            for i in range(seg_start, seg_end - 1):
                for j in range(i + 2, min(seg_end + 1, i + 6)):
                    cand_seq = curr_seq[:i] + curr_seq[i:j][::-1] + curr_seq[j:]
                    cand_res = eval_sequence(cand_seq)
                    if cand_res is not None and cand_res["finish_day"] < best_finish - 0.05:
                        delta = best_finish - cand_res["finish_day"]
                        best_finish = cand_res["finish_day"]
                        best_res = cand_res
                        curr_seq = list(cand_seq)
                        improved = True
                        print(f"  -> 2-opt improvement! Reversed [{i}:{j}]: {best_finish:.4f} days (saved {delta:.3f}d, exc={best_res['exceptions_used']})")
                        break
                if improved: break

print("\n" + "=" * 65)
print(f"WINDOWED OR-OPT COMPLETE")
print(f"Final Easy Finish: {best_finish:.4f} days")
print(f"Exceptions Used:   {best_res['exceptions_used']}/5")
print(f"Max Delta-V:       {max(best_res['dvs']):.2f} m/s")
print("=" * 65)

# Save result
out_file = project_root / "results" / "easy_best_oropt.json"
out_file.write_text(json.dumps(best_res["chromosome"]))
print(f"Saved new best solution to {out_file}!")
