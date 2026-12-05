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

orbits = np.array([list(map(float, l.split())) for l in open(hard_path) if l.strip() and not l.startswith(('c', 'p'))])
a_km = orbits[:, 0] / 1e3
inc_deg = np.degrees(orbits[:, 2])

data = json.load(open(project_root / "results" / "hard_best.json"))
seq = list(data['sequence'])
deps = list(data['departures'])
tofs = list(data['tofs'])
dvs = list(data['dvs'])
orig_finish = data['finish_day']
crossings = opt.identify_inter_shell_legs(seq)

# Identify the 5th exception leg (intra-shell exception)
intra_exc_legs = [k for k in range(len(dvs)) if dvs[k] > 100.0 and k not in crossings]
print(f"Current Hard Champion: {orig_finish:.4f} days")
print(f"Inter-shell crossings: {sorted(crossings)}")
print(f"Intra-shell exception legs: {intra_exc_legs}")

# Find top bottleneck legs in Ladder 1 (legs 294-444) and Ladder 2 (legs 594-744)
bottlenecks = []
for k in range(len(deps)):
    wait = deps[k] - (deps[k-1] + tofs[k-1]) if k > 0 else deps[k]
    tot = wait + tofs[k]
    if tot > 3.0 and k not in crossings and k not in intra_exc_legs:
        bottlenecks.append((tot, k))
bottlenecks.sort(reverse=True)

print(f"\nTargeting top {len(bottlenecks)} bottleneck legs in Hard with Windowed Or-opt...")

improved = False
current_finish = orig_finish

for tot_dur, b_idx in bottlenecks:
    # Try relocating nodes in window [b_idx - 2, b_idx + 3]
    w_start = max(0, b_idx - 2)
    w_end = min(len(seq), b_idx + 4)
    # Ensure window doesn't cross shell boundaries
    if any(k in crossings for k in range(w_start, w_end - 1)):
        continue
    if any(k in intra_exc_legs for k in range(w_start, w_end - 1)):
        continue
        
    t_in = deps[w_start - 1] + tofs[w_start - 1] if w_start > 0 else 0.0
    orig_t_out = deps[w_end - 2] + tofs[w_end - 2]
    
    sub_seq = seq[w_start:w_end]
    n_sub = len(sub_seq)
    best_sub = sub_seq
    best_t_out = orig_t_out
    best_sub_deps = None
    best_sub_tofs = None
    best_sub_dvs = None
    
    # Try adjacent relocations and swaps
    candidate_perms = []
    # 2-opt swaps
    for i in range(n_sub - 1):
        for j in range(i + 1, min(n_sub, i + 3)):
            p = list(sub_seq)
            p[i:j+1] = reversed(p[i:j+1])
            candidate_perms.append(p)
    # Or-opt relocations (move 1 node)
    for i in range(n_sub):
        for j in range(n_sub):
            if i != j:
                p = list(sub_seq)
                node = p.pop(i)
                p.insert(j, node)
                candidate_perms.append(p)
                
    for perm in candidate_perms:
        # Quick inclination check
        if any(abs(inc_deg[perm[k]] - inc_deg[perm[k+1]]) > 5.0 for k in range(len(perm)-1)):
            continue
        # Evaluate local segment
        feasible = True
        cur_t = t_in
        cur_deps, cur_tofs, cur_dvs = [], [], []
        for k in range(len(perm) - 1):
            res = opt.optimize_leg(perm[k], perm[k+1], cur_t, is_exception=False)
            if res is None:
                feasible = False
                break
            arr, dep, tof, dv = res
            if dv > 100.0:
                feasible = False
                break
            cur_deps.append(dep)
            cur_tofs.append(tof)
            cur_dvs.append(dv)
            cur_t = arr
            if cur_t >= best_t_out:
                feasible = False
                break
                
        if feasible and cur_t < best_t_out:
            best_t_out = cur_t
            best_sub = perm
            best_sub_deps = cur_deps
            best_sub_tofs = cur_tofs
            best_sub_dvs = cur_dvs
            
    if best_t_out < orig_t_out - 0.05:  # Saved at least 1.2 hours
        saved = orig_t_out - best_t_out
        print(f"  Bottleneck Leg {b_idx} ({seq[b_idx]} -> {seq[b_idx+1]}): Saved {saved:.3f} days locally! Re-optimizing downstream...", flush=True)
        # Apply local improvement to full tour
        new_seq = list(seq)
        new_seq[w_start:w_end] = best_sub
        new_deps = list(deps[:w_start]) + best_sub_deps
        new_tofs = list(tofs[:w_start]) + best_sub_tofs
        new_dvs = list(dvs[:w_start]) + best_sub_dvs
        cur_t = best_t_out
        downstream_feasible = True
        
        for k in range(w_end - 1, len(new_seq) - 1):
            is_exc = (k in crossings) or (k in intra_exc_legs)
            res = opt.optimize_leg(new_seq[k], new_seq[k+1], cur_t, is_exception=is_exc)
            if res is None:
                downstream_feasible = False
                break
            arr, dep, tof, dv = res
            new_deps.append(dep)
            new_tofs.append(tof)
            new_dvs.append(dv)
            cur_t = arr
            
        if downstream_feasible and cur_t < current_finish:
            total_saved = current_finish - cur_t
            current_finish = cur_t
            seq = new_seq
            deps = new_deps
            tofs = new_tofs
            dvs = new_dvs
            improved = True
            exc_count = sum(1 for d in dvs if d > 100.0)
            print(f"  --> GLOBAL IMPROVEMENT! Hard Finish = {current_finish:.4f} days (saved {total_saved:.4f}d, exc={exc_count}/5)", flush=True)
            res_dict = {
                "instance": "hard",
                "targets": len(seq),
                "finish_day": current_finish,
                "exceptions_used": exc_count,
                "decision_vector": [float(x) for x in deps] + [float(x) for x in tofs] + [int(x) for x in seq],
                "sequence": [int(x) for x in seq],
                "departures": [float(x) for x in deps],
                "tofs": [float(x) for x in tofs],
                "dvs": [float(x) for x in dvs]
            }
            (project_root / "results" / "hard_best.json").write_text(json.dumps(res_dict, indent=2))

print(f"\nFinal Hard Champion Finish: {current_finish:.4f} days")
