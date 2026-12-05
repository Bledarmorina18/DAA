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
mu = 4.9048695e12
a = orbits[:, 0]
a_km = a / 1e3
inc_deg = np.degrees(orbits[:, 2])
n_rad_s = np.sqrt(mu / a**3)
u0_deg = np.degrees(orbits[:, 4] + orbits[:, 5]) % 360.0

def get_u_at_t(targets, t_days):
    return (u0_deg[targets] + np.degrees(n_rad_s[targets] * t_days * 86400.0)) % 360.0

l0 = [i for i in range(1051) if a_km[i] < 6000 and abs(inc_deg[i]) < 15]
l90 = [i for i in range(1051) if a_km[i] < 6000 and abs(inc_deg[i]-90) < 15]
l180 = [i for i in range(1051) if a_km[i] < 6000 and abs(inc_deg[i]-180) < 15]

h_180_90 = [i for i in range(1051) if a_km[i] >= 6000 and inc_deg[i] >= 89.0]
h_90_0 = [i for i in range(1051) if a_km[i] >= 6000 and inc_deg[i] < 89.0]

def build_tour(band_di=0.4, t_h1_end=450.0, t_h2_end=850.0):
    l180_sorted = sorted(l180, key=lambda i: get_u_at_t([i], 5.0)[0])
    
    def sort_high(targets, t_start, t_end, descending=True):
        sorted_t = sorted(targets, key=lambda i: -inc_deg[i] if descending else inc_deg[i])
        bands = []
        cur_b = [sorted_t[0]]
        ref_i = inc_deg[sorted_t[0]]
        for t in sorted_t[1:]:
            if abs(inc_deg[t] - ref_i) <= band_di:
                cur_b.append(t)
            else:
                bands.append(cur_b)
                cur_b = [t]
                ref_i = inc_deg[t]
        if cur_b: bands.append(cur_b)
        
        tour = []
        cur_u = 0.0
        n_b = len(bands)
        for b_idx, b in enumerate(bands):
            t_b = t_start + (b_idx / max(1, n_b - 1)) * (t_end - t_start)
            b_sorted = sorted(b, key=lambda i: (get_u_at_t([i], t_b)[0] - cur_u) % 360.0)
            if tour:
                if abs(inc_deg[b_sorted[0]] - inc_deg[tour[-1]]) > 2.0:
                    b_sorted = sorted(b, key=lambda i: abs(inc_deg[i] - inc_deg[tour[-1]]))
            tour.extend(b_sorted)
            cur_u = get_u_at_t([tour[-1]], t_b)[0]
        return tour
        
    h1 = sort_high(h_180_90, 15.0, t_h1_end, descending=True)
    h2 = sort_high(h_90_0, t_h1_end + 60.0, t_h2_end, descending=True)
    l90_s = sorted(l90, key=lambda i: get_u_at_t([i], t_h1_end + 30.0)[0])
    l0_s = sorted(l0, key=lambda i: get_u_at_t([i], t_h2_end + 20.0)[0])
    return l180_sorted + h1 + l90_s + h2 + l0_s

best_hard = 936.0040
best_sol = None

for band_di in [0.35, 0.45, 0.55]:
    seq = build_tour(band_di=band_di, t_h1_end=400.0, t_h2_end=750.0)
    max_di = max(abs(inc_deg[seq[k+1]] - inc_deg[seq[k]]) for k in range(len(seq)-1) if abs(a_km[seq[k]] - a_km[seq[k+1]]) <= 5000)
    if max_di > 3.0:
        continue
    print(f"\nEvaluating Hard band_di={band_di:.2f} (max_di={max_di:.2f} deg)...", flush=True)
    t0 = time.time()
    try:
        res = opt.optimize_sequence(seq, max_exceptions=5)
        f = res['finish_day']
        print(f"band_di={band_di:.2f} -> Finish: {f:.4f} days in {time.time()-t0:.2f}s (saved {best_hard - f:.4f}d)", flush=True)
        if f < best_hard:
            best_hard = f
            best_sol = res
            summary = {
                "instance": "hard",
                "targets": len(seq),
                "finish_day": f,
                "exceptions_used": res['exceptions_used'],
                "decision_vector": res['chromosome'],
                "sequence": res['sequence'],
                "departures": res['departures'],
                "tofs": res['tofs'],
                "dvs": res['dvs']
            }
            (project_root / "results" / "hard_best.json").write_text(json.dumps(summary, indent=2))
            print(f"  -> NEW CHAMPION SAVED: {best_hard:.4f} days!", flush=True)
    except Exception as e:
        print(f"band_di={band_di:.2f} error: {e}", flush=True)

print(f"\nFinal Best Hard: {best_hard:.4f} days!")
