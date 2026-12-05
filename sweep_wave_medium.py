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

orbits = np.array([list(map(float, l.split())) for l in open(medium_path) if l.strip() and not l.startswith(('c', 'p'))])
a_km = orbits[:, 0] / 1e3
inc_deg = np.degrees(orbits[:, 2])
u0_deg = np.degrees(orbits[:, 4] + orbits[:, 5]) % 360.0

l0 = [i for i in range(181) if a_km[i] < 6000 and abs(inc_deg[i]) < 15]
l90 = [i for i in range(181) if a_km[i] < 6000 and abs(inc_deg[i]-90) < 15]
l180 = [i for i in range(181) if a_km[i] < 6000 and abs(inc_deg[i]-180) < 15]
high = [i for i in range(181) if a_km[i] >= 6000]

h_180_90 = [i for i in high if inc_deg[i] >= 89.0]
h_90_0 = [i for i in high if inc_deg[i] < 89.0]

def build_forward_waves(targets, descending=True, max_band_di=2.5):
    sorted_targets = sorted(targets, key=lambda i: -inc_deg[i] if descending else inc_deg[i])
    bands = []
    current_band = [sorted_targets[0]]
    ref_inc = inc_deg[sorted_targets[0]]
    
    for t in sorted_targets[1:]:
        if abs(inc_deg[t] - ref_inc) <= max_band_di:
            current_band.append(t)
        else:
            bands.append(current_band)
            current_band = [t]
            ref_inc = inc_deg[t]
    if current_band:
        bands.append(current_band)
        
    tour = []
    current_u = 0.0
    
    for band in bands:
        band_sorted = sorted(band, key=lambda i: (u0_deg[i] - current_u) % 360.0)
        if tour:
            trans_di = abs(inc_deg[band_sorted[0]] - inc_deg[tour[-1]])
            if trans_di > 3.5:
                band_sorted = sorted(band, key=lambda i: abs(inc_deg[i] - inc_deg[tour[-1]]))
        tour.extend(band_sorted)
        current_u = u0_deg[tour[-1]]
    return tour

best_finish = 285.7411
best_seq = None

for band_w in [1.5, 1.8, 2.0, 2.2, 2.8, 3.0, 3.2]:
    for low_start_offset in [0, 5, 10]:
        h1 = build_forward_waves(h_180_90, descending=True, max_band_di=band_w)
        h2 = build_forward_waves(h_90_0, descending=True, max_band_di=band_w)
        
        l180_s = sorted(l180, key=lambda i: u0_deg[i])
        l180_s = l180_s[low_start_offset:] + l180_s[:low_start_offset]
        
        l90_s = sorted(l90, key=lambda i: u0_deg[i])
        l0_s = sorted(l0, key=lambda i: u0_deg[i])
        
        seq = l180_s + h1 + l90_s + h2 + l0_s
        
        # Check max delta_inc
        max_di = max(abs(inc_deg[seq[k+1]] - inc_deg[seq[k]]) for k in range(len(seq)-1) if abs(a_km[seq[k]] - a_km[seq[k+1]]) <= 5000)
        if max_di > 4.5:
            continue
            
        try:
            res = opt.optimize_sequence(seq, max_exceptions=5)
            f = res['finish_day']
            print(f"band_w={band_w:.1f}, offset={low_start_offset:2d}: finish = {f:.4f} days (max_di={max_di:.2f} deg, exc={res['exceptions_used']}/5)")
            if f < best_finish:
                diff = best_finish - f
                best_finish = f
                best_seq = res
                print(f"  -> NEW BEST: {best_finish:.4f} days (saved {diff:.4f} days)!")
                
                # Update champion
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
                (project_root / "results" / "medium_best.json").write_text(json.dumps(summary, indent=2))
        except Exception as e:
            pass

print(f"\nFinal Best on Medium: {best_finish:.4f} days!")
