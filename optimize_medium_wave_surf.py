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

# Forward wave sort
l180_sorted = sorted(l180, key=lambda i: u0_deg[i])
l90_sorted = sorted(l90, key=lambda i: u0_deg[i])
l0_sorted = sorted(l0, key=lambda i: u0_deg[i])

def wave_sort_high(targets, descending=True, band_deg=3.5):
    t_inc = sorted(targets, key=lambda i: -inc_deg[i] if descending else inc_deg[i])
    bands = []
    band = [t_inc[0]]
    ref_inc = inc_deg[t_inc[0]]
    for t in t_inc[1:]:
        if abs(inc_deg[t] - ref_inc) <= band_deg:
            band.append(t)
        else:
            bands.append(band)
            band = [t]
            ref_inc = inc_deg[t]
    if band: bands.append(band)
    
    result = []
    cur_u = 0.0
    for b in bands:
        b_sorted = sorted(b, key=lambda i: (u0_deg[i] - cur_u) % 360.0)
        result.extend(b_sorted)
        cur_u = u0_deg[b_sorted[-1]]
    return result

h1_wave = wave_sort_high(h_180_90, descending=True, band_deg=3.5)
h2_wave = wave_sort_high(h_90_0, descending=True, band_deg=3.5)

candidate_seq = l180_sorted + h1_wave + l90_sorted + h2_wave + l0_sorted

# Check maximum delta_inc on all intra-shell legs
max_di = 0.0
for k in range(len(candidate_seq)-1):
    u, v = candidate_seq[k], candidate_seq[k+1]
    if abs(a_km[u] - a_km[v]) > 5000: continue
    di = abs(inc_deg[v] - inc_deg[u])
    if di > max_di: max_di = di
print(f"Candidate Sequence: Max intra-shell delta_inc = {max_di:.2f} deg")

opt = TimingOptimizer(prob, max_revs=20)
print("Starting TimingOptimizer on Wave Surfing Candidate for Medium...")
t0 = time.time()
try:
    res = opt.optimize_sequence(candidate_seq, max_exceptions=5)
    t_el = time.time() - t0
    print(f"\n==========================================")
    print(f"MEDIUM WAVE SURF RESULT:")
    print(f"  Finish day:      {res['finish_day']:.4f} days")
    print(f"  Previous Best:   328.0045 days")
    print(f"  Improvement:     {328.0045 - res['finish_day']:.4f} days")
    print(f"  Exceptions used: {res['exceptions_used']}/5")
    print(f"  Elapsed time:    {t_el:.2f} s")
    print(f"==========================================")
    
    # Save result if better
    if res['finish_day'] < 328.0045:
        out_f = project_root / "results" / "medium_wave_best.json"
        out_f.write_text(json.dumps(res["chromosome"]))
        print(f"Saved new best medium solution to {out_f}!")
except Exception as e:
    print(f"Optimization error: {e}")
