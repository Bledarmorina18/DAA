import json
import numpy as np
import tempfile
from pathlib import Path
from src.official_utils import TomatoProblem

easy_path = Path("problems/easy.kttsp")
header_lines = open(easy_path).readlines()
with tempfile.NamedTemporaryFile("w", suffix=".kttsp", delete=False) as f:
    temp_path = Path(f.name)
    for l in header_lines:
        if l.strip().startswith("p "):
            f.write("p kttsp 0.0 0.001 200.0 100.0\n")
        else:
            f.write(l)
prob = TomatoProblem(str(temp_path), max_revs=20)
temp_path.unlink()

data = json.load(open('results/easy_best.json'))
seq = data['sequence']
deps = data['departures']
tofs = data['tofs']

print(f"Easy Finish: {data['finish_day']:.4f} days")
print(f"{'Leg':3s} | {'From->To':8s} | {'Dep (d)':7s} | {'Wait(h)':7s} | {'TOF(d)':6s} | {'Arr (d)':7s} | {'dV(m/s)':7s} | {'Type':4s}")
print('-'*65)
tot_wait = 0.0
tot_tof = 0.0
exc_count = 0
for k in range(len(deps)):
    u, v = seq[k], seq[k+1]
    wait_d = deps[k] - (deps[k-1]+tofs[k-1]) if k > 0 else deps[0]
    wait_h = wait_d * 24.0
    tot_wait += wait_d
    tot_tof += tofs[k]
    dv = float(prob.compute_transfer(u, v, deps[k], tofs[k]))
    is_exc = dv > 100.0
    if is_exc:
        exc_count += 1
    print(f"{k:3d} | {u:2d} -> {v:2d}  | {deps[k]:7.2f} | {wait_h:6.1f}h | {tofs[k]:6.3f} | {deps[k]+tofs[k]:7.2f} | {dv:6.2f}  | {'EXC' if is_exc else 'NORM'}")

print('-'*65)
print(f"Total Wait: {tot_wait:.3f} days ({tot_wait*24:.1f} hours)")
print(f"Total TOF:  {tot_tof:.3f} days")
print(f"Total Time: {tot_wait+tot_tof:.3f} days, Exceptions: {exc_count}/5")
