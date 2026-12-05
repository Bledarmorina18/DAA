import sys
import json
import numpy as np
from pathlib import Path

inst = sys.argv[1] if len(sys.argv) > 1 else "medium"
path = Path(f"results/{inst}_best.json")
if not path.exists():
    print(f"File {path} does not exist!")
    sys.exit(1)

data = json.load(open(path))
seq = data['sequence']
deps = data.get('departures', [])
tofs = data.get('tofs', [])
dvs = data.get('dvs', [])

print("="*65)
print(f"CHAMPION SUMMARY: {inst.upper()}")
print(f"  Finish:          {data['finish_day']:.4f} days")
print(f"  Exceptions:      {data['exceptions_used']}/5")
print(f"  Targets:         {len(seq)} (legs: {len(deps)})")

if deps and tofs:
    tot_wait = sum(deps[k] - (deps[k-1]+tofs[k-1]) for k in range(1, len(deps))) + deps[0]
    tot_tof = sum(tofs)
    print(f"  Total Wait:      {tot_wait:.3f} days ({tot_wait*24:.1f} hours) -> {tot_wait/data['finish_day']*100:.1f}%")
    print(f"  Total TOF:       {tot_tof:.3f} days -> {tot_tof/data['finish_day']*100:.1f}%")
    print(f"  Mean leg time:   {data['finish_day']/len(deps)*24:.2f} hours/leg")

if dvs:
    norm_dvs = [d for d in dvs if d <= 100.0]
    exc_dvs = [d for d in dvs if d > 100.0]
    print(f"  Max Normal dV:   {max(norm_dvs):.2f} m/s (mean: {np.mean(norm_dvs):.2f} m/s)")
    if exc_dvs:
        print(f"  Max Exc dV:      {max(exc_dvs):.2f} m/s (mean: {np.mean(exc_dvs):.2f} m/s)")
print("="*65)
