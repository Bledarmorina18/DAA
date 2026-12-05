import json
import numpy as np

data = json.load(open('results/medium_forward_wave.json'))
seq = data['sequence']
deps = data['departures']
tofs = data['tofs']
dvs = data['dvs']

print(f"Medium Finish: {data['finish_day']:.4f} days, Exc: {data['exceptions_used']}/5")

legs = []
for k in range(len(deps)):
    u, v = seq[k], seq[k+1]
    wait_d = deps[k] - (deps[k-1]+tofs[k-1]) if k > 0 else deps[0]
    total_leg_d = wait_d + tofs[k]
    legs.append((total_leg_d, wait_d, tofs[k], dvs[k], k, u, v))

legs.sort(key=lambda x: x[0], reverse=True)

print("\nTop 15 Largest Legs in Medium Champion:")
print("Rank | Leg | From -> To | Total Time | Wait (h) | TOF (d) | dV (m/s) | Exc?")
print("-" * 75)
for rank, (tot_d, wait_d, tof_d, dv, k, u, v) in enumerate(legs[:15], 1):
    is_exc = dv > 100.0
    print(f"{rank:4d} | {k:3d} | {u:3d} -> {v:3d}  | {tot_d:6.3f} d  | {wait_d*24:6.1f}h  | {tof_d:6.3f}d | {dv:6.2f}   | {'EXC' if is_exc else 'NORM'}")
