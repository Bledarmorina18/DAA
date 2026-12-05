import json
import math
import sys
from pathlib import Path
import numpy as np

project_root = Path(r"C:\Users\Bledar\Projects\keplerian-tomato-tsp")

def analyze_solution(name, file_path, problem_path, n_targets):
    print("=" * 80)
    print(f"DIAGNOSTIC REPORT: {name.upper()} ({file_path.name})")
    print("=" * 80)
    
    # Load orbits
    lines = open(problem_path).readlines()
    data = [list(map(float, l.split())) for l in lines if l.strip() and not l.startswith(('c', 'p'))]
    orbits = np.array(data)
    a_km = orbits[:, 0] / 1e3
    
    # Load solution
    raw = json.load(open(file_path))
    if isinstance(raw, dict):
        if "decision_vector" in raw:
            vec = raw["decision_vector"]
        else:
            deps = raw["departures"]
            tofs = raw["tofs"]
            seq = raw["sequence"]
            vec = list(deps) + list(tofs) + list(seq)
    else:
        vec = raw
        
    n = n_targets
    deps = np.array(vec[:n-1], dtype=float)
    tofs = np.array(vec[n-1:2*(n-1)], dtype=float)
    seq = [int(x) for x in vec[2*(n-1):]]
    
    # Calculate wait times
    waits = np.zeros(n-1)
    waits[0] = deps[0] - 0.0 # start at t0 = 0.0
    for k in range(1, n-1):
        waits[k] = deps[k] - (deps[k-1] + tofs[k-1])
        
    total_wait = float(np.sum(waits))
    total_tof = float(np.sum(tofs))
    total_mission = float(deps[-1] + tofs[-1])
    
    print(f"Mission Finish Time:     {total_mission:10.4f} days")
    print(f"Total Wait Time:          {total_wait:10.4f} days ({total_wait/total_mission*100:5.1f}% of mission)")
    print(f"Total Time-of-Flight:     {total_tof:10.4f} days ({total_tof/total_mission*100:5.1f}% of mission)")
    print(f"Average Wait per Leg:     {np.mean(waits):10.4f} days ({np.mean(waits)*24:5.2f} hours)")
    print(f"Average TOF per Leg:      {np.mean(tofs):10.4f} days ({np.mean(tofs)*24:5.2f} hours)")
    print(f"Median Wait per Leg:      {np.median(waits):10.4f} days ({np.median(waits)*24:5.2f} hours)")
    print(f"Median TOF per Leg:       {np.median(tofs):10.4f} days ({np.median(tofs)*24:5.2f} hours)")
    
    # Analyze Low vs High shell statistics
    # Low shell: a < 8000 km, Period T ~ 5.71h = 0.238d
    # High shell: a > 8000 km, Period T ~ 45.8h = 1.908d
    T_low_days = 5.711 / 24.0
    T_high_days = 45.802 / 24.0
    
    low_legs = []
    high_legs = []
    crossing_legs = []
    
    for k in range(n-1):
        u, v = seq[k], seq[k+1]
        is_cross = abs(a_km[u] - a_km[v]) > 5000.0
        leg_time = waits[k] + tofs[k]
        if is_cross:
            crossing_legs.append((k, u, v, waits[k], tofs[k], leg_time))
        elif a_km[u] < 8000.0:
            low_legs.append((k, u, v, waits[k], tofs[k], leg_time))
        else:
            high_legs.append((k, u, v, waits[k], tofs[k], leg_time))
            
    print("\nSHELL DECOMPOSITION:")
    print(f"  Crossing Legs: {len(crossing_legs):4d} legs | Total time: {sum(x[5] for x in crossing_legs):8.3f}d")
    
    if low_legs:
        low_total_time = sum(x[5] for x in low_legs)
        low_revs_elapsed = low_total_time / T_low_days
        targets_per_rev_low = len(low_legs) / max(1e-5, low_revs_elapsed)
        print(f"  Low Shell:     {len(low_legs):4d} legs | Total time: {low_total_time:8.3f}d | Revs: {low_revs_elapsed:6.1f} | Targets/Rev: {targets_per_rev_low:5.2f}")
        print(f"                 Mean wait: {np.mean([x[3] for x in low_legs])*24:5.2f}h, Mean TOF: {np.mean([x[4] for x in low_legs])*24:5.2f}h")
        
    if high_legs:
        high_total_time = sum(x[5] for x in high_legs)
        high_revs_elapsed = high_total_time / T_high_days
        targets_per_rev_high = len(high_legs) / max(1e-5, high_revs_elapsed)
        print(f"  High Shell:    {len(high_legs):4d} legs | Total time: {high_total_time:8.3f}d | Revs: {high_revs_elapsed:6.1f} | Targets/Rev: {targets_per_rev_high:5.2f}")
        print(f"                 Mean wait: {np.mean([x[3] for x in high_legs])*24:5.2f}h, Mean TOF: {np.mean([x[4] for x in high_legs])*24:5.2f}h")
        
    # Find Top 5 Bottleneck Legs
    all_legs_sorted = sorted([(k, seq[k], seq[k+1], waits[k], tofs[k], waits[k]+tofs[k]) for k in range(n-1)], key=lambda x: -x[5])
    print("\nTOP 5 LARGEST TIME BOTTLENECKS (wait + TOF):")
    for rank, (k, u, v, w, t, tot) in enumerate(all_legs_sorted[:5], 1):
        u_shell = "Low" if a_km[u] < 8000 else "High"
        v_shell = "Low" if a_km[v] < 8000 else "High"
        print(f"  #{rank}: Leg {k:3d} ({u:4d} [{u_shell}] -> {v:4d} [{v_shell}]): Total = {tot:6.3f}d ({tot*24:6.1f}h) | Wait = {w:6.3f}d ({w*24:5.1f}h), TOF = {t:6.3f}d ({t*24:5.1f}h)")

analyze_solution("Easy", project_root / "results" / "easy_reverse_4exc_optimized.json", project_root / "problems" / "easy.kttsp", 49)
analyze_solution("Medium", project_root / "results" / "medium_best.json", project_root / "problems" / "medium.kttsp", 181)
analyze_solution("Hard", project_root / "results" / "hard_best.json", project_root / "problems" / "hard.kttsp", 1051)
