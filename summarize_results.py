import json
import numpy as np
from pathlib import Path

project_root = Path(r"C:\Users\Bledar\Projects\keplerian-tomato-tsp")

def inspect_solution(name, file_path, prob_name):
    if not file_path.exists():
        print(f"File not found: {file_path}")
        return
    data = json.load(open(file_path))
    if isinstance(data, dict):
        finish = data["finish_day"]
        exc = data["exceptions_used"]
        seq = data["sequence"]
        dvs = data["dvs"]
        deps = data["departures"]
        tofs = data["tofs"]
    else:
        # Chromosome list
        n = 49 if "easy" in prob_name else (181 if "medium" in prob_name else 1051)
        deps = data[:n-1]
        tofs = data[n-1:2*(n-1)]
        seq = [int(x) for x in data[2*(n-1):]]
        finish = deps[-1] + tofs[-1]
        exc = "N/A"
        
    waits = [deps[0]] + [deps[k] - (deps[k-1] + tofs[k-1]) for k in range(1, len(deps))]
    total_wait = sum(waits)
    total_tof = sum(tofs)
    
    print(f"==================================================")
    print(f"INSTANCE: {name.upper()} ({prob_name})")
    print(f"  File:            {file_path.name}")
    print(f"  Finish Day:      {finish:.4f} days")
    print(f"  Total Wait:      {total_wait:.4f} days ({total_wait/finish*100:.1f}%)")
    print(f"  Total TOF:       {total_tof:.4f} days ({total_tof/finish*100:.1f}%)")
    print(f"  Mean TOF/leg:    {total_tof/len(tofs):.4f} days ({total_tof/len(tofs)*24:.1f} hours)")
    print(f"  Exceptions:      {exc}/5")
    print(f"  Total Targets:   {len(seq)} (unique: {len(set(seq))})")
    print(f"==================================================")

inspect_solution("Easy", project_root / "results" / "easy_best.json", "easy.kttsp")
inspect_solution("Medium", project_root / "results" / "medium_best.json", "medium.kttsp")
inspect_solution("Hard", project_root / "results" / "hard_best.json", "hard.kttsp")
