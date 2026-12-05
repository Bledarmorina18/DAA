import json
from pathlib import Path

project_root = Path(r"C:\Users\Bledar\Projects\keplerian-tomato-tsp")

easy_5exc = json.load(open(project_root / "results" / "easy_5exc_bottleneck_relieved.json"))
n = 49
deps = easy_5exc[:n-1]
tofs = easy_5exc[n-1:2*(n-1)]
seq = [int(x) for x in easy_5exc[2*(n-1):]]

summary = {
    "instance": "easy",
    "targets": n,
    "finish_day": deps[-1] + tofs[-1],
    "exceptions_used": 5,
    "decision_vector": easy_5exc,
    "sequence": seq,
    "departures": deps,
    "tofs": tofs,
    "dvs": []
}

out_f = project_root / "results" / "easy_best.json"
if not out_f.exists():
    out_f.write_text(json.dumps(summary, indent=2))
    print(f"Saved {out_f} with finish={summary['finish_day']:.4f} days")
else:
    print(f"{out_f} already exists.")
