import json, math, tempfile
from pathlib import Path
from src.official_utils import TomatoProblem

for name, pf in [('medium', 'problems/medium.kttsp'), ('hard', 'problems/hard.kttsp')]:
    lines = open(pf).readlines()
    with tempfile.NamedTemporaryFile('w', suffix='.kttsp', delete=False) as tf:
        p = Path(tf.name)
        for l in lines: tf.write('p kttsp 0.0 0.001 2000.0 100.0\n' if l.startswith('p ') else l)
    pr = TomatoProblem(str(p), max_revs=20); p.unlink()
    a = pr.tomato_orbital_parameters[:, 0] / 1e3
    inc = pr.tomato_orbital_parameters[:, 2] * 180.0 / math.pi
    d = json.load(open(f'results/{name}_best.json'))
    seq, deps, tofs, dvs = d['sequence'], d['departures'], d['tofs'], d['dvs']
    fin = d['finish_day']
    exc = d['exceptions_used']
    print(f"=== {name.upper()} ({fin:.4f}d, exc={exc}) ===")
    t = 0.0
    for k in range(len(seq) - 1):
        arr = deps[k] + tofs[k]
        u, v = seq[k], seq[k+1]
        if dvs[k] > 100.01 or abs(a[u] - a[v]) > 5000:
            print(f"  CROSS leg {k:4d}: {u:4d}({a[u]:5.0f},{inc[u]:5.1f})->{v:4d}({a[v]:5.0f},{inc[v]:5.1f}) t={t:6.2f}->{arr:6.2f} dv={dvs[k]:5.1f}")
        t = arr
    # Also find top 12 worst non-crossing legs!
    legs = []
    t = 0.0
    for k in range(len(seq) - 1):
        arr = deps[k] + tofs[k]
        if dvs[k] <= 100.01:
            legs.append((arr - t, k, seq[k], seq[k+1], a[seq[k]], inc[seq[k]], inc[seq[k+1]], deps[k] - t))
        t = arr
    legs.sort(reverse=True)
    print("  Top 12 slowest std legs:")
    for dt, k, u, v, au, iu, iv, w in legs[:12]:
        print(f"    leg {k:4d}: {u:4d}({au:5.0f},{iu:5.1f})->{v:4d}({iv:5.1f}) dt={dt:5.2f}d (w={w:4.2f})")
