import json, math, tempfile
from pathlib import Path
from src.official_utils import TomatoProblem

def load_prob(f):
    lines = open(f).readlines()
    with tempfile.NamedTemporaryFile('w', suffix='.kttsp', delete=False) as tf:
        p = Path(tf.name)
        for l in lines:
            tf.write('p kttsp 0.0 0.001 2000.0 100.0\n' if l.startswith('p ') else l)
    pr = TomatoProblem(str(p), max_revs=20)
    p.unlink()
    return pr

for name, pf in [('easy', 'problems/easy.kttsp'), ('medium', 'problems/medium.kttsp'), ('hard', 'problems/hard.kttsp')]:
    d = json.load(open(f'results/{name}_best.json'))
    pr = load_prob(pf)
    a_km = pr.tomato_orbital_parameters[:, 0] / 1e3
    inc = pr.tomato_orbital_parameters[:, 2] * 180.0 / math.pi
    seq, deps, tofs, dvs = d['sequence'], d['departures'], d['tofs'], d['dvs']
    print(f"=== {name.upper()} ({d['finish_day']:.4f}d, exc={d['exceptions_used']}) ===")
    t = 0.0
    legs = []
    for k in range(len(seq) - 1):
        arr = deps[k] + tofs[k]
        wait = deps[k] - t
        legs.append((arr - t, wait, tofs[k], k, seq[k], seq[k+1], a_km[seq[k]], a_km[seq[k+1]], inc[seq[k]], inc[seq[k+1]], dvs[k]))
        t = arr
    print(f"Total wait={sum(x[1] for x in legs):.2f}d, Total tof={sum(x[2] for x in legs):.2f}d")
    for x in sorted(legs, reverse=True)[:15]:
        print(f"  Leg {x[3]:3d}: {x[4]:4d}({x[6]:5.0f},{x[8]:5.1f})->{x[5]:4d}({x[7]:5.0f},{x[9]:5.1f}) dt={x[0]:5.2f}d (w={x[1]:4.2f}, tof={x[2]:4.2f}) dv={x[10]:5.1f}")
