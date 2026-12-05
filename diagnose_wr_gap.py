import json
import numpy as np
import tempfile
from pathlib import Path
from src.official_utils import TomatoProblem

def load_prob(f, min_tof, max_t):
    lines = open(f).readlines()
    with tempfile.NamedTemporaryFile('w', suffix='.kttsp', delete=False) as tf:
        p = Path(tf.name)
        for l in lines:
            tf.write(f'p kttsp 0.0 {min_tof} {max_t} 100.0\n' if l.startswith('p ') else l)
    pr = TomatoProblem(str(p), max_revs=20)
    p.unlink()
    return pr

for name, min_tof, max_t, wr in [
    ("easy", 0.001, 200.0, 101.21),
    ("medium", 0.01, 500.0, 146.40),
    ("hard", 6.944444444444445e-4, 3000.0, 337.65),
]:
    pr = load_prob(f"problems/{name}.kttsp", min_tof, max_t)
    data = json.load(open(f"results/{name}_best.json"))
    seq, deps, tofs = data['sequence'], data['departures'], data['tofs']
    params = pr.tomato_orbital_parameters
    a_km = params[:, 0] / 1e3
    inc = np.degrees(params[:, 2])

    low_wait, low_tof, low_n = 0.0, 0.0, 0
    high_c_wait, high_c_tof, high_c_n = 0.0, 0.0, 0 # |di| < 2.5
    ladder_wait, ladder_tof, ladder_n = 0.0, 0.0, 0 # |di| >= 2.5
    exc_wait, exc_tof, exc_n = 0.0, 0.0, 0

    for k in range(len(deps)):
        u, v = seq[k], seq[k+1]
        wait = deps[k] - (deps[k-1] + tofs[k-1]) if k > 0 else deps[k]
        tof = tofs[k]
        dv = pr.compute_transfer(u, v, deps[k], tof)
        is_low_u = a_km[u] < 6000
        is_low_v = a_km[v] < 6000
        di = abs(inc[v] - inc[u])
        if dv > 100.0:
            exc_wait += wait; exc_tof += tof; exc_n += 1
        elif is_low_u and is_low_v:
            low_wait += wait; low_tof += tof; low_n += 1
        elif di < 2.5:
            high_c_wait += wait; high_c_tof += tof; high_c_n += 1
        else:
            ladder_wait += wait; ladder_tof += tof; ladder_n += 1

    print(f"=== {name.upper()} (Finish={deps[-1]+tofs[-1]:.2f}d, WR={wr:.2f}d, Gap={deps[-1]+tofs[-1]-wr:.2f}d) ===")
    print(f"  Low Cluster ({low_n:3d} legs):      wait={low_wait:6.2f}d, tof={low_tof:6.2f}d, tot={low_wait+low_tof:6.2f}d ({(low_wait+low_tof)/max(1,low_n):.3f} d/leg)")
    print(f"  High Cluster ({high_c_n:3d} legs):     wait={high_c_wait:6.2f}d, tof={high_c_tof:6.2f}d, tot={high_c_wait+high_c_tof:6.2f}d ({(high_c_wait+high_c_tof)/max(1,high_c_n):.3f} d/leg)")
    print(f"  High Ladder ({ladder_n:3d} legs):      wait={ladder_wait:6.2f}d, tof={ladder_tof:6.2f}d, tot={ladder_wait+ladder_tof:6.2f}d ({(ladder_wait+ladder_tof)/max(1,ladder_n):.3f} d/leg)")
    print(f"  Exceptions ({exc_n:3d} legs):       wait={exc_wait:6.2f}d, tof={exc_tof:6.2f}d, tot={exc_wait+exc_tof:6.2f}d")
