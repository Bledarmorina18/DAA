import numpy as np, math, tempfile
from pathlib import Path
from src.official_utils import TomatoProblem
from src.timing_optimizer import TimingOptimizer

def load_prob(f, min_tof, max_t):
    lines = open(f).readlines()
    with tempfile.NamedTemporaryFile('w', suffix='.kttsp', delete=False) as tf:
        p = Path(tf.name)
        for l in lines:
            tf.write(f'p kttsp 0.0 {min_tof} {max_t} 100.0\n' if l.startswith('p ') else l)
    pr = TomatoProblem(str(p), max_revs=20)
    p.unlink()
    return pr

pr = load_prob('problems/easy.kttsp', 0.001, 200.0)
opt = TimingOptimizer(pr, max_revs=20)

def get_u(tomato, t):
    r, v = tomato.eph(t)
    h = np.cross(r, v)
    hu = h / np.linalg.norm(h)
    nn = np.cross([0,0,1], hu)
    nu = nn / np.linalg.norm(nn) if np.linalg.norm(nn) > 1e-6 else np.array([1.0,0.0,0.0])
    pu = np.cross(hu, nu)
    return np.degrees(np.arctan2(np.dot(r, pu), np.dot(r, nu)) % (2*np.pi))

for u, v in [(30, 19), (19, 30), (24, 6), (6, 24), (2, 25), (25, 2), (22, 13), (13, 22)]:
    tu, tv = pr.tomatoes[u], pr.tomatoes[v]
    best_tof = 1e9
    best_pt = None
    # Check across 1 orbital period at t=40, with 0.004d wait step and 0.005d tof step up to 4.5d
    for wait in np.arange(0.0, 1.92, 0.008):
        dep = 40.0 + wait
        ri, vi = tu.eph(dep)
        for tof in np.arange(0.1, 4.5, 0.008):
            if tof >= best_tof:
                break
            rj, vj = tv.eph(dep + tof)
            dv = opt.fast_eval_transfer(ri, vi, rj, vj, tof)
            if dv <= 100.0:
                best_tof = tof
                best_pt = (round(wait,3), round(tof,3), round(dv,2), round(get_u(tu, dep),1), round(get_u(tv, dep+tof),1))
                break
    print(f"{u:2d} -> {v:2d} at t=40: best_tof={best_tof if best_pt else 999:.3f}d | {best_pt}", flush=True)
