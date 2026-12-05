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
params = pr.tomato_orbital_parameters
a_km = params[:, 0] / 1e3
inc = np.degrees(params[:, 2])

# Test: For node 30 (78.32°) -> node 19 (72.34°), check across a 100-day window!
# AND let's check theoretical minimum TOF for di=6.0 deg by varying t in [0, 120]
pairs = [(30, 19), (24, 6), (2, 25), (22, 13), (37, 9), (8, 39)]
for u, v in pairs:
    tu, tv = pr.tomatoes[u], pr.tomatoes[v]
    best_tof = 1e9
    best_info = None
    # Sample every 5 days for epoch, fine step inside 2d window
    for t0 in [0.0, 20.0, 40.0, 60.0, 80.0, 100.0]:
        for wait in np.arange(0.0, 1.92, 0.08):
            dep = t0 + wait
            ri, vi = tu.eph(dep)
            for tof in np.arange(0.1, 4.5, 0.04):
                if tof >= best_tof:
                    break
                rj, vj = tv.eph(dep + tof)
                dv = opt.fast_eval_transfer(ri, vi, rj, vj, tof)
                if dv <= 100.0:
                    best_tof = tof
                    best_info = (t0, wait, tof, dv)
                    break
    print(f"{u:2d} ({inc[u]:5.1f}°, a={a_km[u]:.1f}) -> {v:2d} ({inc[v]:5.1f}°, a={a_km[v]:.1f}): best_tof over [0,100]d = {best_tof:.2f}d at {best_info}")

# Also check: CAN we skip rungs or go in a different order in Easy?
# Compute ideal_dv between ALL high shell nodes in Easy!
high = sorted([i for i in range(49) if a_km[i] >= 6000], key=lambda i: inc[i])
print("\nChecking if ANY non-adjacent ladder jump (skipping a rung, di >= 10) has dv <= 100 m/s:")
v_c = math.sqrt(pr.mu_moon / 15000e3)
for i in high:
    for j in high:
        if i < j:
            di = abs(inc[j] - inc[i])
            if 7.0 < di < 15.0:
                dv_min_plane = 2 * v_c * math.sin(math.radians(di / 2))
                if dv_min_plane <= 105.0:
                    print(f"  {i} ({inc[i]:.2f}°) <-> {j} ({inc[j]:.2f}°): di={di:.2f}°, min_plane_dv={dv_min_plane:.2f} m/s")
