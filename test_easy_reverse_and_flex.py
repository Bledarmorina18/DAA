import json, math, sys, time, itertools, tempfile
from pathlib import Path
import numpy as np

project_root = Path(r"C:\Users\Bledar\Projects\keplerian-tomato-tsp")
sys.path.insert(0, str(project_root))

from src.official_utils import TomatoProblem
from src.fast_lambert import FastLambertSolver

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
opt = FastLambertSolver(pr, max_revs=20)
orbits = pr.tomato_orbital_parameters
a_km = orbits[:, 0] / 1e3
inc_deg = np.degrees(orbits[:, 2])

# First, print exact time-dependent UP and DN for Easy ladder at actual times [0..100]
low = [i for i in range(49) if a_km[i] < 6000]
high = [i for i in range(49) if a_km[i] >= 6000]

l0 = [i for i in low if abs(inc_deg[i]) < 5]
l90 = [i for i in low if abs(inc_deg[i] - 90) < 5]
l180 = [i for i in low if abs(inc_deg[i] - 180) < 5]

h0 = [i for i in high if inc_deg[i] < 3.0] # 33, 14, 42, 3
lad_up1 = sorted([i for i in high if 3.0 <= inc_deg[i] < 88.0], key=lambda i: inc_deg[i]) # 7..29 (14 nodes)
h90 = [i for i in high if 88.0 <= inc_deg[i] < 93.0] # 15, 45, 28, 1
lad_up2 = sorted([i for i in high if 93.0 <= inc_deg[i] < 177.0], key=lambda i: inc_deg[i]) # 48..2 (14 nodes)
h180 = [i for i in high if inc_deg[i] >= 177.0] # 41, 10, 46, 12

print(f"L0={l0}, H0={h0}, lad1={len(lad_up1)}, H90={h90}, L90={l90}, lad2={len(lad_up2)}, H180={h180}, L180={l180}")

# Notice: in Easy, H180 has node 41 (178.29°), 10 (180.0°), 46 (180.94°), 12 (181.47°)!
# And L180 has 23 (179.13°), 18 (180.66°), 34 (181.69°)!
# Can we enter H0 from L0, visit H0, climb lad_up1, enter H90, cross to L90, cross back to H90, climb lad_up2, enter H180, cross to L180?
# Wait: what if we split H90 around L90?! (Visit k nodes of H90 -> L90 -> remaining 4-k nodes of H90)

# Let's run a beam search over (Low/High cluster permutations) in REVERSE (0 -> 90 -> 180) and FORWARD (180 -> 90 -> 0)!
def eval_best_seq(seq, crossings_set, extra_exc=None):
    cur_t = 0.0
    deps, tofs, dvs = [], [], []
    for k in range(len(seq)-1):
        is_exc = (k in crossings_set) or (k == extra_exc)
        res = opt.optimize_leg(seq[k], seq[k+1], cur_t, is_exception=is_exc)
        if res is None:
            return None
        arr, dep, tof, dv = res
        deps.append(dep); tofs.append(tof); dvs.append(dv)
        cur_t = arr
    return cur_t, deps, tofs, dvs

# Quick test of Reverse with default cluster order:
# First optimize L0 (all 6 perms)
best_l0 = None
for p in itertools.permutations(l0):
    res = eval_best_seq(list(p), set())
    if res and (best_l0 is None or res[0] < best_l0[0]):
        best_l0 = (res[0], list(p), res[1], res[2], res[3])
print(f"Best L0: {best_l0[0]:.3f}d, seq={best_l0[1]}")

# Cross L0[-1] to any node in H0, then visit rest of H0 (or go straight to lad_up1?)
# Wait: test all 24 perms of H0 starting from t=best_l0[0]
best_h0 = None
t_l0 = best_l0[0]
for p in itertools.permutations(h0):
    s = [best_l0[1][-1]] + list(p) + [lad_up1[0]]
    cur_t = t_l0
    ok = True
    for k in range(len(s)-1):
        res = opt.optimize_leg(s[k], s[k+1], cur_t, is_exception=(k==0))
        if res is None: ok = False; break
        cur_t = res[0]
    if ok and (best_h0 is None or cur_t < best_h0[0]):
        best_h0 = (cur_t, list(p))
print(f"After L0 + H0 -> lad_up1[0]: {best_h0[0]:.3f}d, H0_perm={best_h0[1]}")

# Now climb lad_up1:
cur_t = best_h0[0]
for k in range(len(lad_up1)-1):
    res = opt.optimize_leg(lad_up1[k], lad_up1[k+1], cur_t, is_exception=False)
    cur_t = res[0]
    print(f"  lad_up1 {lad_up1[k]:2d}->{lad_up1[k+1]:2d}: tof={res[2]:.2f}d (wait={res[1]-(cur_t-res[2]-res[1]+res[1]):.2f} -> arr={cur_t:.2f}d)")
print(f"After lad_up1: {cur_t:.2f}d")

# Then H90 -> L90 -> H90 (try all splits or full H90 -> L90)
best_mid = None
for p90 in itertools.permutations(h90):
    for split in range(1, 5):
        # First `split` nodes of p90, then all 6 perms of l90, then remaining 4-split nodes of p90 (or if split==4, L90 -> lad_up2[0]!)
        for pl90 in itertools.permutations(l90):
            s = [lad_up1[-1]] + list(p90[:split]) + list(pl90) + list(p90[split:]) + [lad_up2[0]]
            # exceptions at crossing to L90 (index split) and from L90 (index split + 3)
            exc_idx1 = split
            exc_idx2 = split + 3
            ct = cur_t
            ok = True
            for k in range(len(s)-1):
                # Note: if split==4, p90[4:] is empty, so L90[-1] -> lad_up2[0] is exc_idx2!
                res = opt.optimize_leg(s[k], s[k+1], ct, is_exception=(k in (exc_idx1, exc_idx2)))
                if res is None: ok = False; break
                ct = res[0]
                if best_mid and ct >= best_mid[0]: ok = False; break
            if ok and (best_mid is None or ct < best_mid[0]):
                best_mid = (ct, s)
                print(f"  New best mid ({best_mid[0]:.2f}d): split={split}, s={s}")
print(f"After mid (H90+L90) -> lad_up2[0]: {best_mid[0]:.2f}d")

cur_t = best_mid[0]
for k in range(len(lad_up2)-1):
    res = opt.optimize_leg(lad_up2[k], lad_up2[k+1], cur_t, is_exception=False)
    cur_t = res[0]
    print(f"  lad_up2 {lad_up2[k]:2d}->{lad_up2[k+1]:2d}: tof={res[2]:.2f}d -> arr={cur_t:.2f}d")
print(f"After lad_up2: {cur_t:.2f}d")

# End with H180 + L180
best_end = None
for p180 in itertools.permutations(h180):
    for pl180 in itertools.permutations(l180):
        s = [lad_up2[-1]] + list(p180) + list(pl180)
        exc_idx = len(p180)
        ct = cur_t
        ok = True
        for k in range(len(s)-1):
            res = opt.optimize_leg(s[k], s[k+1], ct, is_exception=(k == exc_idx))
            if res is None: ok = False; break
            ct = res[0]
            if best_end and ct >= best_end[0]: ok = False; break
        if ok and (best_end is None or ct < best_end[0]):
            best_end = (ct, s)
print(f"FINAL REVERSE BASE (4 exc): {best_end[0]:.3f}d")
