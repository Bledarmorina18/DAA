import numpy as np
import pykep as pk
import math

mu = 4.9048695e12
r = 3745000.0
v_circ = math.sqrt(mu / r)
T_orbit = 2 * math.pi * math.sqrt(r**3 / mu) # in seconds

print(f"Low shell r = {r/1e3} km, v_circ = {v_circ:.2f} m/s, T_orbit = {T_orbit/3600:.3f} h ({T_orbit/86400:.4f} d)")

# Let's test two targets separated by phase angle delta_u (in degrees) on the same circular orbit in the xy-plane
for delta_u_deg in [5, 10, 20, 30, 45, 60, 90, 120, 180]:
    delta_u_rad = math.radians(delta_u_deg)
    # Target 1 at u = 0, Target 2 at u = delta_u
    # At t=0:
    r1_0 = [r, 0.0, 0.0]
    v1_0 = [0.0, v_circ, 0.0]
    
    # Target 2 at t=0 has pos:
    # r2(t) = [r * cos(delta_u + n*t), r * sin(delta_u + n*t), 0]
    n = 2 * math.pi / T_orbit
    
    # We want to find TOF that minimizes delta_v for transfer from r1(0) to r2(TOF)
    # Test TOF from 0.01 T to 3 T
    best_tof = None
    best_dv = float('inf')
    
    for tof in np.linspace(0.1 * T_orbit, 3.0 * T_orbit, 300):
        theta2 = delta_u_rad + n * tof
        r2_tof = [r * math.cos(theta2), r * math.sin(theta2), 0.0]
        v2_tof = [-v_circ * math.sin(theta2), v_circ * math.cos(theta2), 0.0]
        
        # Lambert problem
        for cw in (False, True):
            try:
                lp = pk.lambert_problem(r1_0, r2_tof, tof, mu, cw, 5)
                for v1, v2 in zip(lp.get_v1(), lp.get_v2()):
                    dv = math.sqrt(sum((a-b)**2 for a,b in zip(v1, v1_0))) + math.sqrt(sum((a-b)**2 for a,b in zip(v2, v2_tof)))
                    if dv < best_dv:
                        best_dv = dv
                        best_tof = tof
            except: pass
            
    print(f"Phase delta_u = {delta_u_deg:3d} deg: Best dv = {best_dv:6.2f} m/s at TOF = {best_tof/3600:5.2f} h ({best_tof/T_orbit:4.2f} orbits)")

    # Also test what is the MINIMUM TOF that achieves dv <= 100 m/s
    min_tof_100 = None
    for tof in np.linspace(0.05 * T_orbit, 3.0 * T_orbit, 600):
        theta2 = delta_u_rad + n * tof
        r2_tof = [r * math.cos(theta2), r * math.sin(theta2), 0.0]
        v2_tof = [-v_circ * math.sin(theta2), v_circ * math.cos(theta2), 0.0]
        sub_best_dv = float('inf')
        for cw in (False, True):
            try:
                lp = pk.lambert_problem(r1_0, r2_tof, tof, mu, cw, 5)
                for v1, v2 in zip(lp.get_v1(), lp.get_v2()):
                    dv = math.sqrt(sum((a-b)**2 for a,b in zip(v1, v1_0))) + math.sqrt(sum((a-b)**2 for a,b in zip(v2, v2_tof)))
                    if dv < sub_best_dv: sub_best_dv = dv
            except: pass
        if sub_best_dv <= 100.0:
            min_tof_100 = tof
            break
    if min_tof_100:
        print(f"   -> Min TOF for dv <= 100 m/s: {min_tof_100/3600:5.2f} h ({min_tof_100/T_orbit:4.2f} orbits)")
    else:
        print(f"   -> No TOF <= 3 orbits achieves dv <= 100 m/s!")
