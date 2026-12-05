import numpy as np
import pykep as pk
import math

mu = 4.9048695e12
r = 3745000.0
v_circ = math.sqrt(mu / r)
T_orbit = 2 * math.pi * math.sqrt(r**3 / mu)
n = 2 * math.pi / T_orbit

print("Testing small phase hops in Low shell (r=3745km):")
for delta_u_deg in [1.0, 2.0, 3.0, 5.0, 7.0, 10.0]:
    delta_u_rad = math.radians(delta_u_deg)
    r1_0 = [r, 0.0, 0.0]
    v1_0 = [0.0, v_circ, 0.0]
    
    # What is the minimum TOF for dv <= 75 m/s?
    min_tof_75 = None
    min_dv = float('inf')
    for tof in np.linspace(60.0, 2.0 * T_orbit, 1000): # from 1 min to 2 orbits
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
        if sub_best_dv <= 75.0:
            min_tof_75 = tof
            min_dv = sub_best_dv
            break
            
    if min_tof_75:
        print(f"delta_u = {delta_u_deg:4.1f} deg: Min TOF for dv <= 75 m/s is {min_tof_75/60:5.1f} min ({min_tof_75/3600:4.2f} h, {min_tof_75/T_orbit:4.2f} orbits) | dv = {min_dv:.1f} m/s")
    else:
        print(f"delta_u = {delta_u_deg:4.1f} deg: No solution <= 2 orbits!")
