import numpy as np
import pykep as pk
import math

mu = 4.9048695e12
r = 15000000.0
v_circ = math.sqrt(mu / r)
T_orbit = 2 * math.pi * math.sqrt(r**3 / mu)
n = 2 * math.pi / T_orbit

print(f"High shell r = {r/1e3} km, v_circ = {v_circ:.2f} m/s, T_orbit = {T_orbit/3600:.2f} h ({T_orbit/86400:.3f} d)")

# Test different delta_u and delta_i
for delta_i_deg in [0.0, 1.0, 2.0, 3.0]:
    delta_i_rad = math.radians(delta_i_deg)
    print(f"\n--- Delta i = {delta_i_deg:.1f} deg ---")
    for delta_u_deg in [2.0, 5.0, 10.0, 15.0, 30.0, 45.0]:
        delta_u_rad = math.radians(delta_u_deg)
        r1_0 = [r, 0.0, 0.0]
        v1_0 = [0.0, v_circ, 0.0]
        
        # Target 2 inclined by delta_i
        # Position at t=tof:
        # arg of latitude theta2 = delta_u + n*tof
        # in inclined orbit with raan=0:
        # r = [r * cos(theta2), r * sin(theta2) * cos(i), r * sin(theta2) * sin(i)]
        min_tof = None
        min_dv = float('inf')
        for tof in np.linspace(3600.0, 1.5 * T_orbit, 500):
            theta2 = delta_u_rad + n * tof
            r2_tof = [r * math.cos(theta2), r * math.sin(theta2) * math.cos(delta_i_rad), r * math.sin(theta2) * math.sin(delta_i_rad)]
            v2_tof = [-v_circ * math.sin(theta2), v_circ * math.cos(theta2) * math.cos(delta_i_rad), v_circ * math.cos(theta2) * math.sin(delta_i_rad)]
            
            sub_best = float('inf')
            for cw in (False, True):
                try:
                    lp = pk.lambert_problem(r1_0, r2_tof, tof, mu, cw, 5)
                    for v1, v2 in zip(lp.get_v1(), lp.get_v2()):
                        dv = math.sqrt(sum((a-b)**2 for a,b in zip(v1, v1_0))) + math.sqrt(sum((a-b)**2 for a,b in zip(v2, v2_tof)))
                        if dv < sub_best: sub_best = dv
                except: pass
            if sub_best <= 85.0:
                min_tof = tof
                min_dv = sub_best
                break
        if min_tof:
            print(f"  delta_u = {delta_u_deg:4.1f} deg: Min TOF = {min_tof/3600:5.2f} h ({min_tof/86400:4.2f} d, {min_tof/T_orbit:4.2f} orbits) | dv = {min_dv:.1f} m/s")
        else:
            print(f"  delta_u = {delta_u_deg:4.1f} deg: No solution <= 1.5 orbits with dv <= 85 m/s")
