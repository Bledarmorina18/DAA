import numpy as np
import pykep as pk
import math

mu = 4.9048695e12
orbits = np.array([l.split() for l in open('problems/medium.kttsp') if l.strip() and not l.startswith(('c', 'p'))], dtype=float)

t_test = 50.0 # days
print(f"Comparing exact eph(t={t_test}d) vs linear u(t) = u0 + n*t:")
for i in [0, 50, 100, 150]:
    row = orbits[i]
    a, e, inc, raan, argp, nu0 = row
    tomato = pk.planet.keplerian(pk.epoch(0), list(row), mu, 0.0, 0.0, 0.0)
    r, v = tomato.eph(t_test)
    
    # Exact argument of latitude from r
    # Node vector n_vec = (cos Omega, sin Omega, 0)
    n_vec = np.array([math.cos(raan), math.sin(raan), 0.0])
    # Orbital plane normal h_vec = (sin i * sin Omega, -sin i * cos Omega, cos i)
    h_vec = np.array([math.sin(inc)*math.sin(raan), -math.sin(inc)*math.cos(raan), math.cos(inc)])
    # In-plane y-direction m_vec = h_vec x n_vec
    m_vec = np.cross(h_vec, n_vec)
    r_unit = np.array(r) / np.linalg.norm(r)
    u_exact = math.degrees(math.atan2(np.dot(r_unit, m_vec), np.dot(r_unit, n_vec))) % 360.0
    
    # Linear approx: n = sqrt(mu/a^3) in rad/s
    n_rad_s = math.sqrt(mu / a**3)
    u_linear = (math.degrees(argp + nu0) + math.degrees(n_rad_s * t_test * 86400.0)) % 360.0
    
    diff = abs((u_exact - u_linear + 180) % 360 - 180)
    print(f"Target {i:3d} (a={a/1e3:.1f} km, e={e:.5f}): exact u = {u_exact:6.2f} deg, linear u = {u_linear:6.2f} deg, diff = {diff:5.2f} deg")
