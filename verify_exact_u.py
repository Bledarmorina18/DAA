import numpy as np
import tempfile
from pathlib import Path
from src.official_utils import TomatoProblem

medium_path = Path("problems/medium.kttsp")
header_lines = open(medium_path).readlines()
with tempfile.NamedTemporaryFile("w", suffix=".kttsp", delete=False) as f:
    temp_path = Path(f.name)
    for l in header_lines:
        if l.strip().startswith("p "):
            f.write("p kttsp 0.0 0.01 500.0 100.0\n")
        else:
            f.write(l)
prob = TomatoProblem(str(temp_path), max_revs=20)
temp_path.unlink()

def get_exact_u(tomato, t_days):
    r, v = tomato.eph(t_days)
    # r = [x, y, z]
    # For orbits with RAAN ~ 0, x is along the line of nodes, 
    # y_plane = y*cos(i) + z*sin(i) or simply sqrt(y^2 + z^2) with correct sign
    x, y, z = r[0], r[1], r[2]
    # In-plane angle from ascending node:
    # Since z = r * sin(i) * sin(u) and i in (0, 180): sin(i) > 0, so sign of sin(u) is sign of z!
    # If i ~ 0 or 180, z ~ 0, so sign of sin(u) is sign of y!
    # More generally, the angular momentum vector h = r x v:
    h = np.cross(r, v)
    h_unit = h / np.linalg.norm(h)
    # Line of nodes n_node = z_hat x h:
    n_node = np.cross([0, 0, 1], h_unit)
    norm_n = np.linalg.norm(n_node)
    if norm_n > 1e-6:
        n_unit = n_node / norm_n
    else:
        n_unit = np.array([1.0, 0.0, 0.0])
    
    # Vector in plane perpendicular to n_node:
    p_unit = np.cross(h_unit, n_unit)
    
    # Coordinates of r along n_unit and p_unit:
    rn = np.dot(r, n_unit)
    rp = np.dot(r, p_unit)
    u_rad = np.arctan2(rp, rn) % (2 * np.pi)
    return np.degrees(u_rad)

# Test on 5 tomatoes at t = 100.0 days
print("Testing exact argument of latitude u(t) on Medium at t = 100.0 days:")
for idx in [0, 20, 50, 100, 150]:
    u_val = get_exact_u(prob.tomatoes[idx], 100.0)
    print(f"Tomato {idx:3d}: inc={np.degrees(prob.tomato_orbital_parameters[idx, 2]):5.1f}°, u(100d) = {u_val:6.2f}°")
