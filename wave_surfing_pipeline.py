import json
import math
import sys
import time
from pathlib import Path
import numpy as np
import tempfile
import pykep as pk

project_root = Path(r"C:\Users\Bledar\Projects\keplerian-tomato-tsp")
sys.path.insert(0, str(project_root))

from src.official_utils import TomatoProblem

def load_instance_problem(problem_path: Path) -> TomatoProblem:
    lines = open(problem_path).readlines()
    with tempfile.NamedTemporaryFile("w", suffix=".kttsp", delete=False) as f:
        t_path = Path(f.name)
        for l in lines:
            if l.strip().startswith("p "):
                parts = l.strip().split()
                # p kttsp t0 min_tof max_time dv_limit ...
                f.write(f"p kttsp {parts[2]} {parts[3]} {parts[4]} {parts[5]}\n")
            else:
                f.write(l)
    prob = TomatoProblem(str(t_path), max_revs=20)
    t_path.unlink()
    return prob

def construct_wave_surfing_permutation(orbits: np.ndarray, direction: str = "forward_4exc") -> list[int]:
    """
    Constructs a true forward argument-of-latitude wave-surfing permutation:
    1. In each Low shell island (L0, L90, L180), targets are ordered strictly monotonically
       by true longitude u = (omega + nu) mod 360 deg, enabling dense rolling rendezvous.
    2. In High shell, targets are binned into narrow inclination tiers (delta_i <= 3.0 deg),
       and within each tier, ordered by true longitude so the spacecraft catches all targets
       in a forward orbital wave pass.
    """
    a_km = orbits[:, 0] / 1e3
    inc_deg = np.degrees(orbits[:, 2])
    argp = orbits[:, 4]
    nu = orbits[:, 5]
    u_deg = np.degrees(argp + nu) % 360.0
    
    # Classify low shell into L0, L90, L180
    low_idx = [i for i in range(len(orbits)) if a_km[i] < 8000.0]
    high_idx = [i for i in range(len(orbits)) if a_km[i] >= 8000.0]
    
    l0 = [i for i in low_idx if abs(inc_deg[i]) < 15.0 or abs(inc_deg[i] - 360.0) < 15.0]
    l90 = [i for i in low_idx if abs(inc_deg[i] - 90.0) < 15.0]
    l180 = [i for i in low_idx if abs(inc_deg[i] - 180.0) < 15.0]
    
    # Sort Low clusters monotonically by longitude u (forward wave)
    l0_sorted = sorted(l0, key=lambda i: u_deg[i])
    l90_sorted = sorted(l90, key=lambda i: u_deg[i])
    l180_sorted = sorted(l180, key=lambda i: u_deg[i])
    
    # High shell targets: split into 0->90 and 90->180 bridges
    h_0_90 = [i for i in high_idx if inc_deg[i] <= 90.0]
    h_90_180 = [i for i in high_idx if inc_deg[i] > 90.0]
    
    def wave_sort_high_segment(targets, ascending=True):
        if not targets: return []
        # Sort by inclination primary
        t_sorted = sorted(targets, key=lambda i: inc_deg[i] if ascending else -inc_deg[i])
        # Bin by inclination windows of ~3 deg, then sort by u within each bin
        bins = []
        cur_bin = []
        bin_ref_inc = inc_deg[t_sorted[0]]
        for t in t_sorted:
            if abs(inc_deg[t] - bin_ref_inc) <= 3.2:
                cur_bin.append(t)
            else:
                bins.append(cur_bin)
                cur_bin = [t]
                bin_ref_inc = inc_deg[t]
        if cur_bin: bins.append(cur_bin)
        
        result = []
        for b in bins:
            b_wave = sorted(b, key=lambda i: u_deg[i])
            result.extend(b_wave)
        return result
        
    if direction == "forward_4exc":
        # L0 -> H[0->90] -> L90 -> H[90->180] -> L180
        h1 = wave_sort_high_segment(h_0_90, ascending=True)
        h2 = wave_sort_high_segment(h_90_180, ascending=True)
        tour = l0_sorted + h1 + l90_sorted + h2 + l180_sorted
    elif direction == "reverse_4exc":
        # L180 -> H[180->90] -> L90 -> H[90->0] -> L0
        h1 = wave_sort_high_segment(h_90_180, ascending=False)
        h2 = wave_sort_high_segment(h_0_90, ascending=False)
        tour = l180_sorted + h1 + l90_sorted + h2 + l0_sorted
    else:
        raise ValueError(direction)
        
    return tour

print("Wave surfing permutation generator loaded successfully.")
