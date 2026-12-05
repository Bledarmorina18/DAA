"""CLI and runner to generate and export all candidate permutations for KTTSP."""
from __future__ import annotations

import json
import time
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.permutation_generator import PermutationGenerator

PERMUTATIONS_DIR = PROJECT_ROOT / "permutations"
PROBLEMS_DIR = PROJECT_ROOT / "problems"


def run_generation():
    PERMUTATIONS_DIR.mkdir(parents=True, exist_ok=True)
    
    problems = [
        ("easy", PROBLEMS_DIR / "easy.kttsp"),
        ("medium", PROBLEMS_DIR / "medium.kttsp"),
        ("hard", PROBLEMS_DIR / "hard.kttsp"),
    ]
    
    all_results = {}
    
    for name, path in problems:
        print(f"\n=======================================================", flush=True)
        print(f"Generating Permutations for {name.upper()} ({path.name})", flush=True)
        print(f"=======================================================", flush=True)
        t_start = time.time()
        
        gen = PermutationGenerator(path)
        print(f"Loaded {gen.n_tomatoes} tomatoes: {len(gen.low_indices)} Low shell (L0={len(gen.l0)}, L90={len(gen.l90)}, L180={len(gen.l180)}), {len(gen.high_indices)} High shell", flush=True)
        
        # 1. Forward 4-exception
        print("Running Forward 4-exc generator (L0 -> H[0,90] -> L90 -> H[90,180] -> L180)...", flush=True)
        cand_fwd = gen.generate_forward_4exc()
        out_fwd = PERMUTATIONS_DIR / f"{name}_forward_4exc.json"
        out_fwd.write_text(json.dumps(cand_fwd, indent=2), encoding="utf-8")
        print(f"  -> Saved {out_fwd.name} | Crossings: {cand_fwd['stats']['inter_shell_crossings']}, Max normal dinc: {cand_fwd['stats']['max_normal_delta_inc_deg']:.2f} deg, Plane dV: {cand_fwd['stats']['total_surrogate_plane_dv_m_s']:.1f} m/s", flush=True)
        
        # 2. Reverse 4-exception
        print("Running Reverse 4-exc generator (L180 -> H[180,90] -> L90 -> H[90,0] -> L0)...", flush=True)
        cand_rev = gen.generate_reverse_4exc()
        out_rev = PERMUTATIONS_DIR / f"{name}_reverse_4exc.json"
        out_rev.write_text(json.dumps(cand_rev, indent=2), encoding="utf-8")
        print(f"  -> Saved {out_rev.name} | Crossings: {cand_rev['stats']['inter_shell_crossings']}, Max normal dinc: {cand_rev['stats']['max_normal_delta_inc_deg']:.2f} deg, Plane dV: {cand_rev['stats']['total_surrogate_plane_dv_m_s']:.1f} m/s", flush=True)
        
        # 3. High-start 5-exception
        print("Running High-Start 5-exc generator (H0 -> L0 -> H[0,90] -> L90 -> H[90,180] -> L180)...", flush=True)
        cand_high = gen.generate_highstart_5exc()
        out_high = PERMUTATIONS_DIR / f"{name}_highstart_5exc.json"
        out_high.write_text(json.dumps(cand_high, indent=2), encoding="utf-8")
        print(f"  -> Saved {out_high.name} | Crossings: {cand_high['stats']['inter_shell_crossings']}, Max normal dinc: {cand_high['stats']['max_normal_delta_inc_deg']:.2f} deg, Plane dV: {cand_high['stats']['total_surrogate_plane_dv_m_s']:.1f} m/s", flush=True)
        
        # 4. Multi-start search over alternative start nodes in initial cluster
        print("Running Multi-start Search over alternative starting nodes...", flush=True)
        n_starts = len(gen.l0) if len(gen.l0) <= 20 else 20
        candidates = gen.multi_start_search(skeleton="forward_4exc", n_starts=n_starts)
        best_cand = candidates[0]
        out_best = PERMUTATIONS_DIR / f"{name}_multistart_best.json"
        out_best.write_text(json.dumps(best_cand, indent=2), encoding="utf-8")
        print(f"  -> Evaluated {len(candidates)} starts | Best: start node {best_cand['sequence'][0]} with Plane dV = {best_cand['stats']['total_surrogate_plane_dv_m_s']:.1f} m/s", flush=True)
        print(f"  -> Saved {out_best.name}", flush=True)
        
        dt = time.time() - t_start
        print(f"Completed {name} in {dt:.2f}s", flush=True)
        
        all_results[name] = {
            "forward_4exc": cand_fwd["stats"],
            "reverse_4exc": cand_rev["stats"],
            "highstart_5exc": cand_high["stats"],
            "best_multistart": best_cand["stats"],
            "elapsed_seconds": dt
        }

    # Summary json
    summary_path = PERMUTATIONS_DIR / "summary.json"
    summary_path.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print(f"\nAll permutation files written to {PERMUTATIONS_DIR}", flush=True)


if __name__ == "__main__":
    run_generation()
