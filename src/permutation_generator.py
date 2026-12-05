"""Permutation Generator and Combinatorial 2-Opt Local Search for KTTSP.

Deconstructs KTTSP instances into low-altitude clusters (L0, L90, L180) and
the high-altitude inclination ladder. Generates structured candidate sequences
with strictly minimal inclination jumps and exactly 4 or 5 inter-shell exceptions.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np

MU_MOON = 4.9048695e12
R_LOW_SHELL_MAX = 6.0e6  # 6,000 km threshold separates ~3,745 km and ~15,000 km shells


def _forward_phase_deg(from_long: float, to_long: float) -> float:
    """Forward angular distance in [0, 360) degrees."""
    return (to_long - from_long) % 360.0


def _reverse_phase_deg(from_long: float, to_long: float) -> float:
    """Backward angular distance in [0, 360) degrees."""
    return (from_long - to_long) % 360.0


class PermutationGenerator:
    """Generates physically structured candidate permutations for KTTSP."""

    def __init__(self, problem_path: str | Path):
        self.problem_path = Path(problem_path)
        self.header, self.orbits = self._load_instance(self.problem_path)
        self.n_tomatoes = len(self.orbits)

        # Unpack elements
        self.a = self.orbits[:, 0]
        self.e = self.orbits[:, 1]
        self.inc_rad = self.orbits[:, 2]
        self.raan_rad = self.orbits[:, 3]
        self.argp_rad = self.orbits[:, 4]
        self.nu_rad = self.orbits[:, 5]

        # Derived properties
        self.inc_deg = np.degrees(self.inc_rad)
        self.raan_deg = np.degrees(self.raan_rad)
        self.long_deg = np.degrees(self.argp_rad + self.nu_rad) % 360.0

        # Orbital velocities
        self.v_circ = np.sqrt(MU_MOON / self.a)

        # Unit normal vectors to orbit planes: h = (sin i * sin Omega, -sin i * cos Omega, cos i)
        nx = np.sin(self.inc_rad) * np.sin(self.raan_rad)
        ny = -np.sin(self.inc_rad) * np.cos(self.raan_rad)
        nz = np.cos(self.inc_rad)
        self.normals = np.column_stack((nx, ny, nz))

        # Partition targets
        self._partition_targets()

        # Precompute global plane-change and altitude matrices for fast lookups
        dots = np.clip(self.normals @ self.normals.T, -1.0, 1.0)
        angles = np.arccos(dots)
        v_means = 0.5 * (self.v_circ[:, None] + self.v_circ[None, :])
        self.mat_plane_dv = 2.0 * v_means * np.sin(angles / 2.0)
        self.mat_alt_dv = np.abs(self.v_circ[:, None] - self.v_circ[None, :])

    def _load_instance(self, path: Path) -> Tuple[List[float], np.ndarray]:
        header = None
        rows = []
        for raw in path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("c"):
                continue
            if line.startswith("p "):
                parts = line.split()
                header = [float(x) for x in parts[2:]]
            else:
                rows.append([float(x) for x in line.split()])
        return header, np.asarray(rows, dtype=np.float64)

    def _partition_targets(self):
        low_mask = self.a < R_LOW_SHELL_MAX
        self.low_indices = np.flatnonzero(low_mask).tolist()
        self.high_indices = np.flatnonzero(~low_mask).tolist()

        # Classify low shell into L0, L90, L180
        self.l0 = [i for i in self.low_indices if abs(self.inc_deg[i]) < 15.0 or abs(self.inc_deg[i] - 360.0) < 15.0]
        self.l90 = [i for i in self.low_indices if abs(self.inc_deg[i] - 90.0) < 15.0]
        self.l180 = [i for i in self.low_indices if abs(self.inc_deg[i] - 180.0) < 15.0]

        categorized = len(self.l0) + len(self.l90) + len(self.l180)
        assert categorized == len(self.low_indices), f"Uncategorized low shell targets: {len(self.low_indices) - categorized}"

        # Sort high shell targets by inclination
        self.high_sorted = sorted(self.high_indices, key=lambda i: self.inc_deg[i])

    def plane_change_cost(self, u: int, v: int) -> float:
        """Surrogate DeltaV for plane change in m/s."""
        return float(self.mat_plane_dv[u, v])

    def altitude_change_cost(self, u: int, v: int) -> float:
        """Surrogate DeltaV for altitude difference in m/s."""
        return float(self.mat_alt_dv[u, v])

    def _build_cluster_cost_matrix(self, nodes: List[int], direction: str = "fwd") -> np.ndarray:
        """Build NxN physical cost matrix for nodes in a cluster."""
        n = len(nodes)
        node_arr = np.asarray(nodes, dtype=int)
        plane = self.mat_plane_dv[np.ix_(node_arr, node_arr)]
        alt = self.mat_alt_dv[np.ix_(node_arr, node_arr)]
        longs = self.long_deg[node_arr]

        if direction == "fwd":
            phase_deg = (longs[None, :] - longs[:, None]) % 360.0
        else:
            phase_deg = (longs[:, None] - longs[None, :]) % 360.0

        phase_dv = 1.06 * phase_deg
        return plane + 2.0 * alt + phase_dv

    def _build_high_cost_matrix(self, nodes: List[int], direction: str = "fwd") -> np.ndarray:
        """Build NxN cost matrix for nodes in high-shell segment."""
        node_arr = np.asarray(nodes, dtype=int)
        plane = self.mat_plane_dv[np.ix_(node_arr, node_arr)]
        alt = self.mat_alt_dv[np.ix_(node_arr, node_arr)]
        incs = self.inc_deg[node_arr]
        longs = self.long_deg[node_arr]

        if direction == "fwd":
            inc_diff = incs[:, None] - incs[None, :]
            penalty = 2000.0 * np.maximum(0.0, inc_diff)
            phase_deg = (longs[None, :] - longs[:, None]) % 360.0
        else:
            inc_diff = incs[None, :] - incs[:, None]
            penalty = 2000.0 * np.maximum(0.0, inc_diff)
            phase_deg = (longs[:, None] - longs[None, :]) % 360.0

        phase_dv = 0.25 * phase_deg
        return plane + 2.0 * alt + penalty + phase_dv

    def fast_2opt(self, initial_tour: List[int], cost_matrix: np.ndarray,
                  node_to_idx: Dict[int, int], max_iter: int = 150,
                  fix_start: bool = False, fix_end: bool = False) -> List[int]:
        """Incremental O(N^2) 2-opt local search using precomputed cost matrix."""
        n = len(initial_tour)
        if n <= 2:
            return list(initial_tour)

        tour_indices = [node_to_idx[u] for u in initial_tour]
        start_min = 1 if fix_start else 0
        end_max = n - 1 if fix_end else n

        improved = True
        it = 0
        while improved and it < max_iter:
            improved = False
            it += 1

            for i in range(start_min, end_max):
                u_before = tour_indices[i - 1] if i > 0 else -1
                interior_diff = 0.0

                for j in range(i + 2, end_max + 1):
                    u_prev = tour_indices[j - 2]
                    u_curr = tour_indices[j - 1]
                    interior_diff += cost_matrix[u_curr, u_prev] - cost_matrix[u_prev, u_curr]

                    u_after = tour_indices[j] if j < n else -1

                    old_ends = (cost_matrix[u_before, tour_indices[i]] if u_before >= 0 else 0.0) + \
                               (cost_matrix[u_curr, u_after] if u_after >= 0 else 0.0)
                    new_ends = (cost_matrix[u_before, u_curr] if u_before >= 0 else 0.0) + \
                               (cost_matrix[tour_indices[i], u_after] if u_after >= 0 else 0.0)

                    delta = (new_ends - old_ends) + interior_diff
                    if delta < -1e-6:
                        tour_indices[i:j] = tour_indices[i:j][::-1]
                        improved = True
                        break
                if improved:
                    break

        idx_to_node = {idx: u for u, idx in node_to_idx.items()}
        return [idx_to_node[idx] for idx in tour_indices]

    def _order_cluster_ring(self, cluster: List[int], start_node: Optional[int] = None,
                            direction: str = "fwd") -> List[int]:
        """Order a low-shell cluster by longitude, then optimize with fast 2-opt."""
        if not cluster:
            return []
        if len(cluster) == 1:
            return list(cluster)

        # Sort by longitude
        if direction == "fwd":
            sorted_nodes = sorted(cluster, key=lambda i: self.long_deg[i])
        else:
            sorted_nodes = sorted(cluster, key=lambda i: self.long_deg[i], reverse=True)

        if start_node is not None and start_node in sorted_nodes:
            idx = sorted_nodes.index(start_node)
            initial_tour = sorted_nodes[idx:] + sorted_nodes[:idx]
            fix_start = True
        else:
            initial_tour = sorted_nodes
            fix_start = False

        node_to_idx = {u: i for i, u in enumerate(cluster)}
        cost_matrix = self._build_cluster_cost_matrix(cluster, direction)
        return self.fast_2opt(initial_tour, cost_matrix, node_to_idx, fix_start=fix_start)

    def _order_high_segment(self, segment: List[int], start_node: Optional[int] = None,
                            direction: str = "fwd") -> List[int]:
        """Order a high-shell segment by inclination, then refine with fast 2-opt."""
        if not segment:
            return []
        if len(segment) == 1:
            return list(segment)

        if direction == "fwd":
            initial_tour = sorted(segment, key=lambda i: self.inc_deg[i])
        else:
            initial_tour = sorted(segment, key=lambda i: self.inc_deg[i], reverse=True)

        if start_node is not None and start_node in initial_tour:
            idx = initial_tour.index(start_node)
            initial_tour = [start_node] + [x for x in initial_tour if x != start_node]
            fix_start = True
        else:
            fix_start = False

        node_to_idx = {u: i for i, u in enumerate(segment)}
        cost_matrix = self._build_high_cost_matrix(segment, direction)
        return self.fast_2opt(initial_tour, cost_matrix, node_to_idx, fix_start=fix_start)

    def generate_forward_4exc(self, start_node_l0: Optional[int] = None,
                               boundary_inc: float = 90.0) -> Dict:
        """Forward Skeleton (4 exceptions): L0 -> H[0,90] -> L90 -> H[90,180] -> L180."""
        # 1. Order L0
        l0_tour = self._order_cluster_ring(self.l0, start_node=start_node_l0, direction="fwd")
        exit_l0 = l0_tour[-1]

        # 2. Split High Shell at boundary_inc
        h1_pool = [i for i in self.high_indices if self.inc_deg[i] <= boundary_inc]
        h2_pool = [i for i in self.high_indices if self.inc_deg[i] > boundary_inc]

        # Best entry into H1 from exit_l0
        h1_candidates = sorted(h1_pool, key=lambda i: self.inc_deg[i])[:min(5, len(h1_pool))]
        best_entry_h1 = min(h1_candidates, key=lambda h: self.plane_change_cost(exit_l0, h))

        h1_tour = self._order_high_segment(h1_pool, start_node=best_entry_h1, direction="fwd")
        exit_h1 = h1_tour[-1]

        # 3. Best entry into L90 from exit_h1
        best_entry_l90 = min(self.l90, key=lambda l: self.plane_change_cost(exit_h1, l))
        l90_tour = self._order_cluster_ring(self.l90, start_node=best_entry_l90, direction="fwd")
        exit_l90 = l90_tour[-1]

        # 4. Best entry into H2 from exit_l90
        h2_candidates = sorted(h2_pool, key=lambda i: self.inc_deg[i])[:min(5, len(h2_pool))]
        best_entry_h2 = min(h2_candidates, key=lambda h: self.plane_change_cost(exit_l90, h))

        h2_tour = self._order_high_segment(h2_pool, start_node=best_entry_h2, direction="fwd")
        exit_h2 = h2_tour[-1]

        # 5. Best entry into L180 from exit_h2
        best_entry_l180 = min(self.l180, key=lambda l: self.plane_change_cost(exit_h2, l))
        l180_tour = self._order_cluster_ring(self.l180, start_node=best_entry_l180, direction="fwd")

        # Full sequence
        sequence = l0_tour + h1_tour + l90_tour + h2_tour + l180_tour
        stats = self.analyze_sequence(sequence)

        return {
            "name": f"{self.problem_path.stem}_forward_4exc",
            "skeleton": "forward_4exc",
            "exceptions_used": 4,
            "sequence": sequence,
            "stages": [
                {"name": "L0", "targets": l0_tour},
                {"name": "H0_90", "targets": h1_tour},
                {"name": "L90", "targets": l90_tour},
                {"name": "H90_180", "targets": h2_tour},
                {"name": "L180", "targets": l180_tour},
            ],
            "stats": stats,
        }

    def generate_reverse_4exc(self, start_node_l180: Optional[int] = None,
                               boundary_inc: float = 90.0) -> Dict:
        """Reverse Skeleton (4 exceptions): L180 -> H[180,90] -> L90 -> H[90,0] -> L0."""
        # 1. Order L180 (reverse longitude)
        l180_tour = self._order_cluster_ring(self.l180, start_node=start_node_l180, direction="bwd")
        exit_l180 = l180_tour[-1]

        # 2. Split High Shell
        h2_pool = [i for i in self.high_indices if self.inc_deg[i] >= boundary_inc]
        h1_pool = [i for i in self.high_indices if self.inc_deg[i] < boundary_inc]

        # Best entry into H2 (highest inclination targets)
        h2_candidates = sorted(h2_pool, key=lambda i: self.inc_deg[i], reverse=True)[:min(5, len(h2_pool))]
        best_entry_h2 = min(h2_candidates, key=lambda h: self.plane_change_cost(exit_l180, h))

        h2_tour = self._order_high_segment(h2_pool, start_node=best_entry_h2, direction="bwd")
        exit_h2 = h2_tour[-1]

        # 3. Best entry into L90 from exit_h2
        best_entry_l90 = min(self.l90, key=lambda l: self.plane_change_cost(exit_h2, l))
        l90_tour = self._order_cluster_ring(self.l90, start_node=best_entry_l90, direction="bwd")
        exit_l90 = l90_tour[-1]

        # 4. Best entry into H1 from exit_l90
        h1_candidates = sorted(h1_pool, key=lambda i: self.inc_deg[i], reverse=True)[:min(5, len(h1_pool))]
        best_entry_h1 = min(h1_candidates, key=lambda h: self.plane_change_cost(exit_l90, h))

        h1_tour = self._order_high_segment(h1_pool, start_node=best_entry_h1, direction="bwd")
        exit_h1 = h1_tour[-1]

        # 5. Best entry into L0 from exit_h1
        best_entry_l0 = min(self.l0, key=lambda l: self.plane_change_cost(exit_h1, l))
        l0_tour = self._order_cluster_ring(self.l0, start_node=best_entry_l0, direction="bwd")

        # Full sequence
        sequence = l180_tour + h2_tour + l90_tour + h1_tour + l0_tour
        stats = self.analyze_sequence(sequence)

        return {
            "name": f"{self.problem_path.stem}_reverse_4exc",
            "skeleton": "reverse_4exc",
            "exceptions_used": 4,
            "sequence": sequence,
            "stages": [
                {"name": "L180", "targets": l180_tour},
                {"name": "H180_90", "targets": h2_tour},
                {"name": "L90", "targets": l90_tour},
                {"name": "H90_0", "targets": h1_tour},
                {"name": "L0", "targets": l0_tour},
            ],
            "stats": stats,
        }

    def generate_highstart_5exc(self, boundary_inc: float = 90.0) -> Dict:
        """High-Start Forward (5 exceptions): H0 -> L0 -> H[0,90] -> L90 -> H[90,180] -> L180."""
        # Split high shell: H0_first is lowest inclination high-shell target
        h_sorted = sorted(self.high_indices, key=lambda i: self.inc_deg[i])
        h_start = h_sorted[0]
        h_remaining = h_sorted[1:]

        # Exception 1: Jump from h_start down to L0
        best_entry_l0 = min(self.l0, key=lambda l: self.plane_change_cost(h_start, l))
        l0_tour = self._order_cluster_ring(self.l0, start_node=best_entry_l0, direction="fwd")
        exit_l0 = l0_tour[-1]

        # Exception 2: Jump from exit_l0 to H[0,90]
        h1_pool = [i for i in h_remaining if self.inc_deg[i] <= boundary_inc]
        h2_pool = [i for i in h_remaining if self.inc_deg[i] > boundary_inc]

        h1_candidates = sorted(h1_pool, key=lambda i: self.inc_deg[i])[:min(5, len(h1_pool))]
        best_entry_h1 = min(h1_candidates, key=lambda h: self.plane_change_cost(exit_l0, h))

        h1_tour = self._order_high_segment(h1_pool, start_node=best_entry_h1, direction="fwd")
        exit_h1 = h1_tour[-1]

        # Exception 3: Jump to L90
        best_entry_l90 = min(self.l90, key=lambda l: self.plane_change_cost(exit_h1, l))
        l90_tour = self._order_cluster_ring(self.l90, start_node=best_entry_l90, direction="fwd")
        exit_l90 = l90_tour[-1]

        # Exception 4: Jump to H[90,180]
        h2_candidates = sorted(h2_pool, key=lambda i: self.inc_deg[i])[:min(5, len(h2_pool))]
        best_entry_h2 = min(h2_candidates, key=lambda h: self.plane_change_cost(exit_l90, h))

        h2_tour = self._order_high_segment(h2_pool, start_node=best_entry_h2, direction="fwd")
        exit_h2 = h2_tour[-1]

        # Exception 5: Jump to L180
        best_entry_l180 = min(self.l180, key=lambda l: self.plane_change_cost(exit_h2, l))
        l180_tour = self._order_cluster_ring(self.l180, start_node=best_entry_l180, direction="fwd")

        sequence = [h_start] + l0_tour + h1_tour + l90_tour + h2_tour + l180_tour
        stats = self.analyze_sequence(sequence)

        return {
            "name": f"{self.problem_path.stem}_highstart_5exc",
            "skeleton": "highstart_5exc",
            "exceptions_used": 5,
            "sequence": sequence,
            "stages": [
                {"name": "H_start", "targets": [h_start]},
                {"name": "L0", "targets": l0_tour},
                {"name": "H0_90", "targets": h1_tour},
                {"name": "L90", "targets": l90_tour},
                {"name": "H90_180", "targets": h2_tour},
                {"name": "L180", "targets": l180_tour},
            ],
            "stats": stats,
        }

    def multi_start_search(self, skeleton: str = "forward_4exc",
                           n_starts: int = 20) -> List[Dict]:
        """Test alternative starting nodes across the initial cluster."""
        candidates = []
        if skeleton == "forward_4exc":
            pool = self.l0
            starts = pool if len(pool) <= n_starts else [pool[int(i)] for i in np.linspace(0, len(pool)-1, n_starts)]
            for s in starts:
                res = self.generate_forward_4exc(start_node_l0=s)
                candidates.append(res)
        elif skeleton == "reverse_4exc":
            pool = self.l180
            starts = pool if len(pool) <= n_starts else [pool[int(i)] for i in np.linspace(0, len(pool)-1, n_starts)]
            for s in starts:
                res = self.generate_reverse_4exc(start_node_l180=s)
                candidates.append(res)
        elif skeleton == "highstart_5exc":
            candidates.append(self.generate_highstart_5exc())

        # Sort by total surrogate plane DV (lower is smoother)
        candidates.sort(key=lambda c: c["stats"]["total_surrogate_plane_dv_m_s"])
        return candidates

    def analyze_sequence(self, sequence: List[int]) -> Dict:
        """Compute key kinematic, plane-change, and exception statistics for a sequence."""
        n = len(sequence)
        assert len(set(sequence)) == n == self.n_tomatoes, f"Invalid sequence length {len(sequence)} vs {self.n_tomatoes}"

        crossings = []
        normal_dincs = []
        crossing_dincs = []
        total_plane_dv = 0.0

        for k in range(n - 1):
            u, v = sequence[k], sequence[k + 1]
            is_cross = (self.a[u] < R_LOW_SHELL_MAX) != (self.a[v] < R_LOW_SHELL_MAX)
            dinc = abs(self.inc_deg[v] - self.inc_deg[u])
            dv_plane = self.plane_change_cost(u, v)
            total_plane_dv += dv_plane

            if is_cross:
                crossings.append(k)
                crossing_dincs.append(dinc)
            else:
                normal_dincs.append(dinc)

        return {
            "total_targets": n,
            "inter_shell_crossings": len(crossings),
            "crossing_leg_indices": crossings,
            "max_normal_delta_inc_deg": float(max(normal_dincs)) if normal_dincs else 0.0,
            "mean_normal_delta_inc_deg": float(np.mean(normal_dincs)) if normal_dincs else 0.0,
            "max_crossing_delta_inc_deg": float(max(crossing_dincs)) if crossing_dincs else 0.0,
            "total_surrogate_plane_dv_m_s": float(total_plane_dv),
        }
