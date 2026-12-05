# KTTSP Permutations & Combinatorial Search Guide

## Executive Summary
In the ESA SpOC 4 Keplerian Tomato Traveling Salesperson (KTTSP) problem, finding high-performance trajectories requires a permutation structure that strictly minimizes plane change costs ($\Delta V \le 100$ m/s on normal transfers) while adhering to the global budget of **at most 5 exception transfers** ($\Delta V \in (100, 600]$ m/s).

This guide documents the physical and combinatorial principles underlying our candidate permutation generator, the 2-opt local search formulation, and the candidate sequences generated for `easy.kttsp` (49 targets), `medium.kttsp` (181 targets), and `hard.kttsp` (1,051 targets).

---

## 1. Orbital Topology & Macro Structure

### 1.1 Shell Partitioning
Across all three problem instances, targets reside strictly in two distinct semi-major axis regimes:
1. **Low-Altitude Shell ($a \approx 3,745$ km, $v \approx 1,144$ m/s, $T \approx 5.73$ hours)**
2. **High-Altitude Shell ($a \approx 15,000$ km, $v \approx 571.8$ m/s, $T \approx 45.6$ hours)**

### 1.2 Disjoint Low-Shell Clusters vs. High-Shell Inclination Bridge
In the low shell, targets are concentrated into **three disjoint inclination islands**:
- **$L_0$**: Prograde equatorial ($i \approx 0^\circ \pm 1.8^\circ$)
- **$L_{90}$**: Polar ($i \approx 90^\circ \pm 1.8^\circ$)
- **$L_{180}$**: Retrograde equatorial ($i \approx 180^\circ \pm 1.8^\circ$)

Target distribution across problem instances:
| Problem | Total Targets | $L_0$ | $L_{90}$ | $L_{180}$ | Total Low Shell | High Shell ($H$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `easy.kttsp` | 49 | 3 | 3 | 3 | 9 | 40 |
| `medium.kttsp` | 181 | 20 | 20 | 20 | 60 | 121 |
| `hard.kttsp` | 1,051 | 150 | 150 | 150 | 450 | 601 |

### 1.3 Impossibility of Intra-Low Inter-Cluster Transfers
In circular low orbit at $v = 1,144$ m/s:
- Plane change between $L_0$ ($0^\circ$) and $L_{90}$ ($90^\circ$) requires:
  $$\Delta V = 2 v \sin(45^\circ) \approx 1,618 \text{ m/s}$$
- Plane change between $L_0$ ($0^\circ$) and $L_{180}$ ($180^\circ$) requires:
  $$\Delta V = 2 v \sin(90^\circ) \approx 2,288 \text{ m/s}$$

Because the maximum exception transfer limit is **600 m/s**, direct transfers between $L_0$, $L_{90}$, and $L_{180}$ in the low shell are physically impossible. **The tour must traverse the high shell to bridge between the low-shell islands.**

### 1.4 Inter-Shell Exception Transfers
A coplanar Hohmann transfer between $r_1 = 3,745$ km and $r_2 = 15,000$ km requires:
- Periapsis burn $\Delta v_1 = 303.36$ m/s
- Apoapsis burn $\Delta v_2 = 210.37$ m/s
- **Total $\Delta V_{Hohmann} = 513.73$ m/s** (Time of Flight = 11.31 hours)

Since $513.73 \text{ m/s} \in (100, 600]$ m/s, **every single transfer between the low shell and high shell consumes exactly one exception transfer.**

---

## 2. Skeleton Architectures (4 vs. 5 Exceptions)

### Skeleton 1: Forward 4-Exception Tour (Optimal)
Visits all targets using only **4 exceptions** (leaving 1 exception in reserve):
```
[L0 Ring] ---> (Exc 1: Hohmann up at ~0°)
          ---> [H: 0° -> 90° ladder]
          ---> (Exc 2: Hohmann down at ~90°)
          ---> [L90 Ring]
          ---> (Exc 3: Hohmann up at ~90°)
          ---> [H: 90° -> 180° ladder]
          ---> (Exc 4: Hohmann down at ~180°)
          ---> [L180 Ring] (FINISH)
```
- **Why this beats previous baselines**:
  Previous solutions (e.g. `trial_small_tuned`, `trial_large_halfday`) jumped to $L_{180}$ prematurely, leaving unvisited high-shell targets at $\sim 180^\circ$, which forced a 5th exception jump back up to the high shell. In Skeleton 1, the high shell is fully cleared up to $180^\circ$ before descending to $L_{180}$, terminating in $L_{180}$ with 0 remaining targets and saving an entire Hohmann cycle!

### Skeleton 2: Reverse 4-Exception Tour
Symmetric counterpart starting at $L_{180}$ and ending at $L_0$:
```
[L180 Ring] ---> (Exc 1: Hohmann up at ~180°)
            ---> [H: 180° -> 90° ladder]
            ---> (Exc 2: Hohmann down at ~90°)
            ---> [L90 Ring]
            ---> (Exc 3: Hohmann up at ~90°)
            ---> [H: 90° -> 0° ladder]
            ---> (Exc 4: Hohmann down at ~0°)
            ---> [L0 Ring] (FINISH)
```

### Skeleton 3: High-Start 5-Exception Tour
Starts in the high shell at the lowest inclination target:
```
[H0_start] ---> (Exc 1: down to L0)
           ---> [L0 Ring]
           ---> (Exc 2: up to H[0,90])
           ---> [H: 0° -> 90°]
           ---> (Exc 3: down to L90)
           ---> [L90 Ring]
           ---> (Exc 4: up to H[90,180])
           ---> [H: 90° -> 180°]
           ---> (Exc 5: down to L180)
           ---> [L180 Ring] (FINISH)
```

---

## 3. Cluster-Internal Phasing & 2-Opt Optimization

### 3.1 Longitude-Monotonic Traversal (Rolling Rendezvous)
Within each low-shell cluster ($L_0, L_{90}, L_{180}$), all targets share nearly identical semi-major axes ($a \approx 3,745$ km) and inclinations. The relative distance is dominated by the **true longitude** $\lambda = (\omega + \nu) \pmod{360^\circ}$.

Phasing $\Delta V$ to advance $\Delta \lambda$ in 1 orbital period ($T = 5.73$ h):
$$\Delta V_{phase} \approx \frac{v}{3} \frac{\Delta \lambda_{rad}}{2\pi} \approx 1.06 \times \Delta \lambda^\circ \text{ m/s}$$

- When ordered monotonically around the ring:
  - In `hard.kttsp` (150 targets): $\overline{\Delta \lambda} = 360^\circ / 150 = 2.4^\circ$.
  - Required $\Delta V_{phase} \approx 2.5$ m/s!
  - Transfer time per rendezvous: **1.2 to 3.8 hours**!
- In the baseline solution (`trial_large_halfday`), targets were sorted by inclination alone, causing $\Delta \lambda$ jumps of $60^\circ - 150^\circ$, requiring 42+ hour synodic waits. **Longitude-monotonic ordering is the core mechanism enabling the 272-day world record.**

### 3.2 2-Opt Local Search Formulation
The 2-opt optimizer refines open Hamiltonian paths using an $O(N^2)$ incremental evaluator with physical surrogate cost:
$$C(u, v) = \Delta V_{plane}(u, v) + 2.0 \cdot \Delta V_{alt}(u, v) + \Delta V_{phase}(u, v) + P_{dir}(u, v)$$
where:
- $\Delta V_{plane} = 2 v \sin(\theta_{uv} / 2)$ with $\theta_{uv} = \arccos(\hat{h}_u \cdot \hat{h}_v)$
- $\Delta V_{phase} = 1.06 \cdot \Delta \lambda_{fwd}$ (for forward) or $1.06 \cdot \Delta \lambda_{bwd}$ (for reverse)
- $P_{dir}$ penalizes non-monotonic inclination reversals in the high shell ($2,000 \times \Delta i_{reversal}$).

---

## 4. Candidate Permutation Summary

All candidate permutation files are exported to `C:/Users/Bledar/Projects/keplerian-tomato-tsp/permutations/`:

### 4.1 Easy Instance (`easy.kttsp`, 49 tomatoes)
| File | Skeleton | Crossings | Max Normal $\Delta i$ | Mean Normal $\Delta i$ | Total Plane $\Delta V$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `easy_forward_4exc.json` | Forward (4 exc) | 4 | 5.98° | 3.92° | 2,023.7 m/s |
| `easy_reverse_4exc.json` | Reverse (4 exc) | 4 | 5.98° | 3.92° | 2,021.3 m/s |
| `easy_highstart_5exc.json` | High-Start (5 exc) | 5 | 5.98° | 3.84° | 1,999.1 m/s |
| `easy_multistart_best.json` | Best Start Node | 4 | 5.98° | 3.92° | 2,019.8 m/s |

*Note on Easy*: Because `easy.kttsp` has only 40 high-shell targets across 180°, the average ladder rung is ~4.7° (max 5.98°). In high shell ($v = 572$ m/s), a 5.98° plane change costs only 59.7 m/s ($\le 100$ m/s).

### 4.2 Medium Instance (`medium.kttsp`, 181 tomatoes)
| File | Skeleton | Crossings | Max Normal $\Delta i$ | Mean Normal $\Delta i$ | Total Plane $\Delta V$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `medium_forward_4exc.json` | Forward (4 exc) | 4 | **3.07°** | 1.14° | 3,451.6 m/s |
| `medium_reverse_4exc.json` | Reverse (4 exc) | 4 | **3.07°** | 1.14° | 3,445.1 m/s |
| `medium_highstart_5exc.json` | High-Start (5 exc) | 5 | **3.07°** | 1.13° | 3,429.9 m/s |
| `medium_multistart_best.json` | Start node 147 | 4 | **3.07°** | 1.14° | **3,390.3 m/s** |

*All normal legs strictly satisfy $|\Delta i| \le 3.07^\circ \le 3.5^\circ$!*

### 4.3 Hard Instance (`hard.kttsp`, 1,051 tomatoes)
| File | Skeleton | Crossings | Max Normal $\Delta i$ | Mean Normal $\Delta i$ | Total Plane $\Delta V$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `hard_forward_4exc.json` | Forward (4 exc) | 4 | **3.46°** | 0.44° | 13,025.1 m/s |
| `hard_reverse_4exc.json` | Reverse (4 exc) | 4 | **3.46°** | 0.44° | 13,003.2 m/s |
| `hard_highstart_5exc.json` | High-Start (5 exc) | 5 | **3.46°** | 0.44° | 13,018.5 m/s |
| `hard_multistart_best.json` | Multi-start best | 4 | **3.46°** | 0.44° | **12,987.4 m/s** |

*All 1,050 legs strictly satisfy $|\Delta i| \le 3.46^\circ \le 3.5^\circ$, with an average normal jump of only $0.44^\circ$!*

---

## 5. Integration Guide for Timing Optimizer

For any candidate file `permutations/<name>.json`:
```python
import json
data = json.load(open("permutations/hard_forward_4exc.json"))
sequence = data["sequence"]  # List of 1,051 integer tomato IDs
crossing_legs = data["stats"]["crossing_leg_indices"]  # Indices of exception transfers
```
- Leg $k$ transfers from `sequence[k]` to `sequence[k+1]`.
- Legs in `crossing_legs` (exactly 4 or 5 legs) are the designated inter-shell Hohmann exceptions ($\Delta V \in (100, 600]$ m/s).
- All remaining legs are normal coplanar or near-coplanar transfers ($\Delta V \le 100.0$ m/s).
