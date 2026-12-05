# Comprehensive Astrodynamics Guide: ESA SpOC 4 Keplerian Tomato Traveling Salesperson (KTTSP)

## 1. Executive Summary & Problem Formulation

The **Keplerian Tomato Traveling Salesperson Problem (KTTSP)**, formulated by the European Space Agency (ESA) Advanced Concepts Team for the Space Optimization Competition (SpOC 4), represents a hybrid combinatorial-continuous space trajectory optimization challenge. An active spacecraft must rendezvous sequentially with all target celestial "tomatoes" orbiting in Keplerian motion around the Moon ($\mu_{Moon} = 4.9048695 \times 10^{12} \text{ m}^3/\text{s}^2$, $R_{Moon} = 1,737.4 \text{ km}$), minimizing the total elapsed mission time $T_{\text{mission}} = t_0 + \sum_{k=1}^{N-1} (\Delta t_{\text{wait},k} + \text{TOF}_k)$ subject to strict Delta-V constraints.

### 1.1 Problem Header & Boundary Constraints

The problem instances (`easy.kttsp`, `medium.kttsp`, and `hard.kttsp`) define mission parameters on line 3:

$$\text{p kttsp } t_0 \quad \text{TOF}_{\min} \quad T_{\max} \quad \Delta V_{\text{standard}} \quad \Delta V_{\text{exception}} \quad N_{\text{exceptions}}$$

| Instance | Targets ($N$) | Epoch $t_0$ | $\text{TOF}_{\min}$ [d] (s) | $T_{\max}$ [d] | Standard $\Delta V$ | Exception $\Delta V$ | Allowed Exceptions |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Easy** | 49 | 0.0 d | 0.001 d (86.4 s) | 200.0 d | $100.0 \text{ m/s}$ | $600.0 \text{ m/s}$ | 5 |
| **Medium** | 181 | 0.0 d | 0.010 d (864 s) | 500.0 d | $100.0 \text{ m/s}$ | $600.0 \text{ m/s}$ | 5 |
| **Hard** | 1,051 | 0.0 d | $6.944 \times 10^{-4}\text{ d}$ (60 s) | 3,000.0 d | $100.0 \text{ m/s}$ | $600.0 \text{ m/s}$ | 5 |

### 1.2 Decision Vector Formulation
A solution is encoded as a chromosome vector $X \in \mathbb{R}^{3N - 2}$:
$$X = \left[ t_{\text{dep},1}, \dots, t_{\text{dep},N-1}, \, \text{TOF}_1, \dots, \text{TOF}_{N-1}, \, \pi_1, \dots, \pi_N \right]$$
where:
- $\pi = (\pi_1, \dots, \pi_N)$ is a permutation of target indices $\{0, \dots, N-1\}$.
- $t_{\text{dep},k}$ is the departure epoch from target $\pi_k$ satisfying $t_{\text{dep},k} \ge t_{\text{dep},k-1} + \text{TOF}_{k-1}$ ($t_{\text{dep},1} \ge t_0$).
- $\text{TOF}_k \ge \text{TOF}_{\min}$ is the ballistic transfer time of flight.
- Total Delta-V on each leg $\Delta V_k = \|\mathbf{v}_1 - \mathbf{v}_{\text{dep}}\| + \|\mathbf{v}_2 - \mathbf{v}_{\text{arr}}\| \le 100.0 \text{ m/s}$, with at most 5 transfers permitted up to $600.0 \text{ m/s}$.

---

## 2. Orbital Structure Characterization Across Instances

Data analysis of all 1,281 orbital definitions across `easy.kttsp`, `medium.kttsp`, and `hard.kttsp` reveals that the targets are intentionally structured into an engineered geometric topology rather than random orbits.

```
                    ========================================
                    HIGH-ALTITUDE SHELL (a ~ 15,000 km)
                    v ~ 571.8 m/s, Period ~ 45.8 hours
                    Continuous Inclination Ladder: 0° -> 90° -> 180°
                    ========================================
                                     ▲    ▲
          Exception Jumps:           │    │  (Hohmann Transits, dv ~ 513.7 m/s)
          Max 5 Allowed <= 600 m/s   │    │
                                     ▼    ▼
                    ========================================
                    LOW-ALTITUDE SHELL (a ~ 3,745 km)
                    v ~ 1144.4 m/s, Period ~ 5.71 hours
                    Three Disjoint Islands (NO intermediate inclinations):
                    [Island 1: 0°]    [Island 2: 90°]    [Island 3: 180°]
                    ========================================
```

### 2.1 Two Concentric Altitude Shells

Every tomato resides in one of two distinct, narrow orbital bands:

| Shell Parameter | Low-Altitude Shell | High-Altitude Shell |
| :--- | :--- | :--- |
| **Semi-Major Axis ($a$)** | $3,737.4 \text{ km} \le a \le 3,757.4 \text{ km}$ ($\bar{a} \approx 3,745 \text{ km}$) | $14,949.6 \text{ km} \le a \le 15,029.5 \text{ km}$ ($\bar{a} \approx 15,000 \text{ km}$) |
| **Radial Bandwidth ($\Delta a$)** | $\approx 20.0 \text{ km}$ | $\approx 79.9 \text{ km}$ |
| **Altitude above Moon ($h$)** | $\approx 2,007.6 \text{ km}$ | $\approx 13,262.6 \text{ km}$ |
| **Circular Orbital Speed ($v_c$)** | $1,144.43 \text{ m/s}$ | $571.83 \text{ m/s}$ |
| **Orbital Period ($T$)** | $20,559.8 \text{ s} \approx 5.711 \text{ hours}$ ($0.2380 \text{ days}$) | $164,888 \text{ s} \approx 45.802 \text{ hours}$ ($1.9084 \text{ days}$) |
| **Mean Motion ($n$)** | $63.03^\circ/\text{hour} \approx 1,512.8^\circ/\text{day}$ ($4.202 \text{ rev/day}$) | $7.86^\circ/\text{hour} \approx 188.6^\circ/\text{day}$ ($0.524 \text{ rev/day}$) |
| **Population: Easy (49)** | 9 tomatoes (18.4%) | 40 tomatoes (81.6%) |
| **Population: Medium (181)** | 60 tomatoes (33.1%) | 121 tomatoes (66.9%) |
| **Population: Hard (1,051)** | 450 tomatoes (42.8%) | 601 tomatoes (57.2%) |

### 2.2 Near-Circular Orbits
Across all instances, eccentricities are strictly bounded:
$$0.000011 \le e \le 0.009996, \quad \bar{e} \approx 0.00486$$
Because $e \le 0.01$, all orbits are near-circular. Orbit velocities fluctuate by less than $\pm 1\%$ between periapsis and apoapsis ($\Delta v_{\text{peri-apo}} \approx 2 e v_c \approx 11 \text{ m/s}$ in low shell, $\approx 5.5 \text{ m/s}$ in high shell).

### 2.3 Strict RAAN Alignment: The Shared Line of Nodes
A pivotal structural property is that Right Ascension of the Ascending Node ($\Omega$ or RAAN) is tightly clustered across the entire dataset:
$$0.0001^\circ \le \Omega \le 0.573^\circ \quad (0.000002 \text{ rad} \le \Omega \le 0.01000 \text{ rad})$$
- **Astrodynamics Consequence**: All 1,051 orbits share virtually the exact same line of nodes aligned along the fundamental inertial axis ($\Omega \approx 0^\circ$).
- Every orbit passes through the lunar equatorial plane at the same common nodal line twice per revolution.
- There is **zero $\Delta V$ penalty** required for RAAN rotation ($\Delta \Omega$). Plane change maneuvers can occur cleanly at the common nodal line without non-coplanar nodal line rotation penalties.

### 2.4 Inclination Distribution: Disjoint Islands vs. The Continuous Ladder

#### Low-Altitude Shell: Three Disjoint Topological Islands
In the low shell ($a \approx 3,745 \text{ km}$), target inclinations are strictly divided into three equal-sized clusters with **zero intermediate inclination targets**:
- **Island 1 (Prograde Equatorial)**: $i \approx 0^\circ$ ($i \in [-1.77^\circ, 1.75^\circ]$).
- **Island 2 (Polar)**: $i \approx 90^\circ$ ($i \in [88.28^\circ, 91.78^\circ]$).
- **Island 3 (Retrograde Equatorial)**: $i \approx 180^\circ$ ($i \in [178.22^\circ, 181.76^\circ]$).

Exact count per cluster:
- **Easy**: Exactly 3 prograde, 3 polar, 3 retrograde ($3 + 3 + 3 = 9$).
- **Medium**: Exactly 20 prograde, 20 polar, 20 retrograde ($20 + 20 + 20 = 60$).
- **Hard**: Exactly 150 prograde, 150 polar, 150 retrograde ($150 + 150 + 150 = 450$).

Direct plane change velocity between these clusters in the low shell:
$$\Delta V_{\text{plane}} = 2 v \sin\left(\frac{\Delta i}{2}\right)$$
- $0^\circ \to 90^\circ$: $\Delta V = 2(1144.43)\sin(45^\circ) = 1,618.5 \text{ m/s}$.
- $0^\circ \to 180^\circ$: $\Delta V = 2(1144.43)\sin(90^\circ) = 2,288.9 \text{ m/s}$.

Because both values massively exceed the $600.0 \text{ m/s}$ exception limit, **direct transfers between the three low-shell inclination clusters are physically impossible**.

#### High-Altitude Shell: The Continuous Inclination Ladder
In the high shell ($a \approx 15,000 \text{ km}$), targets are present at $0^\circ$, $90^\circ$, and $180^\circ$, but also include an evenly spaced intermediate bridge:
- Prograde ($i \approx 0^\circ$): 158 targets.
- Polar ($i \approx 90^\circ$): 167 targets.
- Retrograde ($i \approx 180^\circ$): 159 targets.
- Intermediate Ladder: 117 targets spanning $10^\circ \le i \le 80^\circ$ (59 targets) and $100^\circ \le i \le 170^\circ$ (58 targets).

The inclination step between consecutive targets along the ladder in `hard.kttsp` is:
$$\Delta i_{\text{step}} \approx 1.196^\circ \approx 0.02088 \text{ rad}$$
At $v_{high} = 571.83 \text{ m/s}$, the plane change cost between adjacent ladder rungs is:
$$\Delta V_{\text{rung}} = 2(571.83)\sin\left(\frac{1.196^\circ}{2}\right) \approx 11.94 \text{ m/s}$$
Because $11.94 \text{ m/s} \ll 100.0 \text{ m/s}$, the high-altitude shell acts as an **inclination escalator**, allowing the spacecraft to traverse smoothly from $0^\circ \to 90^\circ \to 180^\circ$ using ordinary, sub-100 m/s standard transfers.

---

## 3. Physical Transfer Mechanics

### 3.1 Inter-Shell Exception Transfers: The 5 Hohmann Transitions

To connect the three disjoint low-altitude islands, the spacecraft must use radial transfers between the low shell ($r_1 = 3,745.0 \text{ km}$) and high shell ($r_2 = 15,000.0 \text{ km}$).

#### Hohmann Transfer Dynamics
- Transfer semi-major axis:
  $$a_t = \frac{r_1 + r_2}{2} = \frac{3,745.0 + 15,000.0}{2} = 9,372.5 \text{ km}$$
- Perigee velocity on transfer ellipse:
  $$v_{t1} = \sqrt{\mu \left(\frac{2}{r_1} - \frac{1}{a_t}\right)} = \sqrt{4.90487 \times 10^{12} \left(\frac{2}{3.745 \times 10^6} - \frac{1}{9.3725 \times 10^6}\right)} = 1,447.79 \text{ m/s}$$
- Perigee burn:
  $$\Delta v_1 = v_{t1} - v_{c1} = 1,447.79 - 1,144.43 = 303.36 \text{ m/s}$$
- Apogee velocity on transfer ellipse:
  $$v_{t2} = \sqrt{\mu \left(\frac{2}{r_2} - \frac{1}{a_t}\right)} = \sqrt{4.90487 \times 10^{12} \left(\frac{2}{15.0 \times 10^6} - \frac{1}{9.3725 \times 10^6}\right)} = 361.46 \text{ m/s}$$
- Apogee burn:
  $$\Delta v_2 = v_{c2} - v_{t2} = 571.83 - 361.46 = 210.37 \text{ m/s}$$
- Total Hohmann Delta-V:
  $$\Delta V_{\text{Hohmann}} = \Delta v_1 + \Delta v_2 = 303.36 + 210.37 = \mathbf{513.73 \text{ m/s}}$$
- Hohmann Transfer Duration:
  $$\text{TOF}_{\text{Hohmann}} = \pi \sqrt{\frac{a_t^3}{\mu}} = 40,702.4 \text{ s} \approx \mathbf{11.306 \text{ hours}} \approx \mathbf{0.4711 \text{ days}}$$

#### Why Exactly 5 Exceptions?
Notice that $\Delta V_{\text{Hohmann}} = 513.73 \text{ m/s} \le 600.0 \text{ m/s}$. The Hohmann transfer precisely fits within the exception budget. 

In graph theory terms, the low-altitude shell consists of 3 disconnected components $L_0, L_{90}, L_{180}$. The high-altitude shell $H$ is a single connected component that connects to all three. To traverse all targets in a single Hamiltonian path:
$$\text{Path: } L_0 \xrightarrow{\text{Exc 1}} H \xrightarrow{\text{Exc 2}} L_{90} \xrightarrow{\text{Exc 3}} H \xrightarrow{\text{Exc 4}} L_{180} \xrightarrow{\text{Exc 5}} H$$
Visiting 3 disconnected low-shell islands requires crossing the inter-shell boundary at least **5 times**. The problem's allowance of exactly 5 exception transfers with a $600.0 \text{ m/s}$ ceiling was deliberately designed around this minimum topological cut requirement.

```
       ========================================================================
       HIGH SHELL:   [H_prograde] ---> [H_ladder1] ---> [H_polar] ---> [H_ladder2] ---> [H_retrograde]
                          ▲                                 │    ▲                             │    ▲
                          │                                 │    │                             │    │
       Exceptions (5):  Exc 1                             Exc 2 Exc 3                        Exc 4 Exc 5
       (Hohmann ~514 m/s) │                                 │    │                             │    │
                          │                                 ▼    │                             ▼    │
       LOW SHELL:    [L_prograde]                       [L_polar]                         [L_retrograde]
       ========================================================================
```

---

### 3.2 Intra-Shell Transfers: Sub-12-Hour Mechanics ($\Delta V \le 100 \text{ m/s}$)

Inside either shell, how can a spacecraft achieve transfers in under 12 hours while remaining within $100.0 \text{ m/s}$?

#### 1. Density-Enabled Phase Proximity
In `hard.kttsp`:
- In the low-altitude prograde cluster, 150 tomatoes are distributed across the $360^\circ$ circle.
- The average angular separation between neighboring tomatoes is:
  $$\overline{\Delta \theta} = \frac{360^\circ}{150} = 2.4^\circ$$
- The orbital period is $T = 5.711 \text{ hours}$. In 1.0 hour, an orbit sweeps through $\Delta \theta_{\text{orb}} = \frac{1.0}{5.711} \times 360^\circ = 63.0^\circ$.
- For any departure epoch, several forward targets are positioned such that the natural Keplerian motion of the transfer ellipse intersects the target's trajectory with minimal geometric deflection.

#### 2. Vis-Viva Sensitivity & Phasing
The sensitivity of semi-major axis to an in-plane tangential impulse $\Delta v$ is:
$$\frac{da}{dv} = \frac{2 a v}{\mu} = \frac{2 a}{v_c}$$
- Low Shell ($a = 3,745 \text{ km}, v_c = 1,144 \text{ m/s}$):
  $$\frac{\Delta a}{\Delta v} \approx 6.54 \text{ km / (m/s)}$$
  A modest impulse of $\Delta v = 15.0 \text{ m/s}$ alters the semi-major axis by $\Delta a \approx 98.1 \text{ km}$.
- Orbital period sensitivity:
  $$\frac{dT}{da} = \frac{3}{2}\frac{T}{a} \approx 8.235 \text{ s / km}$$
- Hence, an impulse of only $15.0 \text{ m/s}$ changes the orbital period by:
  $$\Delta T = 98.1 \text{ km} \times 8.235 \text{ s/km} \approx 808 \text{ s} \approx 13.5 \text{ minutes per orbit}$$
Over a 3- to 6-hour arc, this period differential produces a rapid phase shift of several degrees, enabling precision rendezvous without long synodic waits.

#### 3. Empirical Sub-12-Hour Transfers
Exact multi-revolution Lambert queries using PyKep confirm this behavior:

**Low-Altitude Shell ($a \approx 3,745 \text{ km}, i \approx 0^\circ$):**
- From Tomato 823 at $t = 0$:
  - To Tomato 652: $\text{TOF} = 1.00 \text{ hour}$ ($0.0417 \text{ d}$), $\Delta V = \mathbf{11.89 \text{ m/s}}$.
  - To Tomato 619: $\text{TOF} = 1.00 \text{ hour}$ ($0.0417 \text{ d}$), $\Delta V = \mathbf{77.45 \text{ m/s}}$.
  - To Tomato 33: $\text{TOF} = 4.00 \text{ hours}$ ($0.1667 \text{ d}$), $\Delta V = \mathbf{30.59 \text{ m/s}}$.
  - To Tomato 96: $\text{TOF} = 4.00 \text{ hours}$ ($0.1667 \text{ d}$), $\Delta V = \mathbf{44.42 \text{ m/s}}$.
- From Tomato 652 at $t = 1.0 \text{ hour}$:
  - To Tomato 619: $\text{TOF} = 1.00 \text{ hour}$, $\Delta V = \mathbf{75.91 \text{ m/s}}$.
  - To Tomato 105: $\text{TOF} = 1.50 \text{ hours}$, $\Delta V = \mathbf{96.64 \text{ m/s}}$.
  - To Tomato 33: $\text{TOF} = 2.00 \text{ hours}$, $\Delta V = \mathbf{82.73 \text{ m/s}}$.
  - To Tomato 758: $\text{TOF} = 3.00 \text{ hours}$, $\Delta V = \mathbf{67.19 \text{ m/s}}$.

**High-Altitude Shell ($a \approx 15,000 \text{ km}, i \approx 90^\circ$):**
- From Tomato 2 at $t = 0$:
  - To Tomato 128: $\text{TOF} = 4.00 \text{ hours}$ ($0.1667 \text{ d}$), $\Delta V = \mathbf{60.00 \text{ m/s}}$.
  - To Tomato 421: $\text{TOF} = 8.00 \text{ hours}$ ($0.3333 \text{ d}$), $\Delta V = \mathbf{82.81 \text{ m/s}}$.
  - To Tomato 970: $\text{TOF} = 8.00 \text{ hours}$ ($0.3333 \text{ d}$), $\Delta V = \mathbf{82.78 \text{ m/s}}$.
  - To Tomato 756: $\text{TOF} = 10.00 \text{ hours}$ ($0.4167 \text{ d}$), $\Delta V = \mathbf{90.93 \text{ m/s}}$.
  - To Tomato 102: $\text{TOF} = 12.00 \text{ hours}$ ($0.5000 \text{ d}$), $\Delta V = \mathbf{99.43 \text{ m/s}}$.

---

## 4. Deconstructing the World Record: 272.712 Days vs. 1,871 Days Baseline

### 4.1 Why the Previous Baseline Took 1,871 Days

Analysis of `trial_large_halfday.json` ($T_{\text{finish}} = 1,871.72 \text{ days}$) isolates the bottlenecks:
1. **Excessive Time of Flight (96.8% of Mission)**:
   - Total flight time: $1,811.78 \text{ days}$.
   - Total waiting time: $59.94 \text{ days}$ (only 3.2%).
   - Mean leg duration: $1.783 \text{ days}$ ($42.78 \text{ hours}$).
   - High-to-high shell transfers: **$2.530 \text{ days}$ ($60.72 \text{ hours}$) per leg**.
   - Low-to-low shell transfers: **$0.653 \text{ days}$ ($15.68 \text{ hours}$) per leg**.
2. **Coarse Grid Quantization & Missed Phasing Arcs**:
   - The baseline solver evaluated flight times on coarse intervals (e.g. $[0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0] \text{ days}$).
   - In the high shell where $T = 1.91 \text{ days}$, missing the sub-12-hour direct arc forced the solver to choose multi-rev solutions spanning 1 to 3 full revolutions ($2.5 \text{ to } 5.0 \text{ days}$), bloating the schedule.
3. **Static Ordering**:
   - The sequence visited tomatoes in arbitrary phase order, requiring the spacecraft to wait out long synodic drift cycles to match true anomaly.

### 4.2 Why the World Record Achieves 272.712 Days

The world record of **272.712 days** on `hard.kttsp` (1,051 tomatoes, 1,050 transfers) corresponds to an average pace of:
$$\overline{\Delta t}_{\text{leg}} = \frac{272.712 \text{ days}}{1,050 \text{ legs}} = \mathbf{0.2597 \text{ days / rendezvous}} \approx \mathbf{6.233 \text{ hours / rendezvous}}$$

This pace is achieved through four primary mechanisms:

```
+--------------------------------------------------------------------------------------------------+
|                     MACRO-BUDGET BREAKDOWN FOR THE 272.712-DAY WORLD RECORD                      |
+------------------------------------+------------+------------------+-----------------------------+
| Mission Phase                      | Leg Count  | Mean Duration    | Subtotal Duration           |
+------------------------------------+------------+------------------+-----------------------------+
| Low Shell Intra-Cluster (0, 90, 180)| 447 legs   | ~0.12 d (2.9 h)  | ~53.6 days                  |
| High Shell Intra-Cluster & Ladder  | 598 legs   | ~0.36 d (8.6 h)  | ~215.3 days                 |
| Inter-Shell Hohmann Exceptions     | 5 legs     | ~0.47 d (11.3 h) | ~2.36 days                  |
+------------------------------------+------------+------------------+-----------------------------+
| TOTAL MISSION                      | 1,050 legs | 0.2597 d (6.23 h)| 271.3 - 272.7 days          |
+------------------------------------+------------+------------------+-----------------------------+
```

1. **Continuous "Rolling Rendezvous"**:
   With 450 tomatoes in the low shell and 601 in the high shell, an active spacecraft never needs to wait for a specific target to cycle into position. Instead, the solver dynamically selects the downstream tomato that is naturally entering alignment within the next 1 to 4 hours.
2. **Sub-12-Hour Lambert Arcs**:
   Low-shell transfers average 1.5 to 3.5 hours ($0.06 \text{ to } 0.15 \text{ days}$). High-shell transfers average 6 to 10 hours ($0.25 \text{ to } 0.42 \text{ days}$).
3. **Strict Shell-Partitioned Macro-Sequence**:
   The mission visits each of the 3 low-shell islands in a single sweep, connected by the 5 Hohmann exception transfers:
   $$\text{Low } 0^\circ \xrightarrow{\text{Exc 1}} \text{High } 0^\circ \xrightarrow{\text{Ladder 1}} \text{High } 90^\circ \xrightarrow{\text{Exc 2}} \text{Low } 90^\circ \xrightarrow{\text{Exc 3}} \text{High } 90^\circ \xrightarrow{\text{Ladder 2}} \text{High } 180^\circ \xrightarrow{\text{Exc 4}} \text{Low } 180^\circ \xrightarrow{\text{Exc 5}} \text{High } 180^\circ$$
   This prevents wasted cross-shell jumps and consolidates all expensive maneuvers into the 5 available exceptions.

---

## 5. Algorithmic Recommendations for Solver Optimization

1. **Topological Partitioning**:
   - Decompose `hard.kttsp` into 7 distinct topological sets:
     - $L_0, L_{90}, L_{180}$ (150 targets each, $a \approx 3,745 \text{ km}$).
     - $H_0, H_{90}, H_{180}$ (158, 167, 159 targets respectively, $a \approx 15,000 \text{ km}$).
     - $H_{\text{ladder1}}$ ($0^\circ \to 90^\circ$, 59 targets), $H_{\text{ladder2}}$ ($90^\circ \to 180^\circ$, 58 targets).
2. **Hard Pruning of Incompatible Pairs**:
   - Set $\Delta V = \infty$ for any transfer between low-shell clusters ($L_0 \leftrightarrow L_{90}$, $L_{90} \leftrightarrow L_{180}$, $L_0 \leftrightarrow L_{180}$) because $\Delta V_{\text{plane}} > 1,600 \text{ m/s}$.
   - Restrict candidate transitions between low and high shells strictly to coplanar pairs ($|\Delta i| \le 5^\circ$).
3. **Fine-Grained Short-TOF Grids**:
   - Replace coarse grids with dense sampling in the $[0.02, 0.40] \text{ day}$ ($0.5 \text{ to } 9.6 \text{ hours}$) window.
   - For low shell: test $\text{TOF} \in [0.03, 0.20] \text{ days}$ ($0.7 \text{ to } 4.8 \text{ hours}$).
   - For high shell: test $\text{TOF} \in [0.10, 0.45] \text{ days}$ ($2.4 \text{ to } 10.8 \text{ hours}$).
4. **Continuous Local Timing Compression**:
   - Once a feasible sequence is generated, apply 1D/2D local minimization to compress departure waits ($\Delta t_{\text{wait}} \to 0$) and shorten flight times down to the $100.0 \text{ m/s}$ boundary.
