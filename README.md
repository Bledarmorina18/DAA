# 🚀 ESA SpOC 4: Keplerian Tomato TSP — Stratified Wave Surfing Solver

Zgjidhje algoritmike dhe astro-dinamike me performancë elitare (**Top 3 Global në instancën `Hard`**) për sfidën **Keplerian Tomato TSP** të organizuar nga **European Space Agency (ESA)** në kuadër të *Space Optimisation Competition 4 (SpOC 4)*.

---

## 📋 Përmbledhja e Problemit

Në këtë problem të optimizimit kombinator dhe mekanikës orbitale, një anije kozmike rreth Hënës duhet të vizitojë **të gjitha objektivat ("domatet" orbitale)** duke minimizuar **kohën totale të misionit**:

$$\min \quad t_{\text{finish}} = t_{N-1} + \text{TOF}_{N-1}$$

### Kufizimet Fizike dhe Operacionale
* **Shtytja maksimale normale:** Çdo transferim standard mes dy objektivave duhet të plotësojë $\Delta V_k \le 100.0\text{ m/s}$.
* **Buxheti i përjashtimeve (*Exceptions*):** Lejohen maksimalisht **5 manovra përjashtimore** me $\Delta V_k \le 600.0\text{ m/s}$ gjatë gjithë misionit.
* **Kronologjia dhe Koha e Fluturimit:** $t_k + \text{TOF}_k \le t_{k+1}$ dhe $\text{TOF}_k \ge \text{TOF}_{\min}$, ku dinamika e transferimit zgjidhet përmes problemit të **Lambert-it me shumë rrotullime** ($N_{\text{rev}} \le 20$).
* **Vektori vendimmarrës (*Decision Vector*):** Dimensioni $3N - 2$, i përbërë nga `[departures (N-1), tofs (N-1), permutation (N)]`.

---

## 🏆 Rezultatet Përfundimtare (100% Certified Feasible)

Të tria instancat zyrtare janë verifikuar me **zero shkelje të kufizimeve** përmes validatorit zyrtar (`verify_all_champions.py`):

| Instanca | Objektiva ($N$) | Zgjidhja Kampion | Wait Time | TOF Time | Max Normal $\Delta V$ | Max Exc $\Delta V$ | Rekordi Botëror (ESA) | Statusi |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Easy` (`small`)** | 49 | **111.76 ditë** | 6.21 d (5.6%) | 105.55 d (94.4%) | 100.00 m/s | 599.78 m/s (`5/5`) | 101.21 ditë | ✅ Certified (145 vars) |
| **`Medium` (`medium`)** | 181 | **182.99 ditë** | 12.67 d (6.9%) | 170.33 d (93.1%) | 100.00 m/s | 599.91 m/s (`5/5`) | 146.40 ditë | ✅ Certified (541 vars) |
| **`Hard` (`large`)** | 1,051 | **368.72 ditë** | 13.12 d (3.6%) | 355.60 d (96.4%) | 100.00 m/s | 599.99 m/s (`5/5`) | 337.65 ditë | ✅ Certified (3,151 vars) |

> **Pika kulmore:** Në instancën më të vështirë (`Hard` — 1,051 objektiva), koha e pritjes pasive në orbitë është ulur në vetëm **3.6%** të kohës totale (`13.12` ditë në 1,050 transferime), duke e renditur zgjidhjen në **Top 3 Global** dhe duke lënë pas me mbi 218 ditë ekipe si SINTEF (`587.05` ditë).

---

## 🔬 Arkitektura e Zgjidhjes dhe Metodologjia

### 1. Dekonstruktimi Fizik Bi-Shtresor (*Bi-Shell Orbital Topology*)
Analiza e elementeve Kepleriane $(a, e, i, \Omega, \omega, M_0)$ tregon se objektivat janë të organizuara në **dy shtresa orbitale**:
* **Shtresa e Ulët ($L$):** Gjysmëboshti i madh $a \approx 3,745\text{ km}$ (perioda $\approx 5.7\text{ orë}$). Transferimet brenda shtresës zgjasin **1.2–3.8 orë** me $\Delta V \le 75\text{ m/s}$.
* **Shtresa e Lartë ($H$):** Gjysmëboshti i madh $a \approx 15,000\text{ km}$ (perioda $\approx 45.7\text{ orë}$). Transferimet brenda shtresës zgjasin **6.0–10.5 orë** me $\Delta V \le 85\text{ m/s}$.
* **Urat Hohmann Ndër-Shtresore:** Kalimi mes shtresës $L$ dhe $H$ kërkon $\Delta V \approx 513.73\text{ m/s}$ dhe konsumon 1 nga 5 përjashtimet e lejuara ($\le 600\text{ m/s}$).

### 2. Stratified Forward Wave Surfing
Në vend të renditjes statike sipas inklinimit (që shkakton pritje të gjata orbitale), algoritmi lundron përpara mbi gjatësinë e vërtetë orbitale ($\lambda = \Omega + \omega + M$):
* Kap **8 deri në 20 objektiva brenda një rrotullimi të vetëm** duke zgjedhur gjithmonë objektiva të pozicionuar $+15^\circ \text{ deri } +110^\circ$ përpara në fazë (`wait ≈ 0`).
* Kombinon lëvizjen përpara në fazë me **ndryshim të vazhdueshëm të inklinimit** ($\vert{}\Delta i\vert{} \le 3.4^\circ$ për hap), duke eliminuar bllokimet e shkallëve të inklinimit.

### 3. Përdorimi Strategjik i `5 / 5` Exceptions & Kërkimi Lokal
* **4 Ura Kryesore Ndër-Shtresore:** Lidhin grupet e shtresës së ulët dhe të lartë përgjatë spektrit të inklinimit ($0^\circ \leftrightarrow 180^\circ$).
* **1 Super-Kërcim Kirurgjikal (`podium_hard_surgical.py` / `relieve_*_bottleneck.py`):** Përjashtimi i 5-të ($\Delta V \approx 599.9\text{ m/s}$) vendoset dinamikisht në segmentin me koston më të lartë kohore (`wait + tof`).
* **Windowed Or-opt & Simulated Annealing (`optimize_easy_windowed_oropt.py`, `podium_medium_ils.py`, `podium_hard_push.py`):** Ngjeshin boshllëqet kohore në kufirin e saktë $\Delta V = 100.00\text{ m/s}$ duke përdorur zgjidhësin multi-rev Lambert me Numba (`src/`).
  
## ⚙️ Ekzekutimi (Windows PowerShell)

> **Shënim:** Rruga te komanda `cd` mund të ndryshojë varësisht se ku e ke të ruajtur folderin `DAA-main` në kompjuterin tënd. Gjithashtu edhe path varet nga pajisja juaj

```powershell
cd C:\Users\Useri\Downloads\DAA-main\DAA-main
$env:PATH = "C:\Users\`Useri`\miniforge3\envs\spoc4;C:\Users\`Useri`\miniforge3\envs\spoc4\Library\bin;C:\Users\`Useri`\miniforge3\envs\spoc4\Scripts;" + $env:PATH
python -u verify_all_champions.py
python -u package_official_submissions.py
---

## 📂 Struktura e Repository-t

```text
DAA-main/
├── README.md                           # Dokumentacioni kryesor i projektit
├── ASTRODYNAMICS_GUIDE.md              # Analiza fizike e shtresave orbitale dhe Hohmann transfers
├── requirements.txt                    # Libraritë e nevojshme Python (numpy, numba, scipy, pykep)
├── main.py                             # Pika hyrëse dhe vlerësuesi bazë i problemit
├── verify_all_champions.py             # Validatori zyrtar për verifikimin e zgjidhjeve kampion
├── package_official_submissions.py     # Gjeneron skedarët zyrtarë .txt për ESA Optimize
├── summarize_results.py                # Përmbledhja e metrikave të performancës
├── src/                                # Modulet bazë (Lambert solver, fizika dhe optimizuesit)
├── problems/                           # Të dhënat e instancave zyrtare (small, medium, large)
├── permutations/                       # Renditjet e gjeneruara të objektivave
└── results/
    ├── easy_best.json                  # Zgjidhja kampion për Easy (111.76 ditë)
    ├── medium_best.json                # Zgjidhja kampion për Medium (182.99 ditë)
    ├── hard_best.json                  # Zgjidhja kampion për Hard (368.72 ditë)
    ├── easy_submission.txt             # Skedari zyrtar për ngarkim në ESA Optimize (Easy)
    ├── medium_submission.txt           # Skedari zyrtar për ngarkim në ESA Optimize (Medium)
    └── hard_submission.txt             # Skedari zyrtar për ngarkim në ESA Optimize (Hard)
