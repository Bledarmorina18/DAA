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
Në vend të renditjes statike sipas inklinimit (që
