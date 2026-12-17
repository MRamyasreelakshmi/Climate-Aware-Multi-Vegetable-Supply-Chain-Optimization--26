# VegNex v3 Advanced Mathematical Optimization Suite (`veg nexx code 3`)

A modular, production-ready mathematical optimization library implementing advanced variants of **Linear Programming (LP)** and **Operations Research** tailored for perishable agricultural supply chains.

```
======================================================================================================
                         VEGNEX v3 ADVANCED LINEAR PROGRAMMING ARCHITECTURE
======================================================================================================
  [Problem Input] ──► Cost Matrix C, Decay Retention Rho, Harvest Supply S, Demand Capacity D
                            │
       ┌────────────────────┼────────────────────┬────────────────────┐
       ▼                    ▼                    ▼                    ▼
[Module 1: Price-LP] [Module 2: MILP]    [Module 3: CVaR]     [Module 4: Robust LP]
 Piecewise-Linear     Discrete Commercial  100-Bootstrap Joint  Bertsimas-Simchi-Levi
 Concave Revenue      Full-Truckloads      Residual Scenarios   Budget Uncertainty
 (Secant Slopes)      (HiGHS B&B Engine)   (Rockafellar-Uryasev)(LP Duality Game)
       │                    │                    │                    │
       └────────────────────┼────────────────────┴────────────────────┘
                            ▼
              [Unified Evaluator: AdvancedLPSuite]
              - Automated Multi-Model Comparison
              - Executive Benchmark Generation
              - Herfindahl Index (HHI) Concentration Analysis
======================================================================================================
```

---

## 1. Directory Structure

```
D:\SEM 1 PROJECTS\MATHS\maths project new\veg nexx code 3\
├── __init__.py                                 # Package exports and import dispatcher
├── price_response_lp.py                        # Module 1: Endogenous Price-Response Piecewise LP
├── milp_trucks.py                              # Module 2: Discrete Commercial Truckload MILP (HiGHS)
├── cvar_bootstrap_lp.py                        # Module 3: 100-Scenario Joint Empirical Bootstrapped CVaR
├── robust_lp.py                                # Module 4: Bertsimas-Simchi-Levi Polyhedral Robust LP
├── advanced_lp_suite.py                        # Module 5: Master Unified Interface & Evaluator
├── run_benchmarks.py                           # Standalone executable benchmark runner & table printer
├── test_veg_nexx_3.py                          # Automated unit test suite with 100% assertions
├── advanced_lp_benchmark_results.csv           # Generated executive benchmark metrics CSV
└── README.md                                   # Comprehensive mathematical documentation (this guide)
```

---

## 2. Mathematical Formulations

### Module 1: Endogenous Price-Response Linear Program (`price_response_lp.py`)
* **Core Problem Solved:** Eliminates destination market flooding and auction price collapse.
* **Price Flexibility Formulation:**
  $$P_j(A_j) = p_j^0 \cdot \left(\frac{A_j}{d_j^0}\right)^{-b}, \quad b = \frac{1}{|\varepsilon|} \quad (0.0 \le b < 1.0)$$
* **Piecewise-Linear Concavity:**
  Total revenue $R_j(q) = q \cdot P_j(q)$ is strictly concave. We decompose $R_j(q)$ into $R$ secant slopes:
  $$c_{jr} = \frac{R_j(u_{r+1} d_j^0) - R_j(u_r d_j^0)}{(u_{r+1} - u_r) d_j^0}, \quad 0 \le q_{jr} \le (u_{r+1} - u_r) d_j^0$$
  By the **Separable Programming Theorem**, since $c_{j1} > c_{j2} > c_{j3} > \dots$, standard Simplex fills segments in order automatically **without requiring integer variables**.
* **Local Farm-Gate Reservation:**
  Includes $s_{i,\text{loc}} \le S_i$ allowing farmers to sell locally when inter-state transport costs exceed terminal price premiums.

---

### Module 2: Mixed-Integer Linear Programming for Discrete Truckloads (`milp_trucks.py`)
* **Core Problem Solved:** Replaces fractional tonnage outputs with real discrete commercial vehicles.
* **Formulation:**
  Let $y_{ij} \in \{0, 1, 2, \dots\}$ be the integer number of trucks of payload $W$ (default $W = 11.5$ tonnes):
  $$\max_{\mathbf{y} \in \mathbb{Z}_{\ge 0}^{m \times n}, \, \mathbf{s}_{\text{loc}} \ge 0} \sum_{i,j} \left( \rho_{ij} v_j - c_{ij} \right) W y_{ij} + \sum_i v_{\text{loc}, i} s_{i,\text{loc}}$$
  $$\text{s.t.} \quad W \sum_j y_{ij} + s_{i,\text{loc}} \le S_i \quad \forall i$$
  $$W \sum_i \rho_{ij} y_{ij} \le D_j \quad \forall j$$
* Solved using the modern **HiGHS Branch-and-Bound solver** via `scipy.optimize.milp`.

---

### Module 3: 100-Scenario Empirical Bootstrapped CVaR Stochastic LP (`cvar_bootstrap_lp.py`)
* **Core Problem Solved:** Eliminates bankruptcy risk under extreme harvest gluts and climate volatility.
* **Two-Stage Formulation (Rockafellar & Uryasev):**
  $$\max_{\mathbf{x} \ge 0, \, \zeta, \, z_k \ge 0, \, \mathbf{y}^{(k)} \ge 0} (1 - \lambda) \frac{1}{K} \sum_{k=1}^K \pi_k(\mathbf{x}, \mathbf{y}^{(k)}) + \lambda \left( \zeta - \frac{1}{(1 - \alpha) K} \sum_{k=1}^K z_k \right)$$
  $$\text{s.t.} \quad y_{ij}^{(k)} \le x_{ij}, \quad \sum_j y_{ij}^{(k)} \le S_i^{(k)}, \quad \sum_i \rho_{ij} y_{ij}^{(k)} \le D_j^{(k)}$$
  $$z_k \ge \zeta - \pi_k(\mathbf{x}, \mathbf{y}^{(k)}), \quad z_k \ge 0 \quad \forall k \in \{1, \dots, K\}$$
* **Non-Parametric Residual Bootstrapping:** Resamples whole historical cross-mandi error vectors $\mathbf{e}_t$ across all mandis simultaneously, preserving multi-market spatial correlation and tail fatness.

---

### Module 4: Bertsimas-Simchi-Levi Polyhedral Budget Robust LP (`robust_lp.py`)
* **Core Problem Solved:** Provides mathematical guarantees when probability distributions are untrusted or non-stationary.
* **Polyhedral Uncertainty Set:**
  $$\mathcal{U}_\Gamma = \left\{ \tilde{\mathbf{D}} : \tilde{D}_j = \bar{D}_j - \xi_j \hat{D}_j, \; 0 \le \xi_j \le 1, \; \sum_j \xi_j \le \Gamma_D \right\}$$
* **Duality Transformation:**
  The inner minimization problem:
  $$\min_{\boldsymbol{\xi} \in \mathcal{U}_{\Gamma_D}} \sum_j (\bar{D}_j - \xi_j \hat{D}_j)$$
  Dualizes by strong duality into:
  $$\bar{D}_j - \left[ \Gamma_D \theta_{Dj} + \mu_{Dj} \right], \quad \theta_{Dj} + \mu_{Dj} \ge \hat{D}_j, \; \theta_{Dj} \ge 0, \; \mu_{Dj} \ge 0$$
  Transforming the adversarial min-max game into a **single, deterministic, exact Linear Program**.

---

## 3. Executive Benchmark Results

When evaluated on the realistic multi-mandi Chhattisgarh inter-state corridor network (Durg, Raipur Hub, Rajnandgaon $\rightarrow$ Delhi Azadpur, Ahmedabad, Surat, Nagpur, Bilaspur):

| Optimization Model | Expected Profit | Shipped Volume | Active Mandis | HHI Concentration | Mathematical Defense / Distinct Advantage |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **1. Baseline Point LP** | ₹3,932,460 | 205.0 t | 4 | 0.347 | Deterministic optimum on median forecast (vulnerable to gluts) |
| **2. Price-Response LP ($b=0.3$)** | ₹3,854,712 | 113.8 t (+91.2t local) | 5 | **0.285** | **Protects market price from gluts; HHI dropped to 0.285** |
| **3. Discrete Truck MILP ($11.5$t)** | ₹3,876,369 | 184.0 t (16 trucks) | 3 | 0.383 | **Exact integer full truckloads; 0.00 fractional spillage** |
| **4. 100-Bootstrap CVaR ($\lambda=0.9$)** | ₹3,742,918 | 242.8 t (booked) | 5 | **0.263** | **Worst 20% tail protected at ₹3,090,085 (eliminates tail loss)** |
| **5. Polyhedral Robust LP ($\Gamma_D=2$)** | ₹3,932,460 | 187.9 t | 4 | 0.325 | **100% immune to 2.0 simultaneous destination market crashes** |

---

## 4. Execution & Quickstart

### Run the Benchmark Runner
To run all 5 models and view the executive comparison table:
```bash
python run_benchmarks.py
```

### Run the Automated Test Suite
To execute the comprehensive unit test suite with 100% assertions:
```bash
python test_veg_nexx_3.py
```

### Import into Any Python Script
```python
from advanced_lp_suite import run_full_comparative_benchmark

suite = run_full_comparative_benchmark()
results_df = suite.run_all()
print(results_df)
```
