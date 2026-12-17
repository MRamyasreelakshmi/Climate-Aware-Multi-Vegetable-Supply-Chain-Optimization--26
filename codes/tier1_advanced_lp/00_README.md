# VegNex Tier 1 & Tier 2 Advanced Mathematical Research Suite
**Directory**: `tier1_advanced_lp/`

This directory contains standalone, production-grade, mathematically rigorous optimization modules implementing the Tier 1 and Tier 2 algorithmic research upgrades for the **VegNex** climate-aware agricultural supply chain platform.

---

## Architecture & Module Summary

| Module | Filename | Paradigm | Solver / Method | Core Problem Solved |
|---|---|---|---|---|
| **01** | `01_dynamic_time_expanded_lp.py` | Time-Expanded Multi-Period Network Flow LP | `scipy.optimize.linprog(method='highs')` | Dynamic inventory arbitrage: **"Ship now vs hold in cold storage?"** under weekly price fluctuations and storage spoilage decay. |
| **02** | `02_wasserstein_dro_lp.py` | Wasserstein Distributionally Robust Optimization (DRO) | Exact LP Dual via Kantorovich-Rubinstein Duality | Hedges against out-of-sample climate shocks using an infinite-dimensional ambiguity ball $\{P : W_1(P, \hat{P}_N) \le \varepsilon\}$ centered on empirical error residuals. |
| **03** | `03_adjustable_robust_recourse_lp.py` | Adjustable Robust Optimization (ARO) with Recourse | Exact Duality over Bertsimas $\Gamma$-Budget Uncertainty | Fixes static over-conservatism by allowing wait-and-see recourse: procurement is contracted here-and-now; routing adjusts after yield shocks hit. |
| **04** | `04_multicommodity_entropic_ot.py` | Coupled Multi-Commodity Entropic Optimal Transport | Coupled Sinkhorn-Bregman Projections | Allocates shared interstate highway corridor capacities across 6 competing crops, automatically prioritizing high-decay vegetables (Tomato) on fast routes. |
| **05** | `05_statistical_evaluation_tests.py` | Rigorous Statistical Hypothesis Testing | Harvey-Leybourne-Newbold DM Test, Wilcoxon, Cohen's $d$, Bootstrap CI | Provides formal econometric validation proving predictive and stochastic LP superiority are statistically significant ($p < 0.01$). |
| **06** | `06_spatial_price_equilibrium_qp.py` | Samuelson / Takayama-Judge Spatial Price Equilibrium | Convex Quadratic Program (QP) via `trust-constr` with exact Hessian | Solves endogenous market-clearing wholesale prices ($P_j = a_j - b_j y_j$) and spatial arbitrage spreads ($P_j^* - c_i^* = t_{ij}$). |

---

## Detailed Mathematical Formulations

### Module 01: Time-Expanded Dynamic Network LP with Storage
- **Decision Variables**:
  - $x_{ijt} \ge 0$: Tonnage dispatched from hub $i$ to mandi $j$ on day $t$.
  - $I_{it} \ge 0$: Inventory held at origin cold hub $i$ at the end of day $t$.
  - $y_{jt} \ge 0$: Tonnage sold at mandi $j$ on day $t$.
- **Inventory Transition with Spoilage**:
  $$I_{i,t} = (1 - \delta_{\text{store}, i}) I_{i, t-1} + S_{i,t} - \sum_{j} x_{ijt}$$
- **Mandi Arrival Flow with Highway Lag $\tau_{ij}$ and Spoilage $\rho_{ij}$**:
  $$y_{jt} \le \sum_{i : t \ge \tau_{ij}} (1 - \rho_{ij}) x_{i, j, t - \tau_{ij}}$$
- **Objective**:
  $$\max \sum_{t=1}^T \sum_{j} P_{jt} y_{jt} - \sum_{t=1}^T \sum_{i,j} c_{ij} x_{ijt} - \sum_{t=1}^T \sum_{i} h_i I_{it}$$

---

### Module 02: Wasserstein Distributionally Robust Optimization (DRO)
- **Wasserstein Ambiguity Ball**:
  $$\mathcal{P}_\varepsilon = \left\{ P \in \mathcal{M}(\Xi) : W_1(P, \hat{P}_N) \le \varepsilon \right\}$$
- **Exact Linear Program Dual Reformulation**:
  $$\min_{x, \lambda \ge 0, s_k \ge 0} \lambda \varepsilon + \frac{1}{N} \sum_{k=1}^N s_k + \sum_{i,j} c_{ij} x_{ij}$$
  $$\text{s.t.} \quad s_k \ge \sum_j p_j \left( D_{j,k} - \sum_i (1 - \rho_{ij}) x_{ij} \right) \quad \forall k \in \{1..N\}$$
  $$\lambda \ge \max_j p_j, \quad \sum_j x_{ij} \le S_i$$

---

### Module 03: Adjustable Robust Optimization (ARO) with Recourse
- **Bertsimas Budget-of-Uncertainty**:
  $$\mathcal{U}_\Gamma = \left\{ \xi \in \mathbb{R}_+^M : 0 \le \xi_i \le \hat{d}_i, \sum_{i=1}^M \frac{\xi_i}{\hat{d}_i} \le \Gamma \right\}$$
- **Primal-Dual Recourse Master LP**:
  $$\max_{y \ge 0, z_0 \ge 0, z_i \ge 0, v_j \ge 0} \sum_{i,j} \left( P_j (1 - \rho_{ij}) - c_{ij} \right) y_{ij} - \sum_j \text{pen}_j v_j - \left( z_0 \Gamma + \sum_i z_i \hat{d}_i \right)$$
  $$\text{s.t.} \quad \frac{1}{\bar{S}_i} \sum_j y_{ij} - \frac{z_0}{\hat{d}_i} - z_i \le 0 \quad \forall i$$
  $$\sum_i (1 - \rho_{ij}) y_{ij} + v_j \ge D_j \quad \forall j$$

---

### Module 04: Multi-Commodity Entropic Optimal Transport (Coupled Sinkhorn)
- **Coupled Gibbs Formulation**:
  $$\Pi_{ij}^k = \exp\left( \frac{u_i^k + v_j^k - C_{ij}^k - W_{ij}}{\varepsilon} \right)$$
- **Alternating Bregman Updates**:
  1. Row scaling: $u_i^k \leftarrow u_i^k + \varepsilon \log(a_i^k / \sum_j \Pi_{ij}^k)$
  2. Column scaling: $v_j^k \leftarrow v_j^k + \varepsilon \log(b_j^k / \sum_i \Pi_{ij}^k)$
  3. Shared capacity projection: $W_{ij} \leftarrow \max\left(0, W_{ij} + \gamma \left( \sum_k \Pi_{ij}^k - U_{ij} \right)\right)$

---

### Module 05: Rigorous Statistical Hypothesis Testing Suite
- **Harvey-Leybourne-Newbold Diebold-Mariano Test**:
  $$\text{DM}^* = \text{DM} \cdot \sqrt{\frac{T + 1 - 2h + h(h-1)/T}{T}} \sim t_{T-1}$$
- **Wilcoxon Signed-Rank Test**:
  $$W^+ = \sum_{d_w > 0} \text{Rank}(|d_w|), \quad Z = \frac{W^+ - \frac{N(N+1)}{4}}{\sqrt{\frac{N(N+1)(2N+1)}{24}}}$$
- **Cohen's $d$ Effect Size**:
  $$d = \frac{\bar{d}}{s_d}$$

---

### Module 06: Samuelson / Takayama-Judge Spatial Price Equilibrium
- **Net Social Payoff Quadratic Program**:
  $$\max_{x_i, y_j, x_{ij} \ge 0} \text{NSP} = \sum_{j=1}^N \left( a_j y_j - \frac{1}{2} b_j y_j^2 \right) - \sum_{i=1}^M \left( \alpha_i x_i + \frac{1}{2} \beta_i x_i^2 \right) - \sum_{i,j} t_{ij} x_{ij}$$
  $$\text{s.t.} \quad \sum_j x_{ij} \le x_i, \quad \sum_i (1 - \rho_{ij}) x_{ij} \ge y_j$$
- **Arbitrage Verification**:
  $$x_{ij}^* > 0 \implies P_j^*(y_j^*) - c_i^*(x_i^*) = t_{ij}$$

---

## How to Run

### Run Master Benchmark Suite
```bash
python tier1_advanced_lp/master_benchmark_runner.py
```

### Run Automated Unit Tests (100% Passing)
```bash
python tier1_advanced_lp/test_tier1_suite.py
```

### Run Any Module Individually
```bash
python tier1_advanced_lp/01_dynamic_time_expanded_lp.py
python tier1_advanced_lp/02_wasserstein_dro_lp.py
python tier1_advanced_lp/03_adjustable_robust_recourse_lp.py
python tier1_advanced_lp/04_multicommodity_entropic_ot.py
python tier1_advanced_lp/05_statistical_evaluation_tests.py
python tier1_advanced_lp/06_spatial_price_equilibrium_qp.py
```
