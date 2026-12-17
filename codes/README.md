# 💻 Codebase & Algorithm Modules

This directory contains all core mathematical optimization engines, research Jupyter notebooks, backend services, and test suites for the **VegNex** framework.

---

## 🗂️ Directory & File Structure

```
codes/
├── climate_leaky_ot_vegetables_phase_1.ipynb   # Phase 1: Research, baseline LP & Sinkhorn OT
├── projects_phase2.ipynb                       # Phase 2: Conformal prediction & CVaR experiments
├── vegplan/                                    # Core Python optimization package
│   ├── __init__.py                             # Package exports (Planner, PlanError)
│   ├── planner.py                              # Mathematical engines (LP, OT, Hybrid, CVaR)
│   └── api.py                                  # FastAPI REST backend endpoints
├── tests/                                      # Automated validation test suite
│   ├── test_service.py                         # Unit tests for planner solver & data lookups
│   └── test_advisory.py                        # Multi-state routing & price test verification
├── apply_dashboard_fixes.py                    # Patch & verification helper script
└── requirements.txt                            # Python environment dependencies
```

---

## 🔬 Core Algorithms (`vegplan/planner.py`)

### 1. `Planner` Class
The central optimization controller supporting 4 distinct mathematical paradigms:
* **`method="hybrid"` (Default)**: Trust-region regularized formulation coupling exact Simplex LP with an entropic optimal transport reference plan. Ensures **0.00% LP gap** with stable highway corridor loading.
* **`method="cvar"`**: Two-stage stochastic linear program using Rockafellar-Uryasev formulation over conformal arrival quantile realizations ($\tau \in \{0.10, 0.50, 0.90\}$) to hedge against extreme downside supply shocks.
* **`method="ot"`**: Unbalanced entropic optimal transport solved via Sinkhorn-Knopp matrix scaling iterations with soft KL marginal penalties.
* **`method="lp"`**: Classical primal-dual Simplex linear programming solving median arrival forecasts.

### 2. Spoilage Kinetics (`calc_arrhenius_loss`)
Implements first-order chemical degradation kinetics using crop-specific activation energies ($E_a$), pre-exponential rate constants ($A$), and corridor temperature integration with $1.30\times$ road tortuosity.

---

## 📓 Research Jupyter Notebooks

1. **[`climate_leaky_ot_vegetables_phase_1.ipynb`](file:///D:/SEM%201%20PROJECTS/MATHS/maths%20project%20new/codes/climate_leaky_ot_vegetables_phase_1.ipynb)**
   * Exploratory data analysis on 2022–2024 Agmarknet arrivals.
   * Derivation of the "Leaky" Sinkhorn formulation with mass loss.
   * Initial corridor flow visualizations across 14 APMC mandis.

2. **[`projects_phase2.ipynb`](file:///D:/SEM%201%20PROJECTS/MATHS/maths%20project%20new/codes/projects_phase2.ipynb)**
   * Season-stratified Conformal Quantile Regression (CQR) training and calibration.
   * Rockafellar-Uryasev CVaR stochastic optimization formulation and backtest.
   * Multi-commodity shared refrigerated truck fleet bottleneck simulation.
   * Numerical convergence sweeps ($\epsilon$-gap, Jensen's gap).

---

## 🧪 Running the Test Suite

To run all automated verification tests:
```powershell
python -m pytest codes/tests/test_service.py -v
python codes/tests/test_advisory.py
```
