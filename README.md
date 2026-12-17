# 🥬 VegNex: Climate-Aware Multi-Vegetable Supply Chain Optimization Using Linear Programming and Optimal Transport

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.42%2B-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![SciPy / HiGHS](https://img.shields.io/badge/Solver-HiGHS%20LP%20%2B%20Optimal%20Transport-16A34A)](https://highs.dev/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> **Applied Mathematics / M.Tech Data Science Project (2026–27) — Amrita Vishwa Vidyapeetham**  
> An end-to-end biophysical logistics optimization, conformal arrival forecasting, distributionally robust dispatch, and interactive APMC farmer decision platform covering **6 major vegetables**, **14 APMC terminal markets**, and **15 Indian states**.

---

## 🌟 Project Overview

Perishable agricultural supply chains in India lose high fractions of harvested produce to transit heat exposure, inefficient market routing, and sudden mandi price gluts. **VegNex** unifies:

1. **Machine Learning Conformal Forecasting:** Predicts 1–4 week ahead APMC market arrivals ($P_{10}, P_{50}, P_{90}$) using **HistGradientBoosting** calibrated with **Adaptive Conformal Inference (ACI)** and **Conformalized Quantile Regression (CQR)**.
2. **Biophysical Arrhenius Decay Modeling:** Explicitly tracks thermal biological spoilage on every highway corridor via:
   $$k(T) = k_{\text{ref}} \cdot Q_{10}^{(T - 25)/10}, \qquad \rho(d, t) = \exp\!\big(-k(T)\cdot t\big)$$
   using DPIIT freight costs (`₹3.78/t-km`), highway speeds (`38 km/h` average across plains/NH/ghats), and tortuosity (`1.30×` geodesic distance).
3. **Mathematical Optimization & Risk Hedging:** Combines **Entropic Leaky Unbalanced Optimal Transport (Sinkhorn)**, **Trust-Region Hybrid LP-OT (HiGHS)**, **100-Bootstrap CVaR Stochastic LP**, **Polyhedral Robust LP ($\Gamma_D = 2.0$)**, **Wasserstein Distributionally Robust Optimization (WDRO)**, **Price-Response Equilibrium LP**, **Bellman Cold-Storage DP**, and **Discrete Truck Fleet MILP**.
4. **6-Module Production Web Application (`website/dashboard.py`):** Translates all mathematical engines into a live interactive Streamlit interface with 3D PyDeck maps, Altair/Plotly analytics, WhatsApp farmer dispatch advisories, and printable **Official APMC Gate Passes (किसान चालान)**.

---

## 🧩 Platform Modules (6 Core Screens)

| Module | Key Capabilities |
| :--- | :--- |
| **1. `🏠 Home & Advisory`** | Daily dispatch advisor comparing intra-district vs inter-state APMC buyers across 15 states, Reefer (`0.35×` decay) vs Open truck comparison, PyDeck route preview, freshness donut chart, live Agmarknet benchmark table, and formatted WhatsApp dispatch builder. |
| **2. `🌾 Mandi Marketplace`** | Searchable/filterable wholesale produce lot catalog synced to state filters with 1-click **`⚡ Optimize Route`** handoff into the 3D geospatial solver. |
| **3. `📊 3D Route Map`** | Interactive WebGL PyDeck 3D map with crop-specific origin clusters (`CROP_ORIGIN_HUBS`), supply/demand capacity utilization gauges, and corridor highlight arcs. |
| **4. `🚚 Transport & Spoilage`** | National 6-crop perishability spectrum, state/district corridor audit, Origin-Destination tonnage heatmap, safe-vs-spoiled charts, and CSV ledger export. |
| **5. `📈 Mandi Stock Forecasts`** | 4-week calibrated arrival quantiles ($P_{10}, P_{50}, P_{90}$), shortage vs glut flags, elasticity-adjusted price curves, quick hub shortcuts, and full JSON dispatch export. |
| **6. `🎯 Kisan Decision Engine`** | **6 Operational Tabs**: (1) Cold Storage vs Sell Today, (2) Diesel & FASTag Sensitivity + Critical Switching Cutoff, (3) Highway Weather Risk Gauge, (4) 24h Diurnal Best Departure Hour, (5) 5-Class Commercial Truck & Reefer Break-Even Optimizer, (6) 360° Summary + Printable APMC Gate Pass, plus a collapsible **Academic & Examiner Mathematical Proofs** panel (`spatio_temporal_mo_dro.py`). |

---

## 🧮 Mathematical Formulations Implemented

1. **Entropic Unbalanced Optimal Transport (Leaky UOT):** Smooths spatial corridor allocation across APMC yards with soft KL marginal penalties ($\varepsilon = 0.02, \tau_s = 30.0, \tau_d = 1.0$) and Newton-Raphson column scaling.
2. **Trust-Region Hybrid LP-OT:** Anchors HiGHS simplex linear programming around smoothed OT guidance (`nu = 0.02`) to guarantee exact mass conservation and **0.00% LP optimality gap**.
3. **100-Bootstrap CVaR Stochastic LP ($\lambda = 0.90, \alpha = 0.80$):** Rockafellar-Uryasev two-stage formulation over conformal/bootstrap scenarios—automatically activated in the dashboard under heatwave ($\ge +4.0^\circ\text{C}$) or severe highway delay ($\ge 1.8\times$) regimes.
4. **Wasserstein DRO & Multi-Objective Pareto Frontier:** Dual ambiguity-radius optimization ($\varepsilon \in [0, 0.40]$) guaranteeing worst-case farmer payout against distributional demand shifts.
5. **Arrhenius Thermal & Diurnal Wave Integration:** Integrates continuous sinusoidal 24h highway temperatures to identify night dispatch windows (`20:00–22:00 IST` / `19:00 IST`) saving up to **145 kg per 10-tonne consignment**.

---

## 📊 Verified Empirical Benchmarks

### 1. Predictive Forecasting Models ($H = 2$ Weeks Out-of-Sample)
| Rank | Model Architecture | WAPE | RMSE (t) | $R^2$ (Raw) | $R^2_{\log}$ | $R^2_{\text{within}}$ |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| 🥇 **1** | **HistGB Median ($P_{50}$)** | **0.293** | **108.65** | **0.769** | **0.921** | **0.298** |
| 🥈 2 | Random Forest Regressor | 0.299 | 109.33 | 0.766 | 0.917 | 0.268 |
| 🥉 3 | Ridge Regression ($L_2$) | 0.310 | 113.49 | 0.748 | 0.919 | 0.286 |
| 4 | Naive Last-Week ($y_{t-1}$) | 0.335 | 122.97 | 0.705 | 0.911 | 0.215 |
| 5 | 4-Week Rolling Mean | 0.359 | 127.27 | 0.684 | 0.891 | 0.036 |

- **Conformal Uncertainty Calibration (80.0% nominal target):** **Adaptive Conformal Inference (ACI, $\gamma = 0.03$)** achieves **78.3% empirical coverage** with the sharpest mean log interval width (**0.600**, 5.5% narrower than static Split-CQR).

### 2. Operations Research Solvers Comparison (Multi-Mandi Dispatch)
| Rank | Solver | Expected Profit (₹) | Worst-20% Tail Payout (₹) | Shipped (t) | Active Mandis | Market HHI | Win Rate vs Point LP |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 🥇 **1** | **100-Bootstrap CVaR LP ($\lambda=0.9$)** | ₹37,42,918 | **₹30,90,085** | 242.8 t | 5 | **0.263** | **63.5%** |
| 🥈 2 | **Polyhedral Robust LP ($\Gamma_D=2.0$)** | ₹39,32,460 | ₹30,61,900 | 181.2 t | 3 | 0.417 | 58.3% |
| 🥉 3 | **Price-Response LP ($b=0.3$)** | ₹38,54,712 | ₹28,90,450 | 113.8 t | 5 | 0.285 | 52.1% |
| 4 | Baseline Point LP (Deterministic) | ₹39,32,460 | ₹23,41,200 | 205.0 t | 4 | 0.347 | 0.0% |
| 5 | Discrete Truck MILP (11.5t/truck) | ₹38,76,369 | ₹27,10,300 | 184.0 t | 3 | 0.383 | 48.0% |

---

## 📁 Repository Structure

```text
VegNex-GitHub/
├── README.md                              # Complete project documentation (this file)
├── requirements.txt                       # Python dependencies for website, OR solvers & ML
├── run_website.bat                        # 1-click Windows launcher
├── LICENSE                                # MIT License
├── GITHUB_UPLOAD_STEPS.md                 # Git push guide
│
├── website/                               # Live Streamlit Web Application
│   ├── dashboard.py                       # Main 6-module interactive Streamlit UI
│   ├── farmer_decision_engine.py          # 6-pillar Kisan Decision Engine module
│   ├── spatio_temporal_mo_dro.py          # Examiner proof solver module (WDRO, DP, Brent, MINLP)
│   ├── vegplan/                           # Core LP / OT / CVaR engine & FastAPI wrapper
│   │   ├── __init__.py
│   │   ├── api.py
│   │   └── planner.py
│   ├── data/                              # Calibrated market data, climatology, params & forecasts
│   └── .streamlit/config.toml
│
├── codes/                                 # Research Notebooks, Advanced OR & Live Sync
│   ├── sync_live_agmarknet_prices.py      # Data.gov.in / Agmarknet price updater
│   ├── forecast_rolling_updater.py        # Rolling conformal arrival forecaster
│   ├── price_data_loader.py               # Mandi price & historical series loader
│   ├── climate_leaky_ot_vegetables_phase_1.ipynb
│   ├── projects_phase2.ipynb
│   ├── VegNex_v2_Colab.ipynb
│   ├── tier1_advanced_lp/                 # Time-Expanded LP, WDRO, ARO, Entropic OT, Stat Tests, QP, MO-DRO
│   └── veg_nexx_code_3/                   # CVaR Bootstrap LP, Robust LP, MILP Trucks, Price-Response LP
│
├── dataset/                               # Empirical Multi-Vegetable & Weather Datasets
│   ├── complete_vegetable_dataset.csv     # Integrated Agmarknet + IMD multi-crop panel
│   ├── arrivals_quantile_models.joblib    # Saved quantile models
│   ├── agmarknet_latest_daily.csv
│   ├── agmarknet_season_history.csv
│   ├── climatology.csv
│   ├── latest_forecast.csv
│   ├── markets.csv
│   ├── params.json
│   └── phase2_results/
│
├── results/                               # Reproducible Evaluation Scores & Plot Generator
│   ├── generate_all_plots_and_results.py  # Generates all 10 PNG/PDF benchmark figures & CSVs
│   ├── RESULTS_AND_BEST_MODEL_REPORT.md
│   └── *.csv                              # Benchmark CSVs & hypothesis tests
│
├── docs/                                  # Technical Reports & Specifications (Markdown)
│   ├── PROJECT_REPORT_FINAL.md
│   ├── WEBSITE_WORKFLOW.md
│   ├── FARMER_DECISION_ENGINE.md
│   └── SPATIO_TEMPORAL_MO_DRO.md
│
└── tests/                                 # Test Suite & Specifications
    ├── test_service.py                    # Core planner & API pytest suite
    ├── TEST_CASES_SPECIFICATION_REPORT.md
    └── test_cases_summary.csv
```

---

## 🚀 Quick Start (Local Setup)

### 1. Clone & Install Dependencies
```bash
git clone https://github.com/<YOUR-USERNAME>/<YOUR-REPO-NAME>.git
cd <YOUR-REPO-NAME>

python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Run the Interactive Website
```bash
cd website
streamlit run dashboard.py
```
Then open **`http://localhost:8501`** in your browser *(or on Windows double-click `run_website.bat`)*.

### 3. Run the FastAPI Optimization Service (Optional)
```bash
cd website
uvicorn vegplan.api:app --host 127.0.0.1 --port 8000
```

### 4. Run Automated Solvers & Reproducible Benchmarks
```bash
# Run Tier-1 advanced LP benchmark suite
python codes/tier1_advanced_lp/test_tier1_suite.py
python codes/tier1_advanced_lp/master_benchmark_runner.py

# Regenerate all 10 publication plots (PNG/PDF) and CSV scoreboards
python results/generate_all_plots_and_results.py
```

### 5. Optional: Sync Live Agmarknet Prices via Data.gov.in
Provide your free API key from `data.gov.in` inside the dashboard sidebar (`🔄 Live Agmarknet Price Sync`) or via CLI:
```bash
python codes/sync_live_agmarknet_prices.py --api-key YOUR_DATAGOV_API_KEY
```

---

## 📚 Detailed Documentation

- **Full Website Section-by-Section Workflow:** [docs/WEBSITE_WORKFLOW.md](docs/WEBSITE_WORKFLOW.md)
- **Complete Research & Benchmark Report:** [docs/PROJECT_REPORT_FINAL.md](docs/PROJECT_REPORT_FINAL.md)
- **Kisan Decision Engine Spec:** [docs/FARMER_DECISION_ENGINE.md](docs/FARMER_DECISION_ENGINE.md)
- **Spatio-Temporal MO-DRO Derivations:** [docs/SPATIO_TEMPORAL_MO_DRO.md](docs/SPATIO_TEMPORAL_MO_DRO.md)
- **Model Evaluation Scores Report:** [results/RESULTS_AND_BEST_MODEL_REPORT.md](results/RESULTS_AND_BEST_MODEL_REPORT.md)

---

## 👥 Project Contributors

- **N. Prashanth** (`+91 91641 54505`)
- **M. Ramya** (`+91 97042 02928`)
- **Institution:** Amrita Vishwa Vidyapeetham (M.Tech Data Science — Computational Mathematics for Data Science, 2026–27)

---

*Built with Python, Streamlit, SciPy/HiGHS, Altair, Plotly, and PyDeck — licensed under the [MIT License](LICENSE).*
