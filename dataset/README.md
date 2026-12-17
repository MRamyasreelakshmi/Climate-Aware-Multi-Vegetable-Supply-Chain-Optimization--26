# 📂 Dataset & Empirical Parameters

This directory contains all raw data, calibrated biophysical parameters, Agmarknet mandi arrivals, IMD climatology records, and backtest results for the **VegNex Perishable Supply Chain Optimization System**.

---

## 🗂️ File Inventory & Descriptions

### 1. Mandi Arrivals & Historical Market Data
* **[`complete_vegetable_dataset.csv`](file:///D:/SEM%201%20PROJECTS/MATHS/maths%20project%20new/dataset/complete_vegetable_dataset.csv)**
  * **Source**: Government of India Agmarknet agricultural marketing portal (2022–2024).
  * **Contents**: Daily and weekly arrival volumes (tonnes) and modal wholesale prices (₹/quintal) across major vegetable-producing districts and terminal consumption hubs in India.
  * **Covered Commodities**: Tomato, Onion, Potato, Cauliflower, Cabbage, Brinjal, and Ginger.

* **[`markets.csv`](file:///D:/SEM%201%20PROJECTS/MATHS/maths%20project%20new/dataset/markets.csv)**
  * **Description**: Geospatial coordinate catalog for the 14 core APMC wholesale mandis spanning 15 Indian states.
  * **Columns**: `market_name`, `state`, `latitude`, `longitude`, `market_type` (Origin Aggregation Hub vs. Terminal Consumption Hub), `daily_handling_capacity_t`.

### 2. Conformal Quantile Forecasts & Pretrained Models
* **[`latest_forecast.csv`](file:///D:/SEM%201%20PROJECTS/MATHS/maths%20project%20new/dataset/latest_forecast.csv)**
  * **Description**: Season-stratified conformal quantile regression arrival forecasts generated across 1-week, 2-week, and 4-week planning horizons.
  * **Quantiles**: $\tau \in \{0.10, 0.50, 0.90\}$ with empirical 80% calibration coverage ($\lambda = 1.12$).
* **[`arrivals_quantile_models.joblib`](file:///D:/SEM%201%20PROJECTS/MATHS/maths%20project%20new/dataset/arrivals_quantile_models.joblib)**
  * **Description**: Serialized LightGBM / Gradient Boosting Quantile Regressors trained on historical Agmarknet lag series, seasonal harmonics, and weather indices.

### 3. Biophysical Climatology & Parameters
* **[`climatology.csv`](file:///D:/SEM%201%20PROJECTS/MATHS/maths%20project%20new/dataset/climatology.csv)**
  * **Source**: India Meteorological Department (IMD) historical climatology.
  * **Contents**: District-wise monthly baseline ambient temperatures ($T_{\text{ambient}}$ in °C) and relative humidity along major national highway freight corridors.
* **[`params.json`](file:///D:/SEM%201%20PROJECTS/MATHS/maths%20project%20new/dataset/params.json)**
  * **Description**: Calibrated constants for physical logistics and biochemical degradation:
    * **Arrhenius Degradation**: Activation energies $E_a$, pre-exponential factors $A$, reference shelf-life at $20^\circ\text{C}$, and temperature sensitivity coefficients ($Q_{10} \approx 2.0$).
    * **Freight Logistics**: National highway freight rate of **₹3.78 per tonne-km** (DPIIT 2025 logistics study) and reference truck speed of **38 km/h** with 1.30 highway tortuosity factor.
    * **Commodity Benchmark Values**: Base market valuations per tonne for calculating economic loss.

### 4. Phase 2 Experimental Results & Backtest Logs
* **[`phase2_results/`](file:///D:/SEM%201%20PROJECTS/MATHS/maths%20project%20new/dataset/phase2_results)**
  * **`backtest_cases.csv`**: Detailed weekly route allocations across 16 historical shock test weeks.
  * **`backtest_summary.csv`**: Out-of-sample financial realization comparing Deterministic LP, Sinkhorn OT, and CVaR Stochastic Hedging.
  * **`model_comparison.csv`**: Head-to-head performance matrix detailing LP optimality gaps, spoilage loss, and tail risk.
  * **`eps_convergence.csv`**: Sinkhorn entropy regularization parameter $\epsilon$ convergence sweeps.
  * **`interval_coverage.csv`**: Conformal prediction interval coverage validation across Kharif, Rabi, and Zaid seasons.
  * **`shared_capacity.csv`**: Multi-commodity truck fleet coupling bottlenecks and dual shadow prices.
