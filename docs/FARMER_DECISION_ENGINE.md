# VegNex: Advanced Kisan Decision Engine
## Mathematical Modeling & Operations Research Architecture

This document provides the formal mathematical specifications, applied operations research formulations, and agricultural mechanics for the **6 Advanced Decision Features** implemented in VegNex.

---

## 1. Feature Index & Mathematical Classifications

| No. | Feature Name | Operations Research & Mathematical Connection | Practical Agricultural Value |
| :--- | :--- | :--- | :--- |
| **1** | **Cold Storage vs. Immediate Dispatch** | Temporal Dynamic Optimization, Exponential Biological Decay | Solves the farmer's dilemma: store produce or sell today |
| **2** | **Diesel Price & Toll Sensitivity** | Parametric Linear Programming, Shadow Price Analysis | Gauges profit stability under fuel and highway toll spikes |
| **3** | **Highway Weather Intelligence** | Arrhenius Thermal Kinetics, Stochastic Transit Delay | Alerts drivers to heatwaves, fog, and waterlogging |
| **4** | **Optimal Departure Time** | Diurnal Sinusoidal Thermal Integration | Identifies the coolest night dispatch window to cut rot |
| **5** | **Smart Truck Selection** | Mixed-Integer Linear Programming (MILP), Break-Even Analysis | Selects optimal vehicle capacity and reefer cold-chain |
| **6** | **Integrated Kisan Decision Engine** | Joint Spatio-Temporal Mixed-Integer Mathematical Program | Synthesizes all 5 modules into a unified farmer dispatch plan |

---

## 2. Mathematical Formulations

### 2.1 Cold Storage vs. Immediate Dispatch (Temporal Optimization)
Let $Q_0$ be the harvested quantity (kg), $P_0$ the current spot price ($\text{₹/kg}$), and $P_t$ the forecast price at week $t \in \{1, 2, 3, 4\}$.

In controlled-atmosphere cold storage ($2^\circ\text{C} - 4^\circ\text{C}$, $90\% - 95\%$ relative humidity), biological respiration and moisture transpiration follow exponential mass retention:
$$Q(t) = Q_0 \cdot \exp(-\lambda_{\text{cold}} \cdot t)$$
where $\lambda_{\text{cold}}$ is the calibrated weekly storage shrinkage constant ($\approx 0.015$ for Tomato, $0.003$ for Onion).

Total holding expenditure over $t$ weeks includes facility rental $c_{\text{rent}}$, electricity/handling $c_e$, and opportunity cost of capital at interest rate $r$:
$$C_{\text{storage}}(t) = Q_0 \cdot (c_{\text{rent}} + c_e) \cdot t + \left(Q_0 P_0 \cdot \frac{r}{52} \cdot t\right)$$

The temporal decision objective is:
$$\max_{t \in \{0, 1, 2, 3, 4\}} \Pi(t) = Q(t) \cdot P_t - C_{\text{storage}}(t)$$

**Decision Rule:**
$$\text{If } \max_{t \ge 1} \Pi(t) - \Pi(0) > \theta_{\text{threshold}}, \quad \text{Action: HOLD IN COLD STORAGE; Else: DISPATCH IMMEDIATELY}$$

---

### 2.2 Diesel Price & Toll Sensitivity (Parametric LP)
Transportation tariff $c_{ij}$ from origin $i$ to destination mandi $j$ is parameterised by diesel fluctuation $\Delta_{\text{diesel}}$ ($\text{₹/L}$) and highway toll adjustment $\Delta_{\text{toll}}$ ($\%$):

$$c_{ij}(\Delta_{\text{diesel}}, \Delta_{\text{toll}}) = c_{ij}^0 + \left(\frac{\Delta_{\text{diesel}}}{\eta \cdot C_{\text{truck}}}\right) \cdot d_{ij} + \tau_{ij}^0 \cdot (1 + \Delta_{\text{toll}})$$
where:
- $\eta$ is truck fuel mileage ($\approx 3.8 \text{ km/L}$ for 10-wheeler)
- $C_{\text{truck}}$ is freight payload ($10 \text{ tonnes}$)
- $d_{ij}$ is highway distance (km)
- $\tau_{ij}^0$ is base FASTag toll tariff

The critical diesel switching threshold $\Delta_{\text{diesel}}^*$ between a distant high-rate terminal mandi $k$ (e.g. Delhi Azadpur, 1,158 km) and a nearby regional mandi $l$ (e.g. Rajnandgaon, 36 km) occurs where:
$$\Pi_k(\Delta_{\text{diesel}}^*) = \Pi_l(\Delta_{\text{diesel}}^*)$$

$$\Delta_{\text{diesel}}^* = \frac{(\text{Gross}_k - \text{Gross}_l) - (c_{ik}^0 - c_{il}^0) - (\tau_{ik}^0 - \tau_{il}^0)}{\frac{d_{ik} - d_{il}}{\eta \cdot C_{\text{truck}}}}$$

---

### 2.3 Highway Weather Intelligence (Arrhenius Thermal Kinetics)
Vegetable respiration, senescence, and microbial decay accelerate exponentially with transit ambient temperature $T$ according to the Arrhenius-van 't Hoff rate law:
$$k(T) = k_{\text{ref}} \cdot Q_{10}^{\frac{T - T_{\text{ref}}}{10}}$$
where $Q_{10} \approx 2.45$ for Indian perishable vegetables and $T_{\text{ref}} = 20^\circ\text{C}$.

Under adverse highway weather (monsoon rain, waterlogging, or dense winter fog), transit travel time becomes stochastic:
$$\tilde{\tau}_{ij} = \tau_{ij}^0 \cdot (1 + \delta_{\text{weather}})$$
where $\delta_{\text{weather}} \in [0.20, 0.35]$ accounts for reduced speeds and highway chokepoints.

The composite **Highway Weather Risk Score** $\mathcal{R} \in [0, 100]$:
$$\mathcal{R} = \min\left(100, \, 2.2 \max(0, T - 20) + 35 \cdot \mathbf{1}_{\text{rain}} + 25 \cdot \mathbf{1}_{\text{fog}} + 30 \cdot \frac{d_{ij}}{1200}\right)$$

---

### 2.4 Optimal Departure Time (Diurnal Temperature Modeling)
Highway ambient temperature follows a continuous diurnal sinusoidal wave over the 24-hour cycle:
$$T(t) = T_{\text{mean}} + \frac{T_{\text{swing}}}{2} \cdot \sin\left(\frac{\pi (t - 9)}{12}\right)$$
- Minimum temperature occurs at 03:00–05:00 IST ($T_{\text{mean}} - \frac{T_{\text{swing}}}{2}$).
- Peak heat occurs at 14:00–15:00 IST ($T_{\text{mean}} + \frac{T_{\text{swing}}}{2}$).

For a transit duration $\tau$, the cumulative heat exposure for departure at hour $h \in [0, 24)$ is:
$$\mathcal{L}(h) = \frac{1}{\tau} \int_{h}^{h + \tau} Q_{10}^{\frac{T(u) - T_{\text{ref}}}{10}} \, du$$

The optimal departure hour is:
$$h^* = \arg\min_{h \in [0, 24)} \mathcal{L}(h)$$

---

### 2.5 Smart Truck Selection (MILP Fleet Optimization)
Given harvest quantity $Q$ and highway distance $d_{ij}$, the farmer selects vehicle types $k \in \mathcal{V}$ with integer counts $x_k \in \mathbb{Z}_{\ge 0}$:

$$\min \sum_{k \in \mathcal{V}} \left( c_k(d_{ij}) \cdot x_k + P_{\text{mandi}} \cdot Q \cdot L_k(d_{ij}, T) \right)$$
$$\text{subject to } \sum_{k \in \mathcal{V}} \text{Cap}_k \cdot x_k \ge Q$$

**Active Reefer Cold-Chain ($4^\circ\text{C}$):**
Reduces thermal decay factor $L_{\text{reefer}} \approx 0.15 \cdot L_{\text{open}}$.  
The break-even distance $d^*$ where paying the reefer tariff premium yields higher net farmer payout:
$$d^* = \frac{\Delta \text{Tariff}}{\Delta \text{Spoilage Savings per km}}$$

---

### 2.6 Integrated Farmer Decision Engine (Joint Optimization)
The complete decision model solves:
$$\max_{j \in \mathcal{M}, \, t \in \mathcal{T}, \, k \in \mathcal{V}, \, h \in [0, 24)} \Pi(j, t, k, h) = Q_{\text{del}}(j, t, k, h) \cdot P(j, t) - \text{Freight}(j, k) - \text{Storage}(t)$$

```mermaid
flowchart TD
    A["Farmer Consignment (Crop, Tonnes, Origin Mandi)"] --> B{"Cold Storage Viable?"}
    B -- "Forecast Price Rise > Storage Cost" --> C["HOLD (1-4 Weeks in Cold Chain)"]
    B -- "Spot Auction Payout Dominates" --> D["DISPATCH TODAY"]
    D --> E["Optimal Departure Analyzer (Diurnal 24h)"]
    E --> F["Highway Weather & Delay Forecaster"]
    F --> G["Smart Truck Selection (Open vs Reefer MILP)"]
    G --> H["Diesel & Toll Sensitivity Verification"]
    H --> I["🏆 Final Integrated Kisan 360° Dispatch Strategy"]
```

---
*VegNex Agricultural Optimization Platform · Academic Coursework 2026-27*
