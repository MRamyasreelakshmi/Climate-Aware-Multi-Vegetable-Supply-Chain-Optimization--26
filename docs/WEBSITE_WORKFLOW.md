# 🥬 VegNex — Full Detailed Website Workflow (Every Section & Sub-Section)

**Project Title:** *VegNex: Climate-Aware Multi-Vegetable Supply Chain Optimization Using Linear Programming and Optimal Transport*  
**Live App URL:** `http://localhost:8501`  
**Frontend Entrypoint:** [`dashboard.py`](file:///D:/SEM%201%20PROJECTS/MATHS/maths%20project%20new/project%20website%20code/website/dashboard.py) (7,834 lines)  
**Core Solvers & Decision Modules:**
- Network LP / OT / CVaR Solver: [`vegplan/planner.py`](file:///D:/SEM%201%20PROJECTS/MATHS/maths%20project%20new/project%20website%20code/website/vegplan/planner.py)
- 6-Pillar Farmer Engine: [`farmer_decision_engine.py`](file:///D:/SEM%201%20PROJECTS/MATHS/maths%20project%20new/project%20website%20code/website/farmer_decision_engine.py)
- Advanced Examiner Math Module: [`spatio_temporal_mo_dro.py`](file:///D:/SEM%201%20PROJECTS/MATHS/maths%20project%20new/project%20website%20code/website/spatio_temporal_mo_dro.py)
- Parameters & Forecasts: [`params.json`](file:///D:/SEM%201%20PROJECTS/MATHS/maths%20project%20new/project%20website%20code/website/data/params.json), [`latest_forecast.csv`](file:///D:/SEM%201%20PROJECTS/MATHS/maths%20project%20new/project%20website%20code/website/data/latest_forecast.csv)

---

## 0. Global Execution Flow, State Sync, Sidebar & Header (Runs on Every Interaction)

Every user click, dropdown change, slider drag, or text input triggers Streamlit's reactive execution pipeline from top to bottom inside [`dashboard.py`](file:///D:/SEM%201%20PROJECTS/MATHS/maths%20project%20new/project%20website%20code/website/dashboard.py).

```mermaid
flowchart TD
    A["1. Startup & Data Layer"] -->|"Loads params.json, latest_forecast.csv, markets.csv, climatology.csv"| B["2. Global st.session_state Sync"]
    B -->|"Syncs selected_com_name, selected_state, selected_lot, farmer profile, heat/delay"| C{"3. Automatic Solver Switch"}
    C -->|"heat >= 4.0 C OR delay >= 1.8x"| D["solve_cvar (K=12 scenarios, lam=0.5, alpha=0.8)"]
    C -->|"Baseline / Moderate Stress"| E["hybrid (leaky_uot + trust_region_lp via HiGHS)"]
    D & E --> F["4. run_plan_cached() computes network flows, losses, costs"]
    F --> G["5. Top Header Banner & 6 Horizontal Quick-Nav Buttons"]
    G --> H{"6. Page Router (NAV_PAGES)"}
    H --> P1["Section 1: Home & Advisory"]
    H --> P2["Section 2: Mandi Marketplace"]
    H --> P3["Section 3: 3D Route Map"]
    H --> P4["Section 4: Transport & Spoilage"]
    H --> P5["Section 5: Mandi Stock Forecasts"]
    H --> P6["Section 6: Kisan Decision Engine"]
    P1 & P2 & P3 & P4 & P5 & P6 --> I["7. Global Footer"]
```

### 0.1 Data Layer & Cross-Module Synchronization ([`dashboard.py:3319-3388, 3655-3686`](file:///D:/SEM%201%20PROJECTS/MATHS/maths%20project%20new/project%20website%20code/website/dashboard.py#L3319-L3388))
- **6 Supported Vegetables (`ALL_VEG_NAMES`):** `Tomato`, `Onion`, `Potato`, `Cauliflower`, `Cabbage`, `Brinjal`.
- **`set_active_commodity(com_name, sync_widgets=True, reset_lot=True)`:** Whenever the crop changes on *any* page, it updates `st.session_state["selected_com_name"]`, synchronizes all 6 page-level crop dropdown keys (`sidebar_commodity_select`, `advisory_crop_select`, `decision_crop_select`, `spoilage_crop_select`, `forecast_crop_select`, `map_crop_select`), and optionally resets `selected_lot` via `get_default_lot_for_crop()` to match that vegetable's real sourcing hub.
- **`on_sidebar_state_change()` & `on_advisory_state_change()`:** Keeps `selected_state`, `sidebar_state_filter_select`, and `advisory_sourcing_state_select` synchronized across `"All 15 States (National)"` and `ALL_15_STATES_MANDIS` (15 states: Andhra Pradesh, Chandigarh, Chhattisgarh, Goa, Jammu & Kashmir, Karnataka, Madhya Pradesh, Maharashtra, Manipur, Meghalaya, NCT of Delhi, Nagaland, Punjab, Rajasthan, Uttar Pradesh).
- **Network Optimization Under the Hood (`Planner.plan()` in [`vegplan/planner.py:192-276`](file:///D:/SEM%201%20PROJECTS/MATHS/maths%20project%20new/project%20website%20code/website/vegplan/planner.py#L192-L276)):**
  - Road distance: `haversine_km * road_factor (1.30)`.
  - Transit duration: `(distance_km / speed_kmh (38.0) + load_hours (8.0)) * delay`.
  - Mean corridor temperature: `(T_source + T_dest)/2 + heat_c`.
  - Arrhenius spoilage retention: $k = k_{\text{ref}} \cdot Q_{10}^{(\text{temp} - 25.0)/10.0}$, retention fraction $\rho = \exp(-k \cdot \text{hours})$.
  - Runs `run_plan_cached(solver_com, hz, heat, delay, method)` for both the live scenario and a baseline reference (`heat=0.0`, `delay=1.0`) so stress deltas are always visible.

### 0.2 Persistent Left Sidebar ([`dashboard.py:3422-3660`](file:///D:/SEM%201%20PROJECTS/MATHS/maths%20project%20new/project%20website%20code/website/dashboard.py#L3422-L3660))
1. **Theme Switch (`sidebar_dark_toggle`):** Switches Light Mode vs High-Contrast Dark Mode CSS dynamically across cards, text, and plots.
2. **Live Agmarknet Price Sync Expander:** Input `sidebar_datagov_api_key` and button `⚡ Sync Live Mandi Prices Now`, which invokes `sync_live_agmarknet_prices.sync_prices()` to refresh market prices and `last_price_sync`.
3. **`🧭 FARMER MODULES` Radio (`6 ACTIVE`):** Mirrors the 6 main pages in `NAV_PAGES` so users can navigate from either the sidebar or the top bar.
4. **`📦 CROP & HORIZON`:**
   - **Commodity Selectbox:** Switches the active vegetable platform-wide.
   - **Planning Horizon Slider (`1–4` weeks):** Picks `Week 1` through `Week 4` from `latest_forecast.csv` across both macro optimization and forecast visualizations.
5. **`🗺️ STATE / REGION FOCUS`:** Filters Marketplace listings and Advisory/Spoilage defaults to a specific state or keeps all 15 states active.
6. **`🌦️ Weather & Road Conditions` Expander:**
   - **4 Preset Buttons (`apply_scenario_preset()`):** `Normal Weather`, `Heatwave (+4°C)`, `Monsoon (+3°C, 1.5x)`, `Severe Delays (1.8x)`.
   - **Manual Stress Sliders:** `heat_slider` (`0.0–6.0°C`) and `delay_slider` (`1.00–2.00x`). Setting `heat >= 4.0` or `delay >= 1.8` automatically flips the global solver to `cvar`.
   - **`Reset All to Baseline` Button:** Restores normal climate, speed multiplier `1.0x`, and Week 1.

### 0.3 Top Header Banner, Quick-Nav Bar & Macro KPI Strip ([`dashboard.py:3740-3968`](file:///D:/SEM%201%20PROJECTS/MATHS/maths%20project%20new/project%20website%20code/website/dashboard.py#L3740-L3968))
- **Brand Banner:** Displays `🥬 VegNex · Live APMC Network`, `Marketing Season 2026–27`, active `Transit Climate` (`°C`), `14 APMCs`, `Active Commodity`, dynamic `Agmarknet Feed` date (`pl.params.get('last_price_sync')`, e.g., `07-Dec-2026`), and `Dispatch Horizon` (`Week {hz}`). Shows a stress alert banner whenever heat/delay shocks are active.
- **6 Horizontal Quick-Nav Buttons (`top_nav_btn_0` .. `top_nav_btn_5`):** One-click navigation between `🏠 Home`, `🌾 Marketplace`, `📊 3D Map`, `🚚 Spoilage`, `📈 Stock Forecasts`, and `🎯 Decision Engine`.
- **Macro KPI Strip (`render_macro_kpi_cards()`):** Renders 6 network-wide metrics for the active crop & stress settings:
  1. `Daily Harvest` (`t/d`)
  2. `Safe Delivered` (`t/d` & `%` arriving safe)
  3. `Transit Loss` (`%` & `t/d` lost, with progress bar)
  4. `Net Realization` (Indian Lakhs & `₹` value)
  5. `Dispatch Clearance` (`%` cleared across supply hubs)
  6. `Corridor Network` (`14 Mandis / 15 States / 38 km/h Avg`)

---

## 1. Section 1 — `🏠 Home & Advisory` ([`dashboard.py:3974-4890`](file:///D:/SEM%201%20PROJECTS/MATHS/maths%20project%20new/project%20website%20code/website/dashboard.py#L3974-L4890))

**Purpose:** Acts as the farmer's primary daily dispatch desk — enter a harvest lot, compare all local and national buyers, inspect highway spoilage, and send a formatted WhatsApp dispatch advisory.

### 1.1 Step 1: Consignment Input Bar & Farmer Profile ([`lines 4035-4164`](file:///D:/SEM%201%20PROJECTS/MATHS/maths%20project%20new/project%20website%20code/website/dashboard.py#L4035-L4164))
- **Inputs:**
  - `Vegetable` (`advisory_crop_select`): Syncs globally via `set_active_commodity`.
  - `Sourcing State` (`advisory_sourcing_state_select`): Syncs `selected_state`.
  - `Sourcing Mandi` (`adv_mandi_choice`): Dynamic list of APMC mandis across all 15 states or filtered to the chosen state.
  - `Lot Size (Tonnes)`: Range `0.5–100.0 t` (default `10.0 t`).
  - `Truck Type`:
    - `Standard Open Truck (₹3.78/t-km)`
    - `Reefer / Ventilated Truck (₹4.73/t-km)` — reduces biological spoilage by a `0.35×` mitigation factor.
- **Expander — `👤 Farmer Profile & Sourcing State Options (Optional)` ([`lines 4126-4158`](file:///D:/SEM%201%20PROJECTS/MATHS/maths%20project%20new/project%20website%20code/website/dashboard.py#L4126-L4158)):**
  - `adv_farmer_name_input` $\rightarrow$ writes directly into `st.session_state["adv_farmer_name"]` (shared live with WhatsApp preview and the Official Gate Pass!).
  - `adv_phone_input` $\rightarrow$ writes directly into `st.session_state["adv_phone"]`.
  - Quick WhatsApp launch link (`📲 Send WhatsApp Advisory`).
  - `🎯 Optimization Scope` radio: `"⚡ Smart Optimal"` (tests both local + national), `"📍 Inter-District Only"`, or `"🚛 Inter-State Only"`.

### 1.2 Under-the-Hood Consignment Optimizer ([`lines 4166-4315`](file:///D:/SEM%201%20PROJECTS/MATHS/maths%20project%20new/project%20website%20code/website/dashboard.py#L4166-L4315))
1. Builds candidate destinations:
   - **Intra-State / Inter-District (`inter_dist_candidates`):** Same-state mandis $\ge 8\text{ km}$ away.
   - **National / Inter-State (`inter_state_candidates`):** Cross-state mandis from `mk.index` $\ge 15\text{ km}$ away, applying regional urban price multipliers (`1.15×` for Delhi hubs, `1.08×` Jammu, `1.02×` other interstate terminals).
2. Evaluates every route under current climate stress (`heat`) and truck mode:
   - Highway distance: `d_km = haversine * 1.30`
   - Transit time: `h_transit = d_km / 38.0`
   - Exponential decay: `spoil_pct = min(40.0, (1 - exp(-k_adj * h_transit)) * 100)` (multiplied by `0.35` if Reefer selected)
   - Truck freight: `f_cost = d_km * adv_tons * freight_per_t_km`
   - Net payout: `net_pay = gross_pay - f_cost`, selecting `best_dest` by maximum `net_payout_rs`.

### 1.3 Step 2: Three Interactive Output Tabs ([`lines 4394-4797`](file:///D:/SEM%201%20PROJECTS/MATHS/maths%20project%20new/project%20website%20code/website/dashboard.py#L4394-L4797))
- **Tab 1 — `🏆 1. Mandi Profit & Advice` (`lines 4403-4575`):**
  - Top banner naming the recommended buyer + WhatsApp CTA button.
  - **4 Decision Cards:** `#1 Best Target`, `Expected Auction Rate`, `Dedicated Truck Fare`, `Cash in Hand (Net)`.
  - **Local Inter-District vs. National Inter-State Comparison Box:** Calculates `comp_insight` showing exact rupee net payout advantage and freight difference between selling nearby vs long-haul interstate transport.
  - **4-Week Mandi Supply Forecast Banner:** Summarizes upcoming supply/price momentum from the forecast data.
- **Tab 2 — `🗺️ 2. Route & Freshness Map` (`lines 4579-4648`):**
  - **Left Column (`render_google_maps_route_widget`):** Top telemetry card (`3D Spatial Highway Corridor Network` showing evaluated mandi count, `DISTANCE`, `DRIVE TIME`, `FRESH ARRIVAL`, `NET PAYOUT`), interactive **PyDeck 3D Map** displaying origin/winner/midpoint/alternate mandis (`ArcLayer`, `PathLayer`, `ScatterplotLayer` halos & nodes, `TextLayer` labels, hover tooltips), and a `🧭 Open Turn-by-Turn Route in Google Maps ➔` button.
  - **Right Column:** Horizontal Freshness Progress Bar, **Altair Produce Freshness Donut Chart** (`Fresh Delivered Produce` green vs `Transit Spoilage Loss` red), 2 weight/value breakdown cards (`delivered_kg` safe vs `spoilage_kg` and `-₹` lost), and night-driving tip.
- **Tab 3 — `📲 3. WhatsApp Dispatch & Benchmarks` (`lines 4653-4797`):**
  - **Left Column:** Realistic WhatsApp mobile preview (`VegNex Mandi Advisory Bot`) populated live with farmer name, crop, lot weight, origin, winner mandi, net ₹/kg, freight, and team contacts.
  - **Right Column:** Direct `Open & Send Message via WhatsApp` link button, plain-text copyable `st.code` SMS/WhatsApp dispatch block, **`Compare All Mandis`** top-10 ranked comparison table, and **`Live Agmarknet Price & Arrival Benchmark`** table (`load_agmarknet_daily_feed()`).

### 1.4 Macro Expander & Navigation Hub ([`lines 4800-4890`](file:///D:/SEM%201%20PROJECTS/MATHS/maths%20project%20new/project%20website%20code/website/dashboard.py#L4800-L4890))
- Collapsed expander `📊 National Macro Supply Chain Statistics (14 APMC Mandis Network)` calling `render_macro_kpi_cards(t)`.
- **Platform Navigation Hub:** Direct quick-launch cards (`Open Marketplace ➔`, `Open 3D Route Map ➔`, `View Spoilage Ledger ➔`, `Check Stock Forecasts ➔`).

---

## 2. Section 2 — `🌾 Mandi Marketplace` ([`dashboard.py:4891-5098`](file:///D:/SEM%201%20PROJECTS/MATHS/maths%20project%20new/project%20website%20code/website/dashboard.py#L4891-L5098))

**Purpose:** Simulates a direct farm-to-buyer wholesale catalog where any produce lot can be dispatched to the 3D route optimizer in one click.

1. **Search & Filter Controls (`lines 4907-4972`):**
   - `mkt_search_query` text box (searches crop name, seller, mandi, or title).
   - `mkt_cat_filter` dropdown (`All Fresh Produce (20+ Lots)`, `Daily Staples`, `Green Veggies`, `Gourds & Salads`, `Root & Spices`).
   - `🔄 Refresh` button and automatic `selected_state` synchronization badge when a state filter is active in the sidebar.
2. **4-Column Listing Grid (`lines 4974-5098`):**
   - Each card renders produce imagery, category tag, `NEGOTIABLE` pill, title, quoted price/unit, seller & location, and an **`⚡ Optimize Route`** button (`opt_btn_{id}`).
3. **One-Click Optimization Handoff (`lines 5067-5098`):**
   - Parses the card's `price_val` (`/ton`, `/qtl`, or `/kg`) into uniform rupees/ton and rupees/kg.
   - Writes the lot details (10.0 t lot size, origin mandi, seller, quoted rate) into `st.session_state["selected_lot"]`.
   - Calls `set_active_commodity(item["commodity"], sync_widgets=False, reset_lot=False)` so the clicked lot is preserved.
   - Automatically calls `navigate_to("📊 3D Route Map")` and `st.rerun()`.

---

## 3. Section 3 — `📊 3D Route Map` ([`dashboard.py:5102-5736`](file:///D:/SEM%201%20PROJECTS/MATHS/maths%20project%20new/project%20website%20code/website/dashboard.py#L5102-L5736))

**Purpose:** Visualizes national supply-to-demand highway arcs in interactive 3D WebGL and dispatches either a Marketplace consignment or a crop-specific sourcing hub across major Indian terminals.

1. **Crop & Sourcing Hub Controls (`lines 5111-5155`):**
   - Force-revalidates `selected_lot` if its commodity doesn't match the current page crop.
   - `map_crop_select`: Pick any vegetable.
   - `hub_select_{cur_com}`: Picks from `CROP_ORIGIN_HUBS` (5 dedicated sourcing hubs per vegetable, e.g., Tomato $\rightarrow$ Madanapalle/Kolar/Nashik/Sagar/Solapur, Onion $\rightarrow$ Lasalgaon, Potato $\rightarrow$ Agra, Brinjal $\rightarrow$ Alwar, Cauliflower $\rightarrow$ Jalandhar, Cabbage $\rightarrow$ Pune).
2. **Corridor Solver (`lines 5175-5255`):**
   - Validates `SUPPORTED_VEGETABLES`, resolves origin coordinates via `map_origin_mandi()`, and calls `biophysical_corridor_dispatch()` ([`lines 1612-1672`](file:///D:/SEM%201%20PROJECTS/MATHS/maths%20project%20new/project%20website%20code/website/dashboard.py#L1612-L1672)) across `DESTINATION_HUBS` (with `pl.plan(..., method="hybrid")` fallback + diagnostic trace expander if an error occurs).
3. **Optimized Dispatch Advisory Panel (`lines 5265-5384`):**
   - Shows selected lot/hub badge + `opt_res['method_used']`.
   - **4 Gradient KPI Cards:** `1. Best Destination`, `2. Freight Cost`, `3. Safe Arrival`, `4. In-Hand Rate`.
   - **`Send Dispatch Advisory via WhatsApp`** link button and **`✕ Clear Selection`** button (`btn_restore_lot` appears when cleared to bring back the consignment).
4. **Interactive PyDeck 3D Map & Telemetry HUD (`lines 5387-5622`):**
   - Renders `pdk.Deck` (`map_style="dark"`, `pitch=42`, `bearing=-10`) with 4 layers:
     - `ScatterplotLayer` Radar Halos
     - `ArcLayer` Highway Flow Arcs (plus thick `w=6.5` highlight arc for the active consignment)
     - `ScatterplotLayer` Supply (green) & Demand (red) nodes with hover tooltips
     - `TextLayer` APMC city labels
   - Beneath the map: **4 Telemetry HUD Cards** (`Farm Hubs`, `Consumer Mandis`, `Active Corridors`, `Spatial Routing`).
5. **Right-Column Network Utilization Cards (`lines 5624-5735`):**
   - `🏢 Supply Hub Capacity Utilization`: Per-hub dispatch clearance `%` with progress bars.
   - `🎯 Top Demand Market Coverage`: Per-terminal fulfillment `%` with progress bars.

---

## 4. Section 4 — `🚚 Transport & Spoilage` ([`dashboard.py:5740-6278`](file:///D:/SEM%201%20PROJECTS/MATHS/maths%20project%20new/project%20website%20code/website/dashboard.py#L5740-L6278))

**Purpose:** Audits biophysical spoilage across vegetables, states, districts, and highway corridors using Arrhenius exponential decay kinetics.

1. **Macro Strip & Kinetic Rate Card (`lines 5740-5784`):**
   - Calls `render_macro_kpi_cards(t)`, provides `spoilage_crop_select`, and shows the `Biophysical Thermal Decay` rate constant ($k_{\text{crop}} \times 1000\;\text{‰/hour}$ at 25°C).
2. **National Crop Perishability Spectrum (`lines 5785-5868`):**
   - Compares 12-hour highway perishability across all 6 core crops (Tomato `~2.42% / 12h` HIGH DECAY $\rightarrow$ Cauliflower `~1.90%` $\rightarrow$ Cabbage `~1.60%` $\rightarrow$ Brinjal `~1.50%` $\rightarrow$ Onion `~0.19%` $\rightarrow$ Potato `~0.11%` ULTRA LOW).
3. **Regional State & District Intelligence (`lines 5873-6115`):**
   - `spoilage_state_selector` (All 15 States) + `spoilage_district_selector`.
   - Filters active `flows` to that state/district or synthesizes calibrated Arrhenius routes across `DESTINATION_HUBS` when the chosen hub is outside the 14-node solver core.
   - When a state is chosen, displays the **`Highway Spoilage Decay Benchmark`** card contrasting `12h` vs `24h` decay % per crop at `25°C + heat`.
4. **Origin-Destination Matrix, Donut & Volume Charts (`lines 6116-6215`):**
   - **Left:** Altair `Shipment Origin-Destination Matrix (t/day)` green heatmap (`scheme="greens"`) with overlaid numeric tonnage labels.
   - **Right:** Altair `Network Spoilage Loss vs. Safe Delivery (%)` donut chart + 2 numeric breakdown cards (`t/day` delivered vs spoiled).
   - **Stacked Horizontal Bar Chart:** `Corridor Volume Decomposition: Delivered vs Spoiled (t/day)` across corridors.
5. **Interactive Corridor Allocation Ledger (`lines 6216-6277`):**
   - `Filter by Spoilage Risk` (`All`, `Low <4%`, `Moderate 4–8%`, `High >8%`), `Minimum Shipped Tonnage (t/day)` slider, searchable/sortable table (`distance_km`, `transit_hours`, `loss_pct`, `shipped_t_per_day`, `delivered_t_per_day`), and **`📥 Export Flows (CSV)`** download button.

---

## 5. Section 5 — `📈 Mandi Stock Forecasts` ([`dashboard.py:6285-6893`](file:///D:/SEM%201%20PROJECTS/MATHS/maths%20project%20new/project%20website%20code/website/dashboard.py#L6285-L6893))

**Purpose:** Translates calibrated 4-week `P10 / P50 / P90` arrival quantile forecasts (`latest_forecast.csv` scaled by `interval_calibration_lam = 1.12`) into holding/selling timing signals and price outlooks.

1. **Header & 4 Executive Stock KPI Cards (`lines 6285-6422`):**
   - `forecast_crop_select` dropdown + `Daily Mandi Inflow (t/d)`, `Peak Harvest Ceiling (P90)`, `City Consumption Centers`, and `Wholesale Price Outlook`.
2. **4-Week Mandi Supply Forecast Engine (`lines 6423-6713`):**
   - `fc_state_selector` + `fc_mandi_selector` (14 core hubs or state-filtered mandis) + **4 1-Click Quick Hub Buttons**:
     - `🔥 Delhi Azadpur (Deficit)`
     - `🧅 Nashik / Lasalgaon (Glut)`
     - `🌾 Durg / Raipur (Central)`
     - `🏢 Bengaluru Hub (South)`
   - **Elasticity Pricing Model (`lines 6543-6544`):** Computes week-over-week inflow % change `delta_pct` relative to Week 1, adjusts expected wholesale price via `price_mult = 1.0 - 0.38 * (delta_pct / 100.0)` clamped to `[0.65, 1.40]`, and classifies each week as:
     - `🌊 Harvest Glut` (`delta_pct > +12%`)
     - `🔥 Supply Shortage` (`delta_pct < -12%`)
     - `⚖️ Balanced Stock`
   - **Outputs Rendered:**
     - **When Should You Sell?** strategy banner calculating exact rupee gain (`+₹{profit_diff_10t}`) on a 10-tonne consignment.
     - **4 Week-by-Week Forecast Cards:** Arrival progress meter, `P10–P90` uncertainty band, forecasted `₹/kg` & `₹/qtl`, 10t payout estimate, and action tag.
3. **Charts, Ledger & JSON Plan Download (`lines 6718-6892`):**
   - Dual-axis Altair `Inflow vs. Wholesale Price Trajectory` (blue arrival bars + green price line).
   - `National Mandi Surplus vs Deficit Heatmap` summary cards.
   - Horizontal Altair `Comparative Daily Mandi Produce Inflow (All APMCs)` bar chart (green Supply vs blue Demand).
   - `📋 Mandi Produce Arrivals & Stock Status Ledger` DataFrame + **`📥 Download Full Optimization & Inflow Plan (JSON)`** (`vegnex_plan_{com}_season2026_27_wk{hz}_{method}.json`).

---

## 6. Section 6 — `🎯 Kisan Decision Engine` ([`dashboard.py:6897-7642`](file:///D:/SEM%201%20PROJECTS/MATHS/maths%20project%20new/project%20website%20code/website/dashboard.py#L6897-L7642))

**Purpose:** Provides an interactive, farmer-friendly 6-pillar operations workbench ([`farmer_decision_engine.py`](file:///D:/SEM%201%20PROJECTS/MATHS/maths%20project%20new/project%20website%20code/website/farmer_decision_engine.py)) plus a collapsible examiner proof annex ([`spatio_temporal_mo_dro.py`](file:///D:/SEM%201%20PROJECTS/MATHS/maths%20project%20new/project%20website%20code/website/spatio_temporal_mo_dro.py)).

### 6.1 Initialization, Parameter Expander & 6-Pillar KPI Strip ([`lines 6897-7097`](file:///D:/SEM%201%20PROJECTS/MATHS/maths%20project%20new/project%20website%20code/website/dashboard.py#L6897-L7097))
- Resolves `kde_lot` (matching active commodity or `get_default_lot_for_crop()`), `kde_origin_mandi`, `kde_target_mandi`, and `kde_default_dist` via `biophysical_corridor_dispatch()`, and scales 4 dynamic diesel-sensitivity corridors (`_kde_diesel_dests_scaled`) by the active crop's `value_rs_per_t`.
- **Expander `⚙️ Customize Consignment Parameters & Highway Route`:** Allows overriding `Consignment Load Size (1–40 t)`, `Current Spot Mandi Rate (₹/kg)`, and `Target Highway Distance (15–2500 km)`.
- **6-Pillar KPI Row:** `1. Cold Storage` (`Week N` or `Sell Today`), `2. Diesel Cutoff` (`₹/L` switching point), `3. Weather Risk`, `4. Best Departure` (`HH:00 IST` & `Save ~X kg`), `5. Smart Truck` (best fleet & `₹/t-km`), and `6. Payout Max` (`₹/kg Net In-Hand Money`).

### 6.2 The 6 Interactive Farmer Sub-Tabs ([`lines 7100-7627`](file:///D:/SEM%201%20PROJECTS/MATHS/maths%20project%20new/project%20website%20code/website/dashboard.py#L7100-L7627))
*(Also supports direct URL tab selection via `?sub=cold|fuel|weather|departure|truck|pass`.)*

1. **Tab 1 — `❄️ 1. Cold Storage or Sell Today` (`lines 7127-7220`):**
   - Sliders: `Cold Storage Rental (₹/kg per month)` (`0.60–2.50`, default `1.20`), `Handling & Electricity Backup (₹/kg per month)` (`0.10–1.00`, default `0.35`), `Capital Financing / Loan Interest (% per annum)` (`0.0–15.0%`, default `8.5%`).
   - Calls `evaluate_cold_storage(...)`: compares 4-week holding profit (factoring crop-specific cold decay $\exp(-\lambda_{\text{cold}} \cdot w)$ and finance carrying cost) against immediate spot sale, rendering a `HOLD IN COLD STORAGE` vs `SELL TODAY` card, Plotly multi-week net profit chart, and 5-row weekly table.
2. **Tab 2 — `⛽ 2. Fuel & Toll Impact` (`lines 7220-7280`):**
   - Sliders: `Diesel Fuel Price (₹80–125/L)`, `FASTag Toll (-25% to +50%)`, `Vehicle Mileage (2.8–5.5 km/L)`.
   - Calls `evaluate_diesel_toll_sensitivity(...)` on `_kde_diesel_dests_scaled`, reporting the exact **Critical Diesel Switching Threshold (`₹/L`)** where shorter/regional hubs overtake long-haul terminals, plus a Plotly corridor net-profit bar chart and 4-corridor table (`base_freight`, `added_fuel_cost`, `added_toll_cost`, `adjusted_freight`, `net_profit`, `net_rate_kg`).
3. **Tab 3 — `🌦️ 3. Weather & Spoilage` (`lines 7285-7350`):**
   - Controls: `Ambient Highway Temperature (15–48°C)` slider + `🌧️ Monsoon Rain` (`+28%` delay) and `🌫️ Dense Winter Fog` (`+22%` delay) checkboxes.
   - Calls `evaluate_highway_weather_intelligence(...)` ($Q_{10}=2.45$, $T_{\text{ref}}=20^\circ\text{C}$): displays a risk card (`0–100` score, `FAVORABLE` / `MODERATE` / `CRITICAL`, thermal decay factor `x`, pre-cooling/night dispatch advice), a Plotly risk gauge (`0–35` green / `35–65` yellow / `65–100` red), and 3 transit hour metrics (`Base`, `Weather Buffer Delay`, `Total Expected Transit`).
4. **Tab 4 — `🌙 4. Best Departure Time` (`lines 7355-7418`):**
   - Sliders: `Daily Mean Highway Temperature (20–38°C)` and `Diurnal Temperature Swing (6–20°C)`.
   - Calls `evaluate_optimal_departure_window(...)` integrating sinusoidal highway temperature $T(t) = T_{\text{mean}} + \frac{\text{swing}}{2}\sin\left(\frac{\pi(t-9)}{12}\right)$ over every departure hour `00:00–23:00`. Highlights the coolest departure window (`Produce Saved kg`, `+₹ Extra In-Hand Cash`) alongside a Plotly dual-axis Temp line + Spoilage % bar chart (best hour green, worst midday hour red).
5. **Tab 5 — `🚛 5. Truck Selection` (`lines 7423-7484`):**
   - Calls `evaluate_truck_selection(...)` across 5 Indian commercial vehicle classes (`Tata Ace 1.5T`, `6-Wheeler Eicher 4.5T`, `10-Wheeler Taurus 10T`, `16-Tonne Multiaxle`, and `Active Reefer Cold-Chain 10T @ 4°C`).
   - Evaluates break-even trade-off between tariff (`₹/t-km`) and thermal spoilage mitigation, displaying either a **Reefer Cold-Chain Cost-Effective** banner (showing `+₹` net gain) or **Recommended Fleet**, a Plotly `Net Farmer In-Hand Realization (₹/kg)` bar chart, and a full vehicle economics table.
6. **Tab 6 — `📋 6. Summary & Gate Pass` (`lines 7488-7627`):**
   - Calls `run_integrated_kisan_decision_engine(...)` to synthesize the **Executive Kisan Action Plan** card (4 tiles: `1. Timing Strategy`, `2. Vehicle Selection`, `3. Best Departure`, `4. Total Net Payout` + narrative Kisan Dispatch Summary).
   - **Expander `🖨️ View & Print Official APMC Consignment Gate Pass (किसान चालान)`:**
     - Interactive inputs `Farmer / Trader Name` and `Mobile / WhatsApp Number` (updating `st.session_state["adv_farmer_name"]` and `st.session_state["adv_phone"]` across the site on change).
     - Live-renders the printable **Official APMC Gate Pass** containing dynamic `Challan No` (`VNX-YYYY-CROP-KG`), dynamic system Date, Origin Mandi, Target Mandi & distance, Truck Fleet & Departure time, Freight Charge, Expected Net Payout, Driver/Broker/APMC signatures, and a **`🖨️ Print / Save Official Gate Pass (PDF)`** button.

### 6.3 Collapsed Academic & Examiner Expander ([`lines 7631-7743`](file:///D:/SEM%201%20PROJECTS/MATHS/maths%20project%20new/project%20website%20code/website/dashboard.py#L7631-L7743))
Collapsed by default (`🔬 Academic & Examiner Details: Mathematical Optimization Proofs`), exposing 5 mathematical modules from [`spatio_temporal_mo_dro.py`](file:///D:/SEM%201%20PROJECTS/MATHS/maths%20project%20new/project%20website%20code/website/spatio_temporal_mo_dro.py):
1. **Multi-Objective Pareto Frontier (`compute_pareto_frontier`):** Trade-off between expected net profit and spoilage/risk variance.
2. **Wasserstein DRO (`solve_wasserstein_dro_allocation`):** Interactive ambiguity radius slider $\varepsilon \in [0.00, 0.40]$, displaying Worst-Case Profit, Nominal SAA Profit, Robustness Insurance Premium (`₹`), and a grouped Plotly bar chart comparing SAA vs DRO allocations across Rajnandgaon, Raipur, Nagpur, and Azadpur.
3. **Bellman Dynamic Programming Table (`solve_dynamic_programming_cold_storage`):** Week-by-week backward-induction value sequence $V_t$ and `optimal_policy`.
4. **Continuous Nonlinear Optimization & Parametric Hyperplanes:** SciPy Brent continuous diurnal departure minimizer (`optimize_continuous_departure_time`) + Parametric Fuel Switching Hyperplanes (`solve_parametric_switching_hyperplanes`) showing the exact critical diesel threshold (`₹/L`).
5. **Discrete Vehicle Fleet Combinations (`solve_minlp_fleet_allocation`):** Evaluates top 5 integer fleet hire combinations ($x_k \in \mathbb{Z}_+$) ranked by net farmer in-hand rate.

---

## 7. Global Footer ([`dashboard.py:7751-7834`](file:///D:/SEM%201%20PROJECTS/MATHS/maths%20project%20new/project%20website%20code/website/dashboard.py#L7751-L7834))

Displays a 4-column green platform footer across every page:
1. **Brand & Mission:** `VegNex · AGRICULTURAL SUPPLY PLATFORM` (direct farm-to-buyer marketplace across 15 states).
2. **Company Navigation List:** Home, About Us, How It Works, Mandi by State, Categories, Guides & Articles, Contact.
3. **Help & Legal:** FAQ, Terms of Service, Privacy Policy, Delete Account.
4. **Direct WhatsApp Help (`Need Help?` Mon–Sat, 9:00 AM – 7:00 PM IST):**
   - Clickable WhatsApp Web link buttons for **N. Prashanth** (`+91 91641 54505`) and **M. Ramya** (`+91 97042 02928`).
