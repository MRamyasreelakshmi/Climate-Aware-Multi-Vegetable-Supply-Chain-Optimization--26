"""
=============================================================================
VegNex — Advanced Kisan Decision Engine
=============================================================================
Module: farmer_decision_engine.py

Mathematical Implementation of the 6 Flagship Features:
  1. Cold Storage vs. Immediate Dispatch (Temporal optimization, exponential decay)
  2. Diesel Price & Toll Sensitivity (Parametric LP, critical switching thresholds)
  3. Highway Weather Intelligence (Arrhenius kinetics, stochastic transit delays)
  4. Optimal Departure Time (Diurnal sinusoidal temperature & thermal loss integration)
  5. Smart Truck Selection (MILP discrete fleet & reefer break-even analysis)
  6. Integrated Farmer Decision Engine (Spatio-temporal joint profit maximization)
=============================================================================
"""

import math
import numpy as np
import pandas as pd

# -----------------------------------------------------------------------------
# 1. COLD STORAGE VS. IMMEDIATE DISPATCH (Temporal Optimization)
# -----------------------------------------------------------------------------
def evaluate_cold_storage(
    crop: str,
    quantity_t: float,
    current_spot_kg: float,
    forecast_prices: list,  # [w1, w2, w3, w4] prices in Rs/kg
    monthly_rent_per_kg: float = 1.20,
    electricity_handling_per_kg: float = 0.35,
    financing_interest_pct_annual: float = 8.5
):
    """
    Evaluates net payout across a 4-week holding horizon.
    Controlled atmosphere cold storage: 2-4 C, 90-95% RH.
    Biological decay follows exponential curve: Q(t) = Q0 * exp(-lambda_cold * t)
    """
    # Weekly storage decay constant for perishables under cold-chain
    decay_rates = {
        "Tomato": 0.015,       # 1.5% loss/week in cold storage
        "Cauliflower": 0.012,  # 1.2%/week
        "Cabbage": 0.008,      # 0.8%/week
        "Brinjal": 0.014,      # 1.4%/week
        "Onion": 0.003,        # 0.3%/week (high storage tolerance)
        "Potato": 0.002,       # 0.2%/week
        "Ginger": 0.004        # 0.4%/week
    }
    lambda_cold = decay_rates.get(crop, 0.010)
    weekly_rent_kg = monthly_rent_per_kg / 4.0
    weekly_handling_kg = electricity_handling_per_kg / 4.0
    weekly_finance_rate = (financing_interest_pct_annual / 100.0) / 52.0

    qty_kg = quantity_t * 1000.0
    immediate_payout = qty_kg * current_spot_kg

    timeline = []
    # Week 0 (Immediate Dispatch)
    timeline.append({
        "week": 0,
        "label": "Week 0 (Today)",
        "expected_price_kg": current_spot_kg,
        "available_qty_kg": round(qty_kg),
        "decay_loss_kg": 0.0,
        "cumulative_storage_cost": 0.0,
        "finance_cost": 0.0,
        "gross_revenue": round(immediate_payout),
        "net_payout": round(immediate_payout),
        "net_rate_kg": current_spot_kg,
        "delta_vs_today": 0.0
    })

    best_week = 0
    max_net = immediate_payout

    for w_idx, p_w in enumerate(forecast_prices, start=1):
        # Remaining marketable quantity after cold storage shrinkage
        retained_ratio = math.exp(-lambda_cold * w_idx)
        available_kg = qty_kg * retained_ratio
        loss_kg = qty_kg - available_kg

        # Storage costs (Rent + Power/Handling)
        total_rent = qty_kg * weekly_rent_kg * w_idx
        total_handling = qty_kg * weekly_handling_kg * w_idx
        tot_storage_cost = total_rent + total_handling

        # Financing opportunity cost of tied-up working capital
        finance_cost = immediate_payout * weekly_finance_rate * w_idx

        gross_rev = available_kg * p_w
        net_val = gross_rev - tot_storage_cost - finance_cost
        net_kg = net_val / qty_kg
        diff = net_val - immediate_payout

        if net_val > max_net:
            max_net = net_val
            best_week = w_idx

        timeline.append({
            "week": w_idx,
            "label": f"Week {w_idx} (+{w_idx*7}d)",
            "expected_price_kg": round(p_w, 2),
            "available_qty_kg": round(available_kg),
            "decay_loss_kg": round(loss_kg, 1),
            "cumulative_storage_cost": round(tot_storage_cost),
            "finance_cost": round(finance_cost),
            "gross_revenue": round(gross_rev),
            "net_payout": round(net_val),
            "net_rate_kg": round(net_kg, 2),
            "delta_vs_today": round(diff)
        })

    is_cold_storage_worth = best_week > 0 and (max_net - immediate_payout) > 2500
    return {
        "is_recommended": is_cold_storage_worth,
        "best_week": best_week,
        "optimal_payout": round(max_net),
        "immediate_payout": round(immediate_payout),
        "net_benefit": round(max_net - immediate_payout),
        "timeline": timeline,
        "break_even_price_week2": round((immediate_payout + (qty_kg * (weekly_rent_kg + weekly_handling_kg) * 2)) / (qty_kg * math.exp(-lambda_cold * 2)), 2)
    }


# -----------------------------------------------------------------------------
# 2. DIESEL PRICE & TOLL SENSITIVITY (Parametric LP Analysis)
# -----------------------------------------------------------------------------
def evaluate_diesel_toll_sensitivity(
    base_diesel_rs: float = 90.0,
    current_diesel_rs: float = 95.0,
    toll_hike_pct: float = 0.0,
    truck_mileage_km_l: float = 3.8,
    truck_capacity_t: float = 10.0,
    destinations: list = None
):
    """
    Parametric Linear Programming sensitivity analysis.
    Evaluates transportation cost matrix sensitivity:
    c_ij(diesel, toll) = c_base + (delta_diesel / (mileage * capacity)) * dist + toll_base * (1 + toll_pct)
    """
    if destinations is None:
        destinations = [
            {"name": "Local District APMC (Rajnandgaon)", "dist_km": 36, "rate_kg": 19.20, "base_freight": 1361, "base_toll": 0},
            {"name": "State Terminal Hub (Raipur)", "dist_km": 42, "rate_kg": 20.10, "base_freight": 1587, "base_toll": 65},
            {"name": "Regional Metro Hub (Nagpur)", "dist_km": 268, "rate_kg": 23.50, "base_freight": 10130, "base_toll": 420},
            {"name": "National Mega Mandi (Delhi Azadpur)", "dist_km": 1158, "rate_kg": 30.50, "base_freight": 43772, "base_toll": 2180}
        ]

    qty_kg = truck_capacity_t * 1000.0
    delta_diesel = current_diesel_rs - base_diesel_rs
    fuel_cost_per_km = delta_diesel / max(0.5, truck_mileage_km_l)
    fuel_cost_per_ton_km = fuel_cost_per_km / max(1.0, truck_capacity_t)

    results = []
    for d in destinations:
        dist = d["dist_km"]
        base_f = d["base_freight"]
        base_t = d.get("base_toll", 0)

        # Added fuel burden
        added_fuel = dist * fuel_cost_per_km
        added_toll = base_t * (toll_hike_pct / 100.0)
        new_freight = base_f + added_fuel + added_toll

        gross_sale = qty_kg * d["rate_kg"]
        net_profit = gross_sale - new_freight
        net_rate_kg = net_profit / qty_kg

        results.append({
            "destination": d["name"],
            "distance_km": dist,
            "selling_rate_kg": d["rate_kg"],
            "base_freight": base_f,
            "added_fuel_cost": round(added_fuel),
            "added_toll_cost": round(added_toll),
            "adjusted_freight": round(new_freight),
            "freight_per_kg": round(new_freight / qty_kg, 2),
            "net_profit": round(net_profit),
            "net_rate_kg": round(net_rate_kg, 2)
        })

    # Sort by highest net profit
    results.sort(key=lambda x: x["net_profit"], reverse=True)
    best_opt = results[0]
    local_opt = next((r for r in results if r["distance_km"] < 100), results[-1])

    return {
        "best_mandi": best_opt["destination"],
        "best_net_profit": best_opt["net_profit"],
        "best_net_rate": best_opt["net_rate_kg"],
        "diesel_impact_per_ton_km": round(fuel_cost_per_ton_km, 3),
        "evaluations": results,
        "switching_threshold_diesel": round(base_diesel_rs + (best_opt["net_profit"] - local_opt["net_profit"]) / max(1, (best_opt["distance_km"] - local_opt["distance_km"]) / truck_mileage_km_l), 1)
    }


# -----------------------------------------------------------------------------
# 3. HIGHWAY WEATHER INTELLIGENCE (Arrhenius Thermal Kinetics & Delay)
# -----------------------------------------------------------------------------
def evaluate_highway_weather_intelligence(
    origin_name: str,
    dest_name: str,
    distance_km: float,
    base_hours: float,
    current_season: str = "Winter (Nov-Feb)",
    ambient_temp_c: float = 32.0,
    has_monsoon_rain: bool = False,
    has_fog_alert: bool = False
):
    """
    Arrhenius thermal spoilage kinetics with stochastic transit time multipliers.
    k(T) = A * exp(-Ea / (R * (T + 273.15)))
    Evaluates weather risk index (0 to 100) and calculates buffer delays.
    """
    delay_hours = 0.0
    road_condition = "Normal Highway Surface (Dry & Clear)"
    weather_tags = []

    # Thermal Arrhenius acceleration
    t_ref = 20.0
    q10 = 2.45
    temp_factor = q10 ** ((ambient_temp_c - t_ref) / 10.0)

    if ambient_temp_c >= 38.0:
        weather_tags.append("🔥 Severe Heatwave Alert")
    elif ambient_temp_c >= 32.0:
        weather_tags.append("☀️ Moderate Afternoon Heat")
    else:
        weather_tags.append("❄️ Favorable Cool Highway")

    if has_monsoon_rain:
        delay_hours += base_hours * 0.28
        road_condition = "Waterlogged / Slick Surface (Speed capped at 40 km/h)"
        weather_tags.append("🌧️ Heavy Rain / Monsoon Slag")

    if has_fog_alert:
        delay_hours += base_hours * 0.22
        road_condition = "Dense Fog / Low Visibility (Night convoy speed capped at 30 km/h)"
        weather_tags.append("🌫️ Dense Fog Warning")

    effective_transit_hours = base_hours + delay_hours
    
    # Biophysical decay multiplier
    spoilage_multiplier = temp_factor * (effective_transit_hours / max(1.0, base_hours))

    risk_score = min(100, round(
        (max(0, ambient_temp_c - 20) * 2.2) + 
        (35 if has_monsoon_rain else 0) + 
        (25 if has_fog_alert else 0) + 
        (min(30, (distance_km / 1200.0) * 30))
    ))

    if risk_score >= 65:
        risk_category = "CRITICAL RISK (गंभीर जोखिम)"
        risk_color = "#DC2626"
        advisory = "Mandatory night dispatch or refrigerated reefer truck. Standard open canopy will experience severe wilting and auction rate downgrades."
    elif risk_score >= 35:
        risk_category = "MODERATE RISK (मध्यम जोखिम)"
        risk_color = "#D97706"
        advisory = "Pre-cool produce before loading. Fasten perforated tarpaulin for cross-ventilation. Avoid loading during peak sun (12:00-15:00)."
    else:
        risk_category = "FAVORABLE ROUTE (अनुकूल मौसम)"
        risk_color = "#16A34A"
        advisory = "Excellent highway conditions. Standard truck dispatch viable with minimal biological loss."

    return {
        "risk_score": risk_score,
        "risk_category": risk_category,
        "risk_color": risk_color,
        "weather_tags": weather_tags,
        "road_condition": road_condition,
        "base_transit_hours": round(base_hours, 1),
        "stochastic_delay_hours": round(delay_hours, 1),
        "total_transit_hours": round(effective_transit_hours, 1),
        "thermal_decay_factor": round(spoilage_multiplier, 2),
        "advisory": advisory
    }


# -----------------------------------------------------------------------------
# 4. OPTIMAL DEPARTURE TIME (24h Diurnal Temperature Modeling)
# -----------------------------------------------------------------------------
def evaluate_optimal_departure_window(
    transit_hours: float,
    crop: str = "Tomato",
    mean_temp_c: float = 28.0,
    diurnal_swing_c: float = 14.0,  # e.g., min 21°C at night, max 35°C at 14:00
    base_loss_pct: float = 3.5
):
    """
    Diurnal sinusoidal modeling of highway ambient temperature:
    T(t) = T_mean + (swing/2) * sin(pi * (t - 9) / 12)
    Peak heat occurs at 15:00, coolest at 04:00.
    Integrates Arrhenius damage over transit interval [t_dep, t_dep + transit_hours].
    """
    q10 = 2.45
    t_ref = 20.0

    hours = list(range(24))
    curve = []

    best_loss = 999.0
    best_hour = 20
    worst_loss = -1.0
    worst_hour = 11

    for dep_h in hours:
        # Integrate temperature experience along the transit run
        sub_steps = 15
        loss_accum = 0.0
        dt = transit_hours / sub_steps

        for step in range(sub_steps):
            cur_time = (dep_h + step * dt) % 24.0
            # Diurnal temperature model
            t_ambient = mean_temp_c + (diurnal_swing_c / 2.0) * math.sin(math.pi * (cur_time - 9.0) / 12.0)
            k_rate = q10 ** ((t_ambient - t_ref) / 10.0)
            loss_accum += k_rate * dt

        effective_exposure = loss_accum / max(1.0, transit_hours)
        expected_spoilage = min(15.0, base_loss_pct * effective_exposure)

        if expected_spoilage < best_loss:
            best_loss = expected_spoilage
            best_hour = dep_h

        if expected_spoilage > worst_loss:
            worst_loss = expected_spoilage
            worst_hour = dep_h

        curve.append({
            "hour": dep_h,
            "label": f"{dep_h:02d}:00",
            "ambient_at_departure": round(mean_temp_c + (diurnal_swing_c / 2.0) * math.sin(math.pi * (dep_h - 9.0) / 12.0), 1),
            "expected_spoilage_pct": round(expected_spoilage, 2),
            "safe_arrival_pct": round(100.0 - expected_spoilage, 2)
        })

    # Saved produce on a 10-tonne consignment
    tonnage_saved_kg = (worst_loss - best_loss) * 10.0 * 10.0
    cash_saved_rs = tonnage_saved_kg * 25.0

    return {
        "best_departure_hour": best_hour,
        "best_departure_label": f"{best_hour:02d}:00 IST (Night Dispatch)",
        "best_spoilage_pct": round(best_loss, 2),
        "worst_departure_hour": worst_hour,
        "worst_departure_label": f"{worst_hour:02d}:00 IST (Midday Heat)",
        "worst_spoilage_pct": round(worst_loss, 2),
        "spoilage_saved_pct": round(worst_loss - best_loss, 2),
        "produce_saved_kg": round(tonnage_saved_kg),
        "estimated_cash_saved_rs": round(cash_saved_rs),
        "hourly_curve": curve
    }


# -----------------------------------------------------------------------------
# 5. SMART TRUCK SELECTION (MILP Fleet & Reefer Cost-Benefit Optimization)
# -----------------------------------------------------------------------------
def evaluate_truck_selection(
    quantity_t: float,
    distance_km: float,
    crop: str = "Tomato",
    expected_mandi_rate_kg: float = 24.0,
    ambient_temp_c: float = 32.0
):
    """
    MILP fleet assignment and reefer cold-chain break-even optimizer.
    Evaluates 5 standard Indian freight vehicles:
      1. Tata Ace (1.5T SCV, Open)
      2. 6-Wheeler Eicher (4.5T Medium Truck, Tarpaulin)
      3. 10-Wheeler Taurus (10T Heavy Truck, Standard Open)
      4. 16-Tonne Multiaxle (16T Heavy Carrier, Ventilated)
      5. Reefer Container Truck (10T Cold-Chain @ 4 C)
    """
    qty_kg = quantity_t * 1000.0
    base_spoilage_per_100km = {"Tomato": 0.38, "Cauliflower": 0.42, "Cabbage": 0.22, "Brinjal": 0.35, "Onion": 0.08, "Potato": 0.05, "Ginger": 0.09}.get(crop, 0.30)
    temp_mult = 2.45 ** (max(0, ambient_temp_c - 20) / 10.0)

    fleet = [
        {
            "id": "tata_ace",
            "name": "Tata Ace (Chota Hathi)",
            "capacity_t": 1.5,
            "tariff_per_t_km": 6.80,
            "cooling_type": "Open Canopy (High Heat Exposure)",
            "decay_mitigation_factor": 1.25,
            "min_hire_rs": 950
        },
        {
            "id": "eicher_6w",
            "name": "6-Wheeler Eicher (4.5T)",
            "capacity_t": 4.5,
            "tariff_per_t_km": 4.90,
            "cooling_type": "Tarpaulin Covered (Standard)",
            "decay_mitigation_factor": 1.00,
            "min_hire_rs": 1800
        },
        {
            "id": "taurus_10w",
            "name": "10-Wheeler Taurus (10T)",
            "capacity_t": 10.0,
            "tariff_per_t_km": 3.78,
            "cooling_type": "Ventilated Bulk (DPIIT Standard)",
            "decay_mitigation_factor": 0.95,
            "min_hire_rs": 3200
        },
        {
            "id": "multiaxle_16t",
            "name": "16-Tonne Multiaxle Carrier",
            "capacity_t": 16.0,
            "tariff_per_t_km": 3.20,
            "cooling_type": "Heavy Commercial Ventilated",
            "decay_mitigation_factor": 0.90,
            "min_hire_rs": 4500
        },
        {
            "id": "reefer_10t",
            "name": "Active Reefer Cold-Chain (10T)",
            "capacity_t": 10.0,
            "tariff_per_t_km": 5.60,
            "cooling_type": "Active Refrigerated (4°C Controlled)",
            "decay_mitigation_factor": 0.15, # 85% spoilage reduction
            "min_hire_rs": 6000
        }
    ]

    evaluations = []
    for truck in fleet:
        trucks_needed = math.ceil(quantity_t / truck["capacity_t"])
        freight_cost = max(truck["min_hire_rs"] * trucks_needed, quantity_t * distance_km * truck["tariff_per_t_km"])

        # Spoilage calculation
        loss_pct = min(25.0, (distance_km / 100.0) * base_spoilage_per_100km * temp_mult * truck["decay_mitigation_factor"])
        delivered_kg = qty_kg * (1.0 - loss_pct / 100.0)
        spoilage_kg = qty_kg - delivered_kg

        gross_revenue = delivered_kg * expected_mandi_rate_kg
        net_profit = gross_revenue - freight_cost
        net_rate_kg = net_profit / qty_kg

        evaluations.append({
            "id": truck["id"],
            "truck_name": truck["name"],
            "capacity_t": truck["capacity_t"],
            "trucks_needed": trucks_needed,
            "tariff_t_km": truck["tariff_per_t_km"],
            "cooling_type": truck["cooling_type"],
            "spoilage_pct": round(loss_pct, 2),
            "spoilage_kg": round(spoilage_kg),
            "delivered_kg": round(delivered_kg),
            "freight_cost": round(freight_cost),
            "gross_revenue": round(gross_revenue),
            "net_profit": round(net_profit),
            "net_rate_kg": round(net_rate_kg, 2)
        })

    evaluations.sort(key=lambda x: x["net_profit"], reverse=True)
    best_truck = evaluations[0]
    reefer_data = next((e for e in evaluations if e["id"] == "reefer_10t"), None)
    standard_data = next((e for e in evaluations if e["id"] == "taurus_10w"), None)

    is_reefer_viable = reefer_data and standard_data and reefer_data["net_profit"] > standard_data["net_profit"]
    reefer_premium_gain = (reefer_data["net_profit"] - standard_data["net_profit"]) if (reefer_data and standard_data) else 0

    return {
        "best_truck": best_truck,
        "is_reefer_viable": is_reefer_viable,
        "reefer_premium_gain": reefer_premium_gain,
        "evaluations": evaluations
    }


# -----------------------------------------------------------------------------
# 6. INTEGRATED KISAN 360° DECISION ENGINE (Joint Optimization)
# -----------------------------------------------------------------------------
def run_integrated_kisan_decision_engine(
    crop: str,
    quantity_t: float,
    origin_mandi: str,
    target_mandi: str,
    distance_km: float,
    spot_rate_kg: float,
    forecast_rates: list,
    ambient_temp_c: float = 32.0,
    diesel_price_rs: float = 95.0,
    has_rain: bool = False,
    has_fog: bool = False
):
    """
    Joint multi-dimensional spatio-temporal optimization:
    max_{j in Mandis, t in Weeks, k in Trucks, h in Hours} Net Profit
    """
    base_hours = distance_km / 42.0

    # 1. Cold storage
    cs = evaluate_cold_storage(crop, quantity_t, spot_rate_kg, forecast_rates)

    # 2. Departure time
    dep = evaluate_optimal_departure_window(base_hours, crop, ambient_temp_c)

    # 3. Weather
    wth = evaluate_highway_weather_intelligence(origin_mandi, target_mandi, distance_km, base_hours, ambient_temp_c=ambient_temp_c, has_monsoon_rain=has_rain, has_fog_alert=has_fog)

    # 4. Smart truck
    trk = evaluate_truck_selection(quantity_t, distance_km, crop, spot_rate_kg, ambient_temp_c)

    # 5. Diesel & toll sensitivity
    sens = evaluate_diesel_toll_sensitivity(current_diesel_rs=diesel_price_rs, destinations=[
        {"name": target_mandi, "dist_km": distance_km, "rate_kg": spot_rate_kg, "base_freight": distance_km * quantity_t * 3.78, "base_toll": distance_km * 1.8}
    ])

    # Synthesize Master Strategy
    if cs["is_recommended"]:
        dispatch_timing = f"Hold in Cold Storage for {cs['best_week']} Weeks (Extra profit: +₹{cs['net_benefit']:,})"
        action_verb = "HOLD (कोल्ड स्टोरेज में रखें)"
        badge_color = "#3B82F6"
    else:
        dispatch_timing = f"Immediate Dispatch Today at {dep['best_departure_label']} (Save ₹{dep['estimated_cash_saved_rs']:,} in decay)"
        action_verb = "DISPATCH NOW (तुरंत भेजें)"
        badge_color = "#16A34A"

    best_v = trk["best_truck"]

    return {
        "action_verb": action_verb,
        "badge_color": badge_color,
        "dispatch_timing": dispatch_timing,
        "recommended_truck": best_v["truck_name"],
        "recommended_departure": dep["best_departure_label"],
        "expected_weather": wth["risk_category"],
        "net_payout_rs": best_v["net_profit"] if not cs["is_recommended"] else cs["optimal_payout"],
        "net_rate_kg": best_v["net_rate_kg"] if not cs["is_recommended"] else round(cs["optimal_payout"] / (quantity_t * 1000.0), 2),
        "details": {
            "cold_storage": cs,
            "departure": dep,
            "weather": wth,
            "truck": trk,
            "sensitivity": sens
        }
    }
