"""
VegNex v3 Advanced Mathematical Optimization Suite
===================================================
Standalone Demonstration & Comparative Benchmark Runner

Executes all advanced LP models:
    - Model 1: Baseline Point LP
    - Model 2: Endogenous Price-Response LP (Piecewise Concave)
    - Model 3: Discrete Commercial Truck MILP (HiGHS Branch-and-Bound)
    - Model 4: 100-Scenario Joint Empirical Bootstrapped CVaR Stochastic LP
    - Model 5: Bertsimas-Simchi-Levi Polyhedral Budget Robust LP

Outputs a comprehensive executive comparison table and saves
'advanced_lp_benchmark_results.csv'.
"""

import sys
import os

# Ensure veg nexx code 3 folder is in Python path
curr_dir = os.path.dirname(os.path.abspath(__file__))
if curr_dir not in sys.path:
    sys.path.insert(0, curr_dir)

import numpy as np
import pandas as pd
from advanced_lp_suite import run_full_comparative_benchmark


def main():
    print("=" * 90)
    print("        VEGNEX v3 ADVANCED LINEAR PROGRAMMING & OPTIMIZATION SUITE")
    print("=" * 90)
    print("Initializing multi-mandi problem instance (Durg, Raipur, Rajnandgaon -> Terminal Mandis)...")

    suite = run_full_comparative_benchmark()

    print("\n[1/5] Solving Baseline Point LP...")
    res_base = suite.solve_baseline_point_lp()
    print(f"      -> Net Profit: Rs {res_base['net_profit']:,.2f} | Shipped: {res_base['total_shipped_tonnes']:.1f}t | HHI: {res_base['hhi_concentration']:.3f}")

    print("\n[2/5] Solving Endogenous Price-Response Piecewise LP (b=0.30)...")
    res_price = suite.solve_price_response(b=0.30)
    print(f"      -> Net Profit: Rs {res_price['net_profit']:,.2f} | Shipped: {res_price['total_shipped_tonnes']:.1f}t | Local: {res_price['total_local_tonnes']:.1f}t | HHI: {res_price['hhi_concentration']:.3f}")

    print("\n[3/5] Solving Discrete Commercial Truckload MILP (11.5 t/truck)...")
    res_milp = suite.solve_milp_trucks(truck_capacity=11.5)
    print(f"      -> Net Profit: Rs {res_milp['net_profit']:,.2f} | Total Trucks: {res_milp['total_trucks']} | Shipped: {res_milp['total_shipped_tonnes']:.1f}t")
    print("      -> Sample Dispatch Manifest:")
    for leg in res_milp["manifest"][:4]:
        print(f"         * {leg['origin']} -> {leg['destination']}: {leg['trucks']} Truck(s) ({leg['shipped_tonnes']:.1f}t) | Freight: Rs {leg['freight_cost_rs']:,.0f}")

    print("\n[4/5] Solving 100-Scenario Empirical Bootstrapped CVaR LP (lambda=0.90)...")
    res_cvar = suite.solve_cvar_bootstrap(lam=0.90, n_scenarios=100)
    print(f"      -> Expected Profit: Rs {res_cvar['expected_profit']:,.2f} | Worst 20% CVaR: Rs {res_cvar['cvar_value']:,.2f} | Worst-Case: Rs {res_cvar['worst_case_profit']:,.2f}")

    print("\n[5/5] Solving Bertsimas-Simchi-Levi Polyhedral Robust LP (Gamma_D=2.0)...")
    res_rob = suite.solve_robust(gamma_s=1.0, gamma_d=2.0)
    print(f"      -> Nominal Profit: Rs {res_rob['nominal_profit']:,.2f} | Guaranteed Worst-Case: Rs {res_rob['worst_case_profit']:,.2f} | Price of Robustness: Rs {res_rob['price_of_robustness']:,.2f} ({res_rob['price_of_robustness_pct']:.1f}%)")

    print("\n" + "=" * 90)
    print("                        EXECUTIVE COMPARATIVE BENCHMARK")
    print("=" * 90)
    df_summary = suite.run_all()
    print(df_summary.to_string(index=False))
    print("=" * 90)

    # Save benchmark table
    out_csv = os.path.join(curr_dir, "advanced_lp_benchmark_results.csv")
    df_summary.to_csv(out_csv, index=False)
    print(f"\n[OK] Benchmark results saved to: {out_csv}")


if __name__ == "__main__":
    main()
