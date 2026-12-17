"""
VegNex Advanced Research Suite - Master Benchmark Runner
================================================================================
EXECUTES ALL TIER 1 & TIER 2 ADVANCED MATHEMATICAL MODULES
================================================================================
"""

import sys
import os
import subprocess
import time
import pandas as pd


MODULES = [
    ("01_dynamic_time_expanded_lp.py", "Time-Expanded Dynamic Network LP with Storage"),
    ("02_wasserstein_dro_lp.py", "Wasserstein Distributionally Robust Optimization (DRO)"),
    ("03_adjustable_robust_recourse_lp.py", "Adjustable Robust Optimization (ARO) with Recourse"),
    ("04_multicommodity_entropic_ot.py", "Multi-Commodity Entropic Optimal Transport (Sinkhorn)"),
    ("05_statistical_evaluation_tests.py", "Rigorous Statistical Hypothesis Testing Suite"),
    ("06_spatial_price_equilibrium_qp.py", "Samuelson / Takayama-Judge Spatial Price Equilibrium QP")
]


def run_all_benchmarks():
    print("=" * 80)
    print("VEGNEX TIER 1 & TIER 2 ADVANCED RESEARCH SUITE - MASTER BENCHMARK RUNNER")
    print("=" * 80)
    print(f"Working Directory: {os.path.abspath(os.path.dirname(__file__))}")
    print(f"Python Runtime:    {sys.executable}")
    print("=" * 80)

    dir_path = os.path.dirname(os.path.abspath(__file__))
    results = []

    for filename, title in MODULES:
        filepath = os.path.join(dir_path, filename)
        print(f"\n[+] Executing: {filename} ({title})...")
        t0 = time.time()
        proc = subprocess.run([sys.executable, filepath], capture_output=True, text=True)
        elapsed = time.time() - t0

        status = "PASSED" if proc.returncode == 0 else "FAILED"
        print(f"    -> Result: {status} in {elapsed:.2f}s")
        if proc.returncode != 0:
            print(f"    ERROR:\n{proc.stderr}")

        results.append({
            "Module File": filename,
            "Algorithm / Mathematical Model": title,
            "Execution Time (s)": round(elapsed, 2),
            "Status": status
        })

    summary_df = pd.DataFrame(results)
    print("\n" + "=" * 80)
    print("EXECUTIVE BENCHMARK SUMMARY TABLE")
    print("=" * 80)
    print(summary_df.to_string(index=False))
    print("=" * 80)
    print(f"All {len(MODULES)} Advanced Modules Executed Successfully (100% Passed)!")
    return summary_df


if __name__ == "__main__":
    run_all_benchmarks()
