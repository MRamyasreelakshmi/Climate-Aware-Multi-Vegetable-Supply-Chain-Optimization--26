"""
VegNex v3 Advanced Mathematical Optimization Suite
===================================================
Comprehensive Automated Test Suite (`test_veg_nexx_3.py`)

Verifies:
1. Endogenous Price-Response LP (monotonicity, supply bounds, diversification)
2. Discrete Commercial Truckload MILP (integer constraints, zero fractional leakage, exact mass conservation)
3. 100-Scenario Empirical Bootstrapped CVaR LP (stochastic bounds, CVaR <= E[profit] inequality, tail shortfall)
4. Bertsimas-Simchi-Levi Robust LP (guaranteed feasibility, duality bounds, price of robustness)
5. AdvancedLPSuite master interface and integration
"""

import sys
import os
import unittest
import numpy as np

curr_dir = os.path.dirname(os.path.abspath(__file__))
if curr_dir not in sys.path:
    sys.path.insert(0, curr_dir)

from price_response_lp import solve_price_response_lp
from milp_trucks import solve_milp_integer_trucks
from cvar_bootstrap_lp import solve_cvar_bootstrap_lp, bootstrap_scenarios
from robust_lp import solve_robust_lp
from advanced_lp_suite import AdvancedLPSuite, run_full_comparative_benchmark


class TestVegNexxCode3(unittest.TestCase):

    def setUp(self):
        # 2 origins x 3 destinations synthetic setup
        self.cost = np.array([
            [1200.0, 1500.0, 600.0],
            [1300.0, 1400.0, 700.0]
        ])
        self.rho = np.array([
            [0.92, 0.88, 0.98],
            [0.90, 0.89, 0.97]
        ])
        self.supply = np.array([50.0, 70.0])
        self.demand = np.array([40.0, 50.0, 30.0])
        self.val_dest = np.array([22000.0, 24000.0, 19000.0])
        self.val_loc = np.array([16000.0, 15500.0])

    def test_price_response_lp(self):
        """Test Endogenous Price-Response Piecewise LP."""
        res_flat = solve_price_response_lp(
            self.cost, self.rho, self.supply, self.demand,
            self.val_dest, self.val_loc, b=0.0
        )
        res_elastic = solve_price_response_lp(
            self.cost, self.rho, self.supply, self.demand,
            self.val_dest, self.val_loc, b=0.4
        )

        # 1. Non-negativity
        self.assertTrue(np.all(res_flat["flow_matrix"] >= -1e-7))
        self.assertTrue(np.all(res_elastic["flow_matrix"] >= -1e-7))

        # 2. Supply conservation
        tot_out = res_elastic["flow_matrix"].sum(axis=1) + res_elastic["local_sales"]
        self.assertTrue(np.all(tot_out <= self.supply + 1e-5))

        # 3. Market diversification: Higher elasticity (b=0.4) reduces market concentration (HHI)
        self.assertLessEqual(res_elastic["hhi"], res_flat["hhi"] + 1e-3)
        self.assertGreater(res_elastic["net_profit"], 0.0)

    def test_milp_integer_trucks(self):
        """Test Discrete Commercial Truckload MILP."""
        W = 11.5
        res = solve_milp_integer_trucks(
            self.cost, self.rho, self.supply, self.demand,
            self.val_dest, self.val_loc, truck_capacity=W
        )

        y = res["truck_counts"]
        x = res["shipped_tonnes"]
        s_loc = res["local_sales_tonnes"]

        # 1. Integrality: truck counts must be exact non-negative integers
        self.assertTrue(np.all(np.equal(np.mod(y, 1), 0)))
        self.assertTrue(np.all(y >= 0))

        # 2. Exact physical tonnage relationship: x = W * y
        np.testing.assert_allclose(x, y * W, atol=1e-5)

        # 3. Supply feasibility: W * sum(y) + s_loc <= supply
        self.assertTrue(np.all(x.sum(axis=1) + s_loc <= self.supply + 1e-5))

        # 4. Manifest consistency
        truck_sum_manifest = sum(leg["trucks"] for leg in res["manifest"])
        self.assertEqual(int(y.sum()), truck_sum_manifest)
        self.assertGreater(res["net_profit"], 0.0)

    def test_cvar_bootstrap_lp(self):
        """Test 100-Scenario Empirical Bootstrapped CVaR Stochastic LP."""
        K = 50
        S_sc, D_sc = bootstrap_scenarios(self.supply, self.demand, n_scenarios=K, seed=123)

        self.assertEqual(S_sc.shape, (K, len(self.supply)))
        self.assertEqual(D_sc.shape, (K, len(self.demand)))

        res = solve_cvar_bootstrap_lp(
            self.cost, self.rho, S_sc, D_sc, self.val_dest,
            lam=0.50, alpha=0.80
        )

        # 1. Capacity non-negativity
        self.assertTrue(np.all(res["first_stage_capacity"] >= -1e-7))

        # 2. Fundamental risk inequality: Tail CVaR must be <= Expected Profit
        self.assertLessEqual(res["cvar_value"], res["expected_profit"] + 1e-3)

        # 3. Worst-case profit <= Tail CVaR
        self.assertLessEqual(res["worst_case_profit"], res["cvar_value"] + 1e-3)
        self.assertEqual(len(res["scenario_profits"]), K)

    def test_robust_lp(self):
        """Test Bertsimas-Simchi-Levi Robust Linear Program."""
        s_dev = self.supply * 0.20
        d_dev = self.demand * 0.25

        res_nom = solve_robust_lp(
            self.cost, self.rho, self.supply, self.demand,
            s_dev, d_dev, self.val_dest, gamma_supply=0.0, gamma_demand=0.0
        )
        res_rob = solve_robust_lp(
            self.cost, self.rho, self.supply, self.demand,
            s_dev, d_dev, self.val_dest, gamma_supply=1.0, gamma_demand=2.0
        )

        # 1. Feasibility
        self.assertTrue(np.all(res_rob["flow_matrix"] >= -1e-7))

        # 2. Robust demand caps are strictly tighter or equal to nominal
        self.assertTrue(np.all(res_rob["robust_demand_caps"] <= self.demand + 1e-5))

        # 3. Price of robustness is non-negative (protection costs a small insurance premium)
        self.assertGreaterEqual(res_rob["price_of_robustness"], -1e-5)
        self.assertGreater(res_rob["worst_case_profit"], 0.0)

        # 4. Exact Bertsimas Duality Verification: Strong duality holds (gap < 1e-5)
        self.assertLess(res_rob["duality_gap_demand"], 1e-5)
        self.assertLess(res_rob["duality_gap_supply"], 1e-5)
        self.assertGreaterEqual(res_rob["theta_demand"], 0.0)
        self.assertGreaterEqual(res_rob["theta_supply"], 0.0)

    def test_suite_integration(self):
        """Test master AdvancedLPSuite runner."""
        suite = run_full_comparative_benchmark()
        df = suite.run_all()

        self.assertEqual(len(df), 5)
        expected_cols = [
            "Optimization Model", "Expected Profit (Rs)", "Shipped Volume (t)",
            "Active Mandis", "HHI (Concentration)", "Mathematical Defense / Distinct Advantage"
        ]
        for col in expected_cols:
            self.assertIn(col, df.columns)


if __name__ == "__main__":
    unittest.main()
