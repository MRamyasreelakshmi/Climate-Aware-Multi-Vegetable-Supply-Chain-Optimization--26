"""
VegNex Advanced Research Suite - Automated Unit Test Suite
================================================================================
"""

import unittest
import numpy as np
import importlib.util
import os
import sys

DIR = os.path.dirname(os.path.abspath(__file__))


def load_module(filename, module_name):
    path = os.path.join(DIR, filename)
    spec = importlib.util.spec_from_file_location(module_name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


class TestTier1Suite(unittest.TestCase):

    def test_01_dynamic_time_expanded_lp(self):
        mod = load_module("01_dynamic_time_expanded_lp.py", "dynamic_lp")
        origins = ["Nashik", "Pune"]
        destinations = ["Mumbai", "Surat"]
        storage_caps = {"Nashik": 100.0, "Pune": 80.0}
        transit_times = {("Nashik", "Mumbai"): 0, ("Nashik", "Surat"): 0, ("Pune", "Mumbai"): 0, ("Pune", "Surat"): 0}
        transport_costs = {("Nashik", "Mumbai"): 900.0, ("Nashik", "Surat"): 1200.0, ("Pune", "Mumbai"): 800.0, ("Pune", "Surat"): 1400.0}
        transit_spoilage = {k: 0.02 for k in transport_costs}

        daily_harvest = {"Nashik": [30.0, 30.0, 30.0], "Pune": [20.0, 20.0, 20.0]}
        daily_demand = {"Mumbai": [25.0, 25.0, 25.0], "Surat": [20.0, 20.0, 20.0]}
        daily_prices = {"Mumbai": [26000.0, 28000.0, 30000.0], "Surat": [25000.0, 27000.0, 29000.0]}

        params = mod.DynamicNetworkParams(horizon_days=3)
        model = mod.TimeExpandedNetworkLP(origins, destinations, storage_caps, transit_times, transport_costs, transit_spoilage, params)
        res = model.solve(daily_harvest, daily_demand, daily_prices)
        self.assertTrue(res["success"])
        self.assertGreater(res["net_profit_rs"], 0.0)

    def test_02_wasserstein_dro_lp(self):
        mod = load_module("02_wasserstein_dro_lp.py", "wasserstein_dro")
        origins = ["Nashik", "Pune"]
        destinations = ["Mumbai", "Surat"]
        supplies = {"Nashik": 50.0, "Pune": 40.0}
        transport_costs = {("Nashik", "Mumbai"): 900.0, ("Nashik", "Surat"): 1200.0, ("Pune", "Mumbai"): 800.0, ("Pune", "Surat"): 1400.0}
        transit_spoilage = {k: 0.02 for k in transport_costs}
        prices = {"Mumbai": 28000.0, "Surat": 27000.0}
        empirical_demands = np.array([
            [35.0, 25.0],
            [30.0, 28.0],
            [40.0, 22.0]
        ])

        model = mod.WassersteinDistributionallyRobustLP(origins, destinations, supplies, transport_costs, transit_spoilage)
        res = model.solve(empirical_demands, prices, epsilon=0.05)
        self.assertTrue(res["success"])
        self.assertGreater(res["dro_guaranteed_profit_rs"], 0.0)

    def test_03_adjustable_robust_recourse_lp(self):
        mod = load_module("03_adjustable_robust_recourse_lp.py", "adjustable_robust")
        origins = ["Nashik", "Pune"]
        destinations = ["Mumbai", "Surat"]
        nominal_supplies = {"Nashik": 60.0, "Pune": 45.0}
        demands = {"Mumbai": 40.0, "Surat": 30.0}
        prices = {"Mumbai": 28000.0, "Surat": 27000.0}
        transport_costs = {("Nashik", "Mumbai"): 900.0, ("Nashik", "Surat"): 1200.0, ("Pune", "Mumbai"): 800.0, ("Pune", "Surat"): 1400.0}
        transit_spoilage = {k: 0.02 for k in transport_costs}

        model = mod.AdjustableRobustRecourseLP(origins, destinations, nominal_supplies, demands, prices, transport_costs, transit_spoilage)
        res = model.solve(gamma=1.0)
        self.assertTrue(res["success"])
        self.assertGreater(res["worst_case_profit_rs"], 0.0)

    def test_04_multicommodity_entropic_ot(self):
        mod = load_module("04_multicommodity_entropic_ot.py", "entropic_ot")
        origins = ["Nashik", "Pune"]
        destinations = ["Mumbai", "Surat"]
        commodities = ["Tomato", "Onion"]
        shared_caps = {("Nashik", "Mumbai"): 40.0, ("Nashik", "Surat"): 50.0, ("Pune", "Mumbai"): 35.0, ("Pune", "Surat"): 45.0}
        base_freight = {("Nashik", "Mumbai"): 900.0, ("Nashik", "Surat"): 1200.0, ("Pune", "Mumbai"): 800.0, ("Pune", "Surat"): 1400.0}
        values = {"Tomato": 30000.0, "Onion": 25000.0}
        spoilage = {
            ("Nashik", "Mumbai", "Tomato"): 0.03, ("Nashik", "Surat", "Tomato"): 0.04,
            ("Pune", "Mumbai", "Tomato"): 0.02, ("Pune", "Surat", "Tomato"): 0.05,
            ("Nashik", "Mumbai", "Onion"): 0.005, ("Nashik", "Surat", "Onion"): 0.008,
            ("Pune", "Mumbai", "Onion"): 0.004, ("Pune", "Surat", "Onion"): 0.009
        }
        supplies = np.array([[20.0, 15.0], [25.0, 20.0]])
        demands = np.array([[20.0, 15.0], [25.0, 20.0]])

        model = mod.MultiCommodityEntropicOT(origins, destinations, commodities, shared_caps, base_freight, values, spoilage)
        res = model.solve(supplies, demands)
        self.assertTrue(res["success"])
        self.assertGreater(res["total_flow_t"], 0.0)

    def test_05_statistical_evaluation_tests(self):
        mod = load_module("05_statistical_evaluation_tests.py", "stats_tests")
        suite = mod.StatisticalHypothesisSuite()

        actuals = np.array([10.0, 12.0, 15.0, 14.0, 16.0, 18.0, 20.0])
        p1 = actuals + 0.5
        p2 = actuals + 3.0
        dm = suite.diebold_mariano_test(actuals, p1, p2)
        self.assertTrue(dm["is_significant_95"])

        s1 = np.array([100.0, 105.0, 110.0, 108.0, 112.0, 115.0, 120.0])
        s2 = s1 - 5.0
        wil = suite.paired_wilcoxon_test(s1, s2)
        self.assertTrue(wil["is_significant_95"])

    def test_06_spatial_price_equilibrium_qp(self):
        mod = load_module("06_spatial_price_equilibrium_qp.py", "spe_qp")
        origins = ["Nashik", "Pune"]
        destinations = ["Mumbai", "Surat"]
        transport_costs = {("Nashik", "Mumbai"): 900.0, ("Nashik", "Surat"): 1200.0, ("Pune", "Mumbai"): 800.0, ("Pune", "Surat"): 1400.0}
        transit_spoilage = {k: 0.02 for k in transport_costs}
        params = mod.SpatialEquilibriumParams(
            demand_choke_prices={"Mumbai": 35000.0, "Surat": 34000.0},
            demand_slopes={"Mumbai": 80.0, "Surat": 95.0},
            supply_base_costs={"Nashik": 17000.0, "Pune": 17500.0},
            supply_slopes={"Nashik": 50.0, "Pune": 60.0}
        )
        model = mod.SpatialPriceEquilibriumQP(origins, destinations, transport_costs, transit_spoilage, params)
        res = model.solve()
        self.assertTrue(res["success"])
        self.assertGreater(res["net_social_payoff_rs"], 0.0)


if __name__ == "__main__":
    unittest.main()
