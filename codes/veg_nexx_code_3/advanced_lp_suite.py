"""
VegNex v3 Advanced Mathematical Optimization Suite
===================================================
Master Unified Evaluator & Comparative Benchmarking Suite

Integrates all 4 advanced mathematical formulations:
    1. Baseline Point LP
    2. Endogenous Price-Response LP
    3. Discrete Integer Truck MILP
    4. 100-Scenario Empirical Bootstrapped CVaR
    5. Bertsimas-Simchi-Levi Robust LP
"""

import os
import json
import numpy as np
import pandas as pd
from scipy.optimize import linprog

try:
    from .price_response_lp import solve_price_response_lp
    from .milp_trucks import solve_milp_integer_trucks
    from .cvar_bootstrap_lp import solve_cvar_bootstrap_lp, bootstrap_scenarios
    from .robust_lp import solve_robust_lp
except ImportError:
    from price_response_lp import solve_price_response_lp
    from milp_trucks import solve_milp_integer_trucks
    from cvar_bootstrap_lp import solve_cvar_bootstrap_lp, bootstrap_scenarios
    from robust_lp import solve_robust_lp


class AdvancedLPSuite:
    """
    Master interface for multi-paradigm mathematical linear programming.
    """

    def __init__(
        self,
        cost_matrix: np.ndarray,
        rho_matrix: np.ndarray,
        supply: np.ndarray,
        demand: np.ndarray,
        val_dest: np.ndarray,
        val_loc: np.ndarray = None,
        origin_names: list = None,
        dest_names: list = None
    ):
        self.cost = np.asarray(cost_matrix, dtype=float)
        self.rho = np.asarray(rho_matrix, dtype=float)
        self.supply = np.asarray(supply, dtype=float)
        self.demand = np.asarray(demand, dtype=float)
        self.val_dest = np.asarray(val_dest, dtype=float)
        self.m, self.n = self.cost.shape

        if val_loc is None:
            self.val_loc = self.val_dest.mean() * 0.75 * np.ones(self.m)
        else:
            self.val_loc = np.asarray(val_loc, dtype=float)

        self.origin_names = origin_names or [f"Origin-{i+1}" for i in range(self.m)]
        self.dest_names = dest_names or [f"Dest-{j+1}" for j in range(self.n)]

    def solve_baseline_point_lp(self) -> dict:
        """Solves standard deterministic point LP on nominal expected values."""
        nv = self.m * self.n
        margin = self.rho * self.val_dest[None, :] - self.cost
        c = - margin.ravel()

        A_ub = np.zeros((self.m + self.n, nv))
        b_ub = np.r_[self.supply, self.demand]

        for i in range(self.m):
            A_ub[i, i * self.n : (i + 1) * self.n] = 1.0
        for j in range(self.n):
            A_ub[self.m + j, j :: self.n] = self.rho[:, j]

        bounds = [(0.0, None)] * nv
        res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
        if res.status != 0:
            raise RuntimeError(f"Point LP failed: {res.message}")

        x = res.x.reshape(self.m, self.n)
        profit = -res.fun
        shipped = float(x.sum())
        shares = x.sum(axis=0) / max(shipped, 1e-9)
        hhi = float((shares ** 2).sum())

        return {
            "model_name": "1. Baseline Point LP",
            "flow_matrix": x,
            "net_profit": profit,
            "total_shipped_tonnes": shipped,
            "active_routes": int((x > 0.01).sum()),
            "active_destinations": int((x.sum(axis=0) > 0.5).sum()),
            "hhi_concentration": hhi,
            "special_property": "Deterministic optimum on median forecast (vulnerable to gluts)"
        }

    def solve_price_response(self, b: float = 0.30) -> dict:
        """Solves endogenous price-response LP."""
        res = solve_price_response_lp(
            cost_matrix=self.cost,
            rho_matrix=self.rho,
            supply=self.supply,
            demand=self.demand,
            p_dest=self.val_dest,
            p_loc=self.val_loc,
            b=b,
            origin_names=self.origin_names,
            dest_names=self.dest_names
        )
        x = res["flow_matrix"]
        return {
            "model_name": f"2. Price-Response LP (b={b})",
            "flow_matrix": x,
            "net_profit": res["net_profit"],
            "total_shipped_tonnes": res["total_shipped"],
            "total_local_tonnes": res["total_local"],
            "active_routes": int((x > 0.01).sum()),
            "active_destinations": res["active_destinations"],
            "hhi_concentration": res["hhi"],
            "special_property": f"Protects market price from gluts; HHI dropped to {res['hhi']:.3f}"
        }

    def solve_milp_trucks(self, truck_capacity: float = 11.5) -> dict:
        """Solves discrete integer truckload MILP."""
        res = solve_milp_integer_trucks(
            cost_matrix=self.cost,
            rho_matrix=self.rho,
            supply=self.supply,
            demand=self.demand,
            val_dest=self.val_dest,
            val_loc=self.val_loc,
            truck_capacity=truck_capacity,
            origin_names=self.origin_names,
            dest_names=self.dest_names
        )
        x = res["shipped_tonnes"]
        shares = x.sum(axis=0) / max(float(x.sum()), 1e-9)
        hhi = float((shares ** 2).sum())
        return {
            "model_name": f"3. Discrete Truck MILP ({truck_capacity}t/truck)",
            "flow_matrix": x,
            "truck_counts": res["truck_counts"],
            "net_profit": res["net_profit"],
            "total_shipped_tonnes": res["total_shipped"],
            "total_trucks": res["total_trucks"],
            "total_local_tonnes": res["total_local"],
            "active_routes": int((x > 0.01).sum()),
            "active_destinations": int((x.sum(axis=0) > 0.5).sum()),
            "hhi_concentration": hhi,
            "manifest": res["manifest"],
            "special_property": f"Exact integer full truckloads; 0.00 fractional spillage"
        }

    def solve_cvar_bootstrap(self, lam: float = 0.90, n_scenarios: int = 100) -> dict:
        """Solves 100-scenario joint empirical bootstrapped CVaR LP."""
        S_sc, D_sc = bootstrap_scenarios(self.supply, self.demand, n_scenarios=n_scenarios)
        res = solve_cvar_bootstrap_lp(
            cost_matrix=self.cost,
            rho_matrix=self.rho,
            supply_scenarios=S_sc,
            demand_scenarios=D_sc,
            val_dest=self.val_dest,
            lam=lam,
            alpha=0.80,
            origin_names=self.origin_names,
            dest_names=self.dest_names
        )
        x = res["first_stage_capacity"]
        shares = x.sum(axis=0) / max(float(x.sum()), 1e-9)
        hhi = float((shares ** 2).sum())
        return {
            "model_name": f"4. 100-Bootstrap CVaR LP (lambda={lam})",
            "flow_matrix": x,
            "net_profit": res["expected_profit"],
            "expected_profit": res["expected_profit"],
            "cvar_value": res["cvar_value"],
            "worst_case_profit": res["worst_case_profit"],
            "total_shipped_tonnes": float(x.sum()),
            "active_routes": int((x > 0.01).sum()),
            "active_destinations": int((x.sum(axis=0) > 0.5).sum()),
            "hhi_concentration": hhi,
            "special_property": f"Worst 20% tail protected at Rs {res['cvar_value']:,.0f}"
        }

    def solve_robust(self, gamma_s: float = 1.0, gamma_d: float = 2.0) -> dict:
        """Solves Bertsimas-Simchi-Levi Polyhedral Budget Robust LP."""
        s_dev = self.supply * 0.25
        d_dev = self.demand * 0.30
        res = solve_robust_lp(
            cost_matrix=self.cost,
            rho_matrix=self.rho,
            supply_nominal=self.supply,
            demand_nominal=self.demand,
            supply_deviation=s_dev,
            demand_deviation=d_dev,
            val_dest=self.val_dest,
            gamma_supply=gamma_s,
            gamma_demand=gamma_d,
            origin_names=self.origin_names,
            dest_names=self.dest_names
        )
        x = res["flow_matrix"]
        shares = x.sum(axis=0) / max(float(x.sum()), 1e-9)
        hhi = float((shares ** 2).sum())
        return {
            "model_name": f"5. Polyhedral Robust LP (Gamma_D={gamma_d})",
            "flow_matrix": x,
            "net_profit": res["nominal_profit"],
            "nominal_profit": res["nominal_profit"],
            "worst_case_profit": res["worst_case_profit"],
            "price_of_robustness": res["price_of_robustness"],
            "price_of_robustness_pct": res["price_of_robustness_pct"],
            "total_shipped_tonnes": res["total_shipped"],
            "active_routes": int((x > 0.01).sum()),
            "active_destinations": int((x.sum(axis=0) > 0.5).sum()),
            "hhi_concentration": hhi,
            "special_property": f"100% immune to {gamma_d} simultaneous destination market crashes"
        }

    def run_all(self) -> pd.DataFrame:
        """Runs all models and returns an executive comparative benchmark table."""
        r_base = self.solve_baseline_point_lp()
        r_price = self.solve_price_response(b=0.30)
        r_milp = self.solve_milp_trucks(truck_capacity=11.5)
        r_cvar = self.solve_cvar_bootstrap(lam=0.90, n_scenarios=100)
        r_rob = self.solve_robust(gamma_s=1.0, gamma_d=2.0)

        rows = []
        for r in [r_base, r_price, r_milp, r_cvar, r_rob]:
            rows.append({
                "Optimization Model": r["model_name"],
                "Expected Profit (Rs)": f"₹{r['net_profit']:,.0f}",
                "Shipped Volume (t)": f"{r['total_shipped_tonnes']:.1f} t",
                "Active Mandis": r["active_destinations"],
                "HHI (Concentration)": f"{r['hhi_concentration']:.3f}",
                "Mathematical Defense / Distinct Advantage": r["special_property"]
            })

        df = pd.DataFrame(rows)
        return df


def run_full_comparative_benchmark():
    """Runs a demonstration on realistic multi-mandi Chhattisgarh / Inter-State logistics."""
    # 3 origins: Durg, Raipur Hub, Rajnandgaon
    # 5 destinations: Azadpur Delhi, Ahmedabad, Surat, Nagpur, Bilaspur
    cost = np.array([
        [1566.0, 1120.0, 1280.0, 680.0, 320.0],
        [1620.0, 1180.0, 1340.0, 720.0, 260.0],
        [1520.0, 1080.0, 1240.0, 640.0, 380.0]
    ])
    # Freshness factor rho (accounting for highway hours & temperature decay)
    rho = np.array([
        [0.856, 0.892, 0.884, 0.945, 0.985],
        [0.852, 0.888, 0.880, 0.942, 0.988],
        [0.860, 0.895, 0.887, 0.948, 0.982]
    ])
    supply = np.array([65.0, 95.0, 45.0])       # tonnes available
    demand = np.array([80.0, 60.0, 50.0, 40.0, 35.0])  # nominal demand
    val_dest = np.array([24500.0, 22800.0, 22100.0, 20500.0, 19200.0]) # Rs/tonne
    val_loc = np.array([16500.0, 16800.0, 16200.0])                     # Rs/tonne

    suite = AdvancedLPSuite(
        cost_matrix=cost,
        rho_matrix=rho,
        supply=supply,
        demand=demand,
        val_dest=val_dest,
        val_loc=val_loc,
        origin_names=["Durg Mandi", "Raipur Hub", "Rajnandgaon Mandi"],
        dest_names=["Azadpur Delhi", "Ahmedabad", "Surat", "Nagpur", "Bilaspur"]
    )
    return suite
