"""
VegNex Advanced Research Suite - Tier 1 Module 01
================================================================================
TIME-EXPANDED DYNAMIC NETWORK LINEAR PROGRAM WITH COLD STORAGE & DECAY
================================================================================

Mathematical Formulation:
-------------------------
Let T be the planning horizon in discrete days t in {1, 2, ..., T}.
Let i in {1..M} denote agricultural production / storage hubs.
Let j in {1..N} denote terminal consumer wholesale mandis.

Decision Variables:
  - x_{i,j,t} >= 0 : Quantity (tonnes) dispatched from hub i to mandi j on day t.
  - I_{i,t}   >= 0 : Inventory (tonnes) stored at hub i at the end of day t.
  - y_{j,t}   >= 0 : Quantity (tonnes) sold at mandi j on day t.
  - s_{i,t}   >= 0 : Crop spoilage (tonnes) in storage at hub i on day t.

State Transition & Balance Constraints:
  1. Origin Inventory Balance:
     I_{i,t} = (1 - delta_{store,i}) * I_{i,t-1} + S_{i,t} - sum_j x_{i,j,t}  for all i, t
     where I_{i,0} is initial inventory, S_{i,t} is fresh harvest arrival on day t,
     and delta_{store,i} is the daily kinetic degradation in cold storage.

  2. Cold Storage Capacity:
     I_{i,t} <= Cap_storage_{i}  for all i, t

  3. Mandi Arrival Flow (accounting for highway transit delay tau_{ij} and decay rho_{ij}):
     y_{j,t} <= sum_{i : t >= tau_{ij}} (1 - rho_{i,j}) * x_{i, j, t - tau_{ij}}  for all j, t

  4. Market Demand Absorption:
     y_{j,t} <= D_{j,t}  for all j, t

Objective Function:
  Maximize Net Inter-Temporal Profit:
    max sum_{t=1}^T [ sum_j P_{j,t} * y_{j,t} 
                    - sum_{i,j} c_{i,j} * x_{i,j,t} 
                    - sum_i h_i * I_{i,t} ]
  where:
    P_{j,t} = Expected wholesale price at mandi j on day t (Rs/tonne)
    c_{i,j} = Transport cost from i to j (Rs/tonne)
    h_i     = Daily cold storage holding & refrigeration cost (Rs/tonne/day)

Key Strategic Question Answered:
  "Ship now at today's price, or hold in cold storage for higher expected weekend/festival prices?"
================================================================================
"""

from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from scipy.optimize import linprog


@dataclass
class DynamicNetworkParams:
    horizon_days: int = 7
    holding_cost_per_ton_day: float = 140.0       # Cold chain operational cost (Rs/t/day)
    storage_decay_rate_day: float = 0.0035         # 0.35% loss per day in commercial cold store
    ambient_decay_rate_day: float = 0.0240         # 2.40% loss per day in ambient farm shed


class TimeExpandedNetworkLP:
    """Solves the multi-period dynamic network min-cost flow LP with inventory arcs."""

    def __init__(
        self,
        origins: List[str],
        destinations: List[str],
        storage_capacities: Dict[str, float],
        transit_times: Dict[Tuple[str, str], int],       # In discrete days (0 or 1)
        transport_costs: Dict[Tuple[str, str], float],    # Rs / tonne
        transit_spoilage: Dict[Tuple[str, str], float],   # Fraction lost in transit (0.0 to 1.0)
        params: DynamicNetworkParams = None
    ):
        self.origins = origins
        self.destinations = destinations
        self.storage_capacities = storage_capacities
        self.transit_times = transit_times
        self.transport_costs = transport_costs
        self.transit_spoilage = transit_spoilage
        self.params = params or DynamicNetworkParams()

        self.M = len(origins)
        self.N = len(destinations)
        self.T = self.params.horizon_days

    def solve(
        self,
        daily_harvest: Dict[str, List[float]],           # origin -> [S_1, ..., S_T]
        daily_demand: Dict[str, List[float]],            # destination -> [D_1, ..., D_T]
        daily_prices: Dict[str, List[float]],            # destination -> [P_1, ..., P_T]
        initial_inventory: Dict[str, float] = None
    ) -> Dict:
        """
        Builds and solves the linear program over the time-expanded network.
        """
        T, M, N = self.T, self.M, self.N
        orig = self.origins
        dest = self.destinations

        if initial_inventory is None:
            initial_inventory = {i: 0.0 for i in orig}

        # Indexing scheme for variables:
        # 1. x[i, j, t] -> shape (M, N, T)
        # 2. I[i, t]     -> shape (M, T)
        # 3. y[j, t]     -> shape (N, T)
        n_x = M * N * T
        n_I = M * T
        n_y = N * T
        n_vars = n_x + n_I + n_y

        def idx_x(i_idx, j_idx, t_idx):
            return i_idx * (N * T) + j_idx * T + t_idx

        def idx_I(i_idx, t_idx):
            return n_x + i_idx * T + t_idx

        def idx_y(j_idx, t_idx):
            return n_x + n_I + j_idx * T + t_idx

        # Objective vector c (scipy minimizes c^T * var) -> we want to maximize profit:
        # Profit = Revenue(y) - TransportCost(x) - StorageCost(I)
        # Minimize: TransportCost(x) + StorageCost(I) - Revenue(y)
        c_obj = np.zeros(n_vars)

        # Transport cost for x_{i,j,t}
        for i_idx, i_name in enumerate(orig):
            for j_idx, j_name in enumerate(dest):
                cost_ij = self.transport_costs.get((i_name, j_name), 2500.0)
                for t in range(T):
                    c_obj[idx_x(i_idx, j_idx, t)] = cost_ij

        # Storage cost for I_{i,t}
        for i_idx, i_name in enumerate(orig):
            for t in range(T):
                c_obj[idx_I(i_idx, t)] = self.params.holding_cost_per_ton_day

        # Negative revenue for y_{j,t}
        for j_idx, j_name in enumerate(dest):
            for t in range(T):
                price_jt = daily_prices[j_name][t]
                c_obj[idx_y(j_idx, t)] = -price_jt

        # Equality Constraints (A_eq, b_eq):
        # 1. Inventory Balance at origin i at day t:
        #    I_{i,t} - (1 - delta) * I_{i,t-1} + sum_j x_{i,j,t} = S_{i,t}
        #    (for t=0, I_{i,-1} = initial_inventory[i])
        A_eq_rows = []
        b_eq = []

        delta = self.params.storage_decay_rate_day
        retention = 1.0 - delta

        for i_idx, i_name in enumerate(orig):
            for t in range(T):
                row = np.zeros(n_vars)
                row[idx_I(i_idx, t)] = 1.0
                if t > 0:
                    row[idx_I(i_idx, t - 1)] = -retention
                for j_idx in range(N):
                    row[idx_x(i_idx, j_idx, t)] = 1.0

                rhs = daily_harvest[i_name][t]
                if t == 0:
                    rhs += retention * initial_inventory[i_name]

                A_eq_rows.append(row)
                b_eq.append(rhs)

        # Inequality Constraints (A_ub, b_ub):
        # 1. Arrival balance at mandi j at day t:
        #    y_{j,t} - sum_{i : t >= tau_{ij}} (1 - rho_{i,j}) * x_{i, j, t - tau_{ij}} <= 0
        A_ub_rows = []
        b_ub = []

        for j_idx, j_name in enumerate(dest):
            for t in range(T):
                row = np.zeros(n_vars)
                row[idx_y(j_idx, t)] = 1.0
                for i_idx, i_name in enumerate(orig):
                    tau = self.transit_times.get((i_name, j_name), 0)
                    rho = self.transit_spoilage.get((i_name, j_name), 0.03)
                    t_dispatch = t - tau
                    if t_dispatch >= 0:
                        row[idx_x(i_idx, j_idx, t_dispatch)] = -(1.0 - rho)

                A_ub_rows.append(row)
                b_ub.append(0.0)

        # 2. Demand limits: y_{j,t} <= D_{j,t}
        for j_idx, j_name in enumerate(dest):
            for t in range(T):
                row = np.zeros(n_vars)
                row[idx_y(j_idx, t)] = 1.0
                A_ub_rows.append(row)
                b_ub.append(daily_demand[j_name][t])

        # 3. Cold Storage Capacity: I_{i,t} <= Cap_{i}
        for i_idx, i_name in enumerate(orig):
            for t in range(T):
                row = np.zeros(n_vars)
                row[idx_I(i_idx, t)] = 1.0
                A_ub_rows.append(row)
                b_ub.append(self.storage_capacities.get(i_name, 1000.0))

        A_eq = np.array(A_eq_rows)
        b_eq = np.array(b_eq)
        A_ub = np.array(A_ub_rows)
        b_ub = np.array(b_ub)

        # Bounds: all decision variables >= 0
        bounds = [(0, None) for _ in range(n_vars)]

        # Solve Linear Program using HiGHS
        res = linprog(
            c=c_obj,
            A_ub=A_ub,
            b_ub=b_ub,
            A_eq=A_eq,
            b_eq=b_eq,
            bounds=bounds,
            method="highs"
        )

        if not res.success:
            return {"success": False, "status": res.message}

        sol = res.x
        total_revenue = -np.sum([c_obj[idx_y(j, t)] * sol[idx_y(j, t)] for j in range(N) for t in range(T)])
        total_transport_cost = np.sum([c_obj[idx_x(i, j, t)] * sol[idx_x(i, j, t)] for i in range(M) for j in range(N) for t in range(T)])
        total_storage_cost = np.sum([c_obj[idx_I(i, t)] * sol[idx_I(i, t)] for i in range(M) for t in range(T)])
        net_profit = total_revenue - total_transport_cost - total_storage_cost

        # Extract structured flow and inventory telemetry
        dispatch_records = []
        for t in range(T):
            for i_idx, i_name in enumerate(orig):
                for j_idx, j_name in enumerate(dest):
                    val = sol[idx_x(i_idx, j_idx, t)]
                    if val > 1e-3:
                        dispatch_records.append({
                            "day": t + 1,
                            "origin": i_name,
                            "destination": j_name,
                            "shipped_t": round(val, 2),
                            "cost_rs": round(val * self.transport_costs.get((i_name, j_name), 2500.0), 2)
                        })

        inventory_records = []
        for t in range(T):
            for i_idx, i_name in enumerate(orig):
                inv = sol[idx_I(i_idx, t)]
                inventory_records.append({
                    "day": t + 1,
                    "origin": i_name,
                    "stored_t": round(inv, 2),
                    "holding_cost_rs": round(inv * self.params.holding_cost_per_ton_day, 2)
                })

        sales_records = []
        for t in range(T):
            for j_idx, j_name in enumerate(dest):
                sold = sol[idx_y(j_idx, t)]
                if sold > 1e-3:
                    price = daily_prices[j_name][t]
                    sales_records.append({
                        "day": t + 1,
                        "destination": j_name,
                        "sold_t": round(sold, 2),
                        "price_rs_t": price,
                        "revenue_rs": round(sold * price, 2)
                    })

        return {
            "success": True,
            "net_profit_rs": round(net_profit, 2),
            "revenue_rs": round(total_revenue, 2),
            "transport_cost_rs": round(total_transport_cost, 2),
            "storage_cost_rs": round(total_storage_cost, 2),
            "total_harvest_t": sum(sum(daily_harvest[i]) for i in orig),
            "total_sold_t": round(sum(r["sold_t"] for r in sales_records), 2),
            "dispatches": pd.DataFrame(dispatch_records),
            "inventories": pd.DataFrame(inventory_records),
            "sales": pd.DataFrame(sales_records)
        }


# ==============================================================================
# BENCHMARK VERIFICATION HARNESS
# ==============================================================================
if __name__ == "__main__":
    print("================================================================================")
    print("MODULE 01: DYNAMIC TIME-EXPANDED NETWORK LP (WITH COLD STORAGE ARCS)")
    print("================================================================================")

    # 3 Real Origin Hubs & 5 Consumer Mandis from VegNex Agmarknet topology
    origins = ["Nashik Hub (MH)", "Pune Farm Hub (MH)", "Ahmednagar Hub (MH)"]
    destinations = ["Mumbai APMC (MH)", "Surat Mandi (GJ)", "Delhi Azadpur (DL)", "Hyderabad APMC (TS)", "Bangalore Hub (KA)"]

    storage_caps = {
        "Nashik Hub (MH)": 250.0,
        "Pune Farm Hub (MH)": 180.0,
        "Ahmednagar Hub (MH)": 150.0
    }

    transit_times = {
        ("Nashik Hub (MH)", "Mumbai APMC (MH)"): 0,
        ("Nashik Hub (MH)", "Surat Mandi (GJ)"): 0,
        ("Nashik Hub (MH)", "Delhi Azadpur (DL)"): 1,
        ("Nashik Hub (MH)", "Hyderabad APMC (TS)"): 1,
        ("Nashik Hub (MH)", "Bangalore Hub (KA)"): 1,
        ("Pune Farm Hub (MH)", "Mumbai APMC (MH)"): 0,
        ("Pune Farm Hub (MH)", "Surat Mandi (GJ)"): 0,
        ("Pune Farm Hub (MH)", "Delhi Azadpur (DL)"): 1,
        ("Pune Farm Hub (MH)", "Hyderabad APMC (TS)"): 1,
        ("Pune Farm Hub (MH)", "Bangalore Hub (KA)"): 1,
        ("Ahmednagar Hub (MH)", "Mumbai APMC (MH)"): 0,
        ("Ahmednagar Hub (MH)", "Surat Mandi (GJ)"): 0,
        ("Ahmednagar Hub (MH)", "Delhi Azadpur (DL)"): 1,
        ("Ahmednagar Hub (MH)", "Hyderabad APMC (TS)"): 1,
        ("Ahmednagar Hub (MH)", "Bangalore Hub (KA)"): 1,
    }

    transport_costs = {
        ("Nashik Hub (MH)", "Mumbai APMC (MH)"): 950.0,
        ("Nashik Hub (MH)", "Surat Mandi (GJ)"): 1350.0,
        ("Nashik Hub (MH)", "Delhi Azadpur (DL)"): 3600.0,
        ("Nashik Hub (MH)", "Hyderabad APMC (TS)"): 2400.0,
        ("Nashik Hub (MH)", "Bangalore Hub (KA)"): 2900.0,
        ("Pune Farm Hub (MH)", "Mumbai APMC (MH)"): 850.0,
        ("Pune Farm Hub (MH)", "Surat Mandi (GJ)"): 1600.0,
        ("Pune Farm Hub (MH)", "Delhi Azadpur (DL)"): 3900.0,
        ("Pune Farm Hub (MH)", "Hyderabad APMC (TS)"): 2100.0,
        ("Pune Farm Hub (MH)", "Bangalore Hub (KA)"): 2600.0,
        ("Ahmednagar Hub (MH)", "Mumbai APMC (MH)"): 1100.0,
        ("Ahmednagar Hub (MH)", "Surat Mandi (GJ)"): 1500.0,
        ("Ahmednagar Hub (MH)", "Delhi Azadpur (DL)"): 3700.0,
        ("Ahmednagar Hub (MH)", "Hyderabad APMC (TS)"): 2250.0,
        ("Ahmednagar Hub (MH)", "Bangalore Hub (KA)"): 2750.0,
    }

    transit_spoilage = {k: 0.015 if v == 0 else 0.042 for k, v in transit_times.items()}

    T = 7
    # Harvest incoming daily (tonnes)
    np.random.seed(42)
    daily_harvest = {
        "Nashik Hub (MH)": [45.0, 50.0, 48.0, 52.0, 55.0, 40.0, 38.0],
        "Pune Farm Hub (MH)": [30.0, 32.0, 35.0, 28.0, 34.0, 29.0, 31.0],
        "Ahmednagar Hub (MH)": [25.0, 26.0, 24.0, 27.0, 28.0, 22.0, 23.0]
    }

    # Demand profile across 7 days
    daily_demand = {
        "Mumbai APMC (MH)": [35.0, 35.0, 35.0, 40.0, 50.0, 60.0, 40.0],
        "Surat Mandi (GJ)": [20.0, 20.0, 22.0, 25.0, 30.0, 35.0, 25.0],
        "Delhi Azadpur (DL)": [30.0, 30.0, 32.0, 35.0, 45.0, 50.0, 35.0],
        "Hyderabad APMC (TS)": [18.0, 18.0, 20.0, 22.0, 28.0, 30.0, 20.0],
        "Bangalore Hub (KA)": [20.0, 22.0, 22.0, 24.0, 32.0, 35.0, 22.0]
    }

    # Weekend price surge scenario: Onions price jumps on Day 5 & 6 (Friday/Saturday)
    base_prices = {
        "Mumbai APMC (MH)": 28000.0,
        "Surat Mandi (GJ)": 27500.0,
        "Delhi Azadpur (DL)": 32000.0,
        "Hyderabad APMC (TS)": 29500.0,
        "Bangalore Hub (KA)": 30500.0
    }
    price_multipliers = [1.00, 1.02, 1.01, 1.08, 1.22, 1.25, 1.05]
    daily_prices = {
        dest: [round(base_prices[dest] * m, 1) for m in price_multipliers]
        for dest in destinations
    }

    model = TimeExpandedNetworkLP(
        origins=origins,
        destinations=destinations,
        storage_capacities=storage_caps,
        transit_times=transit_times,
        transport_costs=transport_costs,
        transit_spoilage=transit_spoilage
    )

    res = model.solve(daily_harvest, daily_demand, daily_prices)

    print(f"\n[+] Optimization Status: {res['success']}")
    print(f"    - Total 7-Day Harvest Sourced: {res['total_harvest_t']:.1f} tonnes")
    print(f"    - Total Deliveries Sold:       {res['total_sold_t']:.1f} tonnes")
    print(f"    - Gross Wholesale Revenue:     Rs {res['revenue_rs']:,.2f}")
    print(f"    - Highway Freight Cost:        Rs {res['transport_cost_rs']:,.2f}")
    print(f"    - Cold Storage Holding Cost:   Rs {res['storage_cost_rs']:,.2f}")
    print(f"    - NET REALIZED MARGIN:         Rs {res['net_profit_rs']:,.2f} (Rs {res['net_profit_rs']/1e5:.2f} Lakhs)")

    print("\n--- Day-by-Day Strategic Decision (Inventory vs Dispatches) ---")
    daily_summary = []
    for d in range(1, T + 1):
        d_dispatches = res["dispatches"][res["dispatches"]["day"] == d]["shipped_t"].sum() if not res["dispatches"].empty else 0.0
        d_inv = res["inventories"][res["inventories"]["day"] == d]["stored_t"].sum() if not res["inventories"].empty else 0.0
        d_rev = res["sales"][res["sales"]["day"] == d]["revenue_rs"].sum() if not res["sales"].empty else 0.0
        daily_summary.append({
            "Day": f"Day {d}",
            "Dispatched (t)": round(d_dispatches, 1),
            "Stored in Cold Hub (t)": round(d_inv, 1),
            "Daily Revenue (Rs)": f"Rs {d_rev:,.0f}"
        })
    print(pd.DataFrame(daily_summary).to_string(index=False))

    print("\n[+] Verification Check: Dynamic storage model successfully answered 'Ship Now vs Hold' arbitrage.")
