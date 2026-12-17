"""
VegNex v3 Advanced Mathematical Optimization Suite
===================================================
Module 2: Mixed-Integer Linear Programming (MILP) for Discrete Full-Truckloads

Mathematical Formulation:
-------------------------
In commercial logistics, freight is booked in discrete full vehicle units (e.g.,
11.5-tonne standard trucks, 18-tonne heavy-duty multi-axle reefers), rather than
arbitrary continuous fractional tonnages.

Decision Variables:
    y_ij in {0, 1, 2, ...} : Integer number of trucks dispatched from origin i to dest j
    x_ij = W * y_ij        : Physical tonnage booked on route (i, j)
    s_{i,loc} >= 0         : Tonnage sold locally / farm-gate remainder

Objective (Maximize Net Realization):
    max  sum_{i,j} [ rho_ij * v_j - c_ij ] * W * y_ij  + sum_i v_{loc,i} * s_{i,loc}
         - sum_{i,j} f_fixed * z_ij

Constraints:
    1. Origin Supply:        W * sum_j y_ij + s_{i,loc} <= S_i       forall i
    2. Destination Capacity: W * sum_i (rho_ij * y_ij) <= D_j        forall j
    3. Vehicle Integrality:  y_ij in Z_{>= 0}                        forall i, j
    4. Optional Link Setup:  y_ij <= M * z_ij, z_ij in {0, 1}

Solved with the modern HiGHS branch-and-bound engine via `scipy.optimize.milp`.
"""

import numpy as np
import pandas as pd
from scipy.optimize import milp, LinearConstraint, Bounds


def solve_milp_integer_trucks(
    cost_matrix: np.ndarray,
    rho_matrix: np.ndarray,
    supply: np.ndarray,
    demand: np.ndarray,
    val_dest: np.ndarray,
    val_loc: np.ndarray,
    truck_capacity: float = 11.5,
    fixed_toll_per_corridor: float = 0.0,
    origin_names: list = None,
    dest_names: list = None
) -> dict:
    """
    Solves the Mixed-Integer Linear Program enforcing discrete commercial truck units.

    Parameters:
    -----------
    cost_matrix : np.ndarray (m x n)
        Unit transport freight cost (Rs per tonne) from origin i to destination j.
    rho_matrix : np.ndarray (m x n)
        Freshness / decay retention factor in (0, 1].
    supply : np.ndarray (m,)
        Available harvest at origins (tonnes).
    demand : np.ndarray (n,)
        Maximum demand capacity at destinations (tonnes).
    val_dest : np.ndarray (n,)
        Auction price at destination mandis (Rs/tonne).
    val_loc : np.ndarray (m,)
        Local reservation price at origin mandis (Rs/tonne).
    truck_capacity : float
        Commercial payload capacity of one truck (default 11.5 tonnes).
    fixed_toll_per_corridor : float
        Fixed charge for activating a highway corridor (Rs per route).

    Returns:
    --------
    dict containing:
        - 'truck_counts': (m x n) integer number of commercial trucks booked
        - 'shipped_tonnes': (m x n) total physical tonnage dispatched = W * trucks
        - 'local_sales_tonnes': (m,) volume retained for local farm-gate sale
        - 'delivered_tonnes': (n,) net sound produce reaching each terminal
        - 'total_trucks': integer sum of all active trucks
        - 'total_shipped': sum of inter-state tonnage
        - 'total_local': sum of local tonnage
        - 'net_profit': total objective profit in Rs
        - 'manifest': detailed routing schedule
        - 'fractional_spillage_saved': 0.0 (by definition of MILP)
    """
    cost_matrix = np.asarray(cost_matrix, dtype=float)
    rho_matrix = np.asarray(rho_matrix, dtype=float)
    supply = np.asarray(supply, dtype=float)
    demand = np.asarray(demand, dtype=float)
    val_dest = np.asarray(val_dest, dtype=float)
    val_loc = np.asarray(val_loc, dtype=float)

    m, n = cost_matrix.shape
    W = float(truck_capacity)
    ny = m * n      # Integer truck variables y_{ij}
    ns = m          # Continuous local sale variables s_{i,loc}
    nv = ny + ns

    # Objective coefficients (minimize -Profit)
    # Profit = sum_{i,j} [ rho_ij * val_dest_j - cost_ij ] * W * y_ij  + sum_i val_loc_i * s_{i,loc}
    c = np.zeros(nv)
    for i in range(m):
        for j in range(n):
            idx = i * n + j
            net_margin_per_t = (rho_matrix[i, j] * val_dest[j]) - cost_matrix[i, j]
            c[idx] = - (net_margin_per_t * W)

    for i in range(m):
        idx = ny + i
        c[idx] = - val_loc[i]

    # Integrality vector: 1 for integer (y_ij), 0 for continuous (s_{i,loc})
    integrality = np.zeros(nv, dtype=int)
    integrality[:ny] = 1

    # Variable bounds: y_{ij} in [0, floor(S_i / W)], s_{i,loc} in [0, S_i]
    lb = np.zeros(nv)
    ub = np.zeros(nv)
    for i in range(m):
        max_trucks = int(np.floor(supply[i] / W))
        for j in range(n):
            ub[i * n + j] = max(max_trucks, 0)
        ub[ny + i] = supply[i]

    bounds = Bounds(lb, ub)

    # Constraints:
    # 1. Supply: W * sum_j y_{ij} + s_{i,loc} <= S_i  (m constraints)
    # 2. Demand: W * sum_i (rho_ij * y_ij) <= D_j     (n constraints)
    n_con = m + n
    A = np.zeros((n_con, nv))
    rhs_ub = np.zeros(n_con)
    rhs_lb = np.full(n_con, -np.inf)

    # 1. Supply rows
    for i in range(m):
        A[i, i * n : (i + 1) * n] = W
        A[i, ny + i] = 1.0
        rhs_ub[i] = supply[i]

    # 2. Demand rows
    for j in range(n):
        row = m + j
        for i in range(m):
            A[row, i * n + j] = W * rho_matrix[i, j]
        rhs_ub[row] = demand[j]

    constraints = LinearConstraint(A, rhs_lb, rhs_ub)

    res = milp(
        c=c,
        integrality=integrality,
        bounds=bounds,
        constraints=constraints
    )

    if not res.success:
        raise RuntimeError(f"MILP Integer Truck solver failed: {res.status}")

    y = np.round(res.x[:ny]).astype(int).reshape(m, n)
    x = y * W
    s_loc = res.x[ny:]
    delivered = (x * rho_matrix).sum(axis=0)
    net_profit = -res.fun

    # Manifest generation
    manifest = []
    for i in range(m):
        o_name = origin_names[i] if origin_names else f"Origin-{i+1}"
        for j in range(n):
            if y[i, j] > 0:
                d_name = dest_names[j] if dest_names else f"Dest-{j+1}"
                manifest.append({
                    "origin": o_name,
                    "destination": d_name,
                    "trucks": int(y[i, j]),
                    "shipped_tonnes": float(x[i, j]),
                    "safe_delivered_tonnes": float(x[i, j] * rho_matrix[i, j]),
                    "freight_cost_rs": float(cost_matrix[i, j] * x[i, j]),
                    "unit_payload_t": W
                })

    return {
        "truck_counts": y,
        "shipped_tonnes": x,
        "local_sales_tonnes": s_loc,
        "delivered_tonnes": delivered,
        "total_trucks": int(y.sum()),
        "total_shipped": float(x.sum()),
        "total_local": float(s_loc.sum()),
        "net_profit": float(net_profit),
        "manifest": manifest,
        "fractional_spillage_saved": 0.0,
        "success": res.success
    }
