"""
VegNex v3 Advanced Mathematical Optimization Suite
===================================================
Module 1: Endogenous Price-Response Linear Program (Piecewise-Linear Modeling)

Mathematical Formulation:
-------------------------
In agricultural commodity markets, prices crash when supply floods a destination:
    P_j(A_j) = p_j^0 * (A_j / d_j^0)^(-b)
where:
    p_j^0 : Baseline expected auction price at destination j
    d_j^0 : Baseline nominal demand / absorption capacity of market j
    b     : Price flexibility coefficient (b = 1 / |elasticity|, typically 0.2 to 0.5)
    A_j   : Total arrival volume delivered into market j = sum_i (rho_ij * x_ij)

Total Destination Revenue:
    R_j(q) = q * p_j^0 * (1 + q / d_j^0)^(-b)
For b < 1, R_j(q) is strictly concave (diminishing marginal returns).
We approximate R_j(q) via piecewise-linear secant segments:
    c_jr = [R_j(u_{r+1} * d_j^0) - R_j(u_r * d_j^0)] / [(u_{r+1} - u_r) * d_j^0]
Because marginal revenue is strictly decreasing (c_j1 > c_j2 > c_j3 > ...),
standard Simplex / Interior-Point LP solvers automatically fill segments in order
WITHOUT requiring binary integer variables (Separable Programming Theorem).

Local Farm-Gate Reservation Option:
    Farmers can choose to sell locally at origin i (s_{i,loc} <= S_i) if inter-state
    transport freight and spoilage exceed the destination market spread.
"""

import numpy as np
import pandas as pd
from scipy.optimize import linprog


def solve_price_response_lp(
    cost_matrix: np.ndarray,
    rho_matrix: np.ndarray,
    supply: np.ndarray,
    demand: np.ndarray,
    p_dest: np.ndarray,
    p_loc: np.ndarray,
    b: float = 0.30,
    cap_local: float = 1.5,
    dest_segments: tuple = (0.0, 0.25, 0.50, 1.0, 2.0, 4.0),
    loc_segments: tuple = (0.0, 0.10, 0.25, 0.50, 0.75, 1.0),
    origin_names: list = None,
    dest_names: list = None
) -> dict:
    """
    Solves the endogenous price-response linear program with concave piecewise revenue.

    Parameters:
    -----------
    cost_matrix : np.ndarray (m x n)
        Unit transport freight cost per tonne from origin i to destination j.
    rho_matrix : np.ndarray (m x n)
        Freshness / decay retention factor in (0, 1] on corridor (i, j).
    supply : np.ndarray (m,)
        Available produce harvest at each origin i (tonnes).
    demand : np.ndarray (n,)
        Baseline nominal demand capacity at each destination j (tonnes).
    p_dest : np.ndarray (n,)
        Nominal baseline selling price at destination j (Rs/tonne or Rs/kg).
    p_loc : np.ndarray (m,)
        Local mandi / farm-gate reservation price at origin i.
    b : float
        Price flexibility coefficient (0.0 = fixed price, 0.2-0.5 = realistic agri).
    cap_local : float
        Local price cap ratio.
    dest_segments : tuple
        Partition intervals of nominal demand for piecewise linear approximation.
    loc_segments : tuple
        Partition intervals of supply for local sale revenue approximation.
    origin_names : list
        Names of supply origins (length m).
    dest_names : list
        Names of destination markets (length n).

    Returns:
    --------
    dict containing:
        - 'flow_matrix': (m x n) optimal dispatched shipments
        - 'local_sales': (m,) volume retained for local sale
        - 'delivered_demand': (n,) safe volume arriving at each destination
        - 'net_profit': total objective realization
        - 'total_shipped': sum of all inter-state dispatches
        - 'total_local': sum of local sales
        - 'top_destination_share': max share going to a single market
        - 'active_destinations': count of destinations receiving > 0.5 tonnes
        - 'hhi': Herfindahl-Hirschman Index of market concentration (1.0 = monopoly, <0.4 = diversified)
        - 'status': optimizer status code and message
    """
    cost_matrix = np.asarray(cost_matrix, dtype=float)
    rho_matrix = np.asarray(rho_matrix, dtype=float)
    supply = np.asarray(supply, dtype=float)
    demand = np.asarray(demand, dtype=float)
    p_dest = np.asarray(p_dest, dtype=float)
    p_loc = np.asarray(p_loc, dtype=float)

    m, n = cost_matrix.shape
    assert len(supply) == m, f"Supply length {len(supply)} != {m}"
    assert len(demand) == n, f"Demand length {len(demand)} != {n}"

    Rd = len(dest_segments) - 1
    Rl = len(loc_segments) - 1

    nx = m * n         # Shipments x_{ij}
    nl = m * Rl        # Local sale segments
    nq = n * Rd        # Destination sales segments
    nv = nx + nl + nq

    # Objective vector (minimize -Revenue + Freight Cost)
    c = np.zeros(nv)
    c[:nx] = cost_matrix.ravel()

    ub = np.full(nv, np.inf)

    # 1. Local revenue secant slopes (origin i)
    for i in range(m):
        for r in range(Rl):
            lo_, hi_ = loc_segments[r], loc_segments[r + 1]
            # Revenue of selling fraction u of local supply
            def r_loc(u):
                if u <= 1e-9:
                    return 0.0
                return u * p_loc[i] * min(cap_local, max(u, 1e-9) ** (-b))

            slope = (r_loc(hi_) - r_loc(lo_)) / (hi_ - lo_)
            idx = nx + i * Rl + r
            c[idx] = -slope
            ub[idx] = (hi_ - lo_) * supply[i]

    # 2. Destination revenue secant slopes (destination j)
    for j in range(n):
        for r in range(Rd):
            lo_, hi_ = dest_segments[r], dest_segments[r + 1]
            def r_dst(u):
                return u * p_dest[j] * (1.0 + u) ** (-b)

            slope = (r_dst(hi_) - r_dst(lo_)) / (hi_ - lo_)
            idx = nx + nl + j * Rd + r
            c[idx] = -slope
            ub[idx] = (hi_ - lo_) * demand[j]

    # Inequality constraints: sum_j x_{ij} + local_sale_i <= supply_i
    A_ub = np.zeros((m, nv))
    b_ub = np.array(supply, float)
    for i in range(m):
        # Shipments from origin i
        A_ub[i, i * n : (i + 1) * n] = 1.0
        # Local sales from origin i
        A_ub[i, nx + i * Rl : nx + (i + 1) * Rl] = 1.0

    # Equality constraints: sum_i (rho_ij * x_ij) - sum_r q_{jr} = 0
    A_eq = np.zeros((n, nv))
    b_eq = np.zeros(n)
    for j in range(n):
        # Delivered volume from each origin i
        A_eq[j, j : nx : n] = rho_matrix[:, j]
        # Equal to absorbed demand segments at destination j
        A_eq[j, nx + nl + j * Rd : nx + nl + (j + 1) * Rd] = -1.0

    bounds = list(zip(np.zeros(nv), ub))

    res = linprog(
        c,
        A_ub=A_ub,
        b_ub=b_ub,
        A_eq=A_eq,
        b_eq=b_eq,
        bounds=bounds,
        method="highs"
    )

    if res.status != 0:
        raise RuntimeError(f"Price-Response LP failed: {res.message}")

    x = res.x[:nx].reshape(m, n)
    local_sales = res.x[nx : nx + nl].reshape(m, Rl).sum(axis=1)
    delivered = res.x[nx + nl :].reshape(n, Rd).sum(axis=1)
    net_profit = -res.fun

    shipped_tot = float(x.sum())
    local_tot = float(local_sales.sum())

    # Concentration metrics
    tot_deliv = max(shipped_tot, 1e-9)
    shares = x.sum(axis=0) / tot_deliv
    top_share = float(shares.max()) if len(shares) > 0 else 1.0
    hhi = float((shares ** 2).sum())
    active_dest_count = int((x.sum(axis=0) > 0.5).sum())

    return {
        "flow_matrix": x,
        "local_sales": local_sales,
        "delivered_demand": delivered,
        "net_profit": net_profit,
        "total_shipped": shipped_tot,
        "total_local": local_tot,
        "top_destination_share": top_share,
        "active_destinations": active_dest_count,
        "hhi": hhi,
        "status": res.status,
        "message": res.message
    }
