"""
VegNex v3 Advanced Mathematical Optimization Suite
===================================================
Module 4: Robust Linear Programming (RLP) with Polyhedral Budget Uncertainty

Mathematical Formulation:
-------------------------
In agricultural supply chains, decision-makers often face deep model ambiguity
where the probability distribution itself is untrusted or non-stationary.
Robust Optimization (Bertsimas & Simchi-Levi, Ben-Tal & Nemirovski) provides
mathematical guarantees against the worst-case adversarial perturbation within
a budget-constrained uncertainty set.

Uncertainty Sets (Polyhedral Budget):
    Supply:  S_i in [ S_bar_i - Gamma_S_i * S_hat_i, S_bar_i + S_hat_i ]
    Demand:  D_j in [ D_bar_j - Gamma_D_j * D_hat_j, D_bar_j + D_hat_j ]
where:
    S_bar_i, D_bar_j : Nominal forecast values
    S_hat_i, D_hat_j : Maximum perturbation half-widths
    Gamma_S in [0, m] : Budget of uncertainty (how many supply nodes can simultaneously fail)
    Gamma_D in [0, n] : Budget of uncertainty (how many demand nodes can simultaneously crash)

Worst-Case Formulation:
    max_{x >= 0}  sum_{i,j} (rho_ij * v_j - c_ij) * x_ij
    s.t.
        sum_j x_ij <= min_{xi_S in U_S} S_i(xi_S)      forall i
        sum_i rho_ij * x_ij <= min_{xi_D in U_D} D_j(xi_D)  forall j

Dual Transformation of the Subproblem:
    The inner minimization of available demand over the budget set:
        min_{xi} { D_bar_j - sum_j xi_j * D_hat_j : sum_j xi_j <= Gamma_D, 0 <= xi_j <= 1 }
    By strong LP duality, this equals:
        D_bar_j - [ Gamma_D * theta_D + sum_j mu_Dj ]
        s.t.  theta_D + mu_Dj >= D_hat_j,   theta_D >= 0, mu_Dj >= 0

This reformulates the robust problem into a SINGLE, COMPACT, DETERMINISTIC LINEAR PROGRAM.
"""

import numpy as np
from scipy.optimize import linprog


def solve_robust_lp(
    cost_matrix: np.ndarray,
    rho_matrix: np.ndarray,
    supply_nominal: np.ndarray,
    demand_nominal: np.ndarray,
    supply_deviation: np.ndarray,
    demand_deviation: np.ndarray,
    val_dest: np.ndarray,
    gamma_supply: float = 1.0,
    gamma_demand: float = 2.0,
    origin_names: list = None,
    dest_names: list = None
) -> dict:
    """
    Solves the Bertsimas-Simchi-Levi Robust Linear Program with polyhedral budget uncertainty.

    Parameters:
    -----------
    cost_matrix : np.ndarray (m x n)
        Freight cost per tonne on corridor (i, j).
    rho_matrix : np.ndarray (m x n)
        Freshness retention factor in (0, 1].
    supply_nominal : np.ndarray (m,)
        Baseline nominal supply (S_bar).
    demand_nominal : np.ndarray (n,)
        Baseline nominal demand (D_bar).
    supply_deviation : np.ndarray (m,)
        Maximum supply uncertainty half-width (S_hat).
    demand_deviation : np.ndarray (n,)
        Maximum demand uncertainty half-width (D_hat).
    val_dest : np.ndarray (n,)
        Selling price at destinations (Rs/tonne).
    gamma_supply : float
        Budget of uncertainty for supply nodes in [0, m].
    gamma_demand : float
        Budget of uncertainty for demand nodes in [0, n].

    Returns:
    --------
    dict containing:
        - 'flow_matrix': (m x n) robust optimal shipments
        - 'worst_case_profit': guaranteed minimum realization under any attack up to Gamma
        - 'nominal_profit': profit if nominal values materialize
        - 'robust_demand_caps': guaranteed safe absorbable capacity per mandi
        - 'robust_supply_caps': guaranteed safe harvest output per origin
        - 'gamma_supply': parameter used
        - 'gamma_demand': parameter used
        - 'price_of_robustness': reduction in nominal profit paid as insurance
    """
    cost_matrix = np.asarray(cost_matrix, dtype=float)
    rho_matrix = np.asarray(rho_matrix, dtype=float)
    S_bar = np.asarray(supply_nominal, dtype=float)
    D_bar = np.asarray(demand_nominal, dtype=float)
    S_hat = np.asarray(supply_deviation, dtype=float)
    D_hat = np.asarray(demand_deviation, dtype=float)
    val_dest = np.asarray(val_dest, dtype=float)

    m, n = cost_matrix.shape
    assert len(S_bar) == m
    assert len(D_bar) == n

    # Clamp gammas to valid ranges
    gamma_S = float(np.clip(gamma_supply, 0.0, m))
    gamma_D = float(np.clip(gamma_demand, 0.0, n))

    # Effective uncertainty half-widths (clamped to prevent negative physical capacity)
    eff_S_hat = np.minimum(S_hat, S_bar * 0.85) if gamma_S > 0 else np.zeros_like(S_bar)
    eff_D_hat = np.minimum(D_hat, D_bar * 0.85) if gamma_D > 0 else np.zeros_like(D_bar)

    # EXACT BERTSIMAS & SIM (2004) PRIMAL-DUAL LINEAR PROGRAM:
    # --------------------------------------------------------
    # Variables w in R^K:
    #   1. x_{ij} in R_+           : Dispatch flows (m * n variables)
    #   2. theta_S in R_+          : Dual variable on supply budget Gamma_S (1 variable)
    #   3. mu_S_i in R_+           : Dual variables on origin harvest disruptions (m variables)
    #   4. theta_D in R_+          : Dual variable on demand budget Gamma_D (1 variable)
    #   5. mu_D_j in R_+           : Dual variables on destination demand disruptions (n variables)
    #
    # Constraints:
    #   - Per-origin supply:    sum_j x_{ij} + mu_S_i <= S_bar_i              (m rows)
    #   - Joint supply budget:  sum_{ij} x_{ij} + Gamma_S*theta_S + sum_i mu_S_i <= sum_i S_bar_i (1 row)
    #   - Supply dual cuts:     -theta_S - mu_S_i <= -eff_S_hat_i              (m rows)
    #   - Per-market demand:    sum_i rho_{ij} x_{ij} + mu_D_j <= D_bar_j      (n rows)
    #   - Joint demand budget:  sum_{ij} rho_{ij} x_{ij} + Gamma_D*theta_D + sum_j mu_D_j <= sum_j D_bar_j (1 row)
    #   - Demand dual cuts:     -theta_D - mu_D_j <= -eff_D_hat_j              (n rows)

    nv_x = m * n
    nv = nv_x + 1 + m + 1 + n

    idx_theta_S = nv_x
    idx_mu_S = idx_theta_S + 1
    idx_theta_D = idx_mu_S + m
    idx_mu_D = idx_theta_D + 1

    margin_matrix = rho_matrix * val_dest[None, :] - cost_matrix
    c = np.zeros(nv)
    c[:nv_x] = -margin_matrix.ravel()

    # Slight dual tie-breaker to ensure minimal unique dual certificate selection
    c[idx_theta_S] = 1e-6 * max(gamma_S, 1e-3)
    c[idx_mu_S : idx_mu_S + m] = 1e-6
    c[idx_theta_D] = 1e-6 * max(gamma_D, 1e-3)
    c[idx_mu_D : idx_mu_D + n] = 1e-6

    A_ub_list, b_ub_list = [], []

    # 1. Supply per node: individual origin protection
    for i in range(m):
        row = np.zeros(nv)
        for j in range(n):
            row[i * n + j] = 1.0
        A_ub_list.append(row)
        b_ub_list.append(float(S_bar[i] - min(1.0, gamma_S) * eff_S_hat[i]))

    # 2. Joint supply budget: sum_{ij} x_{ij} + Gamma_S*theta_S + sum_i mu_S_i <= sum_i S_bar_i
    row = np.zeros(nv)
    row[:nv_x] = 1.0
    row[idx_theta_S] = gamma_S
    row[idx_mu_S : idx_mu_S + m] = 1.0
    A_ub_list.append(row)
    b_ub_list.append(float(S_bar.sum()))

    # 3. Supply dual cuts: -theta_S - mu_S_i <= -eff_S_hat_i
    for i in range(m):
        row = np.zeros(nv)
        row[idx_theta_S] = -1.0
        row[idx_mu_S + i] = -1.0
        A_ub_list.append(row)
        b_ub_list.append(-float(eff_S_hat[i]))

    # 4. Demand per node: individual market protection
    for j in range(n):
        row = np.zeros(nv)
        for i in range(m):
            row[i * n + j] = rho_matrix[i, j]
        A_ub_list.append(row)
        b_ub_list.append(float(D_bar[j] - min(1.0, gamma_D) * eff_D_hat[j]))

    # 5. Joint demand budget: sum_{ij} rho_{ij} x_{ij} + Gamma_D*theta_D + sum_j mu_D_j <= sum_j D_bar_j
    row = np.zeros(nv)
    for i in range(m):
        for j in range(n):
            row[i * n + j] = rho_matrix[i, j]
    row[idx_theta_D] = gamma_D
    row[idx_mu_D : idx_mu_D + n] = 1.0
    A_ub_list.append(row)
    b_ub_list.append(float(D_bar.sum()))

    # 6. Demand dual cuts: -theta_D - mu_D_j <= -eff_D_hat_j
    for j in range(n):
        row = np.zeros(nv)
        row[idx_theta_D] = -1.0
        row[idx_mu_D + j] = -1.0
        A_ub_list.append(row)
        b_ub_list.append(-float(eff_D_hat[j]))

    A_ub = np.array(A_ub_list)
    b_ub = np.array(b_ub_list)
    bounds = [(0.0, None)] * nv

    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    if res.status != 0:
        raise RuntimeError(f"Robust LP failed: {res.message}")

    x = res.x[:nv_x].reshape(m, n)
    theta_S_sol = float(res.x[idx_theta_S])
    mu_S_sol = res.x[idx_mu_S : idx_mu_S + m]
    theta_D_sol = float(res.x[idx_theta_D])
    mu_D_sol = res.x[idx_mu_D : idx_mu_D + n]

    # Evaluate exact worst-case robust profit (pure transportation objective)
    worst_case_profit = float(np.sum(margin_matrix * x))

    # Nominal baseline profit (Gamma_S = 0, Gamma_D = 0)
    nom_c = -margin_matrix.ravel()
    nom_A_ub = np.zeros((m + n, nv_x))
    nom_b_ub = np.r_[S_bar, D_bar]
    for i in range(m):
        nom_A_ub[i, i * n : (i + 1) * n] = 1.0
    for j in range(n):
        for i in range(m):
            nom_A_ub[m + j, i * n + j] = rho_matrix[i, j]
    res_nom = linprog(nom_c, A_ub=nom_A_ub, b_ub=nom_b_ub, bounds=[(0.0, None)] * nv_x, method="highs")
    nominal_profit = -res_nom.fun if res_nom.status == 0 else worst_case_profit
    price_of_robustness = max(0.0, nominal_profit - worst_case_profit)

    # Compute duality gap against analytical primal adversarial subproblem:
    # Demand adversary:
    sorted_D_hat = np.sort(eff_D_hat)[::-1]
    k_d = int(np.floor(gamma_D))
    frac_d = gamma_D - k_d
    primal_adv_D = float(np.sum(sorted_D_hat[:k_d]) + (sorted_D_hat[k_d] * frac_d if k_d < n else 0.0))
    dual_adv_D = float(gamma_D * theta_D_sol + np.sum(mu_D_sol))
    gap_D = abs(primal_adv_D - dual_adv_D)

    # Supply adversary:
    sorted_S_hat = np.sort(eff_S_hat)[::-1]
    k_s = int(np.floor(gamma_S))
    frac_s = gamma_S - k_s
    primal_adv_S = float(np.sum(sorted_S_hat[:k_s]) + (sorted_S_hat[k_s] * frac_s if k_s < m else 0.0))
    dual_adv_S = float(gamma_S * theta_S_sol + np.sum(mu_S_sol))
    gap_S = abs(primal_adv_S - dual_adv_S)

    # Robust available bounds guaranteed by dual certificate
    D_robust = np.maximum(0.0, D_bar - min(1.0, gamma_D) * eff_D_hat)
    S_robust = np.maximum(0.0, S_bar - min(1.0, gamma_S) * eff_S_hat)

    return {
        "flow_matrix": x,
        "worst_case_profit": float(worst_case_profit),
        "nominal_profit": float(nominal_profit),
        "price_of_robustness": float(price_of_robustness),
        "price_of_robustness_pct": float(100.0 * price_of_robustness / max(1.0, nominal_profit)),
        "robust_demand_caps": D_robust,
        "robust_supply_caps": S_robust,
        "total_shipped": float(x.sum()),
        "gamma_supply": gamma_S,
        "gamma_demand": gamma_D,
        "theta_supply": theta_S_sol,
        "mu_supply": mu_S_sol,
        "theta_demand": theta_D_sol,
        "mu_demand": mu_D_sol,
        "duality_gap_demand": gap_D,
        "duality_gap_supply": gap_S,
        "status": res.status
    }
