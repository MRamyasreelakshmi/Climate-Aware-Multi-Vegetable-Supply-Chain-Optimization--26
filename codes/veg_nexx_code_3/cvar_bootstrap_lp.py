"""
VegNex v3 Advanced Mathematical Optimization Suite
===================================================
Module 3: 100-Scenario Joint Empirical Bootstrapped CVaR Stochastic LP

Mathematical Formulation:
-------------------------
Two-Stage Stochastic Linear Program with Conditional Value-at-Risk (Rockafellar & Uryasev).

First Stage (Here-and-Now):
    Book highway freight capacity x_ij >= 0 before market opening.

Second Stage (Wait-and-See Recourse):
    Under realized climate/harvest scenario k in {1, ..., K}:
        Supply realization: S_i^{(k)}
        Demand realization: D_j^{(k)}
    Recourse dispatch: y_ij^{(k)} <= x_ij (cannot ship more than booked)
    Delivered volume: rho_ij * y_ij^{(k)}

Objective (Risk-Return Tradeoff via lambda parameter):
    max  (1 - lambda) * E[Profit]  +  lambda * CVaR_{alpha}[Profit]

Linearized via VaR auxiliary scalar zeta and tail shortfall slacks z_k >= 0:
    max   (1 - lambda)/K * sum_k pi_k  +  lambda * [ zeta - 1/((1 - alpha)*K) * sum_k z_k ]

Constraints:
    1. Recourse limit:    y_ij^{(k)} - x_ij <= 0                       forall i,j,k
    2. Realized Supply:   sum_j y_ij^{(k)} <= S_i^{(k)}                forall i,k
    3. Realized Demand:   sum_i rho_ij * y_ij^{(k)} <= D_j^{(k)}       forall j,k
    4. CVaR Tail Link:    zeta - z_k <= pi_k(x, y^{(k)})               forall k
    5. Non-negativity:    x_ij >= 0, z_k >= 0, y_ij^{(k)} >= 0, zeta in R

Empirical Bootstrapping:
    Resamples whole historical cross-market forecast error vectors e_t = y_t - y_hat_t
    to capture spatial cross-correlations and fat tails.
"""

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog


def bootstrap_scenarios(
    nominal_supply: np.ndarray,
    nominal_demand: np.ndarray,
    historical_residuals: np.ndarray = None,
    n_scenarios: int = 100,
    seed: int = 42
) -> tuple:
    """
    Generates joint multi-market scenarios using empirical residual bootstrapping.
    Preserves spatial cross-correlations between APMC mandis.
    """
    rng = np.random.default_rng(seed)
    m = len(nominal_supply)
    n = len(nominal_demand)
    dim = m + n

    if historical_residuals is not None and len(historical_residuals) >= 5:
        # Resample entire past weekly error vectors
        n_hist = len(historical_residuals)
        boot_idx = rng.integers(0, n_hist, size=n_scenarios)
        resampled_errs = historical_residuals[boot_idx]
        if resampled_errs.shape[1] != dim:
            # Adjust dimension if needed
            resampled_errs = resampled_errs[:, :dim] if resampled_errs.shape[1] > dim else \
                np.pad(resampled_errs, ((0, 0), (0, dim - resampled_errs.shape[1])), mode="wrap")

        # Multiplicative log-normal shocks around nominals
        shocks = np.exp(np.clip(resampled_errs, -1.2, 1.2))
        S_sc = np.clip(nominal_supply[None, :] * shocks[:, :m], 0.1, None)
        D_sc = np.clip(nominal_demand[None, :] * shocks[:, m:], 0.1, None)
    else:
        # High-fidelity correlated multivariate log-normal fallback
        cov_factor = 0.18
        latent_factor = rng.standard_normal((n_scenarios, 1)) * 0.12
        idiosyncratic = rng.standard_normal((n_scenarios, dim)) * cov_factor
        total_shock = np.exp(latent_factor + idiosyncratic)
        S_sc = np.clip(nominal_supply[None, :] * total_shock[:, :m], 0.1, None)
        D_sc = np.clip(nominal_demand[None, :] * total_shock[:, m:], 0.1, None)

    return S_sc, D_sc


def solve_cvar_bootstrap_lp(
    cost_matrix: np.ndarray,
    rho_matrix: np.ndarray,
    supply_scenarios: np.ndarray,
    demand_scenarios: np.ndarray,
    val_dest: np.ndarray,
    lam: float = 0.50,
    alpha: float = 0.80,
    origin_names: list = None,
    dest_names: list = None
) -> dict:
    """
    Solves the Two-Stage Stochastic CVaR Linear Program over K scenarios.

    Parameters:
    -----------
    cost_matrix : np.ndarray (m x n)
        Unit transport freight cost (Rs per tonne).
    rho_matrix : np.ndarray (m x n)
        Freshness retention factor in (0, 1].
    supply_scenarios : np.ndarray (K x m)
        Realized harvest scenarios for each origin.
    demand_scenarios : np.ndarray (K x n)
        Realized demand absorption scenarios for each destination.
    val_dest : np.ndarray (n,)
        Destination auction rate (Rs/tonne).
    lam : float
        Risk weight in [0, 1]. (0.0 = risk-neutral expected profit, 0.9 = conservative).
    alpha : float
        Confidence level for CVaR (default 0.80 = worst 20% tail).

    Returns:
    --------
    dict containing:
        - 'first_stage_capacity': (m x n) pre-booked truck capacities x_{ij}
        - 'expected_profit': expected profit across all K scenarios
        - 'cvar_value': Conditional Value-at-Risk (mean of worst (1-alpha)% scenarios)
        - 'var_threshold': Value-at-Risk cut-off (zeta)
        - 'scenario_profits': (K,) array of realized profits per scenario
        - 'worst_case_profit': min profit across all scenarios
        - 'risk_adjusted_objective': combined objective value
    """
    cost_matrix = np.asarray(cost_matrix, dtype=float)
    rho_matrix = np.asarray(rho_matrix, dtype=float)
    S_sc = np.asarray(supply_scenarios, dtype=float)
    D_sc = np.asarray(demand_scenarios, dtype=float)
    val_dest = np.asarray(val_dest, dtype=float)

    K, m = S_sc.shape
    n = D_sc.shape[1]
    mn = m * n

    # Variable layout:
    # 0 .. mn-1              : x_{ij} (first-stage capacity)
    # mn                     : zeta (VaR scalar threshold)
    # mn+1 .. mn+K           : z_k (tail shortfall slacks)
    # For each scenario k in 0..K-1:
    #   base + k*(mn) .. base + (k+1)*mn - 1 : y_{ij}^{(k)} (recourse flows)
    ie = mn
    iz = mn + 1
    base = mn + 1 + K
    per = mn
    nv = base + K * per

    # Objective coefficients (minimize -Objective)
    # Maximizing: (1-lam)/K * sum_k [ sum_{ij} (rho_ij*v_j*y_ij^k - c_ij*x_ij) ]
    #             + lam * [ zeta - 1/((1-alpha)*K) * sum_k z_k ]
    c = np.zeros(nv)
    # Freight cost paid upfront in first stage:
    c[:mn] = (1.0 - lam) * cost_matrix.ravel()
    # VaR coefficient:
    c[ie] = -lam
    # Shortfall slacks z_k:
    c[iz : iz + K] = lam / ((1.0 - alpha) * K)

    # Upper/lower bounds
    lo = np.zeros(nv)
    hi = np.full(nv, np.inf)
    lo[ie] = -np.inf     # zeta is unconstrained in sign

    # Scenario revenue coefficients for y_{ij}^{(k)}:
    margin_matrix = rho_matrix * val_dest[None, :]
    for k in range(K):
        o = base + k * per
        c[o : o + mn] = - (1.0 - lam) / K * margin_matrix.ravel()

    # Constraint construction
    R, C, V, b = [], [], [], []
    r_idx = 0

    def add_row(cols, vals, rhs):
        nonlocal r_idx
        R.extend([r_idx] * len(cols))
        C.extend(cols)
        V.extend(vals)
        b.append(rhs)
        r_idx += 1

    for k in range(K):
        o = base + k * per
        # 1. Recourse flow limit: y_{ij}^{(k)} - x_{ij} <= 0
        for a in range(mn):
            add_row([o + a, a], [1.0, -1.0], 0.0)

        # 2. Scenario supply limit: sum_j y_{ij}^{(k)} <= S_i^{(k)}
        for i in range(m):
            cols = [o + i * n + j for j in range(n)]
            add_row(cols, [1.0] * n, S_sc[k, i])

        # 3. Scenario demand limit: sum_i (rho_ij * y_{ij}^{(k)}) <= D_j^{(k)}
        for j in range(n):
            cols = [o + i * n + j for i in range(m)]
            vals = [rho_matrix[i, j] for i in range(m)]
            add_row(cols, vals, D_sc[k, j])

        # 4. Tail shortfall coupling:
        #    zeta - z_k <= sum_{ij} [ rho_ij*v_j*y_ij^{(k)} - c_ij*x_ij ]
        #    <=> zeta - z_k + sum_{ij} c_ij*x_ij - sum_{ij} (rho_ij*v_j)*y_ij^{(k)} <= 0
        cols = [ie, iz + k] + list(range(mn)) + [o + a for a in range(mn)]
        vals = [1.0, -1.0] + list(cost_matrix.ravel()) + list(-margin_matrix.ravel())
        add_row(cols, vals, 0.0)

    A_ub = sp.csr_matrix((V, (R, C)), shape=(r_idx, nv))
    b_ub = np.array(b, dtype=float)

    res = linprog(
        c,
        A_ub=A_ub,
        b_ub=b_ub,
        bounds=list(zip(lo, hi)),
        method="highs"
    )

    if res.status != 0:
        raise RuntimeError(f"CVaR Stochastic LP failed: {res.message}")

    x = res.x[:mn].reshape(m, n)
    zeta = float(res.x[ie])
    z_k = res.x[iz : iz + K]

    # Calculate individual scenario profits
    scenario_profits = np.zeros(K)
    freight_total = (cost_matrix * x).sum()
    for k in range(K):
        o = base + k * per
        y_k = res.x[o : o + mn].reshape(m, n)
        rev_k = (margin_matrix * y_k).sum()
        scenario_profits[k] = rev_k - freight_total

    exp_profit = float(scenario_profits.mean())
    cvar_val = float(zeta - z_k.sum() / ((1.0 - alpha) * K))
    worst_profit = float(scenario_profits.min())

    return {
        "first_stage_capacity": x,
        "expected_profit": exp_profit,
        "cvar_value": cvar_val,
        "var_threshold": zeta,
        "scenario_profits": scenario_profits,
        "worst_case_profit": worst_profit,
        "risk_adjusted_objective": -res.fun,
        "lambda": lam,
        "alpha": alpha,
        "num_scenarios": K
    }
