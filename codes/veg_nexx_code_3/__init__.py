"""
VegNex v3 Advanced Mathematical Optimization Suite
===================================================
A unified package for advanced Linear Programming and Mathematical Operations Research:
1. Endogenous Price-Response Piecewise-Linear LP (price_response_lp)
2. Discrete Commercial Full-Truckload MILP (milp_trucks)
3. 100-Scenario Joint Empirical Bootstrapped CVaR Stochastic LP (cvar_bootstrap_lp)
4. Bertsimas-Simchi-Levi Polyhedral Budget Robust LP (robust_lp)
5. Master Suite & Comparative Evaluator (advanced_lp_suite)
"""

try:
    from .price_response_lp import solve_price_response_lp
    from .milp_trucks import solve_milp_integer_trucks
    from .cvar_bootstrap_lp import solve_cvar_bootstrap_lp, bootstrap_scenarios
    from .robust_lp import solve_robust_lp
    from .advanced_lp_suite import AdvancedLPSuite, run_full_comparative_benchmark
except ImportError:
    from price_response_lp import solve_price_response_lp
    from milp_trucks import solve_milp_integer_trucks
    from cvar_bootstrap_lp import solve_cvar_bootstrap_lp, bootstrap_scenarios
    from robust_lp import solve_robust_lp
    from advanced_lp_suite import AdvancedLPSuite, run_full_comparative_benchmark

__all__ = [
    "solve_price_response_lp",
    "solve_milp_integer_trucks",
    "solve_cvar_bootstrap_lp",
    "bootstrap_scenarios",
    "solve_robust_lp",
    "AdvancedLPSuite",
    "run_full_comparative_benchmark"
]
