"""Forecast lookup and allocation planning for vegetable flows.

Method (from the research notebooks): spoilage-aware entropic ("leaky") unbalanced OT gives a hedged
reference plan; a trust-region LP then solves the exact hard-constrained problem while staying close
to the OT plan (penalty `nu`). nu=0 is the exact LP; large nu returns the OT plan.

All physical and cost parameters live in data/params.json and are partly ASSUMED (see its "unsourced" list).
"""
from __future__ import annotations

import datetime as dt
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.optimize import linprog

DATA_DIR = Path(os.environ.get("VEGPLAN_DATA", Path(__file__).resolve().parent.parent / "data"))
MIN_FLOW_T = 0.05          # flows below this (t/day) are not reported
MIN_NODE_T = 0.5           # nodes with a smaller forecast median are ignored (placeholder-like series)


def haversine(la1, lo1, la2, lo2):
    r = 6371.0
    p1, p2 = np.radians(la1), np.radians(la2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lo2 - lo1) / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


def leaky_uot(c, rho, s, d, eps=0.02, tau_s=30.0, tau_d=1.0, iters=20000, tol=1e-10):
    """Entropic unbalanced OT where delivered mass is rho * shipped mass.
    Plan x_ij = exp((u_i + rho_ij v_j - c_ij) / eps); u updated in closed form, v by Newton steps."""
    m, n = c.shape
    u, v = np.zeros(m), np.zeros(n)
    for _ in range(iters):
        big_r = np.exp((rho * v[None, :] - c) / eps).sum(1)
        u_new = (eps * tau_s / (eps + tau_s)) * np.log(s / big_r)
        v_new = v.copy()
        for _ in range(40):
            e = np.exp((u_new[:, None] + rho * v_new[None, :] - c) / eps)
            mj = np.maximum((rho * e).sum(0), 1e-300)
            g = v_new + tau_d * np.log(mj) - tau_d * np.log(d)
            gp = 1.0 + tau_d * (rho ** 2 * e).sum(0) / (eps * mj)
            step = np.clip(g / gp, -5, 5)
            v_new -= step
            if np.abs(step).max() < 1e-12:
                break
        delta = max(np.abs(u_new - u).max(), np.abs(v_new - v).max())
        u, v = u_new, v_new
        if delta < tol:
            break
    return np.exp((u[:, None] + rho * v[None, :] - c) / eps), u, v


def trust_region_lp(cost, rho, s, d, x0, nu):
    """max sum (rho-cost) x - nu * sum |x - x0|  s.t. supply and (delivered <= demand) caps.
    Returns (plan, supply duals, demand duals); duals are in tonne-equivalents (multiply by commodity value for Rs/t)."""
    m, n = cost.shape
    mn = m * n
    c = np.r_[-(rho - cost).ravel(), nu * np.ones(mn)]
    rows, cols, vals, b, r = [], [], [], [], 0
    for i in range(m):
        for j in range(n):
            rows.append(r); cols.append(i * n + j); vals.append(1.0)
        b.append(s[i]); r += 1
    for j in range(n):
        for i in range(m):
            rows.append(r); cols.append(i * n + j); vals.append(rho[i, j])
        b.append(d[j]); r += 1
    x0f = x0.ravel()
    for a in range(mn):
        rows += [r, r]; cols += [a, mn + a]; vals += [1.0, -1.0]; b.append(x0f[a]); r += 1
        rows += [r, r]; cols += [a, mn + a]; vals += [-1.0, -1.0]; b.append(-x0f[a]); r += 1
    res = linprog(c, A_ub=sp.csr_matrix((vals, (rows, cols)), shape=(r, 2 * mn)), b_ub=np.array(b),
                  bounds=(0, None), method="highs")
    if res.status != 0:
        raise RuntimeError(f"LP failed: {res.message}")
    marg = -np.asarray(res.ineqlin.marginals)          # profit gained per extra unit of each right-hand side (>= 0)
    return res.x[:mn].reshape(m, n), marg[:m], marg[m:m + n]


def solve_cvar(cost: np.ndarray, rho: np.ndarray, s_p50: np.ndarray, s_p10: np.ndarray, s_p90: np.ndarray,
               d_p50: np.ndarray, d_p10: np.ndarray, d_p90: np.ndarray,
               K: int = 12, lam: float = 0.5, alpha: float = 0.8, seed: int = 42) -> np.ndarray:
    """Rockafellar-Uryasev two-stage CVaR stochastic linear programming.
    Hedges dispatch decisions over K conformal quantile arrival and demand scenarios."""
    m, n = len(s_p50), len(d_p50)
    mn = m * n
    rng = np.random.default_rng(seed)

    # Generate scenarios from conformal quantile intervals
    mu_s = np.log1p(s_p50)
    sg_s = np.maximum((np.log1p(s_p90) - np.log1p(s_p10)) / (2 * 1.2816), 0.02)
    z_s = np.sqrt(0.5) * rng.standard_normal((K, 1)) + np.sqrt(0.5) * rng.standard_normal((K, m))
    S_sc = np.clip(np.expm1(mu_s + sg_s * z_s), 0.1, None)

    mu_d = np.log1p(d_p50)
    sg_d = np.maximum((np.log1p(d_p90) - np.log1p(d_p10)) / (2 * 1.2816), 0.02)
    z_d = np.sqrt(0.5) * rng.standard_normal((K, 1)) + np.sqrt(0.5) * rng.standard_normal((K, n))
    D_sc = np.clip(np.expm1(mu_d + sg_d * z_d), 0.1, None)

    nx, per = mn + 1, mn + n + 1
    nv = nx + K * per
    c = np.zeros(nv); c[:mn] = (1 - lam) * cost.ravel(); c[mn] = -lam
    lo, hi = np.zeros(nv), np.full(nv, np.inf); lo[mn] = -np.inf
    R, C, V, b = [], [], [], []; r = 0

    def add(cols, vals, rhs):
        nonlocal r
        R.extend([r] * len(cols)); C.extend(cols); V.extend(vals); b.append(rhs); r += 1

    for k in range(K):
        o = nx + k * per; oy, os_, oz = o, o + mn, o + mn + n
        for a in range(mn): add([oy + a, a], [1, -1], 0)
        for i in range(m): add([oy + i*n + j for j in range(n)], [1] * n, S_sc[k, i])
        for j in range(n): add([os_ + j] + [oy + i*n + j for i in range(m)], [1] + [-rho[i, j] for i in range(m)], 0)
        add([mn, oz] + [os_ + j for j in range(n)] + list(range(mn)), [1, -1] + [-1] * n + list(cost.ravel()), 0)
        hi[os_:os_ + n] = D_sc[k]
        c[os_:os_ + n] = -(1 - lam) / K
        c[oz] = lam / ((1 - alpha) * K)

    res = linprog(c, A_ub=sp.csr_matrix((V, (R, C)), shape=(r, nv)), b_ub=np.array(b), bounds=list(zip(lo, hi)), method="highs")
    if res.status != 0:
        raise RuntimeError(f"CVaR LP failed: {res.message}")
    return res.x[:mn].reshape(m, n)


class PlanError(ValueError):
    """Raised when a plan cannot be built (unknown commodity, no supply or demand nodes, bad input)."""


class Planner:
    def __init__(self, data_dir: Path | str | None = None, today: dt.date | None = None):
        d = Path(data_dir) if data_dir else DATA_DIR
        self.data_dir = d
        self.params = json.loads((d / "params.json").read_text())
        self.fc = pd.read_csv(d / "latest_forecast.csv", parse_dates=["target_week"])
        self.markets = pd.read_csv(d / "markets.csv").set_index("market_key")
        if "market" not in self.fc.columns:
            self.fc["market"] = self.fc["market_key"].map(self.markets["market"].to_dict())
        clim = pd.read_csv(d / "climatology.csv")
        self.clim = {(r.market_key, int(r.month)): float(r.temp_avg) for r in clim.itertuples()}
        self.today = today or dt.date.today()

    # ------------------------------------------------------------------ metadata
    def as_of(self) -> dt.date:
        """Last observed data week (forecast origin)."""
        row = self.fc.iloc[0]
        return (row.target_week - pd.Timedelta(weeks=int(row.h))).date()

    def warnings(self) -> list[str]:
        age = (self.today - self.as_of()).days
        out = []
        if age > self.params["stale_after_days"]:
            out.append(f"Forecasts are STALE: data ends {self.as_of()} ({age} days old). Refresh the data before relying on them.")
        out.append("Supply and demand are proxied by mandi arrivals, and spoilage, freight and values are partly assumed (see /assumptions).")
        return out

    def commodities(self) -> dict:
        res = {}
        for c, g in self.fc.groupby("commodity"):
            sup = g[g.state.isin(self.params["supply_states"])].market_key.nunique()
            dem = g[~g.state.isin(self.params["supply_states"])].market_key.nunique()
            res[c] = {"supply_markets": int(sup), "demand_markets": int(dem), "plannable": bool(sup >= 1 and dem >= 1)}
        return res

    # ------------------------------------------------------------------ forecast
    def forecast(self, commodity: str, market: str | None = None, horizon: int | None = None) -> list[dict]:
        g = self.fc[self.fc.commodity.str.lower() == commodity.lower()]
        if g.empty:
            raise PlanError(f"No live forecast for '{commodity}'. Available: {sorted(self.fc.commodity.unique())}")
        if market:
            g = g[g.market_key.str.contains(market, case=False, regex=False) | g.market.str.contains(market, case=False, regex=False)]
        if horizon:
            g = g[g.h == horizon]
        lam = self.params["interval_calibration_lam"]
        out = []
        for r in g.sort_values(["market_key", "h"]).itertuples():
            l10, l50, l90 = np.log1p([r.p10, r.p50, r.p90])
            out.append(dict(market=r.market, market_key=r.market_key, state=r.state, horizon_weeks=int(r.h),
                            target_week=str(r.target_week.date()), p10=round(float(r.p10), 2), p50=round(float(r.p50), 2),
                            p90=round(float(r.p90), 2),
                            p10_calibrated=round(float(np.expm1(l50 - lam * (l50 - l10))), 2),
                            p90_calibrated=round(float(np.expm1(l50 + lam * (l90 - l50))), 2), unit="tonnes/day"))
        return out

    # ------------------------------------------------------------------ plan
    def _temp(self, key: str, month: int) -> float:
        return self.clim.get((key, month), self.clim[("__ALL__", month)])

    def plan(self, commodity: str, horizon: int = 2, heat_c: float = 0.0, delay: float = 1.0,
             method: str = "hybrid", nu: float | None = None) -> dict:
        p = self.params
        if horizon not in (1, 2, 3, 4):
            raise PlanError("horizon must be 1, 2, 3 or 4 (weeks).")
        if not (0.5 <= delay <= 5.0):
            raise PlanError("delay must be between 0.5 and 5 (multiplier on transit time).")
        if not (-10 <= heat_c <= 15):
            raise PlanError("heat_c must be between -10 and 15 (degrees C added to route temperature).")
        if method not in ("hybrid", "lp", "ot", "cvar"):
            raise PlanError("method must be 'hybrid', 'lp', 'ot' or 'cvar'.")
        match = [c for c in p["k_ref_per_hour_at_25C"] if c.lower() == commodity.lower()]
        if not match:
            raise PlanError(f"Unknown commodity '{commodity}'. Known: {sorted(p['k_ref_per_hour_at_25C'])}")
        com = match[0]
        f = self.fc[(self.fc.commodity == com) & (self.fc.h == horizon)].merge(
            self.markets[["lat", "lon"]], left_on="market_key", right_index=True)
        f = f[f.p50 >= MIN_NODE_T]
        sup = f[f.state.isin(p["supply_states"])].reset_index(drop=True)
        dem = f[~f.state.isin(p["supply_states"])].reset_index(drop=True)
        if sup.empty or dem.empty:
            raise PlanError(f"Cannot plan '{com}': need at least one supply-side and one demand-side market with a live forecast "
                            f"(found {len(sup)} supply, {len(dem)} demand).")
        s, d = sup.p50.values.astype(float), dem.p50.values.astype(float)
        month = int(sup.target_week.iloc[0].month)

        dist = haversine(sup.lat.values[:, None], sup.lon.values[:, None], dem.lat.values[None, :], dem.lon.values[None, :]) * p["road_factor"]
        hours = (dist / p["speed_kmh"] + p["load_hours"]) * delay
        ts = np.array([self._temp(k, month) for k in sup.market_key]); td = np.array([self._temp(k, month) for k in dem.market_key])
        temp = (ts[:, None] + td[None, :]) / 2 + heat_c
        k = p["k_ref_per_hour_at_25C"][com] * p["q10"] ** ((temp - 25.0) / 10.0)
        rho = np.exp(-k * hours)
        value = p["value_rs_per_t"][com]
        cost = p["freight_rs_per_t_km"] * dist / value

        scale = 0.5 * (s.sum() + d.sum())
        x_ot, u, v = leaky_uot(cost, rho, s / scale, d / scale, eps=p["eps"], tau_s=p["tau_s"], tau_d=p["tau_d"])
        x_ot = x_ot * scale
        nu_used = p["nu"] if nu is None else float(nu)
        sup_dual = dem_dual = None
        if method == "ot":
            x = x_ot
        elif method == "lp":
            x, sup_dual, dem_dual = trust_region_lp(cost, rho, s, d, x_ot, 0.0)
        elif method == "cvar":
            s_p10, s_p90 = sup.p10.values.astype(float), sup.p90.values.astype(float)
            d_p10, d_p90 = dem.p10.values.astype(float), dem.p90.values.astype(float)
            x = solve_cvar(cost, rho, s, s_p10, s_p90, d, d_p10, d_p90, K=12, lam=0.5, alpha=0.8)
            _, sup_dual, dem_dual = trust_region_lp(cost, rho, s, d, x_ot, 0.0)
        else:
            x, sup_dual, dem_dual = trust_region_lp(cost, rho, s, d, x_ot, nu_used)
        x = x * np.minimum(1.0, s / np.maximum(x.sum(1), 1e-12))[:, None]      # hard supply cap for every method
        x[x < 1e-9] = 0.0

        arrive = rho * x
        sold = np.minimum(arrive.sum(0), d)
        shipped, delivered = float(x.sum()), float(arrive.sum())
        flows = []
        for i in range(len(sup)):
            for j in range(len(dem)):
                if x[i, j] >= MIN_FLOW_T:
                    flows.append(dict(origin=sup.market[i], destination=dem.market[j], origin_key=sup.market_key[i], destination_key=dem.market_key[j],
                                      shipped_t_per_day=round(float(x[i, j]), 2), delivered_t_per_day=round(float(arrive[i, j]), 2),
                                      loss_pct=round(100 * (1 - float(rho[i, j])), 2), distance_km=round(float(dist[i, j]), 0),
                                      transit_hours=round(float(hours[i, j]), 1)))
        flows.sort(key=lambda r: -r["shipped_t_per_day"])
        sh_u = None if sup_dual is None else np.round(sup_dual * value, 0)
        sh_v = None if dem_dual is None else np.round(dem_dual * value, 0)
        return dict(
            commodity=com, horizon_weeks=horizon, target_week=str(sup.target_week.iloc[0].date()), method=method, nu=nu_used if method == "hybrid" else None,
            scenario=dict(heat_c=heat_c, transit_delay_multiplier=delay),
            totals=dict(forecast_supply_t_per_day=round(float(s.sum()), 1), shipped_t_per_day=round(shipped, 1), delivered_t_per_day=round(delivered, 1),
                        spoiled_t_per_day=round(shipped - delivered, 1), spoilage_pct_of_shipped=round(100 * (shipped - delivered) / max(shipped, 1e-9), 2),
                        unshipped_t_per_day=round(float(s.sum()) - shipped, 1), forecast_demand_t_per_day=round(float(d.sum()), 1),
                        sold_t_per_day=round(float(sold.sum()), 1),
                        net_value_rs_per_day=round(float((sold.sum() - (cost * x).sum()) * value), 0)),
            flows=flows,
            supply_nodes=[dict(market=sup.market[i], forecast_p50=round(float(s[i]), 1), shipped=round(float(x[i].sum()), 1),
                               shadow_rs_per_t=None if sh_u is None else float(sh_u[i])) for i in range(len(sup))],
            demand_nodes=[dict(market=dem.market[j], forecast_p50=round(float(d[j]), 1), delivered=round(float(arrive[:, j].sum()), 1),
                               shadow_rs_per_t=None if sh_v is None else float(sh_v[j])) for j in range(len(dem))],
            as_of=str(self.as_of()), warnings=self.warnings(),
            notes=["shadow_rs_per_t is the LP dual: extra profit (Rs) from one more tonne of supply at an origin, or one more tonne of absorbable demand at a market. "
                   "A demand value of 0 means demand there is not the binding limit. Not available for method 'ot'. Indicative only (assumed prices).",
                   "net_value_rs_per_day uses assumed values and freight; treat as indicative only."])

    # ------------------------------------------------------------------ phase 2 results
    def phase2_data(self) -> dict | None:
        """Loads Phase 2 empirical results if available, choosing the most up-to-date folder."""
        candidates = [
            self.data_dir.parent.parent.parent / "phase2_results",
            self.data_dir / "phase2_results",
            Path("phase2_results")
        ]
        valid = [p for p in candidates if p.exists() and (p / "model_comparison.csv").exists()]
        if not valid:
            return None
        p2_dir = max(valid, key=lambda p: (p / "model_comparison.csv").stat().st_mtime)

        file_map = {
            "model_comparison": "model_comparison.csv",
            "interval_coverage": "interval_coverage.csv",
            "backtest_summary": "backtest_summary.csv",
            "backtest_cases": "backtest_cases.csv",
            "envelope_check": "envelope_check.csv",
            "eps_convergence": "eps_convergence.csv",
            "jensen_gamma": "jensen_gamma.csv",
            "shared_capacity": "shared_capacity.csv",
        }
        mtime_dt = dt.datetime.fromtimestamp((p2_dir / "model_comparison.csv").stat().st_mtime)
        out = {
            "_source_dir": str(p2_dir),
            "_mtime": mtime_dt.isoformat(),
            "_mtime_display": mtime_dt.strftime("%d-%m-%Y %H:%M:%S")
        }
        for k, fn in file_map.items():
            fp = p2_dir / fn
            if fp.exists():
                df = pd.read_csv(fp)
                if k == "interval_coverage" and "Unnamed: 0" in df.columns:
                    df = df.rename(columns={"Unnamed: 0": "method"})
                elif k == "backtest_summary" and "Unnamed: 0" in df.columns:
                    df = df.rename(columns={"Unnamed: 0": "strategy"})
                elif "Unnamed: 0" in df.columns:
                    df = df.drop(columns=["Unnamed: 0"])
                out[k] = df.to_dict(orient="records")
        return out
