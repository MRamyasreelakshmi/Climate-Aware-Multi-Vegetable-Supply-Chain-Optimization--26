import datetime as dt
import sys
from pathlib import Path

# Ensure parent directory (codes/) is in sys.path
_PARENT = Path(__file__).resolve().parent.parent
if str(_PARENT) not in sys.path:
    sys.path.insert(0, str(_PARENT))

import numpy as np
import pytest
from fastapi.testclient import TestClient

from vegplan import Planner, PlanError
from vegplan import api as api_module

TODAY = dt.date(2025, 1, 3)   # shortly after the bundled data ends, so forecasts are "fresh"


@pytest.fixture(scope="module")
def planner():
    return Planner(today=TODAY)


@pytest.fixture(scope="module")
def client():
    api_module._planner = Planner(today=TODAY)
    return TestClient(api_module.app)


@pytest.mark.parametrize("method", ["hybrid", "lp", "ot"])
def test_plan_respects_physical_limits(planner, method):
    r = planner.plan("Tomato", 2, method=method)
    t = r["totals"]
    assert t["shipped_t_per_day"] <= t["forecast_supply_t_per_day"] + 1e-6
    assert t["delivered_t_per_day"] <= t["shipped_t_per_day"] + 1e-6
    assert t["spoiled_t_per_day"] >= -1e-6
    assert all(f["shipped_t_per_day"] > 0 and f["delivered_t_per_day"] <= f["shipped_t_per_day"] for f in r["flows"])
    per_origin = {}
    for f in r["flows"]:
        per_origin[f["origin"]] = per_origin.get(f["origin"], 0) + f["shipped_t_per_day"]
    supply = {n["market"]: n["forecast_p50"] for n in r["supply_nodes"]}
    assert all(per_origin[k] <= supply[k] + 0.2 for k in per_origin)      # rounding tolerance


def test_heat_shock_increases_spoilage(planner):
    base = planner.plan("Tomato", 2)["totals"]["spoilage_pct_of_shipped"]
    hot = planner.plan("Tomato", 2, heat_c=8)["totals"]["spoilage_pct_of_shipped"]
    assert hot > base


def test_delay_increases_spoilage(planner):
    assert planner.plan("Onion", 2, delay=2.0)["totals"]["spoilage_pct_of_shipped"] > planner.plan("Onion", 2)["totals"]["spoilage_pct_of_shipped"]


def test_hybrid_between_lp_and_ot_in_distance_from_ot(planner):
    # nu large should reproduce (a feasible projection of) the OT plan: delivered volume close to OT's
    ot = planner.plan("Potato", 2, method="ot")["totals"]["delivered_t_per_day"]
    big = planner.plan("Potato", 2, method="hybrid", nu=50.0)["totals"]["delivered_t_per_day"]
    assert abs(ot - big) / max(ot, 1) < 0.05


def test_errors(planner):
    with pytest.raises(PlanError):
        planner.plan("Mango")
    with pytest.raises(PlanError):
        planner.plan("Brinjal")            # supply-side forecasts only
    with pytest.raises(PlanError):
        planner.plan("Tomato", horizon=9)


def test_stale_warning():
    assert any("STALE" in w for w in Planner(today=dt.date(2026, 11, 19)).warnings())
    assert not any("STALE" in w for w in Planner(today=TODAY).warnings())


def test_api(client):
    assert client.get("/health").json()["status"] == "ok"
    assert "Tomato" in client.get("/commodities").json()["commodities"]
    f = client.get("/forecast", params={"commodity": "Tomato", "market": "Azadpur", "horizon": 2})
    assert f.status_code == 200 and f.json()["forecast"][0]["p10_calibrated"] <= f.json()["forecast"][0]["p50"] <= f.json()["forecast"][0]["p90_calibrated"]
    assert client.get("/plan", params={"commodity": "Onion", "horizon": 3}).status_code == 200
    assert client.get("/plan", params={"commodity": "Brinjal"}).status_code == 404
    assert client.get("/plan", params={"commodity": "Tomato", "horizon": 7}).status_code == 422
    assert client.get("/plan", params={"commodity": "Tomato", "method": "magic"}).status_code == 422
    assert client.get("/forecast", params={"commodity": "Mango"}).status_code == 404
    assert "unsourced_or_assumed" in client.get("/assumptions").json()


def test_shadow_prices(planner):
    r = planner.plan("Tomato", 2)
    assert all(n["shadow_rs_per_t"] is not None and n["shadow_rs_per_t"] >= -1e-6 for n in r["supply_nodes"] + r["demand_nodes"])
    # supply-limited week: extra supply is valuable, extra demand capacity is not
    assert max(n["shadow_rs_per_t"] for n in r["supply_nodes"]) > 0
    assert all(n["shadow_rs_per_t"] == 0 for n in r["demand_nodes"])
    assert planner.plan("Tomato", 2, method="ot")["supply_nodes"][0]["shadow_rs_per_t"] is None


def test_phase2(planner, client):
    p2 = planner.phase2_data()
    assert p2 is not None
    assert "model_comparison" in p2
    assert "backtest_summary" in p2
    assert "shared_capacity" in p2

    r_all = client.get("/phase2")
    assert r_all.status_code == 200
    assert r_all.json()["status"] == "available"
    assert "model_comparison" in r_all.json()["tables"]

    r_tbl = client.get("/phase2", params={"table": "model_comparison"})
    assert r_tbl.status_code == 200
    assert len(r_tbl.json()["records"]) > 0

    assert client.get("/phase2", params={"table": "nonexistent_table"}).status_code == 404
