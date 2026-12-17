"""REST API.  Run:  uvicorn vegplan.api:app --reload"""
from __future__ import annotations

from fastapi import FastAPI, HTTPException, Query

from .planner import Planner, PlanError

app = FastAPI(title="VegNex", version="0.1.0",
              description="Vegetable arrivals forecasts and spoilage-aware allocation plans. Prototype: read the warnings in every response.")
_planner: Planner | None = None


def get_planner() -> Planner:
    global _planner
    if _planner is None:
        _planner = Planner()
    return _planner


@app.get("/health")
def health():
    p = get_planner()
    return {"status": "ok", "data_as_of": str(p.as_of()), "warnings": p.warnings()}


@app.get("/commodities")
def commodities():
    p = get_planner()
    return {"as_of": str(p.as_of()), "commodities": p.commodities(), "warnings": p.warnings()}


@app.get("/forecast")
def forecast(commodity: str, market: str | None = None, horizon: int | None = Query(None, ge=1, le=4)):
    p = get_planner()
    try:
        rows = p.forecast(commodity, market, horizon)
    except PlanError as e:
        raise HTTPException(status_code=404, detail=str(e))
    if not rows:
        raise HTTPException(status_code=404, detail="No forecast rows match the filters.")
    return {"as_of": str(p.as_of()), "warnings": p.warnings(), "forecast": rows}


@app.get("/plan")
def plan(commodity: str, horizon: int = Query(2, ge=1, le=4), heat_c: float = Query(0.0, ge=-10, le=15),
         delay: float = Query(1.0, ge=0.5, le=5.0), method: str = Query("hybrid", pattern="^(hybrid|lp|ot)$"), nu: float | None = Query(None, ge=0)):
    p = get_planner()
    try:
        return p.plan(commodity, horizon, heat_c, delay, method, nu)
    except PlanError as e:
        raise HTTPException(status_code=404 if "Cannot plan" in str(e) or "Unknown" in str(e) else 422, detail=str(e))


@app.get("/assumptions")
def assumptions():
    pr = get_planner().params
    return {"version": pr["version"], "sources": pr["sources"], "unsourced_or_assumed": pr["unsourced"],
            "parameters": {k: pr[k] for k in ("k_ref_per_hour_at_25C", "value_rs_per_t", "freight_rs_per_t_km", "speed_kmh", "load_hours", "q10", "road_factor", "nu")}}


@app.get("/phase2")
def phase2(table: str | None = None):
    p = get_planner()
    data = p.phase2_data()
    if data is None:
        raise HTTPException(status_code=404, detail="Phase 2 results not found.")
    if table:
        clean_table = table.replace(".csv", "")
        if clean_table not in data:
            tables = [k for k in data.keys() if not k.startswith("_")]
            raise HTTPException(status_code=404, detail=f"Table '{table}' not found. Available: {tables}")
        return {"table": clean_table, "records": data[clean_table], "source_dir": data.get("_source_dir")}
    return {
        "status": "available",
        "last_updated": data.get("_mtime_display"),
        "source_dir": data.get("_source_dir"),
        "tables": [k for k in data.keys() if not k.startswith("_")]
    }
