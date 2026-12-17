"""
VegNex v3 Pricing & Elasticity Manager
======================================
Module: veg nexx code 3/price_manager.py

Provides verified empirical commodity wholesale pricing, price flexibility parameters (b),
and spatial price differentiation across Indian APMC mandis.
"""

from pathlib import Path
from typing import Dict, List, Optional
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "dataset"
PRICES_FILE = DATA_DIR / "verified_commodity_prices.csv"


def load_commodity_price_table() -> pd.DataFrame:
    """Loads the verified multi-source commodity price dataset."""
    if not PRICES_FILE.exists():
        raise FileNotFoundError(f"Prices file not found: {PRICES_FILE}")
    return pd.read_csv(PRICES_FILE)


def get_verified_price(commodity: str) -> float:
    """Returns modal wholesale price in Rs/tonne."""
    df = load_commodity_price_table()
    row = df[df["commodity"].str.lower() == commodity.lower()]
    if row.empty:
        return 20000.0  # Safe fallback
    return float(row["modal_price_rs_per_tonne"].iloc[0])


def get_price_flexibility(commodity: str) -> float:
    """Returns econometric price flexibility parameter b = 1/|epsilon|."""
    df = load_commodity_price_table()
    row = df[df["commodity"].str.lower() == commodity.lower()]
    if row.empty:
        return 0.30  # Standard agri default
    return float(row["price_flexibility_b"].iloc[0])


def get_spatial_prices(commodity: str, destinations: List[str]) -> Dict[str, float]:
    """Computes destination-specific prices in Rs/tonne reflecting spatial arbitrage."""
    base_price = get_verified_price(commodity)
    df = load_commodity_price_table()
    row = df[df["commodity"].str.lower() == commodity.lower()]
    spread = float(row["mandi_spatial_spread_pct"].iloc[0]) / 100.0 if not row.empty else 0.15

    premiums = {
        "azadpur": 1.0 + spread,
        "shahdara": 1.0 + spread * 0.90,
        "keshopur": 1.0 + spread * 0.95,
        "ahmedabad": 1.0 + spread * 0.75,
        "surat": 1.0 + spread * 0.70,
        "chandigarh": 1.0 + spread * 0.60,
        "narwal": 1.0 + spread * 0.85,
        "batote": 1.0 + spread * 0.40,
        "srinagar": 1.0 + spread * 0.90,
        "parimpore": 1.0 + spread * 0.90,
        "durg": 1.0,
        "raipur": 1.0,
        "bilaspur": 1.0 + spread * 0.15,
        "rajnandgaon": 1.0,
    }

    out = {}
    for d in destinations:
        mult = 1.0
        d_lower = d.lower()
        for k, v in premiums.items():
            if k in d_lower:
                mult = v
                break
        out[d] = round(base_price * mult, 2)
    return out
