# 🌐 VegNex Interactive Web Dashboard

Production **Streamlit Web Application** (`http://localhost:8501`) for **VegNex: Climate-Aware Multi-Vegetable Supply Chain Optimization Using Linear Programming and Optimal Transport**.

## 🚀 Quick Start

```bash
pip install -r requirements.txt
streamlit run dashboard.py
```

Or double-click **`run_website.bat`** on Windows.

## 🖥️ 6 Core Interactive Modules

1. **`🏠 Home & Advisory`**: Daily farm-to-mandi optimizer across 15 Indian states with Reefer (`0.35×` decay) vs Open Truck analysis, PyDeck 3D route widget, freshness donut chart, live Agmarknet benchmark table, and WhatsApp advisory generator.
2. **`🌾 Mandi Marketplace`**: Filterable produce lot catalog synced to state filters with 1-click **`⚡ Optimize Route`** dispatch handoff.
3. **`📊 3D Route Map`**: Interactive WebGL PyDeck 3D corridor map, crop origin clusters (`CROP_ORIGIN_HUBS`), supply capacity utilization, and demand market coverage.
4. **`🚚 Transport & Spoilage`**: Arrhenius biophysical spoilage audit across vegetables/states/districts, O-D tonnage heatmap, and CSV ledger export.
5. **`📈 Mandi Stock Forecasts`**: 4-week $P_{10}/P_{50}/P_{90}$ conformal arrival trajectories, shortage/glut classification, elasticity price forecasts, and JSON dispatch plan export.
6. **`🎯 Kisan Decision Engine`**: 6 operational tabs (Cold Storage vs Sell Today, Fuel & Toll Switching Cutoff, Highway Weather Risk, 24h Best Departure Window, 5-Class Truck Selection, and 360° Summary + Printable Official APMC Gate Pass) plus collapsible Mathematical Proof Annex (`spatio_temporal_mo_dro.py`).
