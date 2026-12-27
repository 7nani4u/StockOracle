# Attribution

## StockFlow
- Source: https://github.com/nizhanthhhh/stockflow.git
- Accessed: 2026-08-29
- License: No LICENSE file found at time of integration (default copyright). This integration is a
  clean-room reimplementation of ideas (feature schema 34 cols, 14-day ±3% dead-zone label, time-based split,
  LightGBM + Platt scaling) with no verbatim copy of StockFlow source blocks >10 lines.
  Feature formulas (RSI, MACD, etc.) are public domain. The StockFlow pretrained model file (`lgbm_model.pkl`)
  was not copied; a new model was trained on synthetic data via `scripts/train_ml_model.py`.
- If you are the StockFlow author and wish to clarify license, please open an issue.

## higgack/Stock
- Source: https://github.com/higgack/Stock
- Accessed: 2026-12-27
- License: No LICENSE file found. Only the idea of drawing a macro card sparkline as a min-max normalised
  line over a translucent area (`bot/dashboard.py`) was used; the SVG code in StockOracle was written separately.
  The CNN Fear & Greed endpoint and response field names used by `market_briefing/fear_greed.py` follow
  `bot/fear_greed_client.py`; the code was written separately.

## Other
- HybridTurtle v6.0, k-ant-daily, etc. as per existing StockOracle `market_briefing/__init__.py` headers.
