"""Shared causal indicator arithmetic; preserve the existing EWM seed contract.

This is the alpha=1/period recurrence used by the app, not a claim of identical
initialization to chart vendors that seed with the first period's SMA.
"""
from __future__ import annotations

import pandas as pd


def rsi_from_averages(gain: pd.Series, loss: pd.Series) -> pd.Series:
    """RSI = 100 * gain / (gain + loss); a flat, observed window is neutral.

    Positive gains with zero losses give 100, only losses give 0. Missing
    warmup averages stay missing rather than becoming an artificial signal.
    """
    total = gain + loss
    result = 100 * gain / total.where(total.ne(0))
    return result.mask(total.eq(0) & gain.notna() & loss.notna(), 50.0).clip(0, 100)
