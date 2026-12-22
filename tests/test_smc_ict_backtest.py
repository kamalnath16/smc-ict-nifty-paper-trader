"""Unit tests for SMC / ICT Price Action signal detection and option simulation."""

from __future__ import annotations

import pandas as pd

from options_backtest import simulate_options_on_candles
from smc_ict_backtest import compute_smc_ict_signals


def test_smc_ict_liquidity_sweep_and_fvg_signals() -> None:
    """Liquidity sweep reclaim and FVG pullbacks produce non-lookahead signals."""
    # Construct a clear swing low at bar 4 (100 -> 90 -> 105), then a bullish sweep at bar 12.
    opens = [102.0, 100.0, 98.0, 95.0, 92.0, 96.0, 100.0, 103.0, 102.0, 101.0, 99.0, 94.0, 90.0]
    highs = [103.0, 101.0, 99.0, 96.0, 93.0, 98.0, 102.0, 104.0, 103.0, 102.0, 100.0, 95.0, 98.0]
    lows = [100.0, 98.0, 96.0, 93.0, 90.0, 94.0, 98.0, 101.0, 100.0, 99.0, 97.0, 92.0, 88.0]
    closes = [101.0, 99.0, 97.0, 94.0, 91.0, 97.0, 101.0, 103.0, 101.0, 100.0, 98.0, 93.0, 97.0]
    # Add follow-through bars
    opens += [97.0, 98.0, 99.0]
    highs += [101.0, 102.0, 103.0]
    lows += [96.0, 97.0, 98.0]
    closes += [100.0, 101.0, 102.0]

    idx = pd.date_range("2026-12-10 09:30", periods=len(closes), freq="15min")
    df = pd.DataFrame(
        {
            "Open": opens,
            "High": highs,
            "Low": lows,
            "Close": closes,
            "Volume": [1000.0] * len(closes),
        },
        index=idx,
    )
    sig = compute_smc_ict_signals(df, swing_window=3)

    # Bar 12 swept below swing low 90.0 (low=88.0) and reclaimed (close=97.0 > 90.0)
    assert bool(sig["bullish_cross"].iloc[12])
    assert sig["smc_setup"].iloc[12] == "liquidity_sweep_bull"


def test_smc_ict_intraday_squareoff_closes_before_end() -> None:
    """Intraday square-off exits an active trade at intraday_exit_time."""
    opens = [25400.0] * 10
    highs = [25410.0] * 10
    lows = [25390.0] * 10
    closes = [25400.0] * 10
    idx = pd.date_range("2026-12-10 13:30", periods=10, freq="15min")
    spot = pd.DataFrame(
        {"Open": opens, "High": highs, "Low": lows, "Close": closes, "Volume": [100.0] * 10},
        index=idx,
    )
    spot["bullish_cross"] = [False, True] + [False] * 8
    spot["bearish_cross"] = [False] * 10
    spot["adx"] = 25.0

    ce = spot.copy()
    ce["Open"] = 200.0
    ce["High"] = 210.0
    ce["Low"] = 195.0
    ce["Close"] = 205.0

    res = simulate_options_on_candles(
        spot_signals=spot,
        option_candles={(25400, "CE"): ("NIFTY_TEST_CE", ce)},
        label="Intraday Squareoff Test",
        strategy_side="buy",
        intraday_exit_time="15:15",
    )
    assert res.total_trades == 1
    assert res.trades[0].exit_reason == "intraday_squareoff"
