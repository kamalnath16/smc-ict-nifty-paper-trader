"""Unit tests for NIFTY options EMA crossover simulation."""

from __future__ import annotations

from typing import Literal

import pandas as pd

from ema_backtest import compute_ema_signals
from options_backtest import (
    black_scholes_price,
    simulate_options_black_scholes,
    simulate_options_on_candles,
)
from paper_trader import evaluate_position_size


def _make_spot_and_option_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create deterministic spot trend + synthetic CE/PE candles for unit tests."""
    closes = (
        [25400.0] * 55
        + [25400.0 + i * 25.0 for i in range(1, 30)]
        + [26125.0 - i * 30.0 for i in range(1, 35)]
    )
    idx = pd.date_range("2026-12-01 09:15", periods=len(closes), freq="15min")
    spot_df = pd.DataFrame(
        {
            "Open": closes,
            "High": [c + 10.0 for c in closes],
            "Low": [c - 10.0 for c in closes],
            "Close": closes,
            "Volume": [1000.0] * len(closes),
        },
        index=idx,
    )
    ce_prices = [max(20.0, 150.0 + (c - 25400.0) * 0.55) for c in closes]
    pe_prices = [max(20.0, 150.0 + (25400.0 - c) * 0.55) for c in closes]
    ce_df = pd.DataFrame(
        {
            "Open": ce_prices,
            "High": [p + 5.0 for p in ce_prices],
            "Low": [max(5.0, p - 5.0) for p in ce_prices],
            "Close": ce_prices,
            "Volume": [500.0] * len(closes),
        },
        index=idx,
    )
    pe_df = pd.DataFrame(
        {
            "Open": pe_prices,
            "High": [p + 5.0 for p in pe_prices],
            "Low": [max(5.0, p - 5.0) for p in pe_prices],
            "Close": pe_prices,
            "Volume": [500.0] * len(closes),
        },
        index=idx,
    )
    return spot_df, ce_df, pe_df


def test_real_candle_options_buy_and_sell() -> None:
    """Option simulation enters CE/PE on spot EMA 20/50 crossovers and computes PnL."""
    spot_df, ce_df, pe_df = _make_spot_and_option_data()
    signals = compute_ema_signals(spot_df, fast_span=20, slow_span=50)

    strikes = {int(round(float(c) / 50.0) * 50) for c in spot_df["Close"]}
    candles = {}
    for s in strikes:
        candles[(s, "CE")] = (f"NIFTY_TEST_{s}CE", ce_df)
        candles[(s, "PE")] = (f"NIFTY_TEST_{s}PE", pe_df)

    buy_summary = simulate_options_on_candles(
        spot_signals=signals,
        option_candles=candles,
        label="Test Buy",
        strategy_side="buy",
        lot_size=65,
        fee_per_order=40.0,
    )
    sell_summary = simulate_options_on_candles(
        spot_signals=signals,
        option_candles=candles,
        label="Test Sell",
        strategy_side="sell",
        lot_size=65,
        fee_per_order=40.0,
    )

    assert buy_summary.total_trades >= 1
    assert buy_summary.trades[0].action == "BUY_CE"
    assert sell_summary.total_trades >= 1
    assert sell_summary.trades[0].action == "SELL_PE"


def test_black_scholes_atm_simulation_and_pricing() -> None:
    """Black-Scholes pricing is positive and 60D simulation produces option trades."""
    call_px = black_scholes_price(25400.0, 25400.0, 7.0 / 365.0, 14.0, is_call=True)
    put_px = black_scholes_price(25400.0, 25400.0, 7.0 / 365.0, 14.0, is_call=False)
    assert call_px > 100.0
    assert put_px > 80.0

    spot_df, _, _ = _make_spot_and_option_data()
    signals = compute_ema_signals(spot_df, fast_span=20, slow_span=50)
    summary = simulate_options_black_scholes(
        spot_signals=signals,
        iv_pct=14.0,
        label="Test BS",
        strategy_side="buy",
        lot_size=65,
    )
    assert summary.total_trades >= 1
    assert summary.trades[0].quantity == 65


def test_adx_filter_blocks_flat_entries_and_stop_loss_exits() -> None:
    """Very high ADX threshold skips low-ADX entries; stop_loss exits adverse moves."""
    spot_df, ce_df, pe_df = _make_spot_and_option_data()
    signals = compute_ema_signals(spot_df, fast_span=20, slow_span=50)
    assert "adx" in signals.columns

    strikes = {int(round(float(c) / 50.0) * 50) for c in spot_df["Close"]}
    candles = {}
    for s in strikes:
        candles[(s, "CE")] = (f"NIFTY_TEST_{s}CE", ce_df)
        candles[(s, "PE")] = (f"NIFTY_TEST_{s}PE", pe_df)

    blocked = simulate_options_on_candles(
        spot_signals=signals,
        option_candles=candles,
        label="High ADX",
        strategy_side="buy",
        min_adx=99.9,
    )
    assert blocked.total_trades == 0

    ce_sl_df = ce_df.copy()
    # Force an adverse intrabar drop after entry to verify stop-loss execution.
    ce_sl_df.iloc[58:, ce_sl_df.columns.get_loc("Low")] = 10.0
    ce_sl_df.iloc[58:, ce_sl_df.columns.get_loc("Close")] = 10.0
    sl_candles = {**candles}
    for s in strikes:
        sl_candles[(s, "CE")] = (f"NIFTY_TEST_{s}CE", ce_sl_df)

    with_sl = simulate_options_on_candles(
        spot_signals=signals,
        option_candles=sl_candles,
        label="SL Test",
        strategy_side="buy",
        stop_loss_pct=20.0,
    )
    assert any(t.exit_reason == "stop_loss" for t in with_sl.trades)


def test_trailing_sl_and_position_sizing() -> None:
    """Trailing SL locks gains after a peak; position sizing respects risk budget."""
    lots, risk = evaluate_position_size(
        capital=100_000.0,
        max_risk_pct=3.0,
        option_premium=200.0,
        stop_loss_pct=20.0,
        lot_size=65,
    )
    assert lots == 1
    assert risk == 2600.0

    spot_df, ce_df, pe_df = _make_spot_and_option_data()
    signals = compute_ema_signals(spot_df, fast_span=20, slow_span=50)
    strikes = {int(round(float(c) / 50.0) * 50) for c in spot_df["Close"]}
    ce_trail = ce_df.copy()
    # Rally then drop 25% to trigger trailing stop loss from peak
    ce_trail.iloc[65:, ce_trail.columns.get_loc("Low")] = 50.0
    candles: dict[tuple[int, Literal["CE", "PE"]], tuple[str, pd.DataFrame]] = {}
    for s in strikes:
        candles[(s, "CE")] = (f"NIFTY_{s}CE", ce_trail)
        candles[(s, "PE")] = (f"NIFTY_{s}PE", pe_df)

    res = simulate_options_on_candles(
        spot_signals=signals,
        option_candles=candles,
        label="Trail Test",
        strategy_side="buy",
        trailing_sl_pct=20.0,
        trail_activation_pct=15.0,
    )
    assert any(t.exit_reason == "trailing_sl" for t in res.trades)
    for t in res.trades:
        if t.exit_reason == "trailing_sl":
            assert t.exit_premium >= t.entry_premium
