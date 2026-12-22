"""Unit tests for the local EMA crossover backtester."""

from __future__ import annotations

import pandas as pd
import pytest

from ema_backtest import BacktestConfig, compute_ema_signals, run_backtest


def _make_ohlcv(closes: list[float]) -> pd.DataFrame:
    """Build deterministic synthetic OHLCV bars from a list of close prices."""
    dates = pd.date_range("2025-01-01", periods=len(closes), freq="D")
    return pd.DataFrame(
        {
            "Open": closes,
            "High": [c * 1.01 for c in closes],
            "Low": [c * 0.99 for c in closes],
            "Close": closes,
            "Volume": [1000] * len(closes),
        },
        index=dates,
    )


def test_ema_signals_require_warmup_and_detect_crossover() -> None:
    """No signals appear before slow_span warmup; a trend shift creates a crossover."""
    closes = [100.0] * 60 + [100.0 + i * 2.0 for i in range(1, 35)]
    df = _make_ohlcv(closes)
    signals = compute_ema_signals(df, fast_span=20, slow_span=50)

    assert not bool(signals["bullish_cross"].iloc[:50].to_numpy().any())
    assert bool(signals["bullish_cross"].to_numpy().any())
    assert not bool(signals["bearish_cross"].to_numpy().any())


def test_long_only_captures_uptrend_and_exits_on_downtrend() -> None:
    """Long-only mode enters after bullish crossover and exits on bearish crossunder."""
    closes = (
        [100.0] * 55
        + [100.0 + i * 3.0 for i in range(1, 35)]
        + [202.0 - i * 4.0 for i in range(1, 45)]
    )
    df = _make_ohlcv(closes)
    cfg = BacktestConfig(symbol="TEST", fast_span=20, slow_span=50, mode="long_only")
    res = run_backtest(df, cfg)

    assert res.metrics.total_trades >= 1
    assert res.trades[0].direction == "LONG"
    assert res.trades[0].exit_reason == "bearish_cross"


def test_long_short_flips_direction_on_crossunder() -> None:
    """Long-short mode flips from LONG to SHORT on bearish crossover."""
    closes = (
        [100.0] * 55
        + [100.0 + i * 3.0 for i in range(1, 35)]
        + [202.0 - i * 4.0 for i in range(1, 45)]
    )
    df = _make_ohlcv(closes)
    cfg = BacktestConfig(symbol="TEST", fast_span=20, slow_span=50, mode="long_short")
    res = run_backtest(df, cfg)

    directions = [t.direction for t in res.trades]
    assert "LONG" in directions
    assert "SHORT" in directions


def test_invalid_ema_spans_raise_value_error() -> None:
    """Fast span >= slow span must be rejected."""
    df = _make_ohlcv([100.0] * 70)
    with pytest.raises(ValueError, match="fast_span"):
        compute_ema_signals(df, fast_span=50, slow_span=20)


def test_long_short_initial_bearish_crossover_and_fees() -> None:
    """Long-short mode enters SHORT on an initial bearish crossover and accounts for fees."""
    closes = [200.0] * 55 + [200.0 - i * 2.5 for i in range(1, 35)]
    df = _make_ohlcv(closes)
    cfg = BacktestConfig(
        symbol="TEST",
        fast_span=20,
        slow_span=50,
        mode="long_short",
        fee_bps=10.0,
    )
    res = run_backtest(df, cfg)

    assert res.metrics.total_trades == 1
    trade = res.trades[0]
    assert trade.direction == "SHORT"
    assert trade.fees > 0.0
    assert res.metrics.final_equity == pytest.approx(cfg.initial_capital + trade.net_pnl)
