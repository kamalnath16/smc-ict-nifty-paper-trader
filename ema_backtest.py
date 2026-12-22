"""Local EMA crossover backtester for historical OHLCV data (simulation only)."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Literal, cast

import numpy as np
import pandas as pd
import yfinance as yf

PositionMode = Literal["long_only", "long_short"]
FillMode = Literal["next_open", "close"]


@dataclass(frozen=True)
class BacktestConfig:
    """Configuration parameters for an EMA crossover backtest."""

    symbol: str = "^NSEI"
    interval: str = "1d"
    period: str = "1y"
    fast_span: int = 20
    slow_span: int = 50
    initial_capital: float = 100_000.0
    mode: PositionMode = "long_only"
    fill_on: FillMode = "next_open"
    fee_bps: float = 0.0
    stop_loss_pct: float | None = None
    take_profit_pct: float | None = None


@dataclass(frozen=True)
class Trade:
    """Single completed simulated trade."""

    direction: Literal["LONG", "SHORT"]
    entry_time: pd.Timestamp
    entry_price: float
    exit_time: pd.Timestamp
    exit_price: float
    quantity: float
    gross_pnl: float
    fees: float
    net_pnl: float
    return_pct: float
    exit_reason: str


@dataclass(frozen=True)
class BacktestMetrics:
    """Summary performance metrics for a backtest run."""

    start_time: pd.Timestamp
    end_time: pd.Timestamp
    bars: int
    total_trades: int
    winning_trades: int
    losing_trades: int
    win_rate_pct: float
    initial_capital: float
    final_equity: float
    total_return_pct: float
    buy_and_hold_return_pct: float
    max_drawdown_pct: float
    sharpe_ratio: float
    profit_factor: float
    avg_win_pct: float
    avg_loss_pct: float


@dataclass(frozen=True)
class BacktestResult:
    """Full result bundle containing config, metrics, trades, and equity curve."""

    config: BacktestConfig
    metrics: BacktestMetrics
    trades: list[Trade]
    equity_curve: pd.DataFrame


def _as_timestamp(value: object) -> pd.Timestamp:
    """Convert an index label into a non-null pandas Timestamp."""
    ts = pd.Timestamp(cast(str | int | float | pd.Timestamp, value))
    if not isinstance(ts, pd.Timestamp) or pd.isna(ts):
        raise ValueError(f"Invalid timestamp value: {value!r}")
    return ts


def _periods_per_year(interval: str) -> float:
    """Return approximate trading bars per year for Sharpe annualization."""
    mapping = {
        "1d": 252.0,
        "1wk": 52.0,
        "1mo": 12.0,
        "1h": 252.0 * 6.25,
        "60m": 252.0 * 6.25,
        "30m": 252.0 * 12.5,
        "15m": 252.0 * 25.0,
        "5m": 252.0 * 75.0,
    }
    return mapping.get(interval, 252.0)


def _fetch_period_with_warmup(period: str, interval: str) -> str:
    """Extend fetch window when possible so slow EMA is warmed up before target window."""
    if interval in {"1d", "1wk", "1mo"} and period == "1y":
        return "2y"
    return period


def fetch_ohlcv(
    symbol: str, interval: str, period: str
) -> tuple[pd.DataFrame, pd.Timestamp | None]:
    """Download historical OHLCV bars via yfinance and return (df, evaluation_start)."""
    fetch_period = _fetch_period_with_warmup(period, interval)
    raw = yf.download(
        tickers=symbol,
        period=fetch_period,
        interval=interval,
        auto_adjust=True,
        progress=False,
        multi_level_index=False,
    )
    if raw is None or raw.empty:
        raise ValueError(f"No OHLCV data returned for {symbol} ({interval}, {period}).")

    df = raw.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    required_cols = ["Open", "High", "Low", "Close", "Volume"]
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Missing expected columns {missing} in downloaded data.")

    selected = cast(pd.DataFrame, df[required_cols])
    df = selected.dropna(subset=["Open", "High", "Low", "Close"]).sort_index()
    eval_start: pd.Timestamp | None = None
    if fetch_period != period and period == "1y" and not df.empty:
        last_ts = _as_timestamp(df.index[-1])
        eval_start = last_ts - pd.DateOffset(years=1)
    return df, eval_start


def compute_adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Compute Wilder's Average Directional Index (ADX) series from OHLC bars."""
    if period <= 0:
        raise ValueError("ADX period must be positive.")

    high = df["High"].astype(float)
    low = df["Low"].astype(float)
    close = df["Close"].astype(float)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = pd.Series(
        np.where((up_move > down_move) & (up_move > 0.0), up_move, 0.0),
        index=df.index,
        dtype=float,
    )
    minus_dm = pd.Series(
        np.where((down_move > up_move) & (down_move > 0.0), down_move, 0.0),
        index=df.index,
        dtype=float,
    )

    alpha = 1.0 / period
    atr = tr.ewm(alpha=alpha, adjust=False, min_periods=period).mean()
    plus_di = 100.0 * plus_dm.ewm(alpha=alpha, adjust=False, min_periods=period).mean() / atr
    minus_di = 100.0 * minus_dm.ewm(alpha=alpha, adjust=False, min_periods=period).mean() / atr

    di_sum = (plus_di + minus_di).replace(0.0, np.nan)
    dx = 100.0 * (plus_di - minus_di).abs() / di_sum
    adx = dx.ewm(alpha=alpha, adjust=False, min_periods=period).mean()
    return cast(pd.Series, adx)


def compute_ema_signals(
    df: pd.DataFrame,
    fast_span: int = 20,
    slow_span: int = 50,
    eval_start: pd.Timestamp | None = None,
    adx_period: int = 14,
) -> pd.DataFrame:
    """Compute fast/slow EMAs, Wilder's ADX, and crossover columns without lookahead."""
    if fast_span <= 0 or slow_span <= 0 or fast_span >= slow_span:
        raise ValueError("fast_span and slow_span must be positive with fast_span < slow_span.")

    out = df.copy()
    close = out["Close"].astype(float)
    out["ema_fast"] = close.ewm(span=fast_span, adjust=False, min_periods=fast_span).mean()
    out["ema_slow"] = close.ewm(span=slow_span, adjust=False, min_periods=slow_span).mean()
    out["adx"] = compute_adx(out, period=adx_period)

    prev_fast = out["ema_fast"].shift(1)
    prev_slow = out["ema_slow"].shift(1)
    valid = (
        out["ema_fast"].notna() & out["ema_slow"].notna() & prev_fast.notna() & prev_slow.notna()
    )

    out["bullish_cross"] = valid & (prev_fast <= prev_slow) & (out["ema_fast"] > out["ema_slow"])
    out["bearish_cross"] = valid & (prev_fast >= prev_slow) & (out["ema_fast"] < out["ema_slow"])

    if eval_start is not None:
        out = out.loc[out.index >= eval_start].copy()
    return out


def _calculate_trade_pnl(
    direction: Literal["LONG", "SHORT"],
    entry_price: float,
    exit_price: float,
    quantity: float,
    fee_bps: float,
) -> tuple[float, float, float, float]:
    """Compute gross PnL, total fees, net PnL, and percentage return for a closed trade."""
    if direction == "LONG":
        gross_pnl = (exit_price - entry_price) * quantity
        raw_ret = (exit_price / entry_price) - 1.0
    else:
        gross_pnl = (entry_price - exit_price) * quantity
        raw_ret = (entry_price / exit_price) - 1.0

    fee_rate = fee_bps / 10_000.0
    fees = (entry_price + exit_price) * quantity * fee_rate
    net_pnl = gross_pnl - fees
    return gross_pnl, fees, net_pnl, raw_ret * 100.0


def _compute_metrics(
    config: BacktestConfig,
    equity_df: pd.DataFrame,
    trades: list[Trade],
    first_close: float,
    last_close: float,
) -> BacktestMetrics:
    """Compute summary performance and risk metrics from equity curve and trade list."""
    equity = equity_df["equity"].astype(float)
    final_equity = float(equity.iloc[-1])
    total_return_pct = ((final_equity / config.initial_capital) - 1.0) * 100.0
    buy_and_hold_pct = ((last_close / first_close) - 1.0) * 100.0

    running_max = equity.cummax()
    drawdown_pct = ((equity / running_max) - 1.0) * 100.0
    dd_vals = drawdown_pct.to_numpy(dtype=float)
    max_drawdown_pct = float(abs(np.min(dd_vals))) if dd_vals.size > 0 else 0.0

    bar_returns = equity.pct_change().dropna().to_numpy(dtype=float)
    sharpe = 0.0
    if bar_returns.size > 1:
        std = float(np.std(bar_returns, ddof=1))
        if std > 0.0:
            sharpe = float(
                (np.mean(bar_returns) / std) * np.sqrt(_periods_per_year(config.interval))
            )

    wins = [t for t in trades if t.net_pnl > 0.0]
    losses = [t for t in trades if t.net_pnl <= 0.0]
    total_trades = len(trades)
    win_rate_pct = (len(wins) / total_trades) * 100.0 if total_trades > 0 else 0.0

    gross_profit = sum(t.net_pnl for t in wins)
    gross_loss = abs(sum(t.net_pnl for t in losses))
    if gross_loss > 0.0:
        profit_factor = gross_profit / gross_loss
    elif gross_profit > 0.0:
        profit_factor = float("inf")
    else:
        profit_factor = 0.0

    avg_win_pct = float(np.mean([t.return_pct for t in wins])) if wins else 0.0
    avg_loss_pct = float(np.mean([t.return_pct for t in losses])) if losses else 0.0

    return BacktestMetrics(
        start_time=_as_timestamp(equity_df.index[0]),
        end_time=_as_timestamp(equity_df.index[-1]),
        bars=len(equity_df),
        total_trades=total_trades,
        winning_trades=len(wins),
        losing_trades=len(losses),
        win_rate_pct=win_rate_pct,
        initial_capital=config.initial_capital,
        final_equity=final_equity,
        total_return_pct=total_return_pct,
        buy_and_hold_return_pct=buy_and_hold_pct,
        max_drawdown_pct=max_drawdown_pct,
        sharpe_ratio=sharpe,
        profit_factor=profit_factor,
        avg_win_pct=avg_win_pct,
        avg_loss_pct=avg_loss_pct,
    )


def run_backtest(
    df: pd.DataFrame,
    config: BacktestConfig,
    eval_start: pd.Timestamp | None = None,
) -> BacktestResult:
    """Run deterministic EMA crossover simulation on OHLCV DataFrame."""
    signals = compute_ema_signals(
        df=df,
        fast_span=config.fast_span,
        slow_span=config.slow_span,
        eval_start=eval_start,
    )
    if len(signals) < 2:
        raise ValueError("Not enough bars after signal computation to run backtest.")

    cash = config.initial_capital
    position_dir: Literal["LONG", "SHORT"] | None = None
    entry_time: pd.Timestamp | None = None
    entry_price = 0.0
    quantity = 0.0
    pending_action: (
        Literal["ENTER_LONG", "EXIT_LONG", "ENTER_SHORT", "FLIP_LONG", "FLIP_SHORT"] | None
    ) = None

    trades: list[Trade] = []
    equity_records: list[dict[str, float | pd.Timestamp]] = []

    def close_position(
        exit_ts: pd.Timestamp,
        exit_px: float,
        reason: str,
    ) -> None:
        nonlocal cash, position_dir, entry_time, entry_price, quantity
        if position_dir is None or entry_time is None:
            return
        gross_pnl, fees, net_pnl, ret_pct = _calculate_trade_pnl(
            direction=position_dir,
            entry_price=entry_price,
            exit_price=exit_px,
            quantity=quantity,
            fee_bps=config.fee_bps,
        )
        fee_rate = config.fee_bps / 10_000.0
        if position_dir == "LONG":
            cash += exit_px * quantity * (1.0 - fee_rate)
        else:
            # Short proceeds were never credited separately; settle net PnL against reserved cash.
            cash += (entry_price * quantity) + gross_pnl - (exit_px * quantity * fee_rate)
        trades.append(
            Trade(
                direction=position_dir,
                entry_time=entry_time,
                entry_price=entry_price,
                exit_time=exit_ts,
                exit_price=exit_px,
                quantity=quantity,
                gross_pnl=gross_pnl,
                fees=fees,
                net_pnl=net_pnl,
                return_pct=ret_pct,
                exit_reason=reason,
            )
        )
        position_dir = None
        entry_time = None
        entry_price = 0.0
        quantity = 0.0

    def open_position(
        direction: Literal["LONG", "SHORT"],
        open_ts: pd.Timestamp,
        open_px: float,
    ) -> None:
        nonlocal cash, position_dir, entry_time, entry_price, quantity
        fee_rate = config.fee_bps / 10_000.0
        deployable = cash / (1.0 + fee_rate)
        qty = deployable / open_px
        cash -= qty * open_px * (1.0 + fee_rate)
        position_dir = direction
        entry_time = open_ts
        entry_price = open_px
        quantity = qty

    index_list = list(signals.index)
    for idx_pos, ts_raw in enumerate(index_list):
        ts = _as_timestamp(ts_raw)
        row = signals.iloc[idx_pos]
        bar_open = float(row["Open"])
        bar_high = float(row["High"])
        bar_low = float(row["Low"])
        bar_close = float(row["Close"])

        # 1. Execute any signal generated at the previous bar's close on this bar's open.
        if config.fill_on == "next_open" and pending_action is not None:
            if pending_action == "EXIT_LONG":
                close_position(ts, bar_open, "bearish_cross")
            elif pending_action == "ENTER_LONG":
                open_position("LONG", ts, bar_open)
            elif pending_action == "ENTER_SHORT":
                open_position("SHORT", ts, bar_open)
            elif pending_action == "FLIP_LONG":
                close_position(ts, bar_open, "bullish_cross")
                open_position("LONG", ts, bar_open)
            elif pending_action == "FLIP_SHORT":
                close_position(ts, bar_open, "bearish_cross")
                open_position("SHORT", ts, bar_open)
            pending_action = None

        # 2. Check intrabar stop-loss / take-profit if configured.
        if position_dir is not None and (
            config.stop_loss_pct is not None or config.take_profit_pct is not None
        ):
            sl_hit = False
            tp_hit = False
            exit_px = bar_close
            if position_dir == "LONG":
                if config.stop_loss_pct is not None:
                    sl_px = entry_price * (1.0 - config.stop_loss_pct / 100.0)
                    if bar_low <= sl_px:
                        sl_hit = True
                        exit_px = min(bar_open, sl_px)
                if not sl_hit and config.take_profit_pct is not None:
                    tp_px = entry_price * (1.0 + config.take_profit_pct / 100.0)
                    if bar_high >= tp_px:
                        tp_hit = True
                        exit_px = max(bar_open, tp_px)
            else:
                if config.stop_loss_pct is not None:
                    sl_px = entry_price * (1.0 + config.stop_loss_pct / 100.0)
                    if bar_high >= sl_px:
                        sl_hit = True
                        exit_px = max(bar_open, sl_px)
                if not sl_hit and config.take_profit_pct is not None:
                    tp_px = entry_price * (1.0 - config.take_profit_pct / 100.0)
                    if bar_low <= tp_px:
                        tp_hit = True
                        exit_px = min(bar_open, tp_px)

            if sl_hit:
                close_position(ts, exit_px, "stop_loss")
            elif tp_hit:
                close_position(ts, exit_px, "take_profit")

        # 3. Evaluate bar-close crossover signals.
        bullish = bool(row["bullish_cross"])
        bearish = bool(row["bearish_cross"])
        is_last_bar = idx_pos == len(index_list) - 1

        if config.fill_on == "close":
            if config.mode == "long_only":
                if position_dir == "LONG" and bearish:
                    close_position(ts, bar_close, "bearish_cross")
                elif position_dir is None and bullish and not is_last_bar:
                    open_position("LONG", ts, bar_close)
            else:
                if bullish and position_dir != "LONG":
                    if position_dir == "SHORT":
                        close_position(ts, bar_close, "bullish_cross")
                    if not is_last_bar:
                        open_position("LONG", ts, bar_close)
                elif bearish and position_dir != "SHORT":
                    if position_dir == "LONG":
                        close_position(ts, bar_close, "bearish_cross")
                    if not is_last_bar:
                        open_position("SHORT", ts, bar_close)
        else:
            if not is_last_bar:
                if config.mode == "long_only":
                    if position_dir == "LONG" and bearish:
                        pending_action = "EXIT_LONG"
                    elif position_dir is None and bullish:
                        pending_action = "ENTER_LONG"
                else:
                    if bullish and position_dir != "LONG":
                        pending_action = "FLIP_LONG" if position_dir == "SHORT" else "ENTER_LONG"
                    elif bearish and position_dir != "SHORT":
                        pending_action = "FLIP_SHORT" if position_dir == "LONG" else "ENTER_SHORT"

        # Close open position at the final bar close so equity and trade log reconcile cleanly.
        if is_last_bar and position_dir is not None:
            close_position(ts, bar_close, "end_of_test")

        mark_equity = cash
        if position_dir == "LONG":
            mark_equity += quantity * bar_close
        elif position_dir == "SHORT":
            mark_equity += (entry_price * quantity) + (entry_price - bar_close) * quantity
        equity_records.append({"timestamp": ts, "equity": mark_equity})

    equity_df = pd.DataFrame(equity_records).set_index("timestamp")
    metrics = _compute_metrics(
        config=config,
        equity_df=equity_df,
        trades=trades,
        first_close=float(signals["Close"].iloc[0]),
        last_close=float(signals["Close"].iloc[-1]),
    )
    return BacktestResult(config=config, metrics=metrics, trades=trades, equity_curve=equity_df)


def format_report(result: BacktestResult) -> str:
    """Format backtest metrics and trade summary as human-readable text."""
    cfg = result.config
    m = result.metrics
    pf_str = f"{m.profit_factor:.2f}" if np.isfinite(m.profit_factor) else "inf"
    lines = [
        f"=== EMA {cfg.fast_span}/{cfg.slow_span} Crossover ({cfg.mode}) ===",
        (
            f"Symbol: {cfg.symbol} | Interval: {cfg.interval} | "
            f"Fill: {cfg.fill_on} | Fee: {cfg.fee_bps} bps"
        ),
        (
            f"Window: {m.start_time.strftime('%Y-%m-%d %H:%M')} -> "
            f"{m.end_time.strftime('%Y-%m-%d %H:%M')} ({m.bars} bars)"
        ),
        f"Initial Capital: {m.initial_capital:,.2f} -> Final Equity: {m.final_equity:,.2f}",
        (
            f"Strategy Return: {m.total_return_pct:+.2f}% | "
            f"Buy & Hold: {m.buy_and_hold_return_pct:+.2f}%"
        ),
        (
            f"Trades: {m.total_trades} (Wins: {m.winning_trades}, "
            f"Losses: {m.losing_trades}, Win Rate: {m.win_rate_pct:.1f}%)"
        ),
        (
            f"Max Drawdown: {m.max_drawdown_pct:.2f}% | Sharpe: {m.sharpe_ratio:.2f} | "
            f"Profit Factor: {pf_str}"
        ),
        f"Avg Win: {m.avg_win_pct:+.2f}% | Avg Loss: {m.avg_loss_pct:+.2f}%",
    ]
    if result.trades:
        lines.append("Trades:")
        for i, t in enumerate(result.trades, start=1):
            entry_str = t.entry_time.strftime("%Y-%m-%d %H:%M")
            exit_str = t.exit_time.strftime("%Y-%m-%d %H:%M")
            lines.append(
                f"  {i}. {t.direction:<5} {entry_str} @ {t.entry_price:,.2f} "
                f"-> {exit_str} @ {t.exit_price:,.2f} "
                f"| {t.return_pct:+.2f}% (PnL: {t.net_pnl:+,.2f}) [{t.exit_reason}]"
            )
    return "\n".join(lines)


def main() -> None:
    """CLI entrypoint to run EMA 20/50 crossover backtest locally."""
    parser = argparse.ArgumentParser(description="Run local EMA crossover backtest.")
    parser.add_argument("--symbol", default="^NSEI", help="Yahoo Finance ticker (default: ^NSEI)")
    parser.add_argument("--interval", default="1d", help="Bar interval (e.g. 1d, 15m, 5m)")
    parser.add_argument("--period", default="1y", help="Lookback period (e.g. 1y, 60d, 2y)")
    parser.add_argument("--fast", type=int, default=20, help="Fast EMA span (default: 20)")
    parser.add_argument("--slow", type=int, default=50, help="Slow EMA span (default: 50)")
    parser.add_argument("--capital", type=float, default=100_000.0, help="Initial capital")
    parser.add_argument("--fee-bps", type=float, default=0.0, help="One-way fee/slippage in bps")
    parser.add_argument(
        "--mode",
        choices=["long_only", "long_short", "both"],
        default="both",
        help="Strategy direction mode",
    )
    parser.add_argument(
        "--fill-on",
        choices=["next_open", "close"],
        default="next_open",
        help="Order fill assumption",
    )
    args = parser.parse_args()

    df, eval_start = fetch_ohlcv(args.symbol, args.interval, args.period)
    modes: list[PositionMode] = ["long_only", "long_short"] if args.mode == "both" else [args.mode]
    for mode in modes:
        cfg = BacktestConfig(
            symbol=args.symbol,
            interval=args.interval,
            period=args.period,
            fast_span=args.fast,
            slow_span=args.slow,
            initial_capital=args.capital,
            mode=mode,
            fill_on=args.fill_on,
            fee_bps=args.fee_bps,
        )
        res = run_backtest(df=df, config=cfg, eval_start=eval_start)
        print(format_report(res))
        print()


if __name__ == "__main__":
    main()
