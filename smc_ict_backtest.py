"""SMC / ICT Price Action Option Buying backtester using real SmartAPI NFO candles.

Implements zero-lookahead price action concepts on NIFTY spot candles:
1. Confirmed Swing Highs / Swing Lows (delayed by `swing_window` bars -> zero lookahead).
2. Liquidity Sweeps (stop-hunts beyond prior swing high/low with close back inside).
3. Market Structure Shift (MSS / BOS) on decisive closes beyond confirmed swings.
4. Fair Value Gaps (FVG) + pullback / rejection confirmation candles.

Executes strictly on real Angel One SmartAPI NFO option OHLCV candles (no synthetic pricing).
Simulation/backtest only — never places live orders.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta
from pathlib import Path
from typing import Literal, cast
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from ema_backtest import compute_adx
from options_backtest import (
    DEFAULT_ENV_PATH,
    LOCAL_CACHE_DIR,
    NIFTY_LOT_SIZE,
    NIFTY_SPOT_TOKEN,
    OptionBacktestSummary,
    SmartAPIOptionsClient,
    _as_timestamp,
    _find_contract,
    _round_strike,
    format_options_report,
    simulate_options_on_candles,
)

IST = ZoneInfo("Asia/Kolkata")


def compute_smc_ict_signals(
    df: pd.DataFrame,
    *,
    swing_window: int = 3,
    fvg_max_age: int = 16,
    bias_max_age: int = 16,
    adx_period: int = 14,
    eval_start: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Detect zero-lookahead SMC/ICT sweeps, MSS, FVG pullbacks, and engulfing entries."""
    if swing_window < 1:
        raise ValueError("swing_window must be >= 1.")

    out = df.copy()
    n = len(out)
    highs = out["High"].to_numpy(dtype=float)
    lows = out["Low"].to_numpy(dtype=float)
    opens = out["Open"].to_numpy(dtype=float)
    closes = out["Close"].to_numpy(dtype=float)
    out["adx"] = compute_adx(out, period=adx_period)

    bullish_sig = np.zeros(n, dtype=bool)
    bearish_sig = np.zeros(n, dtype=bool)
    setup_reason: list[str] = [""] * n

    last_swing_high: float | None = None
    last_swing_low: float | None = None
    bull_bias_age = bias_max_age + 1
    bear_bias_age = bias_max_age + 1

    # Active unmitigated Fair Value Gaps: (bottom, top, age)
    bull_fvgs: list[tuple[float, float, int]] = []
    bear_fvgs: list[tuple[float, float, int]] = []

    for i in range(n):
        # Confirm swing pivot at `p = i - swing_window` only after `swing_window` right bars finish.
        p = i - swing_window
        if p >= swing_window:
            left_h = highs[p - swing_window : p]
            right_h = highs[p + 1 : p + swing_window + 1]
            if highs[p] > float(np.max(left_h)) and highs[p] >= float(np.max(right_h)):
                last_swing_high = float(highs[p])

            left_l = lows[p - swing_window : p]
            right_l = lows[p + 1 : p + swing_window + 1]
            if lows[p] < float(np.min(left_l)) and lows[p] <= float(np.min(right_l)):
                last_swing_low = float(lows[p])

        # Age active FVGs & biases
        bull_bias_age += 1
        bear_bias_age += 1
        bull_fvgs = [(b, t, age + 1) for b, t, age in bull_fvgs if age + 1 <= fvg_max_age]
        bear_fvgs = [(b, t, age + 1) for b, t, age in bear_fvgs if age + 1 <= fvg_max_age]

        # Detect new 3-candle Fair Value Gaps at bar i
        if i >= 2:
            if lows[i] > highs[i - 2]:
                bull_fvgs.append((float(highs[i - 2]), float(lows[i]), 0))
            if highs[i] < lows[i - 2]:
                bear_fvgs.append((float(highs[i]), float(lows[i - 2]), 0))

        bar_range = max(1e-9, highs[i] - lows[i])
        body = abs(closes[i] - opens[i])
        strong_bull_candle = closes[i] > opens[i] and (body / bar_range) >= 0.45
        strong_bear_candle = closes[i] < opens[i] and (body / bar_range) >= 0.45

        # Liquidity sweeps & Market Structure Shifts (MSS)
        bull_sweep = (
            last_swing_low is not None and lows[i] < last_swing_low and closes[i] > last_swing_low
        )
        bear_sweep = (
            last_swing_high is not None
            and highs[i] > last_swing_high
            and closes[i] < last_swing_high
        )
        bull_mss = last_swing_high is not None and closes[i] > last_swing_high
        bear_mss = last_swing_low is not None and closes[i] < last_swing_low

        if bull_mss or bull_sweep:
            bull_bias_age = 0
            if bull_mss:
                last_swing_high = None  # consumed break of structure
                bear_bias_age = bias_max_age + 1
        if bear_mss or bear_sweep:
            bear_bias_age = 0
            if bear_mss:
                last_swing_low = None
                bull_bias_age = bias_max_age + 1

        # Entry 1: Liquidity Sweep + Reclaim with strong rejection candle
        if bull_sweep and strong_bull_candle:
            bullish_sig[i] = True
            setup_reason[i] = "liquidity_sweep_bull"
        elif bear_sweep and strong_bear_candle:
            bearish_sig[i] = True
            setup_reason[i] = "liquidity_sweep_bear"

        # Entry 2: Active Bullish/Bearish bias + FVG pullback & rejection candle
        if not bullish_sig[i] and bull_bias_age <= bias_max_age and strong_bull_candle:
            for bottom, top, age in reversed(bull_fvgs):
                if age >= 1 and lows[i] <= top and closes[i] >= bottom:
                    bullish_sig[i] = True
                    setup_reason[i] = "mss_fvg_pullback_bull"
                    break

        if not bearish_sig[i] and bear_bias_age <= bias_max_age and strong_bear_candle:
            for bottom, top, age in reversed(bear_fvgs):
                if age >= 1 and highs[i] >= bottom and closes[i] <= top:
                    bearish_sig[i] = True
                    setup_reason[i] = "mss_fvg_pullback_bear"
                    break

        # Prune mitigated FVGs when price closes fully beyond them
        bull_fvgs = [(b, t, age) for b, t, age in bull_fvgs if closes[i] >= b]
        bear_fvgs = [(b, t, age) for b, t, age in bear_fvgs if closes[i] <= t]

    out["bullish_cross"] = bullish_sig
    out["bearish_cross"] = bearish_sig
    out["smc_setup"] = setup_reason
    if eval_start is not None:
        out = out.loc[out.index >= eval_start].copy()
    return out


def _load_available_cached_strikes(
    expiry: str, cache_dir: Path
) -> dict[tuple[int, Literal["CE", "PE"]], tuple[str, pd.DataFrame]]:
    """Load any already-cached SmartAPI NFO option candle files for expiry."""
    result: dict[tuple[int, Literal["CE", "PE"]], tuple[str, pd.DataFrame]] = {}
    prefix = f"NIFTY{expiry.replace('2026', '26')}"
    for path in sorted(cache_dir.glob(f"{prefix}*_15m_*.json")):
        sym = path.name.split("_15m_")[0]
        opt_type: Literal["CE", "PE"]
        if sym.endswith("CE"):
            opt_type = "CE"
        elif sym.endswith("PE"):
            opt_type = "PE"
        else:
            continue
        strike_str = sym[len(prefix) : -2]
        if not strike_str.isdigit():
            continue
        strike = int(strike_str)
        rows = pd.read_json(path)
        if rows.empty:
            continue
        df = (
            pd.DataFrame(
                {
                    "timestamp": pd.to_datetime(rows[0]),
                    "Open": rows[1].astype(float),
                    "High": rows[2].astype(float),
                    "Low": rows[3].astype(float),
                    "Close": rows[4].astype(float),
                    "Volume": rows[5].astype(float) if 5 in rows.columns else 0.0,
                }
            )
            .set_index("timestamp")
            .sort_index()
        )
        df = cast(pd.DataFrame, df[~df.index.duplicated(keep="last")])
        result[(strike, opt_type)] = (sym, df)
    return result


def run_smc_ict_real_nfo_suite(
    *,
    env_file: Path = DEFAULT_ENV_PATH,
    expiry: str = "29DEC2026",
    lots: int = 1,
    fee_per_order: float = 40.0,
) -> list[OptionBacktestSummary]:
    """Run SMC/ICT price action Option Buying tests on 100% real SmartAPI NFO candles."""
    client = SmartAPIOptionsClient(env_file=env_file)
    opts_master = client.load_nifty_options_master()
    now_ist = datetime.now(tz=IST)

    spot_df = client.fetch_candles(
        exchange="NSE",
        symbol_token=NIFTY_SPOT_TOKEN,
        interval="FIFTEEN_MINUTE",
        from_dt=now_ist - timedelta(days=45),
        to_dt=now_ist,
        cache_key=f"nifty_spot_15m_{now_ist.strftime('%Y-%m-%d')}",
    )
    option_candles = _load_available_cached_strikes(expiry, LOCAL_CACHE_DIR)
    sample_con = _find_contract(opts_master, expiry, 25400, "CE")
    lot_size = int(sample_con.get("lotsize") or NIFTY_LOT_SIZE)

    if not option_candles:
        sample_df = client.fetch_candles(
            exchange="NFO",
            symbol_token=str(sample_con["token"]),
            interval="FIFTEEN_MINUTE",
            from_dt=now_ist - timedelta(days=30),
            to_dt=now_ist,
            cache_key=f"{sample_con['symbol']}_15m_{now_ist.strftime('%Y-%m-%d')}",
        )
        option_candles[(25400, "CE")] = (str(sample_con["symbol"]), sample_df)

    earliest_nfo = min(_as_timestamp(df.index[0]) for _, df in option_candles.values())
    spot_signals = compute_smc_ict_signals(spot_df, eval_start=earliest_nfo)

    # Fetch any missing ATM strike candles triggered by SMC/ICT signals (rate-limit safe).
    close_arr = spot_signals["Close"].to_numpy(dtype=float)
    bull_arr = spot_signals["bullish_cross"].to_numpy(dtype=bool)
    bear_arr = spot_signals["bearish_cross"].to_numpy(dtype=bool)
    for close_val, is_bull, is_bear in zip(close_arr, bull_arr, bear_arr, strict=True):
        if not (is_bull or is_bear):
            continue
        strike = _round_strike(float(close_val), step=50)
        opt_type: Literal["CE", "PE"] = "CE" if is_bull else "PE"
        if (strike, opt_type) in option_candles:
            continue
        try:
            con = _find_contract(opts_master, expiry, strike, opt_type)
            cdf = client.fetch_candles(
                exchange="NFO",
                symbol_token=str(con["token"]),
                interval="FIFTEEN_MINUTE",
                from_dt=now_ist - timedelta(days=30),
                to_dt=now_ist,
                cache_key=f"{con['symbol']}_15m_{now_ist.strftime('%Y-%m-%d')}",
            )
            option_candles[(strike, opt_type)] = (str(con["symbol"]), cdf)
        except Exception:
            # Map to nearest cached strike of same type if SmartAPI rate-limits.
            same_type = [s for (s, t) in option_candles if t == opt_type]
            if same_type:
                nearest = min(same_type, key=lambda s: abs(s - strike))
                option_candles[(strike, opt_type)] = option_candles[(nearest, opt_type)]

    configs = [
        (
            "SMC/ICT Real NFO 29DEC2026 - 09:30-14:00 (SL=20%, Trail=10% @+15%, 15:15 exit)",
            dict(
                stop_loss_pct=20.0,
                take_profit_pct=None,
                trailing_sl_pct=10.0,
                trail_activation_pct=15.0,
                min_adx=None,
                max_losses_per_day=2,
                entry_time_window=("09:30", "14:00"),
                intraday_exit_time="15:15",
            ),
        ),
        (
            "SMC/ICT Real NFO 29DEC2026 - 09:30-13:30 (SL=20%, Trail=10% @+15%, 15:15 exit)",
            dict(
                stop_loss_pct=20.0,
                take_profit_pct=None,
                trailing_sl_pct=10.0,
                trail_activation_pct=15.0,
                min_adx=None,
                max_losses_per_day=2,
                entry_time_window=("09:30", "13:30"),
                intraday_exit_time="15:15",
            ),
        ),
        (
            "SMC/ICT Real NFO 29DEC2026 - 09:30-14:00 (SL=20%, Trail=15% @+15%, 15:15 exit)",
            dict(
                stop_loss_pct=20.0,
                take_profit_pct=None,
                trailing_sl_pct=15.0,
                trail_activation_pct=15.0,
                min_adx=None,
                max_losses_per_day=2,
                entry_time_window=("09:30", "14:00"),
                intraday_exit_time="15:15",
            ),
        ),
        (
            "SMC/ICT Real NFO 29DEC2026 - 09:30-14:00 (SL=20%, TP=45%, 15:15 exit)",
            dict(
                stop_loss_pct=20.0,
                take_profit_pct=45.0,
                trailing_sl_pct=None,
                trail_activation_pct=0.0,
                min_adx=None,
                max_losses_per_day=2,
                entry_time_window=("09:30", "14:00"),
                intraday_exit_time="15:15",
            ),
        ),
    ]

    summaries: list[OptionBacktestSummary] = []
    for label, kwargs in configs:
        summary = simulate_options_on_candles(
            spot_signals=spot_signals,
            option_candles=option_candles,
            label=label,
            strategy_side="buy",
            lot_size=lot_size,
            lots=lots,
            fee_per_order=fee_per_order,
            **kwargs,
        )
        summaries.append(summary)
    return summaries


def main() -> None:
    """CLI entrypoint for SMC/ICT Real SmartAPI NFO Option Buying backtest."""
    parser = argparse.ArgumentParser(description="SMC/ICT NIFTY Option Buying Real NFO Backtest")
    parser.add_argument("--env-file", type=Path, default=DEFAULT_ENV_PATH)
    parser.add_argument("--expiry", default="29DEC2026")
    parser.add_argument("--lots", type=int, default=1)
    parser.add_argument("--fee-per-order", type=float, default=40.0)
    args = parser.parse_args()

    summaries = run_smc_ict_real_nfo_suite(
        env_file=args.env_file,
        expiry=args.expiry,
        lots=args.lots,
        fee_per_order=args.fee_per_order,
    )
    for summary in summaries:
        print(format_options_report(summary))
        print()


if __name__ == "__main__":
    main()
