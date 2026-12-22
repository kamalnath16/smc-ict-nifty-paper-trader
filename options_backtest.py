"""NIFTY options EMA 20/50 crossover backtester using Angel One SmartAPI NFO data.

Supports:
1. Real NFO historical option candles from Angel One SmartAPI (for active contracts).
2. Extended Black-Scholes ATM option simulation over 60D spot + VIX data.

Simulation/backtest only — never places live orders.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Literal, cast
from zoneinfo import ZoneInfo

import logzero
import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv
from pyotp.totp import TOTP
from SmartApi import SmartConnect

from ema_backtest import compute_ema_signals, fetch_ohlcv

IST = ZoneInfo("Asia/Kolkata")
SCRIP_MASTER_URL = "https://margincalculator.angelone.in/OpenAPI_File/files/OpenAPIScripMaster.json"
DEFAULT_ENV_PATH = Path(r"C:\Users\kamal\.gemini\antigravity\scratch\nifty-options-sr\.env")
SHARED_CACHE_DIR = Path(r"C:\Users\kamal\.gemini\antigravity\scratch\nifty-options-sr\output\cache")
LOCAL_CACHE_DIR = Path("cache")
NIFTY_LOT_SIZE = 65
INDIA_VIX_TOKEN = "99926017"
NIFTY_SPOT_TOKEN = "99926000"

OptionStrategySide = Literal["buy", "sell"]


@dataclass(frozen=True)
class OptionTrade:
    """Completed simulated NIFTY option trade."""

    strategy_side: OptionStrategySide
    action: Literal["BUY_CE", "BUY_PE", "SELL_PE", "SELL_CE"]
    contract: str
    strike: int
    lots: int
    quantity: int
    entry_time: pd.Timestamp
    entry_spot: float
    entry_premium: float
    exit_time: pd.Timestamp
    exit_spot: float
    exit_premium: float
    gross_pnl: float
    fees: float
    net_pnl: float
    return_on_premium_pct: float
    exit_reason: str


@dataclass(frozen=True)
class OptionBacktestSummary:
    """Summary metrics for an options EMA crossover simulation."""

    label: str
    strategy_side: OptionStrategySide
    window_start: pd.Timestamp
    window_end: pd.Timestamp
    bars: int
    lot_size: int
    lots: int
    total_trades: int
    winning_trades: int
    losing_trades: int
    win_rate_pct: float
    total_net_pnl: float
    max_drawdown_inr: float
    profit_factor: float
    avg_win_inr: float
    avg_loss_inr: float
    trades: list[OptionTrade]


def _as_timestamp(value: object) -> pd.Timestamp:
    ts = pd.Timestamp(cast(str | int | float | pd.Timestamp, value))
    if not isinstance(ts, pd.Timestamp) or pd.isna(ts):
        raise ValueError(f"Invalid timestamp: {value!r}")
    return ts


def _round_strike(spot: float, step: int = 50) -> int:
    return int(round(spot / step) * step)


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def black_scholes_price(
    spot: float,
    strike: float,
    t_years: float,
    iv_pct: float,
    *,
    rate: float = 0.065,
    is_call: bool = True,
) -> float:
    """Compute theoretical European option price via Black-Scholes-Merton."""
    sigma = iv_pct / 100.0
    if spot <= 0.0 or strike <= 0.0 or t_years <= 0.0 or sigma <= 0.0:
        return max(0.0, spot - strike) if is_call else max(0.0, strike - spot)

    sqrt_t = math.sqrt(t_years)
    vol_sqrt_t = sigma * sqrt_t
    d1 = (math.log(spot / strike) + (rate + 0.5 * sigma * sigma) * t_years) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t
    discount = math.exp(-rate * t_years)
    if is_call:
        return max(0.05, spot * _norm_cdf(d1) - strike * discount * _norm_cdf(d2))
    return max(0.05, strike * discount * _norm_cdf(-d2) - spot * _norm_cdf(-d1))


def _next_tuesday_expiry(ts: pd.Timestamp) -> pd.Timestamp:
    """Return the active NIFTY weekly Tuesday 15:30 expiry for timestamp ts."""
    naive = ts.tz_localize(None) if ts.tzinfo is not None else ts
    days_ahead = (1 - naive.weekday()) % 7
    exp_date = naive.normalize() + pd.Timedelta(days=days_ahead)
    exp_close = _as_timestamp(exp_date + pd.Timedelta(hours=15, minutes=30))
    if naive > exp_close:
        exp_close = _as_timestamp(exp_close + pd.Timedelta(days=7))
    return exp_close


class SmartAPIOptionsClient:
    """Read-only Angel One SmartAPI adapter with disk caching and rate-limit backoff."""

    def __init__(
        self, env_file: Path = DEFAULT_ENV_PATH, cache_dir: Path = LOCAL_CACHE_DIR
    ) -> None:
        if env_file.exists():
            load_dotenv(env_file, override=False)
        else:
            load_dotenv(override=False)

        self.api_key = os.getenv("ANGELONE_API_KEY", "").strip()
        self.client_id = os.getenv("ANGELONE_CLIENT_ID", "").strip()
        self.pin = os.getenv("ANGELONE_PIN", "").strip()
        self.totp_secret = os.getenv("ANGELONE_TOTP_SECRET", "").strip()
        if not all((self.api_key, self.client_id, self.pin, self.totp_secret)):
            raise RuntimeError("Missing ANGELONE_* credentials in environment / .env file.")

        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._api: SmartConnect | None = None
        self._last_call_ts = 0.0

    def _connect(self) -> SmartConnect:
        if self._api is not None:
            return self._api
        logzero.loglevel(logging.CRITICAL)
        api = SmartConnect(api_key=self.api_key)
        totp = TOTP(self.totp_secret).now()
        resp = api.generateSession(self.client_id, self.pin, totp)
        if not isinstance(resp, dict) or not resp.get("status"):
            raise RuntimeError("SmartAPI session login failed.")
        self._api = api
        return api

    def _call_with_backoff(self, fn: Callable[[], Any], retries: int = 4) -> Any:
        last_exc: Exception | None = None
        for attempt in range(retries):
            elapsed = time.monotonic() - self._last_call_ts
            if elapsed < 2.2:
                time.sleep(2.2 - elapsed)
            try:
                self._last_call_ts = time.monotonic()
                return fn()
            except Exception as exc:
                last_exc = exc
                if attempt + 1 >= retries:
                    break
                time.sleep(3.0 * (attempt + 1))
        assert last_exc is not None
        raise last_exc

    def load_nifty_options_master(self) -> list[dict[str, Any]]:
        """Load today's NIFTY OPTIDX contracts from shared/local cache or Angel One CDN."""
        today_str = datetime.now(tz=IST).strftime("%Y-%m-%d")
        for directory in (self.cache_dir, SHARED_CACHE_DIR):
            candidate = directory / f"nifty_nfo_master_{today_str}.json"
            if candidate.exists():
                data = json.loads(candidate.read_text(encoding="utf-8"))
                if isinstance(data, list) and data:
                    return cast(list[dict[str, Any]], data)

        resp = requests.get(
            SCRIP_MASTER_URL,
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=(10, 45),
        )
        resp.raise_for_status()
        all_scrips = resp.json()
        nifty_opts = [
            item
            for item in all_scrips
            if item.get("exch_seg") == "NFO"
            and item.get("name") == "NIFTY"
            and item.get("instrumenttype") == "OPTIDX"
        ]
        if not nifty_opts:
            raise RuntimeError("No NIFTY OPTIDX contracts found in OpenAPIScripMaster.")
        cache_file = self.cache_dir / f"nifty_nfo_master_{today_str}.json"
        cache_file.write_text(json.dumps(nifty_opts), encoding="utf-8")
        return nifty_opts

    def fetch_candles(
        self,
        exchange: str,
        symbol_token: str,
        interval: str,
        from_dt: datetime,
        to_dt: datetime,
        cache_key: str,
    ) -> pd.DataFrame:
        """Fetch historical OHLCV candles from SmartAPI with disk cache."""
        cache_file = self.cache_dir / f"{cache_key}.json"
        rows: list[list[Any]] | None = None
        if cache_file.exists():
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            if isinstance(cached, list) and cached:
                rows = cached

        if rows is None:
            api = self._connect()
            params = {
                "exchange": exchange,
                "symboltoken": symbol_token,
                "interval": interval,
                "fromdate": from_dt.strftime("%Y-%m-%d %H:%M"),
                "todate": to_dt.strftime("%Y-%m-%d %H:%M"),
            }
            resp = self._call_with_backoff(lambda: api.getCandleData(params))
            if not isinstance(resp, dict) or not resp.get("status"):
                msg = resp.get("message") if isinstance(resp, dict) else "No response"
                raise RuntimeError(f"SmartAPI getCandleData failed for {cache_key}: {msg}")
            raw_rows = resp.get("data") or []
            if not raw_rows:
                raise RuntimeError(f"No candle data returned for {cache_key}.")
            rows = cast(list[list[Any]], raw_rows)
            cache_file.write_text(json.dumps(rows), encoding="utf-8")

        records = [
            {
                "timestamp": pd.Timestamp(r[0]),
                "Open": float(r[1]),
                "High": float(r[2]),
                "Low": float(r[3]),
                "Close": float(r[4]),
                "Volume": float(r[5]) if len(r) > 5 else 0.0,
            }
            for r in rows
            if len(r) >= 5
        ]
        df = pd.DataFrame(records).set_index("timestamp").sort_index()
        df = cast(pd.DataFrame, df[~df.index.duplicated(keep="last")])
        return df

    def fetch_ltp(self, exchange: str, symbol: str, token: str) -> float:
        """Fetch current Last Traded Price (LTP) via SmartAPI read-only ltpData."""
        api = self._connect()
        resp = self._call_with_backoff(lambda: api.ltpData(exchange, symbol, token))
        if not isinstance(resp, dict) or not resp.get("status"):
            raise RuntimeError(f"SmartAPI ltpData failed for {symbol}: {resp}")
        data = resp.get("data") or {}
        ltp = data.get("ltp")
        if ltp is None:
            raise RuntimeError(f"Missing ltp in SmartAPI response for {symbol}")
        return float(ltp)

    def get_nearest_active_expiry(self, now_ist: datetime | None = None) -> str:
        """Return nearest upcoming NIFTY OPTIDX expiry (e.g. '29DEC2026')."""
        today = (now_ist or datetime.now(tz=IST)).date()
        opts = self.load_nifty_options_master()
        valid: list[tuple[datetime, str]] = []
        for item in opts:
            raw = str(item.get("expiry") or "").strip().upper()
            if not raw:
                continue
            try:
                dt = datetime.strptime(raw, "%d%b%Y")
            except ValueError:
                continue
            if dt.date() >= today:
                valid.append((dt, raw))
        if not valid:
            raise RuntimeError("No upcoming NIFTY OPTIDX expiry found in ScripMaster.")
        valid.sort(key=lambda pair: pair[0])
        return valid[0][1]


def _find_contract(
    opts_master: list[dict[str, Any]],
    expiry: str,
    strike: int,
    opt_type: Literal["CE", "PE"],
) -> dict[str, Any]:
    target_symbol_suffix = f"{strike}{opt_type}"
    for item in opts_master:
        if (
            str(item.get("expiry", "")).upper() == expiry.upper()
            and int(round(float(item["strike"]) / 100.0)) == strike
            and str(item.get("symbol", "")).endswith(target_symbol_suffix)
        ):
            return item
    raise RuntimeError(f"Contract not found for expiry={expiry}, strike={strike}, type={opt_type}")


def _summarize_option_trades(
    label: str,
    strategy_side: OptionStrategySide,
    window_start: pd.Timestamp,
    window_end: pd.Timestamp,
    bars: int,
    lot_size: int,
    lots: int,
    trades: list[OptionTrade],
) -> OptionBacktestSummary:
    wins = [t for t in trades if t.net_pnl > 0.0]
    losses = [t for t in trades if t.net_pnl <= 0.0]
    total_net_pnl = sum(t.net_pnl for t in trades)

    cum_pnl = 0.0
    peak_pnl = 0.0
    max_dd = 0.0
    for t in trades:
        cum_pnl += t.net_pnl
        peak_pnl = max(peak_pnl, cum_pnl)
        max_dd = max(max_dd, peak_pnl - cum_pnl)

    gross_profit = sum(t.net_pnl for t in wins)
    gross_loss = abs(sum(t.net_pnl for t in losses))
    if gross_loss > 0.0:
        pf = gross_profit / gross_loss
    elif gross_profit > 0.0:
        pf = float("inf")
    else:
        pf = 0.0

    return OptionBacktestSummary(
        label=label,
        strategy_side=strategy_side,
        window_start=window_start,
        window_end=window_end,
        bars=bars,
        lot_size=lot_size,
        lots=lots,
        total_trades=len(trades),
        winning_trades=len(wins),
        losing_trades=len(losses),
        win_rate_pct=(len(wins) / len(trades) * 100.0) if trades else 0.0,
        total_net_pnl=total_net_pnl,
        max_drawdown_inr=max_dd,
        profit_factor=pf,
        avg_win_inr=float(np.mean([t.net_pnl for t in wins])) if wins else 0.0,
        avg_loss_inr=float(np.mean([t.net_pnl for t in losses])) if losses else 0.0,
        trades=trades,
    )


def _compute_option_trade_pnl(
    strategy_side: OptionStrategySide,
    entry_premium: float,
    exit_premium: float,
    quantity: int,
    fee_per_order: float,
) -> tuple[float, float, float, float]:
    if strategy_side == "buy":
        gross_pnl = (exit_premium - entry_premium) * quantity
    else:
        gross_pnl = (entry_premium - exit_premium) * quantity
    fees = 2.0 * fee_per_order
    net_pnl = gross_pnl - fees
    ret_pct = (
        ((exit_premium - entry_premium) / entry_premium * 100.0)
        if strategy_side == "buy"
        else ((entry_premium - exit_premium) / entry_premium * 100.0)
    )
    return gross_pnl, fees, net_pnl, ret_pct


def simulate_options_on_candles(
    spot_signals: pd.DataFrame,
    option_candles: dict[tuple[int, Literal["CE", "PE"]], tuple[str, pd.DataFrame]],
    *,
    label: str,
    strategy_side: OptionStrategySide,
    lot_size: int = NIFTY_LOT_SIZE,
    lots: int = 1,
    fee_per_order: float = 40.0,
    stop_loss_pct: float | None = None,
    take_profit_pct: float | None = None,
    trailing_sl_pct: float | None = None,
    trail_activation_pct: float = 0.0,
    min_adx: float | None = None,
    max_losses_per_day: int | None = None,
    allowed_weekdays: set[int] | None = None,
    entry_time_window: tuple[str, str] | None = None,
    intraday_exit_time: str | None = None,
    fixed_strike: int | None = None,
) -> OptionBacktestSummary:
    """Simulate EMA 20/50 spot crossover trades using real NFO option OHLCV candles."""
    qty = lot_size * lots
    index_list = list(spot_signals.index)
    if len(index_list) < 2:
        raise ValueError("Need at least 2 bars to simulate options.")

    active_dir: Literal["BULL", "BEAR"] | None = None
    active_opt_type: Literal["CE", "PE"] | None = None
    active_strike = 0
    active_contract = ""
    entry_time: pd.Timestamp | None = None
    entry_spot = 0.0
    entry_prem = 0.0
    best_prem = 0.0
    losses_by_day: dict[str, int] = {}
    pending_action: Literal["CLOSE", "ENTER", "FLIP"] | None = None
    pending_dir: Literal["BULL", "BEAR"] | None = None
    pending_strike = 0

    trades: list[OptionTrade] = []

    def lookup_bar(
        strike: int, opt_type: Literal["CE", "PE"], ts: pd.Timestamp
    ) -> tuple[float, float, float, float] | None:
        bundle = option_candles.get((strike, opt_type))
        if bundle is None:
            return None
        _, opt_df = bundle
        if ts not in opt_df.index:
            return None
        pos = opt_df.index.get_loc(ts)
        row_idx = int(pos.start) if isinstance(pos, slice) else int(pos)
        row = opt_df.iloc[row_idx]
        return float(row["Open"]), float(row["High"]), float(row["Low"]), float(row["Close"])

    def close_active(ts: pd.Timestamp, spot_px: float, exit_prem: float, reason: str) -> None:
        nonlocal active_dir, active_opt_type, active_strike, active_contract
        nonlocal entry_time, entry_spot, entry_prem, best_prem
        if active_dir is None or active_opt_type is None or entry_time is None:
            return
        action: Literal["BUY_CE", "BUY_PE", "SELL_PE", "SELL_CE"]
        if strategy_side == "buy":
            action = "BUY_CE" if active_opt_type == "CE" else "BUY_PE"
        else:
            action = "SELL_PE" if active_opt_type == "PE" else "SELL_CE"

        gross_pnl, fees, net_pnl, ret_pct = _compute_option_trade_pnl(
            strategy_side=strategy_side,
            entry_premium=entry_prem,
            exit_premium=exit_prem,
            quantity=qty,
            fee_per_order=fee_per_order,
        )
        if net_pnl <= 0.0:
            day_key = ts.strftime("%Y-%m-%d")
            losses_by_day[day_key] = losses_by_day.get(day_key, 0) + 1
        trades.append(
            OptionTrade(
                strategy_side=strategy_side,
                action=action,
                contract=active_contract,
                strike=active_strike,
                lots=lots,
                quantity=qty,
                entry_time=entry_time,
                entry_spot=entry_spot,
                entry_premium=entry_prem,
                exit_time=ts,
                exit_spot=spot_px,
                exit_premium=exit_prem,
                gross_pnl=gross_pnl,
                fees=fees,
                net_pnl=net_pnl,
                return_on_premium_pct=ret_pct,
                exit_reason=reason,
            )
        )
        active_dir = None
        active_opt_type = None
        active_strike = 0
        active_contract = ""
        entry_time = None
        entry_spot = 0.0
        entry_prem = 0.0
        best_prem = 0.0

    def open_new(
        ts: pd.Timestamp, direction: Literal["BULL", "BEAR"], strike: int, spot_px: float
    ) -> None:
        nonlocal active_dir, active_opt_type, active_strike, active_contract
        nonlocal entry_time, entry_spot, entry_prem, best_prem
        opt_type: Literal["CE", "PE"]
        if strategy_side == "buy":
            opt_type = "CE" if direction == "BULL" else "PE"
        else:
            opt_type = "PE" if direction == "BULL" else "CE"

        bar = lookup_bar(strike, opt_type, ts)
        bundle = option_candles.get((strike, opt_type))
        if bar is None or bundle is None:
            return
        contract_name, _ = bundle
        active_dir = direction
        active_opt_type = opt_type
        active_strike = strike
        active_contract = contract_name
        entry_time = ts
        entry_spot = spot_px
        entry_prem = bar[0]
        best_prem = bar[0]

    for idx_pos, ts_raw in enumerate(index_list):
        ts = _as_timestamp(ts_raw)
        s_row = spot_signals.iloc[idx_pos]
        spot_open = float(s_row["Open"])
        spot_close = float(s_row["Close"])

        # 1. Execute pending signal on next bar's Open.
        if pending_action is not None:
            if active_dir is not None and active_opt_type is not None:
                exit_bar = lookup_bar(active_strike, active_opt_type, ts)
                if exit_bar is not None:
                    reason = "bullish_cross" if pending_dir == "BULL" else "bearish_cross"
                    close_active(ts, spot_open, exit_bar[0], reason)
            if (
                pending_action in ("ENTER", "FLIP")
                and pending_dir is not None
                and active_dir is None
            ):
                open_new(ts, pending_dir, pending_strike, spot_open)
            pending_action = None
            pending_dir = None

        # 2. Check optional SL / Trailing SL / TP on active option bar.
        if (
            active_dir is not None
            and active_opt_type is not None
            and (
                stop_loss_pct is not None
                or take_profit_pct is not None
                or trailing_sl_pct is not None
            )
        ):
            cur_bar = lookup_bar(active_strike, active_opt_type, ts)
            if cur_bar is not None:
                opt_open, opt_high, opt_low, _ = cur_bar
                if strategy_side == "buy":
                    trail_active = trailing_sl_pct is not None and best_prem >= entry_prem * (
                        1.0 + trail_activation_pct / 100.0
                    )
                    trail_px = (
                        max(
                            entry_prem if trail_activation_pct > 0.0 else 0.0,
                            best_prem * (1.0 - trailing_sl_pct / 100.0),
                        )
                        if trail_active and trailing_sl_pct is not None
                        else -1.0
                    )
                    if stop_loss_pct is not None and opt_low <= entry_prem * (
                        1.0 - stop_loss_pct / 100.0
                    ):
                        sl_px = min(opt_open, entry_prem * (1.0 - stop_loss_pct / 100.0))
                        close_active(ts, spot_close, sl_px, "stop_loss")
                    elif trail_active and opt_low <= trail_px:
                        close_active(ts, spot_close, min(opt_open, trail_px), "trailing_sl")
                    elif take_profit_pct is not None and opt_high >= entry_prem * (
                        1.0 + take_profit_pct / 100.0
                    ):
                        tp_px = max(opt_open, entry_prem * (1.0 + take_profit_pct / 100.0))
                        close_active(ts, spot_close, tp_px, "take_profit")
                    best_prem = max(best_prem, opt_high)
                else:
                    trail_active = (
                        trailing_sl_pct is not None
                        and best_prem > 0.0
                        and best_prem <= entry_prem * (1.0 - trail_activation_pct / 100.0)
                    )
                    trail_px = (
                        min(
                            entry_prem if trail_activation_pct > 0.0 else float("inf"),
                            best_prem * (1.0 + trailing_sl_pct / 100.0),
                        )
                        if trail_active and trailing_sl_pct is not None
                        else float("inf")
                    )
                    if stop_loss_pct is not None and opt_high >= entry_prem * (
                        1.0 + stop_loss_pct / 100.0
                    ):
                        sl_px = max(opt_open, entry_prem * (1.0 + stop_loss_pct / 100.0))
                        close_active(ts, spot_close, sl_px, "stop_loss")
                    elif trail_active and opt_high >= trail_px:
                        close_active(ts, spot_close, max(opt_open, trail_px), "trailing_sl")
                    elif take_profit_pct is not None and opt_low <= entry_prem * (
                        1.0 - take_profit_pct / 100.0
                    ):
                        tp_px = min(opt_open, entry_prem * (1.0 - take_profit_pct / 100.0))
                        close_active(ts, spot_close, tp_px, "take_profit")
                    best_prem = min(best_prem, opt_low) if best_prem > 0 else opt_low

        # 3. Evaluate spot EMA 20/50 crossover signal at bar close with Option Buying filters.
        bullish = bool(s_row["bullish_cross"])
        bearish = bool(s_row["bearish_cross"])
        adx_val = float(s_row["adx"]) if "adx" in spot_signals.columns else float("nan")
        trend_ok = min_adx is None or (np.isfinite(adx_val) and adx_val >= min_adx)
        day_ok = allowed_weekdays is None or ts.weekday() in allowed_weekdays
        hhmm = ts.strftime("%H:%M")
        time_ok = entry_time_window is None or (
            entry_time_window[0] <= hhmm <= entry_time_window[1]
        )
        day_losses = losses_by_day.get(ts.strftime("%Y-%m-%d"), 0)
        loss_cap_ok = max_losses_per_day is None or day_losses < max_losses_per_day
        entry_allowed = trend_ok and day_ok and time_ok and loss_cap_ok

        is_last = idx_pos == len(index_list) - 1
        if not is_last:
            if bullish and active_dir != "BULL":
                pending_dir = "BULL"
                pending_strike = (
                    fixed_strike if fixed_strike is not None else _round_strike(spot_close, step=50)
                )
                if active_dir == "BEAR":
                    pending_action = "FLIP" if entry_allowed else "CLOSE"
                elif entry_allowed:
                    pending_action = "ENTER"
            elif bearish and active_dir != "BEAR":
                pending_dir = "BEAR"
                pending_strike = (
                    fixed_strike if fixed_strike is not None else _round_strike(spot_close, step=50)
                )
                if active_dir == "BULL":
                    pending_action = "FLIP" if entry_allowed else "CLOSE"
                elif entry_allowed:
                    pending_action = "ENTER"

        # 4. Close at intraday square-off or final bar close.
        should_square_off = intraday_exit_time is not None and hhmm >= intraday_exit_time
        if (
            (is_last or should_square_off)
            and active_dir is not None
            and active_opt_type is not None
        ):
            close_reason = "end_of_test" if is_last else "intraday_squareoff"
            last_bar = lookup_bar(active_strike, active_opt_type, ts)
            if last_bar is None:
                # Fall back to last available candle before or at ts.
                bundle = option_candles.get((active_strike, active_opt_type))
                if bundle is not None:
                    _, opt_df = bundle
                    prior = opt_df.loc[opt_df.index <= ts]
                    if not prior.empty:
                        close_active(ts, spot_close, float(prior["Close"].iloc[-1]), close_reason)
            else:
                close_active(ts, spot_close, last_bar[3], close_reason)
            if should_square_off:
                pending_action = None
                pending_dir = None

    return _summarize_option_trades(
        label=label,
        strategy_side=strategy_side,
        window_start=_as_timestamp(index_list[0]),
        window_end=_as_timestamp(index_list[-1]),
        bars=len(index_list),
        lot_size=lot_size,
        lots=lots,
        trades=trades,
    )


def simulate_options_black_scholes(
    spot_signals: pd.DataFrame,
    *,
    iv_pct: float,
    label: str,
    strategy_side: OptionStrategySide,
    lot_size: int = NIFTY_LOT_SIZE,
    lots: int = 1,
    fee_per_order: float = 40.0,
    stop_loss_pct: float | None = None,
    take_profit_pct: float | None = None,
    min_adx: float | None = None,
) -> OptionBacktestSummary:
    """Approximate 60D ATM NIFTY option backtest via Black-Scholes + weekly Tuesday expiry."""
    qty = lot_size * lots
    index_list = list(spot_signals.index)
    if len(index_list) < 2:
        raise ValueError("Need at least 2 bars for Black-Scholes option simulation.")

    active_dir: Literal["BULL", "BEAR"] | None = None
    active_opt_type: Literal["CE", "PE"] | None = None
    active_strike = 0
    active_expiry: pd.Timestamp | None = None
    entry_time: pd.Timestamp | None = None
    entry_spot = 0.0
    entry_prem = 0.0
    pending_action: Literal["CLOSE", "ENTER", "FLIP"] | None = None
    pending_dir: Literal["BULL", "BEAR"] | None = None
    pending_strike = 0
    trades: list[OptionTrade] = []

    def bs_prem(
        spot_px: float, strike: int, ts: pd.Timestamp, expiry: pd.Timestamp, opt_type: str
    ) -> float:
        naive_ts = ts.tz_localize(None) if ts.tzinfo is not None else ts
        dte_days = max(1.0 / 24.0, (expiry - naive_ts).total_seconds() / 86400.0)
        return black_scholes_price(
            spot=spot_px,
            strike=float(strike),
            t_years=dte_days / 365.0,
            iv_pct=iv_pct,
            is_call=(opt_type == "CE"),
        )

    def close_active(ts: pd.Timestamp, spot_px: float, reason: str) -> None:
        nonlocal active_dir, active_opt_type, active_strike, active_expiry
        nonlocal entry_time, entry_spot, entry_prem
        if (
            active_dir is None
            or active_opt_type is None
            or active_expiry is None
            or entry_time is None
        ):
            return
        exit_prem = bs_prem(spot_px, active_strike, ts, active_expiry, active_opt_type)
        action: Literal["BUY_CE", "BUY_PE", "SELL_PE", "SELL_CE"]
        if strategy_side == "buy":
            action = "BUY_CE" if active_opt_type == "CE" else "BUY_PE"
        else:
            action = "SELL_PE" if active_opt_type == "PE" else "SELL_CE"

        gross_pnl, fees, net_pnl, ret_pct = _compute_option_trade_pnl(
            strategy_side=strategy_side,
            entry_premium=entry_prem,
            exit_premium=exit_prem,
            quantity=qty,
            fee_per_order=fee_per_order,
        )
        contract_label = (
            f"NIFTY_{active_expiry.strftime('%d%b%y').upper()}_{active_strike}{active_opt_type}(BS)"
        )
        trades.append(
            OptionTrade(
                strategy_side=strategy_side,
                action=action,
                contract=contract_label,
                strike=active_strike,
                lots=lots,
                quantity=qty,
                entry_time=entry_time,
                entry_spot=entry_spot,
                entry_premium=entry_prem,
                exit_time=ts,
                exit_spot=spot_px,
                exit_premium=exit_prem,
                gross_pnl=gross_pnl,
                fees=fees,
                net_pnl=net_pnl,
                return_on_premium_pct=ret_pct,
                exit_reason=reason,
            )
        )
        active_dir = None
        active_opt_type = None
        active_strike = 0
        active_expiry = None
        entry_time = None
        entry_spot = 0.0
        entry_prem = 0.0

    def open_new(
        ts: pd.Timestamp, direction: Literal["BULL", "BEAR"], strike: int, spot_px: float
    ) -> None:
        nonlocal active_dir, active_opt_type, active_strike, active_expiry
        nonlocal entry_time, entry_spot, entry_prem
        opt_type: Literal["CE", "PE"]
        if strategy_side == "buy":
            opt_type = "CE" if direction == "BULL" else "PE"
        else:
            opt_type = "PE" if direction == "BULL" else "CE"

        expiry = _next_tuesday_expiry(ts)
        active_dir = direction
        active_opt_type = opt_type
        active_strike = strike
        active_expiry = expiry
        entry_time = ts
        entry_spot = spot_px
        entry_prem = bs_prem(spot_px, strike, ts, expiry, opt_type)

    for idx_pos, ts_raw in enumerate(index_list):
        ts = _as_timestamp(ts_raw)
        s_row = spot_signals.iloc[idx_pos]
        spot_open = float(s_row["Open"])
        spot_close = float(s_row["Close"])

        # Handle weekly expiry rollover if a trade stays open past 15:30 expiry.
        if active_dir is not None and active_expiry is not None:
            naive_ts = ts.tz_localize(None) if ts.tzinfo is not None else ts
            if naive_ts >= active_expiry:
                saved_dir = active_dir
                close_active(ts, spot_open, "expiry_roll")
                open_new(ts, saved_dir, _round_strike(spot_open, 50), spot_open)

        if pending_action is not None:
            if active_dir is not None:
                reason = "bullish_cross" if pending_dir == "BULL" else "bearish_cross"
                close_active(ts, spot_open, reason)
            if (
                pending_action in ("ENTER", "FLIP")
                and pending_dir is not None
                and active_dir is None
            ):
                open_new(ts, pending_dir, pending_strike, spot_open)
            pending_action = None
            pending_dir = None

        if (
            active_dir is not None
            and active_opt_type is not None
            and active_expiry is not None
            and (stop_loss_pct is not None or take_profit_pct is not None)
        ):
            cur_prem = bs_prem(spot_close, active_strike, ts, active_expiry, active_opt_type)
            if strategy_side == "buy":
                if stop_loss_pct is not None and cur_prem <= entry_prem * (
                    1.0 - stop_loss_pct / 100.0
                ):
                    close_active(ts, spot_close, "stop_loss")
                elif take_profit_pct is not None and cur_prem >= entry_prem * (
                    1.0 + take_profit_pct / 100.0
                ):
                    close_active(ts, spot_close, "take_profit")
            else:
                if stop_loss_pct is not None and cur_prem >= entry_prem * (
                    1.0 + stop_loss_pct / 100.0
                ):
                    close_active(ts, spot_close, "stop_loss")
                elif take_profit_pct is not None and cur_prem <= entry_prem * (
                    1.0 - take_profit_pct / 100.0
                ):
                    close_active(ts, spot_close, "take_profit")

        bullish = bool(s_row["bullish_cross"])
        bearish = bool(s_row["bearish_cross"])
        adx_val = float(s_row["adx"]) if "adx" in spot_signals.columns else float("nan")
        trend_ok = min_adx is None or (np.isfinite(adx_val) and adx_val >= min_adx)
        is_last = idx_pos == len(index_list) - 1
        if not is_last:
            if bullish and active_dir != "BULL":
                pending_dir = "BULL"
                pending_strike = _round_strike(spot_close, step=50)
                if active_dir == "BEAR":
                    pending_action = "FLIP" if trend_ok else "CLOSE"
                elif trend_ok:
                    pending_action = "ENTER"
            elif bearish and active_dir != "BEAR":
                pending_dir = "BEAR"
                pending_strike = _round_strike(spot_close, step=50)
                if active_dir == "BULL":
                    pending_action = "FLIP" if trend_ok else "CLOSE"
                elif trend_ok:
                    pending_action = "ENTER"

        if is_last and active_dir is not None:
            close_active(ts, spot_close, "end_of_test")

    return _summarize_option_trades(
        label=label,
        strategy_side=strategy_side,
        window_start=_as_timestamp(index_list[0]),
        window_end=_as_timestamp(index_list[-1]),
        bars=len(index_list),
        lot_size=lot_size,
        lots=lots,
        trades=trades,
    )


def format_options_report(summary: OptionBacktestSummary) -> str:
    """Format an option backtest summary and trade log as readable text."""
    pf_str = f"{summary.profit_factor:.2f}" if np.isfinite(summary.profit_factor) else "inf"
    lines = [
        f"=== {summary.label} ({summary.strategy_side.upper()}) ===",
        (
            f"Window: {summary.window_start.strftime('%Y-%m-%d %H:%M')} -> "
            f"{summary.window_end.strftime('%Y-%m-%d %H:%M')} ({summary.bars} bars)"
        ),
        (
            f"Position Size: {summary.lots} lot(s) x {summary.lot_size} = "
            f"{summary.lots * summary.lot_size} qty"
        ),
        (
            f"Trades: {summary.total_trades} (Wins: {summary.winning_trades}, "
            f"Losses: {summary.losing_trades}, Win Rate: {summary.win_rate_pct:.1f}%)"
        ),
        (
            f"Net PnL: INR {summary.total_net_pnl:+,.2f} | "
            f"Max Drawdown: INR {summary.max_drawdown_inr:,.2f} | Profit Factor: {pf_str}"
        ),
        f"Avg Win: INR {summary.avg_win_inr:+,.2f} | Avg Loss: INR {summary.avg_loss_inr:+,.2f}",
    ]
    if summary.trades:
        lines.append("Trades:")
        for i, t in enumerate(summary.trades, start=1):
            lines.append(
                f"  {i}. {t.action:<7} {t.contract} | "
                f"{t.entry_time.strftime('%Y-%m-%d %H:%M')} @ {t.entry_premium:.2f} -> "
                f"{t.exit_time.strftime('%Y-%m-%d %H:%M')} @ {t.exit_premium:.2f} "
                f"| {t.return_on_premium_pct:+.1f}% | Net: {t.net_pnl:+,.2f} [{t.exit_reason}]"
            )
    return "\n".join(lines)


def run_smartapi_options_suite(
    *,
    env_file: Path = DEFAULT_ENV_PATH,
    expiry: str = "29DEC2026",
    lots: int = 1,
    fee_per_order: float = 40.0,
    min_adx: float | None = None,
    stop_loss_pct: float | None = None,
    take_profit_pct: float | None = None,
    include_1y_bs: bool = True,
) -> list[OptionBacktestSummary]:
    """Fetch real SmartAPI spot + NFO option candles and run buy/sell EMA 20/50 tests."""
    client = SmartAPIOptionsClient(env_file=env_file)
    opts_master = client.load_nifty_options_master()
    now_ist = datetime.now(tz=IST)
    spot_from = now_ist - timedelta(days=45)

    spot_df = client.fetch_candles(
        exchange="NSE",
        symbol_token=NIFTY_SPOT_TOKEN,
        interval="FIFTEEN_MINUTE",
        from_dt=spot_from,
        to_dt=now_ist,
        cache_key=f"nifty_spot_15m_{now_ist.strftime('%Y-%m-%d')}",
    )

    # Fetch 15m candles for a sample active contract to determine exact NFO history start.
    sample_con = _find_contract(opts_master, expiry, 25400, "CE")
    sample_df = client.fetch_candles(
        exchange="NFO",
        symbol_token=str(sample_con["token"]),
        interval="FIFTEEN_MINUTE",
        from_dt=now_ist - timedelta(days=30),
        to_dt=now_ist,
        cache_key=f"{sample_con['symbol']}_15m_{now_ist.strftime('%Y-%m-%d')}",
    )
    nfo_start = _as_timestamp(sample_df.index[0])
    spot_signals = compute_ema_signals(spot_df, fast_span=20, slow_span=50, eval_start=nfo_start)

    # Identify only the exact strikes triggered on crossovers to minimize API calls.
    needed_strikes: set[int] = set()
    close_arr = spot_signals["Close"].to_numpy(dtype=float)
    bull_arr = spot_signals["bullish_cross"].to_numpy(dtype=bool)
    bear_arr = spot_signals["bearish_cross"].to_numpy(dtype=bool)
    for close_val, is_bull, is_bear in zip(close_arr, bull_arr, bear_arr, strict=True):
        if is_bull or is_bear:
            needed_strikes.add(_round_strike(float(close_val), step=50))

    option_candles: dict[tuple[int, Literal["CE", "PE"]], tuple[str, pd.DataFrame]] = {
        (25400, "CE"): (str(sample_con["symbol"]), sample_df)
    }
    lot_size = int(sample_con.get("lotsize") or NIFTY_LOT_SIZE)

    rate_limit_note: str | None = None
    for strike in sorted(needed_strikes):
        for opt_type in ("CE", "PE"):
            key: tuple[int, Literal["CE", "PE"]] = (strike, opt_type)
            if key in option_candles:
                continue
            con = _find_contract(opts_master, expiry, strike, opt_type)
            try:
                cdf = client.fetch_candles(
                    exchange="NFO",
                    symbol_token=str(con["token"]),
                    interval="FIFTEEN_MINUTE",
                    from_dt=now_ist - timedelta(days=30),
                    to_dt=now_ist,
                    cache_key=f"{con['symbol']}_15m_{now_ist.strftime('%Y-%m-%d')}",
                )
                option_candles[key] = (str(con["symbol"]), cdf)
            except Exception as exc:
                rate_limit_note = (
                    f"SmartAPI NFO rate-limited/unavailable for extra strikes ({exc}); "
                    f"using cached {sample_con['symbol']} candles for Real NFO test."
                )
                break
        if rate_limit_note is not None:
            break

    summaries: list[OptionBacktestSummary] = []
    use_fixed = 25400 if rate_limit_note is not None else None
    filter_tags: list[str] = []
    if min_adx is not None:
        filter_tags.append(f"ADX>={min_adx:.0f}")
    if stop_loss_pct is not None:
        filter_tags.append(f"SL={stop_loss_pct:.0f}%")
    if take_profit_pct is not None:
        filter_tags.append(f"TP={take_profit_pct:.0f}%")
    tag_str = (", " + ", ".join(filter_tags)) if filter_tags else ""

    nfo_label = (
        f"Real SmartAPI NFO {sample_con['symbol']} Only (15m, EMA 20/50{tag_str})"
        if use_fixed is not None
        else f"Real SmartAPI NFO {expiry} Dynamic ATM Options (15m, EMA 20/50{tag_str})"
    )
    if rate_limit_note is not None:
        print(f"NOTE: {rate_limit_note}\n")

    for side in ("buy", "sell"):
        s_side = cast(OptionStrategySide, side)
        summaries.append(
            simulate_options_on_candles(
                spot_signals=spot_signals,
                option_candles=option_candles,
                label=nfo_label,
                strategy_side=s_side,
                lot_size=lot_size,
                lots=lots,
                fee_per_order=fee_per_order,
                stop_loss_pct=stop_loss_pct,
                take_profit_pct=take_profit_pct,
                min_adx=min_adx,
                fixed_strike=use_fixed,
            )
        )

    # Also run 60D (15m) and optionally 1Y (1d) Black-Scholes approximations.
    bs_windows = [("15m", "60d", "60D 15m")]
    if include_1y_bs:
        bs_windows.append(("1d", "1y", "1Y 1d"))
    for interval, period, bs_tag in bs_windows:
        spot_hist, eval_start = fetch_ohlcv("^NSEI", interval, period)
        spot_hist_signals = compute_ema_signals(
            spot_hist, fast_span=20, slow_span=50, eval_start=eval_start
        )
        try:
            vix_df, _ = fetch_ohlcv("^INDIAVIX", "1d", period)
            avg_vix = float(np.mean(vix_df["Close"].to_numpy(dtype=float)))
        except Exception:
            avg_vix = 14.0

        for side in ("buy", "sell"):
            s_side = cast(OptionStrategySide, side)
            summaries.append(
                simulate_options_black_scholes(
                    spot_signals=spot_hist_signals,
                    iv_pct=avg_vix,
                    label=(
                        f"{bs_tag} Black-Scholes ATM Approx (IV={avg_vix:.1f}%, EMA 20/50{tag_str})"
                    ),
                    strategy_side=s_side,
                    lot_size=lot_size,
                    lots=lots,
                    fee_per_order=fee_per_order,
                    stop_loss_pct=stop_loss_pct,
                    take_profit_pct=take_profit_pct,
                    min_adx=min_adx,
                )
            )
    return summaries


def main() -> None:
    """CLI entrypoint for NIFTY options EMA 20/50 crossover backtest."""
    parser = argparse.ArgumentParser(description="NIFTY Options EMA 20/50 Crossover Backtest")
    parser.add_argument("--env-file", type=Path, default=DEFAULT_ENV_PATH)
    parser.add_argument("--expiry", default="29DEC2026")
    parser.add_argument("--lots", type=int, default=1)
    parser.add_argument("--fee-per-order", type=float, default=40.0)
    parser.add_argument("--min-adx", type=float, default=None)
    parser.add_argument("--sl-pct", type=float, default=None)
    parser.add_argument("--tp-pct", type=float, default=None)
    parser.add_argument("--skip-1y", action="store_true")
    args = parser.parse_args()

    summaries = run_smartapi_options_suite(
        env_file=args.env_file,
        expiry=args.expiry,
        lots=args.lots,
        fee_per_order=args.fee_per_order,
        min_adx=args.min_adx,
        stop_loss_pct=args.sl_pct,
        take_profit_pct=args.tp_pct,
        include_1y_bs=not args.skip_1y,
    )
    for summary in summaries:
        print(format_options_report(summary))
        print()


if __name__ == "__main__":
    main()
