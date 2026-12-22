"""10-Day SMC/ICT Option Buying Paper-Trading Engine (Local Replay & Cloud Tick).

Runs strictly in PAPER / SIMULATION mode — NEVER places real broker orders.
Enforces the optimized Option Buying rules:
- Strategy: SMC / ICT Price Action (Liquidity Sweep, MSS, FVG Pullback) on 15m NIFTY Spot
- Entry window: 09:30 to 13:30 IST (Mon-Fri, skips late afternoon chop)
- Hard Stop Loss: 20%
- Profit-Activated Trailing SL: 10% trail once option premium reaches +15% profit
- Intraday Square-off: 15:15 IST (no overnight gap / theta exposure)
- Daily circuit breaker: max 2 losing trades per day
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Literal, cast
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from ema_backtest import compute_ema_signals, fetch_ohlcv
from options_backtest import (
    DEFAULT_ENV_PATH,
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
from smc_ict_backtest import compute_smc_ict_signals

IST = ZoneInfo("Asia/Kolkata")


@dataclass(frozen=True)
class OptionBuyingRules:
    """Risk and entry rules for Option Buying paper trading."""

    capital: float = 100_000.0
    max_risk_pct_per_trade: float = 3.0
    stop_loss_pct: float = 20.0
    trailing_sl_pct: float = 10.0
    trail_activation_pct: float = 15.0
    max_losses_per_day: int = 2
    entry_window: tuple[str, str] = ("09:30", "13:30")
    intraday_exit_time: str = "15:15"
    paper_days: int = 10
    fee_per_order: float = 40.0


def evaluate_position_size(
    capital: float,
    max_risk_pct: float,
    option_premium: float,
    stop_loss_pct: float,
    lot_size: int = NIFTY_LOT_SIZE,
) -> tuple[int, float]:
    """Compute allowed lots and rupee risk per lot under capital risk cap."""
    max_risk_inr = capital * (max_risk_pct / 100.0)
    risk_per_lot = option_premium * (stop_loss_pct / 100.0) * lot_size
    if risk_per_lot <= 0.0:
        return 0, 0.0
    lots = int(max_risk_inr // risk_per_lot)
    return lots, risk_per_lot


def is_nse_market_open(now_ist: datetime) -> bool:
    """Return True if timestamp falls within NSE Mon-Fri 09:15-15:30 IST."""
    if now_ist.weekday() >= 5:
        return False
    hhmm = now_ist.strftime("%H:%M")
    return "09:15" <= hhmm <= "15:30"


def _load_ledger(path: Path, rules: OptionBuyingRules) -> dict[str, Any]:
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data
    return {
        "campaign_days_target": rules.paper_days,
        "initial_capital": rules.capital,
        "realized_pnl": 0.0,
        "trading_days": [],
        "last_bar_ts": None,
        "open_position": None,
        "losses_by_day": {},
        "closed_trades": [],
    }


def _compute_campaign_verdict(ledger: dict[str, Any], target_days: int) -> tuple[str, str]:
    days_count = len(ledger.get("trading_days") or [])
    trades = ledger.get("closed_trades") or []
    net_pnl = float(ledger.get("realized_pnl") or 0.0)
    wins = [t for t in trades if float(t.get("net_pnl", 0.0)) > 0.0]
    losses = [t for t in trades if float(t.get("net_pnl", 0.0)) <= 0.0]
    gross_win = sum(float(t["net_pnl"]) for t in wins)
    gross_loss = abs(sum(float(t["net_pnl"]) for t in losses))
    pf = (gross_win / gross_loss) if gross_loss > 0 else (float("inf") if gross_win > 0 else 0.0)

    if days_count < target_days:
        return (
            "IN_PROGRESS",
            (
                f"Day {days_count}/{target_days} completed; "
                f"continue paper trading until Day {target_days}."
            ),
        )
    if len(trades) >= 5 and net_pnl > 0.0 and pf >= 1.2:
        return (
            "GO",
            f"10-day target reached with positive PnL (INR {net_pnl:+,.2f}) and PF {pf:.2f}.",
        )
    return (
        "NO_GO",
        (
            f"10-day target reached but criteria not met "
            f"(Trades={len(trades)}, Net PnL=INR {net_pnl:+,.2f}, PF={pf:.2f}). Keep paper trading."
        ),
    )


def _write_campaign_summary(
    ledger: dict[str, Any], out_dir: Path, rules: OptionBuyingRules
) -> None:
    trades = ledger.get("closed_trades") or []
    wins = [t for t in trades if float(t.get("net_pnl", 0.0)) > 0.0]
    losses = [t for t in trades if float(t.get("net_pnl", 0.0)) <= 0.0]
    win_rate = (len(wins) / len(trades) * 100.0) if trades else 0.0
    net_pnl = float(ledger.get("realized_pnl") or 0.0)
    days = ledger.get("trading_days") or []
    verdict, reason = _compute_campaign_verdict(ledger, rules.paper_days)

    cum = 0.0
    peak = 0.0
    max_dd = 0.0
    for t in trades:
        cum += float(t["net_pnl"])
        peak = max(peak, cum)
        max_dd = max(max_dd, peak - cum)

    summary_lines = [
        "# SMC/ICT NIFTY Option Buying — 10-Day Paper Campaign Summary",
        "",
        f"- **Campaign Progress:** {len(days)} / {rules.paper_days} trading days",
        f"- **Verdict:** `{verdict}` — {reason}",
        (
            f"- **Closed Trades:** {len(trades)} "
            f"(Wins: {len(wins)}, Losses: {len(losses)}, Win Rate: {win_rate:.1f}%)"
        ),
        f"- **Realized Net PnL:** INR {net_pnl:+,.2f}",
        f"- **Max Drawdown:** INR {max_dd:,.2f}",
        f"- **Open Position:** `{ledger.get('open_position')}`",
        "",
        "## Rules Active (Paper Only)",
        (
            f"- Entry window: `{rules.entry_window[0]}–{rules.entry_window[1]} IST`, "
            f"Square-off: `{rules.intraday_exit_time} IST`"
        ),
        (
            f"- SL: `{rules.stop_loss_pct:.0f}%` | Trail: `{rules.trailing_sl_pct:.0f}%` "
            f"after `+{rules.trail_activation_pct:.0f}%` profit"
        ),
        (
            f"- Max losses/day: `{rules.max_losses_per_day}` | "
            f"Brokerage: `INR {rules.fee_per_order:.0f}/order`"
        ),
    ]
    (out_dir / "campaign_summary.md").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

    if trades:
        pd.DataFrame(trades).to_csv(out_dir / "paper_trades.csv", index=False)


def process_paper_tick(
    *,
    spot_signals: pd.DataFrame,
    now_ist: datetime,
    rules: OptionBuyingRules,
    out_dir: Path,
    get_contract_and_ltp: Any,
    get_option_ltp: Any,
    force_market_open: bool = False,
) -> dict[str, Any]:
    """Process one 15-minute paper-trading tick (pure state transition, zero real orders)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ledger_path = out_dir / "paper_ledger.json"
    ledger = _load_ledger(ledger_path, rules)

    if not force_market_open and not is_nse_market_open(now_ist):
        _write_campaign_summary(ledger, out_dir, rules)
        return {"status": "market_closed", "now": now_ist.isoformat()}

    today_str = now_ist.strftime("%Y-%m-%d")
    trading_days: list[str] = list(ledger.get("trading_days") or [])
    if today_str not in trading_days:
        trading_days.append(today_str)
        ledger["trading_days"] = trading_days

    latest_ts = _as_timestamp(spot_signals.index[-1])
    latest_row = spot_signals.iloc[-1]
    spot_close = float(latest_row["Close"])
    bullish = bool(latest_row["bullish_cross"])
    bearish = bool(latest_row["bearish_cross"])
    hhmm = now_ist.strftime("%H:%M")
    bar_hhmm = latest_ts.strftime("%H:%M")

    actions_taken: list[str] = []
    open_pos: dict[str, Any] | None = ledger.get("open_position")
    current_opt_ltp: float | None = None

    # 1. Manage existing open paper position
    if open_pos is not None:
        current_opt_ltp = float(get_option_ltp(open_pos["contract"], open_pos["token"]))
        entry_prem = float(open_pos["entry_prem"])
        prev_best = max(float(open_pos.get("best_prem", entry_prem)), current_opt_ltp)
        open_pos["best_prem"] = prev_best

        exit_reason: str | None = None
        sl_px = entry_prem * (1.0 - rules.stop_loss_pct / 100.0)
        trail_active = prev_best >= entry_prem * (1.0 + rules.trail_activation_pct / 100.0)
        trail_px = max(entry_prem, prev_best * (1.0 - rules.trailing_sl_pct / 100.0))

        if current_opt_ltp <= sl_px:
            exit_reason = "stop_loss"
        elif trail_active and current_opt_ltp <= trail_px:
            exit_reason = "trailing_sl"
        elif hhmm >= rules.intraday_exit_time:
            exit_reason = "intraday_squareoff"
        elif (open_pos["action"] == "BUY_CE" and bearish) or (
            open_pos["action"] == "BUY_PE" and bullish
        ):
            exit_reason = "opposite_signal"

        if exit_reason is not None:
            qty = int(open_pos["qty"])
            gross = (current_opt_ltp - entry_prem) * qty
            fees = 2.0 * rules.fee_per_order
            net_pnl = gross - fees
            ret_pct = ((current_opt_ltp - entry_prem) / entry_prem) * 100.0
            closed_trade = {
                "action": open_pos["action"],
                "contract": open_pos["contract"],
                "strike": open_pos["strike"],
                "qty": qty,
                "entry_time": open_pos["entry_time"],
                "entry_spot": open_pos["entry_spot"],
                "entry_premium": round(entry_prem, 2),
                "exit_time": now_ist.strftime("%Y-%m-%d %H:%M"),
                "exit_spot": round(spot_close, 2),
                "exit_premium": round(current_opt_ltp, 2),
                "net_pnl": round(net_pnl, 2),
                "return_pct": round(ret_pct, 2),
                "exit_reason": exit_reason,
            }
            ledger["closed_trades"].append(closed_trade)
            ledger["realized_pnl"] = round(float(ledger["realized_pnl"]) + net_pnl, 2)
            if net_pnl <= 0.0:
                losses_by_day = dict(ledger.get("losses_by_day") or {})
                losses_by_day[today_str] = int(losses_by_day.get(today_str, 0)) + 1
                ledger["losses_by_day"] = losses_by_day
            ledger["open_position"] = None
            open_pos = None
            actions_taken.append(
                f"EXIT {closed_trade['contract']} ({exit_reason}, Net {net_pnl:+.2f})"
            )

    # 2. Check new SMC/ICT entry on unconsumed completed bar inside entry window
    last_bar_ts = ledger.get("last_bar_ts")
    is_new_bar = last_bar_ts != latest_ts.isoformat()
    losses_today = int((ledger.get("losses_by_day") or {}).get(today_str, 0))
    in_entry_window = rules.entry_window[0] <= bar_hhmm <= rules.entry_window[1]

    if (
        open_pos is None
        and is_new_bar
        and in_entry_window
        and losses_today < rules.max_losses_per_day
        and (bullish or bearish)
    ):
        opt_type: Literal["CE", "PE"] = "CE" if bullish else "PE"
        strike = _round_strike(spot_close, step=50)
        contract, token, lot_size, opt_ltp = get_contract_and_ltp(strike, opt_type)
        _, risk_inr = evaluate_position_size(
            capital=rules.capital,
            max_risk_pct=rules.max_risk_pct_per_trade,
            option_premium=float(opt_ltp),
            stop_loss_pct=rules.stop_loss_pct,
            lot_size=int(lot_size),
        )
        action = "BUY_CE" if opt_type == "CE" else "BUY_PE"
        ledger["open_position"] = {
            "action": action,
            "contract": contract,
            "token": str(token),
            "strike": strike,
            "qty": int(lot_size),
            "entry_time": now_ist.strftime("%Y-%m-%d %H:%M"),
            "entry_spot": round(spot_close, 2),
            "entry_prem": float(opt_ltp),
            "best_prem": float(opt_ltp),
            "risk_per_lot_inr": round(risk_inr, 2),
        }
        current_opt_ltp = float(opt_ltp)
        actions_taken.append(f"ENTER {action} {contract} @ {float(opt_ltp):.2f}")

    ledger["last_bar_ts"] = latest_ts.isoformat()
    ledger_path.write_text(json.dumps(ledger, indent=2), encoding="utf-8")

    # Append tick audit row
    ticks_path = out_dir / "paper_ticks.csv"
    tick_row = pd.DataFrame(
        [
            {
                "timestamp": now_ist.strftime("%Y-%m-%d %H:%M:%S"),
                "bar_ts": latest_ts.isoformat(),
                "spot_close": round(spot_close, 2),
                "bullish": bullish,
                "bearish": bearish,
                "smc_setup": str(latest_row.get("smc_setup", "")),
                "open_contract": (ledger.get("open_position") or {}).get("contract", ""),
                "opt_ltp": current_opt_ltp if current_opt_ltp is not None else "",
                "realized_pnl": ledger["realized_pnl"],
                "actions": "; ".join(actions_taken) if actions_taken else "hold",
            }
        ]
    )
    tick_row.to_csv(ticks_path, mode="a", header=not ticks_path.exists(), index=False)
    _write_campaign_summary(ledger, out_dir, rules)

    verdict, verdict_msg = _compute_campaign_verdict(ledger, rules.paper_days)
    return {
        "status": "ok",
        "bar_ts": latest_ts.isoformat(),
        "spot_close": spot_close,
        "actions": actions_taken or ["no_trade_signal"],
        "realized_pnl": ledger["realized_pnl"],
        "trading_days": len(trading_days),
        "verdict": verdict,
        "verdict_msg": verdict_msg,
    }


def run_live_paper_tick(
    rules: OptionBuyingRules,
    *,
    env_file: Path = DEFAULT_ENV_PATH,
    out_dir: Path = Path("output"),
    force_market_open: bool = False,
) -> dict[str, Any]:
    """Run one cloud/scheduled SmartAPI paper tick using real live spot & option LTP."""
    now_ist = datetime.now(tz=IST)
    if not force_market_open and not is_nse_market_open(now_ist):
        out_dir.mkdir(parents=True, exist_ok=True)
        ledger = _load_ledger(out_dir / "paper_ledger.json", rules)
        _write_campaign_summary(ledger, out_dir, rules)
        return {"status": "market_closed", "now": now_ist.isoformat()}

    client = SmartAPIOptionsClient(env_file=env_file)
    try:
        spot_df = client.fetch_candles(
            exchange="NSE",
            symbol_token=NIFTY_SPOT_TOKEN,
            interval="FIFTEEN_MINUTE",
            from_dt=now_ist - timedelta(days=15),
            to_dt=now_ist,
            cache_key=f"live_spot_15m_{now_ist.strftime('%Y%m%d_%H%M')}",
        )
    except Exception:
        spot_df, _ = fetch_ohlcv("^NSEI", "15m", "1mo")

    # Drop currently forming incomplete 15m bar during market hours so signals use closed candles.
    if is_nse_market_open(now_ist) and len(spot_df) > 2:
        last_bar = _as_timestamp(spot_df.index[-1])
        bar_naive = last_bar.tz_localize(None) if last_bar.tzinfo is not None else last_bar
        now_naive = now_ist.replace(tzinfo=None)
        if now_naive < bar_naive + timedelta(minutes=15):
            spot_df = cast(pd.DataFrame, spot_df.iloc[:-1].copy())

    spot_signals = compute_smc_ict_signals(spot_df)
    opts_master = client.load_nifty_options_master()
    expiry = client.get_nearest_active_expiry(now_ist)

    def get_contract_and_ltp(
        strike: int, opt_type: Literal["CE", "PE"]
    ) -> tuple[str, str, int, float]:
        con = _find_contract(opts_master, expiry, strike, opt_type)
        sym = str(con["symbol"])
        tok = str(con["token"])
        lot = int(con.get("lotsize") or NIFTY_LOT_SIZE)
        ltp = client.fetch_ltp("NFO", sym, tok)
        return sym, tok, lot, ltp

    def get_option_ltp(contract: str, token: str) -> float:
        return client.fetch_ltp("NFO", contract, token)

    return process_paper_tick(
        spot_signals=spot_signals,
        now_ist=now_ist,
        rules=rules,
        out_dir=out_dir,
        get_contract_and_ltp=get_contract_and_ltp,
        get_option_ltp=get_option_ltp,
        force_market_open=force_market_open,
    )


def _filter_last_n_trading_days(df: pd.DataFrame, n_days: int) -> pd.Timestamp:
    """Return the first timestamp belonging to the last N distinct trading dates."""
    dates = sorted({ts.strftime("%Y-%m-%d") for ts in df.index})
    if not dates:
        raise ValueError("Empty signal DataFrame.")
    target_date = dates[-min(n_days, len(dates))]
    for ts in df.index:
        if ts.strftime("%Y-%m-%d") >= target_date:
            return cast(pd.Timestamp, ts)
    return cast(pd.Timestamp, df.index[0])


def run_10day_replay(
    rules: OptionBuyingRules,
    *,
    env_file: Path = DEFAULT_ENV_PATH,
    expiry: str = "29DEC2026",
    csv_out: Path = Path("output/paper_replay_10d.csv"),
) -> OptionBacktestSummary:
    """Run 10-trading-day SMC/ICT Option Buying replay on real SmartAPI NFO candles."""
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
    sample_con = _find_contract(opts_master, expiry, 25400, "CE")
    lot_size = int(sample_con.get("lotsize") or NIFTY_LOT_SIZE)
    full_signals = compute_ema_signals(spot_df, fast_span=20, slow_span=50)
    replay_start = _filter_last_n_trading_days(full_signals, rules.paper_days)
    spot_signals = compute_smc_ict_signals(spot_df, eval_start=replay_start)

    option_candles: dict[tuple[int, Literal["CE", "PE"]], tuple[str, pd.DataFrame]] = {}
    close_arr = spot_signals["Close"].to_numpy(dtype=float)
    bull_arr = spot_signals["bullish_cross"].to_numpy(dtype=bool)
    bear_arr = spot_signals["bearish_cross"].to_numpy(dtype=bool)
    for close_val, is_bull, is_bear in zip(close_arr, bull_arr, bear_arr, strict=True):
        if is_bull or is_bear:
            strike = _round_strike(float(close_val), step=50)
            opt_type: Literal["CE", "PE"] = "CE" if is_bull else "PE"
            if (strike, opt_type) not in option_candles:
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

    summary = simulate_options_on_candles(
        spot_signals=spot_signals,
        option_candles=option_candles,
        label=f"10D SMC/ICT Replay - Real SmartAPI NFO {expiry} (09:30-13:30)",
        strategy_side="buy",
        lot_size=lot_size,
        lots=1,
        fee_per_order=rules.fee_per_order,
        stop_loss_pct=rules.stop_loss_pct,
        take_profit_pct=None,
        trailing_sl_pct=rules.trailing_sl_pct,
        trail_activation_pct=rules.trail_activation_pct,
        max_losses_per_day=rules.max_losses_per_day,
        entry_time_window=rules.entry_window,
        intraday_exit_time=rules.intraday_exit_time,
    )
    if summary.trades:
        csv_out.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            [
                {
                    "action": t.action,
                    "contract": t.contract,
                    "entry_time": t.entry_time.strftime("%Y-%m-%d %H:%M"),
                    "entry_premium": t.entry_premium,
                    "exit_time": t.exit_time.strftime("%Y-%m-%d %H:%M"),
                    "exit_premium": t.exit_premium,
                    "net_pnl": round(t.net_pnl, 2),
                    "exit_reason": t.exit_reason,
                }
                for t in summary.trades
            ]
        ).to_csv(csv_out, index=False)
    return summary


def main() -> None:
    """CLI entrypoint for scheduled cloud --paper-tick or historical --replay."""
    parser = argparse.ArgumentParser(description="SMC/ICT NIFTY Option Buying Paper Trader")
    parser.add_argument("--paper-tick", action="store_true", help="Run one scheduled paper tick")
    parser.add_argument("--replay", action="store_true", help="Run 10D historical SmartAPI replay")
    parser.add_argument("--force-market-open", action="store_true")
    parser.add_argument("--capital", type=float, default=100_000.0)
    parser.add_argument("--days", type=int, default=10)
    parser.add_argument("--out-dir", type=Path, default=Path("output"))
    parser.add_argument("--env-file", type=Path, default=DEFAULT_ENV_PATH)
    args = parser.parse_args()

    rules = OptionBuyingRules(capital=args.capital, paper_days=args.days)
    if args.paper_tick:
        res = run_live_paper_tick(
            rules,
            env_file=args.env_file,
            out_dir=args.out_dir,
            force_market_open=args.force_market_open,
        )
        print(json.dumps(res, indent=2))
        return

    summary = run_10day_replay(rules, env_file=args.env_file)
    print(format_options_report(summary))
    print(
        f"\nAverage return check: Net INR {summary.total_net_pnl:+,.2f} | "
        f"Trades: {summary.total_trades}"
    )
    _ = np.isfinite(summary.profit_factor)


if __name__ == "__main__":
    main()
