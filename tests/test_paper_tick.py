"""Unit tests for the live/cloud 10-day SMC/ICT paper-tick state machine."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from paper_trader import OptionBuyingRules, is_nse_market_open, process_paper_tick

IST = ZoneInfo("Asia/Kolkata")


def _make_signals(bullish_last: bool = True, bar_time: str = "2026-12-22 10:30") -> pd.DataFrame:
    ts = pd.Timestamp(bar_time, tz="Asia/Kolkata")
    return pd.DataFrame(
        {
            "Open": [25400.0],
            "High": [25450.0],
            "Low": [25390.0],
            "Close": [25440.0],
            "Volume": [1000.0],
            "bullish_cross": [bullish_last],
            "bearish_cross": [False],
            "smc_setup": ["liquidity_sweep_bull" if bullish_last else ""],
        },
        index=pd.DatetimeIndex([ts]),
    )


def test_market_hours_guard() -> None:
    """Market hours guard allows Mon-Fri 09:15-15:30 IST and blocks weekends/off-hours."""
    assert is_nse_market_open(datetime(2026, 12, 22, 10, 0, tzinfo=IST))
    assert not is_nse_market_open(datetime(2026, 12, 22, 15, 45, tzinfo=IST))
    assert not is_nse_market_open(datetime(2026, 12, 20, 11, 0, tzinfo=IST))


def test_paper_tick_enters_and_trails_profit(tmp_path: Path) -> None:
    """Paper tick enters on SMC signal, activates trailing SL after +15%, and exits cleanly."""
    rules = OptionBuyingRules(capital=100_000.0, paper_days=10)

    def mock_contract(strike: int, opt_type: str) -> tuple[str, str, int, float]:
        return f"NIFTY29DEC26{strike}{opt_type}", "64019", 65, 200.0

    # Tick 1: Entry at 10:30 @ 200.0
    res1 = process_paper_tick(
        spot_signals=_make_signals(True, "2026-12-22 10:30"),
        now_ist=datetime(2026, 12, 22, 10, 31, tzinfo=IST),
        rules=rules,
        out_dir=tmp_path,
        get_contract_and_ltp=mock_contract,
        get_option_ltp=lambda _c, _t: 200.0,
    )
    assert res1["status"] == "ok"
    assert any("ENTER BUY_CE" in a for a in res1["actions"])

    # Tick 2: Price rallies +25% to 250.0 (activates trailing SL)
    process_paper_tick(
        spot_signals=_make_signals(False, "2026-12-22 10:45"),
        now_ist=datetime(2026, 12, 22, 10, 46, tzinfo=IST),
        rules=rules,
        out_dir=tmp_path,
        get_contract_and_ltp=mock_contract,
        get_option_ltp=lambda _c, _t: 250.0,
    )

    # Tick 3: Price pulls back >10% from 250.0 to 220.0 -> exits on trailing_sl in profit
    res3 = process_paper_tick(
        spot_signals=_make_signals(False, "2026-12-22 11:00"),
        now_ist=datetime(2026, 12, 22, 11, 1, tzinfo=IST),
        rules=rules,
        out_dir=tmp_path,
        get_contract_and_ltp=mock_contract,
        get_option_ltp=lambda _c, _t: 220.0,
    )
    assert any("trailing_sl" in a for a in res3["actions"])
    ledger = json.loads((tmp_path / "paper_ledger.json").read_text(encoding="utf-8"))
    assert ledger["realized_pnl"] > 0.0
    assert (tmp_path / "campaign_summary.md").exists()
