# SMC/ICT & EMA Crossover NIFTY Options Backtester + 10-Day Cloud Paper Trader

Simulation-only NIFTY 50 & NIFTY Options backtesting and automated 10-day paper-trading suite using **Angel One SmartAPI** (read-only market data; **never places live broker orders**).

## Setup

```powershell
uv venv .venv
uv sync
```

Copy `.env.example` to `.env` and fill in your Angel One SmartAPI credentials (never commit `.env`):
- `ANGELONE_API_KEY`
- `ANGELONE_CLIENT_ID`
- `ANGELONE_PIN`
- `ANGELONE_TOTP_SECRET`

## Run Backtests & 10-Day Paper Trader

```powershell
# SMC/ICT Real SmartAPI NFO (29DEC2026, 15m) Option Buying backtest
.venv\Scripts\python.exe smc_ict_backtest.py --expiry 29DEC2026 --lots 1 --fee-per-order 40

# 10-Day historical SmartAPI replay
.venv\Scripts\python.exe paper_trader.py --replay --days 10 --capital 100000

# Live/scheduled 15m paper-trade tick (for cron / GitHub Actions)
.venv\Scripts\python.exe paper_trader.py --paper-tick --days 10 --capital 100000 --force-market-open
```

## Cloud Deployment (Runs Mon–Fri 09:15–15:30 IST Automatically)

### Option A: GitHub Actions (No Laptop / Server Needed)
1. Create a **private** GitHub repository (e.g. `smc-ict-nifty-paper-trader`).
2. Add Repository Secrets under **Settings → Secrets and variables → Actions**:
   `ANGELONE_API_KEY`, `ANGELONE_CLIENT_ID`, `ANGELONE_PIN`, `ANGELONE_TOTP_SECRET`.
3. Push this project (`git push -u origin main`).
4. `.github/workflows/smc-ict-paper-trader.yml` runs every 15 minutes Mon–Fri during NSE hours (`09:15–15:30 IST`) and saves `output/paper_ledger.json`, `output/paper_trades.csv`, `output/paper_ticks.csv`, and `output/campaign_summary.md` to the `paper-state` branch.

### Option B: Docker / Linux VPS
```bash
bash deploy/setup_vps.sh /opt/smc-ict-nifty-paper-trader
```

## Verify Tests & Quality Checks

```powershell
.venv\Scripts\python.exe -m pytest -v
.venv\Scripts\ruff.exe check .
.venv\Scripts\pyright.exe
```
