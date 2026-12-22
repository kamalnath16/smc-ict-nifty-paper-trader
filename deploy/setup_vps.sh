#!/usr/bin/env bash
set -euo pipefail

APP_DIR="${1:-/opt/smc-ict-nifty-paper-trader}"
cd "$APP_DIR"

if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral-sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

uv sync --no-dev

CRON_LINE="CRON_TZ=Asia/Kolkata"
JOB_LINE="*/15 9-15 * * 1-5 cd $APP_DIR && $HOME/.local/bin/uv run --no-dev smc-paper-trader --paper-tick --days 10 --capital 100000 >> $APP_DIR/output/cron.log 2>&1"

(
  crontab -l 2>/dev/null | grep -v "smc-paper-trader --paper-tick" || true
  echo "$CRON_LINE"
  echo "$JOB_LINE"
) | crontab -

echo "Installed IST 15-minute SMC/ICT SmartAPI paper-trade cron job in $APP_DIR"
