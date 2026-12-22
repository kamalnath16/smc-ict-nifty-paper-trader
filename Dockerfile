FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TZ=Asia/Kolkata

WORKDIR /app

COPY --from=ghcr.io/astral-sh/uv:0.5.14 /uv /usr/local/bin/uv

COPY pyproject.toml README.md ema_backtest.py options_backtest.py smc_ict_backtest.py paper_trader.py ./

RUN uv sync --no-dev

RUN useradd --create-home appuser && mkdir -p /app/output /app/cache && chown -R appuser:appuser /app
USER appuser

ENTRYPOINT ["uv", "run", "--no-dev", "smc-paper-trader"]
CMD ["--paper-tick", "--days", "10", "--capital", "100000"]
