"""Запуск панели: python -m dashboard  ->  http://127.0.0.1:8787

Сервер слушает только этот компьютер (127.0.0.1) и отдаёт данные только на чтение.
"""

import argparse
import threading
from pathlib import Path

import uvicorn
from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse

from .data import MarketCache, build_state, market_asset, market_candles, market_liquidations, market_prices, market_universe

STATIC = Path(__file__).resolve().parent / "static"

app = FastAPI(title="Панель робота", docs_url=None, redoc_url=None, openapi_url=None)
_cache = MarketCache()
_lock = threading.Lock()
_market_lock = threading.Lock()
_liq_lock = threading.Lock()  # первая загрузка архива занимает до полуминуты — не держим остальные запросы
NO_STORE = {"Cache-Control": "no-store"}


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-store"})


@app.get("/api/state")
def state() -> JSONResponse:
    with _lock:
        payload = build_state(cache=_cache)
    return JSONResponse(payload, headers=NO_STORE)


@app.get("/api/universe")
def universe() -> JSONResponse:
    """Все пары к USDT на споте Binance: монеты и токенизированные акции."""
    try:
        with _market_lock:
            rows = market_universe(_cache)
    except Exception:
        return JSONResponse({"error": "Список пар недоступен: нет связи с зеркалом Binance"}, status_code=503, headers=NO_STORE)
    return JSONResponse(rows, headers=NO_STORE)


@app.get("/api/asset")
def asset(symbol: str) -> JSONResponse:
    """Свечи, сигнал и прогноз для одной пары из списка."""
    try:
        with _market_lock:
            payload = market_asset(symbol, _cache)
    except Exception:
        return JSONResponse({"error": "Данные по паре недоступны: нет связи с зеркалом Binance"}, status_code=503, headers=NO_STORE)
    if payload is None:
        return JSONResponse({"error": "Такой пары к USDT нет на споте Binance"}, status_code=404, headers=NO_STORE)
    return JSONResponse(payload, headers=NO_STORE)


@app.get("/api/candles")
def candles(symbol: str, interval: str = "1d", count: int = 1000, end: int | None = None) -> JSONResponse:
    """Свечи за длинный период — для полноэкранного графика; end (мс) — кусок истории до этого момента."""
    try:
        with _market_lock:
            payload = market_candles(symbol, interval, count, _cache, end_ms=end)
    except Exception:
        return JSONResponse({"error": "Свечи недоступны: нет связи с зеркалом Binance"}, status_code=503, headers=NO_STORE)
    if payload is None:
        return JSONResponse({"error": "Нет такой пары или размера свечей"}, status_code=404, headers=NO_STORE)
    return JSONResponse(payload, headers=NO_STORE)


@app.get("/api/liquidations")
def liquidations(symbol: str, days: int = 30) -> JSONResponse:
    """Оценка уровней ликвидаций по открытому интересу фьючерса (как карта CoinGlass)."""
    try:
        with _liq_lock:
            payload = market_liquidations(symbol, days, _cache)
    except Exception:
        return JSONResponse({"error": "Архив фьючерсов Binance недоступен"}, status_code=503, headers=NO_STORE)
    if payload is None:
        return JSONResponse({"error": "Нет такой пары или окна (7, 30 или 90 дней)"}, status_code=404, headers=NO_STORE)
    return JSONResponse(payload, status_code=404 if "error" in payload else 200, headers=NO_STORE)


@app.get("/api/prices")
def prices(symbols: str) -> JSONResponse:
    """Текущие цены нескольких пар (до 12) — для живого обновления."""
    try:
        with _market_lock:
            payload = market_prices(symbols.split(","), _cache)
    except Exception:
        return JSONResponse({"error": "Цены недоступны"}, status_code=503, headers=NO_STORE)
    return JSONResponse(payload, headers=NO_STORE)


def main() -> None:
    parser = argparse.ArgumentParser(prog="dashboard", description="Панель наблюдения за роботом")
    parser.add_argument("--port", type=int, default=8787)
    args = parser.parse_args()
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
