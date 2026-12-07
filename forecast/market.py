"""Список торгуемых на споте Binance монет и токенизированных акций и загрузка их свечей.

Данные берутся с официального зеркала публичных данных Binance; ключи не нужны.
"""

import re
import time

import pandas as pd
import requests

API = "https://data-api.binance.vision/api/v3"
FIAT_AND_PEGGED = {"EUR", "AEUR", "EURI", "TRY", "BRL", "ARS", "MXN", "PLN", "RON", "CZK", "JPY", "UAH", "ZAR", "NGN",
                   "GBP", "AUD", "RUB", "COP", "IDRT", "BIDR"}
GOLD = {"PAXG", "XAUT"}
LEVERAGED = re.compile(r"(UP|DOWN|BULL|BEAR)$")
CRYPTO_GROUPS = {"TRD_GRP_015", "TRD_GRP_016"}  # есть у всех монет и ни у одного токена акций

_session = requests.Session()
_session.headers.update({"User-Agent": "research-script/1.0"})


def _get(path: str, params: dict | None = None, timeout: float = 30):
    for attempt in range(4):
        try:
            response = _session.get(f"{API}/{path}", params=params, timeout=timeout)
            if response.status_code in (418, 429) or response.status_code >= 500:
                time.sleep(3 * (attempt + 1))
                continue
            response.raise_for_status()
            return response.json()
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"зеркало Binance не ответило: {path}")


def classify(symbol_info: dict, ticker: dict) -> str | None:
    """crypto, stock или None (стейблкоины, фиатные валюты, токены с плечом)."""
    base = symbol_info["baseAsset"]
    if base in GOLD:
        return "stock"
    if base in FIAT_AND_PEGGED or LEVERAGED.search(base):
        return None
    groups = set(symbol_info.get("permissionSets", [[]])[0] if symbol_info.get("permissionSets") else [])
    if base.endswith("B") and len(base) > 2 and not (groups & CRYPTO_GROUPS):
        return "stock"
    price = float(ticker.get("lastPrice") or 0)
    high, low = float(ticker.get("highPrice") or 0), float(ticker.get("lowPrice") or 0)
    if 0.97 <= price <= 1.03 and price > 0 and (high - low) / price < 0.01:
        return None  # стейблкоин: цена у доллара и почти не двигается
    return "crypto"


def display_name(base: str, kind: str) -> str:
    if kind == "stock" and base not in GOLD:
        return base[:-1]  # NVDAB -> NVDA
    return base


def universe(timeout: float = 30) -> list[dict]:
    """Все торгуемые пары к USDT: монеты и токенизированные акции, по убыванию оборота за сутки."""
    info = _get("exchangeInfo", timeout=timeout)
    tickers = {t["symbol"]: t for t in _get("ticker/24hr", timeout=timeout)}
    out = []
    for s in info["symbols"]:
        if s["quoteAsset"] != "USDT" or s["status"] != "TRADING":
            continue
        ticker = tickers.get(s["symbol"], {})
        kind = classify(s, ticker)
        if kind is None:
            continue
        out.append({
            "symbol": s["symbol"],
            "base": s["baseAsset"],
            "name": display_name(s["baseAsset"], kind),
            "kind": kind,
            "price": float(ticker.get("lastPrice") or 0),
            "change_pct": float(ticker.get("priceChangePercent") or 0),
            "volume_usd": float(ticker.get("quoteVolume") or 0),
        })
    return sorted(out, key=lambda row: -row["volume_usd"])


def klines(symbol: str, interval: str, limit: int = 1000, start_ms: int | None = None, timeout: float = 20,
           end_ms: int | None = None) -> pd.DataFrame:
    params = {"symbol": symbol, "interval": interval, "limit": limit}
    if start_ms is not None:
        params["startTime"] = start_ms
    if end_ms is not None:
        params["endTime"] = end_ms
    rows = _get("klines", params, timeout=timeout)
    return pd.DataFrame({
        "date": pd.to_datetime([r[0] for r in rows], unit="ms", utc=True),
        "open": [float(r[1]) for r in rows],
        "high": [float(r[2]) for r in rows],
        "low": [float(r[3]) for r in rows],
        "close": [float(r[4]) for r in rows],
        "volume": [float(r[7]) for r in rows],
        "close_time": pd.to_datetime([r[6] for r in rows], unit="ms", utc=True),
    })


def history(symbol: str, interval: str, days: int) -> pd.DataFrame:
    start = int((pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=days)).timestamp() * 1000)
    frames = []
    while True:
        frame = klines(symbol, interval, 1000, start)
        if frame.empty:
            break
        frames.append(frame)
        if len(frame) < 1000:
            break
        start = int(frame["date"].iloc[-1].timestamp() * 1000) + 1
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def recent(symbol: str, interval: str, count: int, end_ms: int | None = None) -> pd.DataFrame:
    """Последние `count` свечей (до `end_ms`, если задан), запрашиваются кусками по 1000 от конца к началу."""
    frames, end = [], end_ms
    while count > 0:
        frame = klines(symbol, interval, min(1000, count), end_ms=end)
        if frame.empty:
            break
        frames.insert(0, frame)
        count -= len(frame)
        if len(frame) < 1000:
            break
        end = int(frame["date"].iloc[0].timestamp() * 1000) - 1
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True).drop_duplicates("date").sort_values("date").reset_index(drop=True)


def tickers(symbols: list[str]) -> list[dict]:
    import json as _json
    return _get("ticker/24hr", {"symbols": _json.dumps(symbols, separators=(",", ":"))}, timeout=10)
