"""Загрузка истории для прогнозатора. Все источники публичные, ключи не нужны.

Каждый источник сохраняется отдельным файлом в user_data/data/forecast/raw/.
Сбой одного источника не останавливает остальные.
"""

import io
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "user_data" / "data" / "forecast" / "raw"
ASSETS = {"BTC": "BTCUSDT", "ETH": "ETHUSDT"}
START = "2017-01-01"
ARCHIVE = "https://data.binance.vision/data/futures/um"
SPOT_API = "https://data-api.binance.vision/api/v3/klines"

KLINE_COLUMNS = ["open_time", "open", "high", "low", "close", "volume", "close_time", "quote_volume",
                 "trades", "taker_buy_base", "taker_buy_quote", "ignore"]

_session = requests.Session()
_session.headers.update({"User-Agent": "research-script/1.0"})


def get(url: str, params: dict | None = None, timeout: float = 60, tries: int = 6, pause: float = 2):
    response = None
    for attempt in range(tries):
        try:
            response = _session.get(url, params=params, timeout=timeout)
            if response.status_code in (418, 429) or response.status_code >= 500:
                time.sleep(max(pause, 6) * (attempt + 1))
                continue
            return response
        except requests.RequestException:
            if attempt == tries - 1:
                raise
            time.sleep(pause * (attempt + 1))
    return response


def utc_ms(text: str) -> int:
    return int(pd.Timestamp(text, tz="UTC").timestamp() * 1000)


def save(name: str, frame: pd.DataFrame) -> str:
    RAW.mkdir(parents=True, exist_ok=True)
    frame.reset_index(drop=True).to_feather(RAW / f"{name}.feather")
    first = frame["date"].min() if "date" in frame else None
    last = frame["date"].max() if "date" in frame else None
    span = f"{first:%Y-%m-%d} — {last:%Y-%m-%d}" if first is not None else ""
    return f"{len(frame):,} строк {span}"


def _klines_frame(rows: list) -> pd.DataFrame:
    frame = pd.DataFrame(rows, columns=KLINE_COLUMNS)
    frame["date"] = pd.to_datetime(pd.to_numeric(frame["open_time"]), unit="ms", utc=True)
    numeric = ["open", "high", "low", "close", "volume", "quote_volume", "trades", "taker_buy_base", "taker_buy_quote"]
    frame[numeric] = frame[numeric].apply(pd.to_numeric, errors="coerce")
    return frame[["date", *numeric]].drop_duplicates("date").sort_values("date")


# ---------- спот Binance: свечи, объёмы, число сделок, объём агрессивных покупок ----------

def spot_klines(symbol: str, interval: str) -> pd.DataFrame:
    rows, start = [], utc_ms(START)
    while True:
        response = get(SPOT_API, {"symbol": symbol, "interval": interval, "limit": 1000, "startTime": start})
        response.raise_for_status()
        batch = response.json()
        if not batch:
            break
        rows += batch
        if len(batch) < 1000:
            break
        start = batch[-1][0] + 1
    return _klines_frame(rows)


# ---------- фьючерсы Binance из публичного архива ----------

def _archive_csv(url: str) -> pd.DataFrame | None:
    response = get(url)
    if response is None or response.status_code == 404:
        return None
    response.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        raw = archive.read(archive.namelist()[0])
    has_header = not raw[:1].isdigit()
    return pd.read_csv(io.BytesIO(raw), header=0 if has_header else None)


def _months(start: str) -> list[str]:
    last = (datetime.now(timezone.utc).replace(day=1) - timedelta(days=1)).strftime("%Y-%m")
    return [p.strftime("%Y-%m") for p in pd.period_range(start, last, freq="M")]


def _many(urls: list[str], workers: int = 12) -> list[pd.DataFrame]:
    with ThreadPoolExecutor(workers) as pool:
        return [frame for frame in pool.map(_archive_csv, urls) if frame is not None]


def futures_klines(symbol: str, kind: str = "klines") -> pd.DataFrame:
    """kind: klines (объём и агрессивные покупки) или premiumIndexKlines (премия фьючерса к споту)."""
    urls = [f"{ARCHIVE}/monthly/{kind}/{symbol}/1d/{symbol}-1d-{m}.zip" for m in _months("2019-09")]
    frames = _many(urls)
    for frame in frames:
        frame.columns = KLINE_COLUMNS[: len(frame.columns)]
    return _klines_frame(pd.concat(frames, ignore_index=True).reindex(columns=KLINE_COLUMNS).values.tolist())


def funding(symbol: str) -> pd.DataFrame:
    urls = [f"{ARCHIVE}/monthly/fundingRate/{symbol}/{symbol}-fundingRate-{m}.zip" for m in _months("2019-09")]
    frames = _many(urls)
    for frame in frames:
        frame.columns = ["calc_time", "interval_hours", "rate"][: len(frame.columns)]
    data = pd.concat(frames, ignore_index=True)
    data["date"] = pd.to_datetime(pd.to_numeric(data["calc_time"]), unit="ms", utc=True)
    data["rate"] = pd.to_numeric(data["rate"], errors="coerce")
    return data[["date", "rate"]].drop_duplicates("date").sort_values("date")


def futures_metrics(symbol: str) -> pd.DataFrame:
    """Открытый интерес и соотношения длинных и коротких позиций, снимки раз в 5 минут -> за день."""
    end = datetime.now(timezone.utc).date() - timedelta(days=1)
    days = pd.date_range("2021-06-01", end, freq="D")
    urls = [f"{ARCHIVE}/daily/metrics/{symbol}/{symbol}-metrics-{d:%Y-%m-%d}.zip" for d in days]
    frames = _many(urls, workers=16)
    data = pd.concat(frames, ignore_index=True)
    data["ts"] = pd.to_datetime(data["create_time"], utc=True)
    data["date"] = data["ts"].dt.floor("D")
    numeric = ["sum_open_interest", "sum_open_interest_value", "count_toptrader_long_short_ratio",
               "sum_toptrader_long_short_ratio", "count_long_short_ratio", "sum_taker_long_short_vol_ratio"]
    data[numeric] = data[numeric].apply(pd.to_numeric, errors="coerce")
    data = data.sort_values("ts")
    daily = data.groupby("date").agg(
        oi=("sum_open_interest", "last"),
        oi_usd=("sum_open_interest_value", "last"),
        ls_top_accounts=("count_toptrader_long_short_ratio", "mean"),
        ls_top_positions=("sum_toptrader_long_short_ratio", "mean"),
        ls_all_accounts=("count_long_short_ratio", "mean"),
        taker_ls=("sum_taker_long_short_vol_ratio", "mean"),
        snapshots=("ts", "count"),
    )
    return daily.reset_index()


# ---------- настроения, ончейн, ликвидность, внимание, новости, макро ----------

def fear_greed() -> pd.DataFrame:
    data = get("https://api.alternative.me/fng/", {"limit": 0, "format": "json"}).json()["data"]
    frame = pd.DataFrame(data)
    frame["date"] = pd.to_datetime(pd.to_numeric(frame["timestamp"]), unit="s", utc=True).dt.floor("D")
    frame["fng"] = pd.to_numeric(frame["value"])
    return frame[["date", "fng"]].drop_duplicates("date").sort_values("date")


CM_METRICS = ["CapMrktCurUSD", "CapMVRVCur", "AdrActCnt", "TxCnt", "TxTfrCnt", "FlowInExUSD", "FlowOutExUSD",
              "SplyExNtv", "SplyCur", "HashRate", "FeeTotNtv", "IssTotUSD"]


def coinmetrics(asset: str) -> pd.DataFrame:
    url = "https://community-api.coinmetrics.io/v4/timeseries/asset-metrics"
    params = {"assets": asset.lower(), "metrics": ",".join(CM_METRICS), "frequency": "1d", "start_time": "2016-01-01",
              "page_size": 10000, "ignore_unsupported_errors": "true", "ignore_forbidden_errors": "true"}
    payload = get(url, params).json()
    rows = list(payload.get("data", []))
    while payload.get("next_page_url"):
        time.sleep(1)
        payload = get(payload["next_page_url"]).json()
        rows += payload.get("data", [])
    frame = pd.DataFrame(rows)
    frame["date"] = pd.to_datetime(frame["time"], utc=True).dt.floor("D")
    present = [m for m in CM_METRICS if m in frame]
    frame[present] = frame[present].apply(pd.to_numeric, errors="coerce")
    return frame[["date", *present]]


def stablecoins() -> pd.DataFrame:
    data = get("https://stablecoins.llama.fi/stablecoincharts/all").json()
    frame = pd.DataFrame({
        "date": pd.to_datetime([int(row["date"]) for row in data], unit="s", utc=True),
        "stable_usd": [row.get("totalCirculatingUSD", {}).get("peggedUSD") for row in data],
    })
    return frame.dropna().drop_duplicates("date").sort_values("date")


def wikipedia(article: str) -> pd.DataFrame:
    end = datetime.now(timezone.utc).strftime("%Y%m%d")
    url = f"https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/en.wikipedia/all-access/user/{article}/daily/20150701/{end}"
    items = get(url).json()["items"]
    return pd.DataFrame({
        "date": pd.to_datetime([i["timestamp"][:8] for i in items], format="%Y%m%d", utc=True),
        "views": [i["views"] for i in items],
    })


GDELT_QUERIES = {
    "bitcoin": "bitcoin",
    "ethereum": "ethereum",
    "crypto": "(cryptocurrency OR crypto)",
    "crypto_risk": "(bitcoin OR cryptocurrency) (hack OR ban OR crash OR lawsuit OR fraud)",
}


def gdelt(query: str) -> pd.DataFrame:
    """Новости мира по запросу: число статей в день, доля от всех статей и средний тон."""
    url = "https://api.gdeltproject.org/api/v2/doc/doc"
    end = datetime.now(timezone.utc).strftime("%Y%m%d000000")
    out = None
    for mode in ("timelinevolraw", "timelinetone"):
        payload = None
        for attempt in range(6):
            time.sleep(6 + 15 * attempt)  # GDELT разрешает не чаще одного запроса в 5 секунд
            response = get(url, {"query": query, "mode": mode, "format": "json", "startdatetime": "20170101000000",
                                 "enddatetime": end}, timeout=120, pause=8)
            try:
                payload = response.json()
                break
            except ValueError:  # вместо данных пришёл текст об ограничении частоты
                continue
        if payload is None:
            raise RuntimeError(f"GDELT не отдал данные для запроса {query!r}")
        data = payload["timeline"][0]["data"]
        frame = pd.DataFrame(data)
        frame["date"] = pd.to_datetime(frame["date"], format="%Y%m%dT%H%M%SZ", utc=True)
        if mode == "timelinevolraw":
            frame = frame.rename(columns={"value": "articles", "norm": "all_articles"})[["date", "articles", "all_articles"]]
        else:
            frame = frame.rename(columns={"value": "tone"})[["date", "tone"]]
        out = frame if out is None else out.merge(frame, on="date", how="outer")
    return out.sort_values("date")


YAHOO = {"spx": "^GSPC", "ndx": "^IXIC", "vix": "^VIX", "dxy": "DX-Y.NYB", "gold": "GC=F", "tnx": "^TNX"}


def yahoo(ticker: str) -> pd.DataFrame:
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{requests.utils.quote(ticker)}"
    params = {"period1": int(pd.Timestamp("2016-01-01", tz="UTC").timestamp()),
              "period2": int(datetime.now(timezone.utc).timestamp()), "interval": "1d"}
    result = get(url, params).json()["chart"]["result"][0]
    frame = pd.DataFrame({
        "date": pd.to_datetime(result["timestamp"], unit="s", utc=True).floor("D"),
        "close": result["indicators"]["quote"][0]["close"],
    })
    return frame.dropna().drop_duplicates("date", keep="last").sort_values("date")


def dvol(currency: str) -> pd.DataFrame:
    """Индекс подразумеваемой волатильности опционов Deribit (с весны 2021 года)."""
    url = "https://www.deribit.com/api/v2/public/get_volatility_index_data"
    rows = []
    start = pd.Timestamp("2021-03-01", tz="UTC")
    now = pd.Timestamp.now(tz="UTC")
    while start < now:
        end = min(start + pd.Timedelta(days=700), now)
        payload = get(url, {"currency": currency, "start_timestamp": int(start.timestamp() * 1000),
                            "end_timestamp": int(end.timestamp() * 1000), "resolution": "1D"}).json()
        rows += payload["result"]["data"]
        start = end
    frame = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close"])
    frame["date"] = pd.to_datetime(frame["ts"], unit="ms", utc=True).dt.floor("D")
    return frame[["date", "close"]].rename(columns={"close": "dvol"}).drop_duplicates("date").sort_values("date")


# ---------- всё вместе ----------

def jobs() -> dict:
    tasks = {}
    for asset, symbol in ASSETS.items():
        tasks[f"spot_1d_{asset}"] = lambda s=symbol: spot_klines(s, "1d")
        tasks[f"spot_1h_{asset}"] = lambda s=symbol: spot_klines(s, "1h")
        tasks[f"fut_1d_{asset}"] = lambda s=symbol: futures_klines(s, "klines")
        tasks[f"premium_1d_{asset}"] = lambda s=symbol: futures_klines(s, "premiumIndexKlines")
        tasks[f"funding_{asset}"] = lambda s=symbol: funding(s)
        tasks[f"metrics_{asset}"] = lambda s=symbol: futures_metrics(s)
        tasks[f"onchain_{asset}"] = lambda a=asset: coinmetrics(a)
        tasks[f"dvol_{asset}"] = lambda a=asset: dvol(a)
    tasks["fear_greed"] = fear_greed
    tasks["stablecoins"] = stablecoins
    for article in ("Bitcoin", "Ethereum", "Cryptocurrency"):
        tasks[f"wiki_{article.lower()}"] = lambda a=article: wikipedia(a)
    for name, query in GDELT_QUERIES.items():
        tasks[f"news_{name}"] = lambda q=query: gdelt(q)
    for name, ticker in YAHOO.items():
        tasks[f"macro_{name}"] = lambda t=ticker: yahoo(t)
    return tasks


def fetch_all(only: list[str] | None = None) -> dict:
    report = {}
    for name, task in jobs().items():
        if only and not any(name.startswith(prefix) for prefix in only):
            continue
        started = time.monotonic()
        try:
            report[name] = "ok: " + save(name, task())
        except Exception as exc:  # один сбойный источник не мешает остальным
            report[name] = f"ОШИБКА: {type(exc).__name__}: {str(exc)[:160]}"
        print(f"{name:24s} {report[name]}  ({time.monotonic() - started:.0f} с)", flush=True)
    return report


if __name__ == "__main__":
    fetch_all(sys.argv[1:] or None)
