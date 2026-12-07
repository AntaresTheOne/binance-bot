"""Оценка уровней ликвидаций по открытому интересу — то же, что «карта ликвидаций» CoinGlass.

Фактических ордеров ликвидации в публичном архиве Binance нет, поэтому уровни моделируются:

1. Каждые 5 минут берётся изменение открытого интереса бессрочного фьючерса (архив data.binance.vision).
2. Рост интереса — новые позиции по текущей цене. Доля длинных — доля покупок по рынку (taker buy)
   в эти 5 минут, остальное — короткие.
3. Новые позиции распределяются по плечам 10x, 25x, 50x и 100x. Для каждого плеча считается цена
   ликвидации: у длинных ниже входа, у коротких выше (с поддерживающей маржой 0,4%).
4. Падение интереса — часть позиций закрыта: все уровни уменьшаются пропорционально.
5. Когда цена доходит до уровня, позиции на нём считаются ликвидированными и исчезают.

Результат — матрица «время × цена»: сколько долларов позиций будет ликвидировано на каждом уровне
в каждый момент. Архив публикуется с задержкой около суток; после его конца новые позиции не
добавляются, но уровни, до которых дошла цена (по спотовым 5-минутным свечам), снимаются.
"""

from __future__ import annotations

import base64
import io
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ARCHIVE = "https://data.binance.vision/data/futures/um/daily"
CACHE = Path(__file__).resolve().parent.parent / "user_data" / "data" / "liquidations"
LEVERAGE = ((10, 0.30), (25, 0.25), (50, 0.25), (100, 0.20))  # плечо и доля новых позиций
MAINTENANCE = 0.004  # поддерживающая маржа
STEP = pd.Timedelta(minutes=5)
KLINE_COLUMNS = ["open_time", "open", "high", "low", "close", "volume", "close_time",
                 "quote_volume", "count", "taker_buy_volume", "taker_buy_quote_volume", "ignore"]


class NoFutures(Exception):
    """У пары нет бессрочного фьючерса USDT-M в архиве Binance."""


def _download(url: str, path: Path) -> bytes | None:
    """CSV из архивного zip; дни в архиве не меняются, поэтому хранятся на диске."""
    if path.exists():
        return path.read_bytes()
    for attempt in range(3):
        try:
            response = requests.get(url, timeout=30)
            if response.status_code == 404:
                return None
            response.raise_for_status()
            with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
                raw = archive.read(archive.namelist()[0])
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
            return raw
        except (requests.RequestException, zipfile.BadZipFile):
            if attempt == 2:
                raise
    return None


def _day_files(symbol: str, day: date) -> tuple[bytes | None, bytes | None]:
    stamp = f"{day:%Y-%m-%d}"
    folder = CACHE / symbol
    metrics = _download(f"{ARCHIVE}/metrics/{symbol}/{symbol}-metrics-{stamp}.zip", folder / f"metrics-{stamp}.csv")
    klines = _download(f"{ARCHIVE}/klines/{symbol}/5m/{symbol}-5m-{stamp}.zip", folder / f"klines-{stamp}.csv")
    return metrics, klines


def archive_frame(symbol: str, days: int, today: date | None = None, fetch=_day_files) -> pd.DataFrame:
    """5-минутные свечи фьючерса с открытым интересом за последние `days` дней архива."""
    today = today or datetime.now(timezone.utc).date()
    wanted = [today - timedelta(days=k) for k in range(days + 2, 0, -1)]
    with ThreadPoolExecutor(12) as pool:
        files = list(pool.map(lambda d: fetch(symbol, d), wanted))
    metrics, klines = [], []
    for raw_m, raw_k in files:
        if raw_m is None or raw_k is None:
            continue
        metrics.append(pd.read_csv(io.BytesIO(raw_m)))
        k = pd.read_csv(io.BytesIO(raw_k), header=None if raw_k[:1].isdigit() else 0)
        k.columns = KLINE_COLUMNS
        klines.append(k)
    if not metrics:
        raise NoFutures(symbol)
    m = pd.concat(metrics, ignore_index=True)
    m["date"] = pd.to_datetime(m["create_time"], utc=True).dt.floor("5min")
    m["oi"] = pd.to_numeric(m["sum_open_interest"], errors="coerce")
    m = m.dropna(subset=["oi"]).drop_duplicates("date", keep="last")[["date", "oi"]]
    k = pd.concat(klines, ignore_index=True)
    k["date"] = pd.to_datetime(pd.to_numeric(k["open_time"]), unit="ms", utc=True)
    for column in ("high", "low", "close", "volume", "taker_buy_volume"):
        k[column] = pd.to_numeric(k[column], errors="coerce")
    k = k.drop_duplicates("date").sort_values("date")[["date", "high", "low", "close", "volume", "taker_buy_volume"]]
    # Снимок интереса на конец 5-минутки: метка в метриках — время снимка, свеча — время открытия.
    frame = k.merge(m.assign(date=m["date"] - STEP), on="date", how="left").sort_values("date")
    frame["oi"] = frame["oi"].ffill()
    return frame.dropna(subset=["oi", "close"]).reset_index(drop=True)


def simulate(frame: pd.DataFrame, start: pd.Timestamp, column: pd.Timedelta, bins: int = 160,
             extra: pd.DataFrame | None = None) -> dict:
    """Моделирует уровни ликвидаций. Возвращает матрицы длинных и коротких (столбцы × уровни цены)."""
    price = frame["close"].to_numpy(float)
    high, low = frame["high"].to_numpy(float), frame["low"].to_numpy(float)
    oi = frame["oi"].to_numpy(float)
    buy = np.where(frame["volume"] > 0, frame["taker_buy_volume"] / frame["volume"].where(frame["volume"] > 0, 1), 0.5)
    dates = frame["date"]

    # Сетка цен: весь размах окна с запасом на дальние уровни 10x.
    shown = frame[frame["date"] >= start]
    tail_hi = [shown["high"].max()] + ([extra["high"].max()] if extra is not None and len(extra) else [])
    tail_lo = [shown["low"].min()] + ([extra["low"].min()] if extra is not None and len(extra) else [])
    top, bottom = max(tail_hi) * 1.12, min(tail_lo) * 0.88
    edges = np.geomspace(bottom, top, bins + 1)
    centers = np.sqrt(edges[:-1] * edges[1:])

    longs = np.zeros(bins)
    shorts = np.zeros(bins)
    columns, snap_l, snap_s, col_times = [], [], [], []
    current = None

    def place(amount_usd: float, p: float, side: int) -> None:
        for lev, share in LEVERAGE:
            level = p * (1 - 1 / lev + MAINTENANCE) if side > 0 else p * (1 + 1 / lev - MAINTENANCE)
            b = np.searchsorted(edges, level) - 1
            if 0 <= b < bins:
                (longs if side > 0 else shorts)[b] += amount_usd * share

    def advance(bucket: pd.Timestamp) -> None:
        """Записывает законченный столбец; пропуски в данных заполняются тем же состоянием."""
        nonlocal current
        if current is None:
            current = bucket
            return
        while current < bucket:
            snap_l.append(longs.copy())
            snap_s.append(shorts.copy())
            col_times.append(current)
            current = current + column

    for i in range(len(frame)):
        t = dates.iloc[i]
        # Столбец — состояние на конец своего часа: предыдущий закрывается до того, как применится эта свеча.
        if t >= start:
            advance(start + ((t - start) // column) * column)
        # Цена дошла до уровня — эти позиции ликвидированы.
        longs[centers >= low[i]] = 0.0
        shorts[centers <= high[i]] = 0.0
        change = oi[i] - oi[i - 1] if i else 0.0
        if change > 0:
            usd = change * price[i]
            place(usd * buy[i], price[i], +1)
            place(usd * (1 - buy[i]), price[i], -1)
        elif change < 0 and oi[i - 1] > 0:
            keep = max(0.0, 1 + change / oi[i - 1])
            longs *= keep
            shorts *= keep
    archive_end = dates.iloc[-1] + STEP

    # После конца архива: новых позиций нет, но уровни, до которых дошла цена, снимаются.
    if extra is not None and len(extra):
        extra = extra[extra["date"] >= archive_end]
        for when, lo_, hi_ in zip(extra["date"], extra["low"].to_numpy(float), extra["high"].to_numpy(float)):
            advance(start + ((when - start) // column) * column)
            longs[centers >= lo_] = 0.0
            shorts[centers <= hi_] = 0.0
    if current is not None:
        advance(current + column)  # последний, ещё идущий столбец

    return {"edges": edges, "times": col_times, "longs": np.array(snap_l), "shorts": np.array(snap_s),
            "archive_end": archive_end, "now_longs": longs, "now_shorts": shorts, "centers": centers}


def _pack(matrix: np.ndarray, scale: float) -> str:
    """Матрица в байты: q = 255·√(v/scale), без потери малых значений; на странице v = scale·(q/255)²."""
    q = np.clip(np.round(255 * np.sqrt(np.clip(matrix, 0, None) / scale)), 0, 255).astype(np.uint8)
    return base64.b64encode(q.tobytes()).decode()


def clusters(centers: np.ndarray, amounts: np.ndarray, price: float, above: bool, top: int = 4, reach: float = 0.25) -> list[dict]:
    """Крупнейшие скопления уровней по одну сторону от цены, не дальше `reach` (соседние уровни сливаются)."""
    near = np.abs(centers / price - 1) <= reach
    side = (centers > price if above else centers < price) & near
    values = np.where(side, amounts, 0.0)
    out = []
    for b in np.argsort(values)[::-1]:
        if values[b] <= 0 or len(out) >= top:
            break
        if any(abs(b - o["bin"]) <= 2 for o in out):
            continue
        lo, hi = max(0, b - 2), min(len(values), b + 3)
        out.append({"bin": int(b), "price": float(centers[b]), "usd": float(values[lo:hi].sum())})
    out.sort(key=lambda o: abs(o["price"] - price))
    return [{"price": o["price"], "usd": o["usd"], "pct": (o["price"] / price - 1) * 100} for o in out]


def heatmap(symbol: str, days: int = 30, column_minutes: int = 60, warmup_days: int = 7,
            frame: pd.DataFrame | None = None, extra: pd.DataFrame | None = None) -> dict:
    """Готовые данные для страницы: упакованные матрицы, сетка цен, время столбцов и крупные уровни."""
    if frame is None:
        frame = archive_frame(symbol, days + warmup_days)
    end = frame["date"].iloc[-1] + STEP
    start = (end - pd.Timedelta(days=days)).floor(f"{column_minutes}min")
    result = simulate(frame, start, pd.Timedelta(minutes=column_minutes), extra=extra)
    total = result["longs"] + result["shorts"]
    positive = total[total > 0]
    scale = float(np.quantile(positive, 0.995)) if positive.size else 1.0
    price = float(extra["close"].iloc[-1]) if extra is not None and len(extra) else float(frame["close"].iloc[-1])
    return {
        "symbol": symbol,
        "start": pd.Timestamp(result["times"][0]).isoformat(),
        "column_ms": column_minutes * 60_000,
        "columns": len(result["times"]),
        "bins": len(result["edges"]) - 1,
        "edges": [float(v) for v in result["edges"]],
        "scale": scale,
        "longs": _pack(result["longs"], scale),
        "shorts": _pack(result["shorts"], scale),
        "archive_end": pd.Timestamp(result["archive_end"]).isoformat(),
        "price": price,
        "above": clusters(result["centers"], result["now_shorts"], price, above=True),
        "below": clusters(result["centers"], result["now_longs"], price, above=False),
        "total_long": float(result["now_longs"].sum()),
        "total_short": float(result["now_shorts"].sum()),
        "leverage": [lev for lev, _ in LEVERAGE],
    }
