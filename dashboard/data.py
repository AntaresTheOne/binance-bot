"""Сбор состояния робота для панели: рынок, сигналы стратегии, сделки, новости.

Все источники открываются только на чтение. Если какой-то из них недоступен,
соответствующий раздел возвращается пустым с пояснением, а панель продолжает работать.
"""

import json
import re
import sqlite3
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from forecast import live as forecast_live

PROJECT_ROOT = Path(__file__).resolve().parent.parent
USER_DATA = PROJECT_ROOT / "user_data"

# Окна скользящих средних стратегии VoteTrend (user_data/strategies/trend_news_guard.py).
WINDOWS = (50, 100, 200)
CHART_DAYS = 365
KLINES_URL = "https://data-api.binance.vision/api/v3/klines"
MARKET_TTL = 300  # секунд между обращениями за ценами
HEARTBEAT_MAX_AGE = 180  # секунд без сигнала в журнале, после которых робот считается остановленным

_HEARTBEAT_RE = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}),\d+ .*Bot heartbeat.*state='(\w+)'")


@dataclass
class Paths:
    config: Path = USER_DATA / "config.json"
    trades_db: Path = USER_DATA / "tradesv3.dryrun.sqlite"
    bot_log: Path = USER_DATA / "logs" / "dryrun.log"
    news_db: Path = USER_DATA / "news.sqlite"
    news_state: Path = USER_DATA / "news_state.json"
    candles: Path = USER_DATA / "data" / "binance"
    forecast_model: Path = USER_DATA / "data" / "forecast" / "weekly_range_model.json"


@dataclass
class MarketCache:
    fetched_at: float = 0.0
    frames: dict = field(default_factory=dict)
    source: str = ""
    hourly_fetched_at: float = 0.0
    hourly: dict = field(default_factory=dict)
    monthly_fetched_at: float = 0.0
    monthly: dict = field(default_factory=dict)
    universe_fetched_at: float = 0.0
    universe: list = field(default_factory=list)
    assets: dict = field(default_factory=dict)  # символ -> (время, данные)


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def iso(value: datetime | None) -> str | None:
    return value.isoformat() if value else None


# ---------- рынок ----------

def fetch_daily(pair: str, limit: int = 1000, timeout: float = 15.0) -> pd.DataFrame:
    """Дневные свечи с официального зеркала публичных данных Binance."""
    response = requests.get(
        KLINES_URL,
        params={"symbol": pair.replace("/", ""), "interval": "1d", "limit": limit},
        timeout=timeout,
    )
    response.raise_for_status()
    rows = response.json()
    frame = pd.DataFrame(
        {
            "date": [datetime.fromtimestamp(r[0] / 1000, tz=timezone.utc) for r in rows],
            "open": [float(r[1]) for r in rows],
            "high": [float(r[2]) for r in rows],
            "low": [float(r[3]) for r in rows],
            "close": [float(r[4]) for r in rows],
            "volume": [float(r[7]) for r in rows],
            "close_time": [datetime.fromtimestamp(r[6] / 1000, tz=timezone.utc) for r in rows],
        }
    )
    return frame


def fetch_hourly(pair: str, limit: int = 1000, timeout: float = 15.0) -> pd.DataFrame:
    """Часовые свечи за последние ~40 дней — для прогноза диапазона на неделю."""
    response = requests.get(
        KLINES_URL,
        params={"symbol": pair.replace("/", ""), "interval": "1h", "limit": limit},
        timeout=timeout,
    )
    response.raise_for_status()
    rows = response.json()
    return pd.DataFrame({
        "date": pd.to_datetime([r[0] for r in rows], unit="ms", utc=True),
        "open": [float(r[1]) for r in rows],
        "high": [float(r[2]) for r in rows],
        "low": [float(r[3]) for r in rows],
        "close": [float(r[4]) for r in rows],
        "volume": [float(r[7]) for r in rows],
    })


def fetch_monthly(pair: str, limit: int = 100, timeout: float = 15.0) -> pd.DataFrame:
    """Месячные свечи — для графика с прогнозом на год. Текущий месяц приходит незаконченным."""
    response = requests.get(
        KLINES_URL,
        params={"symbol": pair.replace("/", ""), "interval": "1M", "limit": limit},
        timeout=timeout,
    )
    response.raise_for_status()
    rows = response.json()
    return pd.DataFrame({
        "date": pd.to_datetime([r[0] for r in rows], unit="ms", utc=True),
        "open": [float(r[1]) for r in rows],
        "high": [float(r[2]) for r in rows],
        "low": [float(r[3]) for r in rows],
        "close": [float(r[4]) for r in rows],
        "volume": [float(r[7]) for r in rows],
        "close_time": pd.to_datetime([r[6] for r in rows], unit="ms", utc=True),
    })


# Свечей каждого размера в данных панели; график берёт из них нужное окно.
CANDLE_LIMITS = {"1h": 168, "4h": 180, "1d": 365, "1w": 140, "1M": 72}


def ohlc(frame: pd.DataFrame) -> pd.DataFrame:
    """Свечи с открытием, максимумом, минимумом и закрытием; где их нет, берётся закрытие."""
    frame = frame.copy()
    for column in ("open", "high", "low"):
        if column not in frame:
            frame[column] = frame["close"]
    if "volume" not in frame:
        frame["volume"] = 0.0
    return frame


def candle_payload(frame: pd.DataFrame, limit: int, end: pd.Timestamp, partial: bool = False) -> dict:
    """end — момент, по который известны данные последней свечи; от него строится прогноз."""
    tail = frame.tail(limit)
    return {
        "t": [pd.Timestamp(ts).isoformat() for ts in tail["date"]],
        **{key: [float(v) for v in tail[column]] for key, column in
           (("o", "open"), ("h", "high"), ("l", "low"), ("c", "close"), ("v", "volume")) if column in tail},
        "end": pd.Timestamp(end).isoformat(),
        "partial": partial,
    }


def resample_with_current(frame: pd.DataFrame, rule: str, parts: int) -> tuple[pd.DataFrame, bool]:
    """Сводит свечи в более крупные. Неполные периоды отбрасываются, кроме текущего —
    он показывается незаконченной свечой, чтобы прогноз начинался от последней известной цены."""
    indexed = ohlc(frame).set_index("date")
    grouped = indexed.resample(rule, label="left", closed="left")
    out = grouped.agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
    counts = grouped["close"].count()
    keep = counts == parts
    keep.iloc[-1] = counts.iloc[-1] > 0
    return out[keep].reset_index(), bool(counts.iloc[-1] < parts)


def daily_candles(frame: pd.DataFrame, now: datetime) -> dict:
    closed = ohlc(frame[frame["close_time"] <= now])
    end = closed["date"].iloc[-1] + pd.Timedelta(days=1)
    weeks, partial = resample_with_current(closed, "W-MON", 7)
    return {
        "1d": candle_payload(closed, CANDLE_LIMITS["1d"], end),
        "1w": candle_payload(weeks, CANDLE_LIMITS["1w"], end, partial),
    }


def hourly_candles(frame: pd.DataFrame, now: datetime) -> dict:
    closed = ohlc(frame[frame["date"] + pd.Timedelta(hours=1) <= pd.Timestamp(now)])
    end = closed["date"].iloc[-1] + pd.Timedelta(hours=1)
    blocks, partial = resample_with_current(closed, "4h", 4)
    return {
        "1h": candle_payload(closed, CANDLE_LIMITS["1h"], end),
        "4h": candle_payload(blocks, CANDLE_LIMITS["4h"], end, partial),
    }


def monthly_candles(frame: pd.DataFrame, now: datetime) -> dict:
    frame = ohlc(frame)
    last_close_time = frame["close_time"].iloc[-1]
    partial = bool(last_close_time > pd.Timestamp(now))
    end = pd.Timestamp(now) if partial else last_close_time
    return {"1M": candle_payload(frame, CANDLE_LIMITS["1M"], end, partial)}


def get_hourly(pairs: list[str], cache: MarketCache, fetch=fetch_hourly) -> dict:
    if cache.hourly and time.monotonic() - cache.hourly_fetched_at < MARKET_TTL and set(pairs) <= set(cache.hourly):
        return cache.hourly
    frames = {}
    for pair in pairs:
        try:
            frames[pair] = fetch(pair)
        except Exception:
            continue
    if frames:
        cache.hourly, cache.hourly_fetched_at = frames, time.monotonic()
    return frames


def get_monthly(pairs: list[str], cache: MarketCache, fetch=fetch_monthly) -> dict:
    if cache.monthly and time.monotonic() - cache.monthly_fetched_at < MARKET_TTL and set(pairs) <= set(cache.monthly):
        return cache.monthly
    frames = {}
    for pair in pairs:
        try:
            frames[pair] = fetch(pair)
        except Exception:
            continue
    if frames:
        cache.monthly, cache.monthly_fetched_at = frames, time.monotonic()
    return frames


def width_scale(model: dict, base: str, kind: str) -> float:
    """BTC и ETH откалиброваны на своей истории; для остальных — поправка, измеренная на популярных монетах и акциях."""
    if base in ("BTC", "ETH"):
        return 1.0
    return float((model.get("kind_scale") or {}).get(kind, 1.0))


def weekly_forecast(pair: dict, hourly: pd.DataFrame | None, model: dict | None, now: datetime,
                    daily: pd.DataFrame | None = None, kind: str = "crypto") -> dict | None:
    """Прогноз диапазонов цены от последнего закрытия дня (направление не прогнозируется)."""
    if model is None or hourly is None or hourly.empty:
        return None
    today = pd.Timestamp(now).floor("D")
    inputs = forecast_live.har_inputs(hourly, today)
    if inputs is None:
        return None
    asset = pair["pair"].split("/")[0]
    scale = width_scale(model, asset, kind)
    vol_long = None
    if daily is not None and len(daily) > 60:
        closed = daily[daily["close_time"] <= now] if "close_time" in daily else daily
        vol_long = forecast_live.long_run_vol(closed["close"])
    result = forecast_live.weekly_range(model, asset, inputs, pair["last_close"], scale=scale, vol_long=vol_long)
    low, high = result["bands"]["90"]
    level = pair["flip_level"]
    result["flip_position"] = None if level is None else ("выше" if level > high else "ниже" if level < low else "внутри")
    result["width_scale"] = scale
    return result


def load_local_daily(pair: str, candles_dir: Path) -> pd.DataFrame:
    """Запасной источник: история, скачанная Freqtrade для бэктестов."""
    frame = pd.read_feather(candles_dir / f"{pair.replace('/', '_')}-1d.feather")[["date", "open", "high", "low", "close"]].copy()
    frame["date"] = pd.to_datetime(frame["date"], utc=True)
    frame["close_time"] = frame["date"] + timedelta(days=1)
    return frame


def get_market(pairs: list[str], paths: Paths, cache: MarketCache, fetch=fetch_daily) -> tuple[dict, str]:
    if cache.frames and time.monotonic() - cache.fetched_at < MARKET_TTL and set(pairs) <= set(cache.frames):
        return cache.frames, cache.source
    frames, source = {}, "зеркало данных Binance"
    for pair in pairs:
        try:
            frames[pair] = fetch(pair)
        except Exception:  # сеть недоступна — берём скачанную историю
            try:
                frames[pair] = load_local_daily(pair, paths.candles)
                source = "локальная история (цены могут быть устаревшими)"
            except Exception:
                continue
    if frames:
        cache.frames, cache.fetched_at, cache.source = frames, time.monotonic(), source
    return frames, source


def flat_projection(close: pd.Series, flat: float, max_days: int = 365) -> dict:
    """Что будет с сигналом, если цена с завтрашнего дня застынет на уровне `flat`.

    Средние за 50, 100 и 200 дней сдвигаются к цене, поэтому в нисходящем тренде уровень
    покупки снижается сам. Возвращает уровень через 30 и 90 дней и через сколько дней
    сигнал сменится (None — не сменится за год).
    """
    if len(close) < max(WINDOWS):
        return {"levels": {}, "days_to_flip": None}
    values = close.to_numpy(dtype=float)
    smas_now = sorted(values[-n:].mean() for n in WINDOWS)
    up_now = values[-1] > smas_now[1]
    levels, days_to_flip = {}, None
    for k in range(1, max_days + 1):
        future = np.concatenate([values, np.full(k, flat)])
        middle = sorted(future[-n:].mean() for n in WINDOWS)[1]
        if k in (30, 90):
            levels[str(k)] = float(middle)
        if days_to_flip is None and (flat > middle) != up_now:
            days_to_flip = k
        if days_to_flip is not None and k >= 90:
            break
    return {"levels": levels, "days_to_flip": days_to_flip}


def pair_signal(pair: str, frame: pd.DataFrame, now: datetime) -> dict:
    """Текущее положение цены относительно средних — то же правило, что в стратегии."""
    closed = frame[frame["close_time"] <= now].reset_index(drop=True)
    price = float(frame["close"].iloc[-1])  # последняя цена, включая незакрытый день
    close = closed["close"]
    smas = {n: close.rolling(n).mean() for n in WINDOWS}
    last = {n: (float(s.iloc[-1]) if len(s) and pd.notna(s.iloc[-1]) else None) for n, s in smas.items()}
    last_close = float(close.iloc[-1])
    above = {n: (last[n] is not None and last_close > last[n]) for n in WINDOWS}
    votes = sum(above.values())

    known = sorted(v for v in last.values() if v is not None)
    # Позиция открыта, пока цена выше хотя бы двух средних из трёх, поэтому
    # уровень смены сигнала — средняя по величине из трёх скользящих средних.
    flip = known[1] if len(known) == len(WINDOWS) else None
    flip_window = next((n for n in WINDOWS if last[n] == flip), None) if flip is not None else None

    tail = closed.tail(CHART_DAYS)
    idx = tail.index
    series = {
        "dates": [d.date().isoformat() for d in tail["date"]],
        "close": [round(float(v), 2) for v in tail["close"]],
    }
    for n in WINDOWS:
        series[f"sma{n}"] = [None if pd.isna(v) else round(float(v), 2) for v in smas[n].loc[idx]]

    return {
        "pair": pair,
        "price": price,
        "last_close": last_close,
        "last_close_date": closed["date"].iloc[-1].date().isoformat(),
        "smas": {str(n): last[n] for n in WINDOWS},
        "above": {str(n): above[n] for n in WINDOWS},
        "votes": votes,
        "uptrend": votes * 2 > len(WINDOWS),
        "flip_level": flip,
        "flip_window": flip_window,
        "distance_pct": ((flip / last_close - 1) * 100) if flip else None,
        "distance_now_pct": ((flip / price - 1) * 100) if flip else None,
        "flat": flat_projection(close, price) if flip else {"levels": {}, "days_to_flip": None},
        "series": series,
        "candles": daily_candles(frame, now),
    }


# ---------- робот ----------

def bot_status(log_path: Path, now: datetime) -> dict:
    status = {"running": False, "state": None, "last_heartbeat": None, "age_seconds": None}
    if not log_path.exists():
        return status
    try:
        with log_path.open("rb") as handle:
            handle.seek(0, 2)
            handle.seek(max(0, handle.tell() - 60_000))
            tail = handle.read().decode("utf-8", errors="replace").splitlines()
    except OSError:
        return status
    for line in reversed(tail):
        match = _HEARTBEAT_RE.match(line)
        if match:
            # Freqtrade пишет в журнал местное время компьютера.
            beat = datetime.strptime(match.group(1), "%Y-%m-%d %H:%M:%S").astimezone()
            age = (now - beat).total_seconds()
            status.update(
                state=match.group(2),
                last_heartbeat=iso(beat.astimezone(timezone.utc)),
                age_seconds=int(age),
                running=age < HEARTBEAT_MAX_AGE and match.group(2) == "RUNNING",
            )
            break
    return status


def _rows(db_path: Path, query: str, params: tuple = ()) -> list[dict]:
    if not db_path.exists():
        return []
    try:
        db = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True, timeout=5)
        db.row_factory = sqlite3.Row
        try:
            return [dict(row) for row in db.execute(query, params)]
        finally:
            db.close()
    except sqlite3.Error:
        return []


def _as_utc(value: str | None) -> str | None:
    """Freqtrade хранит время в UTC без пометки зоны."""
    if not value:
        return None
    parsed = datetime.fromisoformat(value)
    return iso(parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc))


def load_trades(db_path: Path, prices: dict[str, float]) -> dict:
    rows = _rows(db_path, "SELECT * FROM trades ORDER BY id DESC")
    open_trades, closed = [], []
    for row in rows:
        base = {
            "id": row["id"],
            "pair": row["pair"],
            "amount": row["amount"],
            "stake": row["stake_amount"],
            "open_rate": row["open_rate"],
            "open_date": _as_utc(row["open_date"]),
        }
        if row["is_open"]:
            price = prices.get(row["pair"])
            profit = (price - row["open_rate"]) * row["amount"] if price else None
            open_trades.append({
                **base,
                "price": price,
                "profit_abs": profit,
                "profit_pct": ((price / row["open_rate"] - 1) * 100) if price else None,
                "stop_price": row.get("stop_loss"),
            })
        else:
            closed.append({
                **base,
                "close_rate": row["close_rate"],
                "close_date": _as_utc(row["close_date"]),
                "profit_abs": row["close_profit_abs"],
                "profit_pct": (row["close_profit"] or 0) * 100,
                "exit_reason": row["exit_reason"],
            })
    return {"open": open_trades, "closed": closed}


# ---------- новости ----------

def load_news(paths: Paths, now: datetime, limit: int = 40) -> dict:
    news = {"updated_at": None, "age_seconds": None, "vetoes": [], "items": [], "counts": {"items": 0, "scored": 0}}
    if paths.news_state.exists():
        try:
            updated = json.loads(paths.news_state.read_text(encoding="utf-8")).get("updated_at")
            if updated:
                stamp = datetime.fromisoformat(updated)
                news["updated_at"] = iso(stamp)
                news["age_seconds"] = int((now - stamp).total_seconds())
        except (OSError, ValueError):
            pass

    counts = _rows(paths.news_db, "SELECT COUNT(*) AS items, COUNT(scored_at) AS scored FROM items")
    if counts:
        news["counts"] = counts[0]

    active = _rows(
        paths.news_db,
        "SELECT v.scope, v.until, v.reason, i.title, i.source, i.url FROM vetoes v "
        "JOIN items i ON i.id = v.item_id WHERE v.until > ? ORDER BY v.until DESC",
        (now.isoformat(),),
    )
    veto_titles = {v["title"] for v in active}
    # Одно событие часто приходит из нескольких лент. Показываем один запрет на область
    # (с самым поздним сроком) и число остальных новостей-оснований.
    by_scope: dict[str, dict] = {}
    for veto in active:
        if veto["scope"] in by_scope:
            by_scope[veto["scope"]]["more"] += 1
        else:
            by_scope[veto["scope"]] = {**veto, "more": 0}
    news["vetoes"] = list(by_scope.values())

    for row in _rows(
        paths.news_db,
        "SELECT title, source, url, published_at, score_json FROM items "
        "WHERE score_json IS NOT NULL ORDER BY published_at DESC LIMIT ?",
        (limit,),
    ):
        try:
            score = json.loads(row["score_json"])
        except ValueError:
            continue
        news["items"].append({
            "title": row["title"],
            "source": row["source"],
            "url": row["url"] if str(row["url"]).startswith(("http://", "https://")) else "",
            "published_at": row["published_at"],
            "relevant": bool(score.get("relevant")),
            "direction": score.get("direction"),
            "severity": score.get("severity"),
            "confidence": score.get("confidence"),
            "assets": score.get("assets") or [],
            "horizon_hours": score.get("horizon_hours"),
            "reason": score.get("reason", ""),
            "veto": row["title"] in veto_titles,
        })
    return news


# ---------- сводка ----------

def fmt_price(value: float) -> str:
    """Число в русской записи: пробел между тысячами, запятая перед дробной частью."""
    text = f"{value:,.0f}" if value >= 1000 else f"{value:,.2f}"
    return text.replace(",", " ").replace(".", ",")


def plural_days(n: int) -> str:
    if n % 10 == 1 and n % 100 != 11:
        return "день"
    if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14:
        return "дня"
    return "дней"


def fmt_percent(value: float) -> str:
    return f"{value:+.1f}%".replace(".", ",").replace("-", "−")


def headline(pairs: list[dict], trades: dict, news: dict, bot: dict) -> dict:
    """Одна фраза простым языком: что робот делает сейчас и чего ждёт."""
    holding = sorted({t["pair"].split("/")[0] for t in trades["open"]})
    global_veto = any(v["scope"] == "global" for v in news["vetoes"])
    vetoed_pairs = {v["scope"] for v in news["vetoes"]}

    if not bot["running"]:
        title = "Робот остановлен"
    elif holding:
        title = "Робот держит " + " и ".join(holding)
    else:
        title = "Робот в деньгах и ждёт сигнала"

    notes = []
    for pair in pairs:
        coin = pair["pair"].split("/")[0]
        level = pair["flip_level"]
        if level is None:
            continue
        if pair["uptrend"]:
            blocked = global_veto or pair["pair"] in vetoed_pairs
            if coin in holding:
                notes.append(f"{coin}: тренд вверх, позиция открыта; продаст, если день закроется ниже ≈ {fmt_price(level)}.")
            elif blocked:
                notes.append(f"{coin}: тренд вверх, но вход запрещён новостным вето.")
            else:
                notes.append(f"{coin}: тренд вверх, робот купит при ближайшей проверке.")
        else:
            window = f"средней цены за {pair['flip_window']} дней" if pair.get("flip_window") else "уровня покупки"
            note = (f"{coin}: тренд вниз, робот ждёт в деньгах. Купит, когда дневная свеча закроется выше "
                    f"{window} — сейчас это ≈ {fmt_price(level)}, на {abs(pair['distance_now_pct']):.0f}% выше цены.")
            flat = pair.get("flat") or {}
            days = flat.get("days_to_flip")
            month = (flat.get("levels") or {}).get("30")
            if days:
                note += (f" Уровень снижается сам: если цена останется около {fmt_price(pair['price'])}, "
                         f"сигнал на покупку появится примерно через {days} {plural_days(days)}.")
            elif month and month < level:
                note += f" Уровень снижается сам: при той же цене через месяц он будет ≈ {fmt_price(month)}."
            notes.append(note)
    return {"title": title, "notes": notes}


def build_state(paths: Paths | None = None, cache: MarketCache | None = None,
                now: datetime | None = None, fetch=fetch_daily, fetch_hours=fetch_hourly,
                fetch_months=fetch_monthly) -> dict:
    paths = paths or Paths()
    cache = cache if cache is not None else MarketCache()
    now = now or utcnow()

    config = json.loads(paths.config.read_text(encoding="utf-8")) if paths.config.exists() else {}
    pair_names = config.get("exchange", {}).get("pair_whitelist", ["BTC/USDT", "ETH/USDT"])
    currency = config.get("stake_currency", "USDT")
    start_balance = float(config.get("dry_run_wallet", 1000))

    frames, source = get_market(pair_names, paths, cache, fetch)
    pairs = [pair_signal(name, frames[name], now) for name in pair_names if name in frames]
    prices = {p["pair"]: p["price"] for p in pairs}

    model = forecast_live.load_model(paths.forecast_model)
    hourly = get_hourly([p["pair"] for p in pairs], cache, fetch_hours) if pairs else {}
    monthly = get_monthly([p["pair"] for p in pairs], cache, fetch_months) if pairs else {}
    for pair in pairs:
        pair["forecast"] = weekly_forecast(pair, hourly.get(pair["pair"]), model, now, frames.get(pair["pair"]))
        pair.update({"kind": "crypto", "name": pair["pair"].split("/")[0], "robot": True})
        if pair["pair"] in hourly:
            pair["candles"].update(hourly_candles(hourly[pair["pair"]], now))
        if pair["pair"] in monthly:
            pair["candles"].update(monthly_candles(monthly[pair["pair"]], now))
    if model is None:
        forecast_status = "Модель диапазона не обучена: выполните python -m forecast fit"
    elif pairs and all(p["forecast"] is None for p in pairs):
        forecast_status = "Нет свежих часовых цен для прогноза"
    else:
        forecast_status = "ok"

    bot = bot_status(paths.bot_log, now)
    trades = load_trades(paths.trades_db, prices)
    news = load_news(paths, now)

    closed_profit = sum(t["profit_abs"] or 0 for t in trades["closed"])
    open_profit = sum(t["profit_abs"] or 0 for t in trades["open"])
    wins = sum(1 for t in trades["closed"] if (t["profit_abs"] or 0) > 0)

    return {
        "generated_at": iso(now),
        "mode": "dry_run" if config.get("dry_run", True) else "live",
        "strategy": config.get("strategy", ""),
        "currency": currency,
        "market_source": source if pairs else "нет данных о ценах",
        "forecast_status": forecast_status,
        "forecast_model": None if model is None else {
            "trained_until": model.get("trained_until"), "calibration": model.get("calibration")},
        "bot": bot,
        "wallet": {
            "start": start_balance,
            "closed_profit": closed_profit,
            "open_profit": open_profit,
            "balance": start_balance + closed_profit + open_profit,
            "profit_pct": (closed_profit + open_profit) / start_balance * 100 if start_balance else 0,
        },
        "stats": {
            "open": len(trades["open"]),
            "closed": len(trades["closed"]),
            "wins": wins,
            "losses": len(trades["closed"]) - wins,
        },
        "headline": headline(pairs, trades, news, bot),
        "pairs": pairs,
        "trades": trades,
        "news": news,
    }


# ---------- рынок: любые монеты и токенизированные акции ----------

ASSET_TTL = 120   # секунд, сколько держать данные по выбранной монете
ASSET_CACHE_SIZE = 40
_SYMBOL_RE = re.compile(r"^[A-Z0-9]{2,20}USDT$")


def market_universe(cache: MarketCache, listing=None) -> list[dict]:
    """Все пары к USDT на споте Binance: монеты и токенизированные акции, по обороту."""
    if cache.universe and time.monotonic() - cache.universe_fetched_at < MARKET_TTL:
        return cache.universe
    from forecast import market

    rows = (listing or market.universe)()
    if rows:
        cache.universe, cache.universe_fetched_at = rows, time.monotonic()
    return rows


def market_asset(symbol: str, cache: MarketCache, paths: Paths | None = None, now: datetime | None = None,
                 fetch=fetch_daily, fetch_hours=fetch_hourly, fetch_months=fetch_monthly, listing=None) -> dict | None:
    """Свечи, сигнал по правилу стратегии и прогноз для любой пары из списка. None — пары нет в списке."""
    paths = paths or Paths()
    now = now or utcnow()
    symbol = symbol.upper()
    if not _SYMBOL_RE.match(symbol):
        return None
    known = {row["symbol"]: row for row in market_universe(cache, listing)}
    if symbol not in known:
        return None
    cached = cache.assets.get(symbol)
    if cached and time.monotonic() - cached[0] < ASSET_TTL:
        return cached[1]

    info = known[symbol]
    pair = f"{info['base']}/USDT"
    daily = fetch(pair)
    payload = pair_signal(pair, daily, now)
    model = forecast_live.load_model(paths.forecast_model)
    try:
        hourly = fetch_hours(pair)
    except Exception:
        hourly = None
    payload["forecast"] = weekly_forecast(payload, hourly, model, now, daily, info["kind"])
    if hourly is not None and not hourly.empty:
        payload["candles"].update(hourly_candles(hourly, now))
    try:
        payload["candles"].update(monthly_candles(fetch_months(pair), now))
    except Exception:
        pass
    payload.update({"symbol": symbol, "name": info["name"], "kind": info["kind"], "robot": False,
                    "change_pct": info["change_pct"], "volume_usd": info["volume_usd"],
                    "generated_at": iso(now),
                    "forecast_status": "ok" if payload["forecast"] else (
                        "Модель диапазона не обучена: выполните python -m forecast fit" if model is None
                        else "Мало часовой истории для прогноза (нужно хотя бы 30 дней)")})
    cache.assets[symbol] = (time.monotonic(), payload)
    if len(cache.assets) > ASSET_CACHE_SIZE:
        oldest = min(cache.assets, key=lambda key: cache.assets[key][0])
        cache.assets.pop(oldest, None)
    return payload


INTERVALS = {"1h": 5000, "4h": 3000, "1d": 4000, "1w": 1000, "1M": 200}  # сколько свечей можно запросить


def market_candles(symbol: str, interval: str, count: int, cache: MarketCache, listing=None, history=None,
                   end_ms: int | None = None) -> dict | None:
    """Свечи любой пары из списка за длинный период — для полноэкранного графика.

    end_ms — свечи до этого момента (кусок истории для приближения на старых датах); без него — до текущей.
    """
    symbol = symbol.upper()
    if interval not in INTERVALS or not _SYMBOL_RE.match(symbol):
        return None
    if symbol not in {row["symbol"] for row in market_universe(cache, listing)}:
        return None
    count = max(10, min(int(count), INTERVALS[interval]))
    now = pd.Timestamp(utcnow())
    if end_ms is not None and not (1_483_228_800_000 <= int(end_ms) < now.timestamp() * 1000):  # с 2017 года и в прошлом
        end_ms = None
    key = ("candles", symbol, interval, count, end_ms)
    cached = cache.assets.get(key)
    if cached and time.monotonic() - cached[0] < (60 if end_ms is None else 3600):
        return cached[1]
    from forecast import market

    fetch = history or market.recent
    frame = fetch(symbol, interval, count, end_ms=int(end_ms)) if end_ms is not None else fetch(symbol, interval, count)
    if frame.empty:
        return None
    last_close = frame["close_time"].iloc[-1]
    partial = bool(last_close > now)
    payload = candle_payload(ohlc(frame), count, now if partial else last_close, partial)
    payload.update({"symbol": symbol, "interval": interval, "live": end_ms is None})
    cache.assets[key] = (time.monotonic(), payload)
    return payload


LIQUIDATION_WINDOWS = {7: 15, 30: 60, 90: 240}  # дней -> минут в столбце карты


def market_liquidations(symbol: str, days: int, cache: MarketCache, listing=None, archive=None, spot=None) -> dict | None:
    """Карта ликвидаций для пары с бессрочным фьючерсом. None — нет такой пары или окна;
    {"error": ...} — у пары нет фьючерса в архиве Binance."""
    from forecast import liquidations, market

    symbol = symbol.upper()
    if days not in LIQUIDATION_WINDOWS or not _SYMBOL_RE.match(symbol):
        return None
    if symbol not in {row["symbol"] for row in market_universe(cache, listing)}:
        return None
    key = ("liquidations", symbol, days)
    cached = cache.assets.get(key)
    if cached and time.monotonic() - cached[0] < 600:
        return cached[1]
    try:
        frame = (archive or liquidations.archive_frame)(symbol, days + 7)
    except liquidations.NoFutures:
        payload = {"error": "У этой пары нет бессрочного фьючерса на Binance — ликвидаций нет."}
        cache.assets[key] = (time.monotonic(), payload)
        return payload
    archive_end = frame["date"].iloc[-1] + liquidations.STEP
    behind = int((pd.Timestamp(utcnow()) - archive_end) / liquidations.STEP) + 2
    try:
        extra = (spot or market.recent)(symbol, "5m", max(2, min(1000, behind)))
    except Exception:
        extra = None  # без свежих свечей карта просто заканчивается на конце архива
    payload = liquidations.heatmap(symbol, days, LIQUIDATION_WINDOWS[days], frame=frame, extra=extra)
    cache.assets[key] = (time.monotonic(), payload)
    return payload


def market_prices(symbols: list[str], cache: MarketCache, listing=None, tickers=None) -> dict:
    """Текущие цены и изменение за сутки — для живого обновления чисел на странице."""
    known = {row["symbol"] for row in market_universe(cache, listing)}
    wanted = [s.upper() for s in symbols if _SYMBOL_RE.match(s.upper()) and s.upper() in known][:12]
    if not wanted:
        return {}
    from forecast import market

    rows = (tickers or market.tickers)(wanted)
    return {r["symbol"]: {"price": float(r["lastPrice"]), "change_pct": float(r["priceChangePercent"])} for r in rows}
