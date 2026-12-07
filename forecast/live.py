"""Живой прогноз диапазона цены на неделю. Только numpy и pandas — используется панелью.

Модель — HAR: логарифм волатильности следующих 7 дней как линейная функция волатильности
за последний день, неделю и месяц. Диапазон строится от цены последнего закрытия дня; середина
диапазона — эта цена: направление не прогнозируется (проверено, оно не предсказуемо).
Множители для 68- и 90-процентного диапазонов взяты из ошибок модели вне выборки, поэтому
учитывают толстые хвосты криптовалют.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

FEATURES = ["px_lrv1", "px_lrv7", "px_lrv30", "is_eth"]
WEEK = np.sqrt(7 / 365)


def daily_variance(hourly: pd.DataFrame, before: pd.Timestamp) -> pd.Series:
    """Дневная реализованная дисперсия по часовым свечам; только полные дни до `before`."""
    hourly = hourly.sort_values("date")
    r = np.log(hourly["close"].astype(float)).diff()
    day = hourly["date"].dt.floor("D")
    var = (r ** 2).groupby(day).sum()
    count = r.groupby(day).count()
    return var[(count >= 20) & (var.index < before)]


def har_inputs(hourly: pd.DataFrame, before: pd.Timestamp) -> dict | None:
    var = daily_variance(hourly, before)
    if len(var) < 30:
        return None
    return {
        "px_lrv1": 0.5 * np.log(var.iloc[-1] * 365),
        "px_lrv7": 0.5 * np.log(var.iloc[-7:].mean() * 365),
        "px_lrv30": 0.5 * np.log(var.iloc[-30:].mean() * 365),
        "as_of": var.index[-1],
    }


HORIZON_DAYS = (1, 3, 7, 28, 30, 91, 182, 365)
NEAR_DAYS = 30  # первый месяц — текущая волатильность, дальше — обычная за год


def effective_sigma(vol_now: float, vol_long: float | None, days: float) -> float:
    """Волатильность за срок `days` (не годовая): текущая на первые 30 дней, дальше — обычная.

    Волатильность возвращается к своему обычному уровню, поэтому для сроков в месяцы и годы
    одна только сегодняшняя волатильность даёт слишком широкий или узкий диапазон.
    """
    long = vol_long if vol_long and vol_long > 0 else vol_now
    near = min(days, NEAR_DAYS)
    far = max(days - NEAR_DAYS, 0)
    return float(np.sqrt((vol_now ** 2 * near + long ** 2 * far) / 365))


def long_run_vol(daily_close: pd.Series) -> float | None:
    """Обычная волатильность: медиана 30-дневной волатильности за последний год (годовая)."""
    returns = np.log(daily_close.astype(float)).diff()
    rolling = returns.rolling(30, min_periods=20).std() * np.sqrt(365)
    recent = rolling.dropna().tail(365)
    return float(recent.median()) if len(recent) >= 60 else None


def load_model(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def weekly_range(model: dict, asset: str, inputs: dict, anchor: float,
                 scale: float = 1.0, vol_long: float | None = None) -> dict:
    """scale — поправка ширины для монет и акций, на которых модель не обучалась;
    vol_long — обычная волатильность за год, для сроков длиннее месяца."""
    x = np.array([inputs["px_lrv1"], inputs["px_lrv7"], inputs["px_lrv30"], 1.0 if asset == "ETH" else 0.0])
    sigma_year = float(np.exp(model["intercept"] + np.dot(model["coef"], x))) * scale
    vol_long = vol_long * scale if vol_long else None
    sigma_week = sigma_year * WEEK
    bands = {}
    for level, multiplier in model["multipliers"].items():
        bands[level] = [anchor * float(np.exp(-multiplier * sigma_week)), anchor * float(np.exp(multiplier * sigma_week))]
    regime = model["regime"].get(asset, {})
    if not regime and vol_long:
        # Для монет без собственной истории в модели — сравнение с их обычной волатильностью за год.
        regime = {"p20": vol_long * 0.8, "p50": vol_long, "p80": vol_long * 1.25}
    if regime and sigma_year < regime["p20"]:
        label = "спокойная"
    elif regime and sigma_year > regime["p80"]:
        label = "высокая"
    else:
        label = "обычная"
    as_of = pd.Timestamp(inputs["as_of"])
    return {
        "anchor": anchor,
        "as_of": as_of.date().isoformat(),
        "until": (as_of + pd.Timedelta(days=7)).date().isoformat(),
        "vol_year": sigma_year,
        "vol_long": vol_long,
        "vol_week": sigma_week,
        "regime": label,
        "regime_median": regime.get("p50"),
        "bands": bands,
        # Множители для других сроков (1, 3, 7, 28 дней): ширина диапазона = множитель × σ × √(срок/365).
        "horizons": model.get("horizons") or {"7": model["multipliers"]},
        # Распределение |изменение цены| / σ по срокам — для вероятности любого уровня.
        "dist": model.get("dist"),
    }


def prob_above(result: dict, days: int, price_now: float, level: float) -> float | None:
    """Вероятность, что через `days` дней цена закрытия будет выше `level`.

    Распределение изменения цены считается симметричным (направление не прогнозируется),
    а его хвосты взяты из фактических ошибок модели на истории.
    """
    dist = (result.get("dist") or {}).get(str(days))
    if not dist:
        return None
    sigma = effective_sigma(result["vol_year"], result.get("vol_long"), days)
    r = float(np.log(level / price_now))
    t = abs(r) / sigma
    q, z = np.array(dist["q"]), np.array(dist["z"])
    if t <= z[0]:
        inside = q[0] * t / z[0]
    else:
        inside = float(np.interp(t, z, q))  # за пределами таблицы — её последнее значение
    tail = (1 - inside) / 2
    return tail if r >= 0 else 1 - tail
