"""Что из истории предсказывает цену BTC и ETH — и насколько.

    python -m forecast study      какие признаки связаны с будущей доходностью и волатильностью; новости вокруг сильных движений
    python -m forecast evaluate   модели на периоде разработки (2020–2024), пошаговая проверка во времени
    python -m forecast holdout    выбранные модели один раз на отложенном периоде (2025 — ноябрь 2026)

Пошаговая проверка: модель переобучается каждые 30 дней только на данных, метки которых уже
были известны на момент переобучения, и прогнозирует следующие 30 дней. Так модель ни разу
не видит будущего, как в реальной работе.

Критерии, заданные до первого запуска:
- прогноз направления (вверх или вниз за 1 и 7 дней) имеет смысл, если на периоде разработки
  нижняя граница 95-процентного интервала AUC выше 0,5 и оценка Брайера лучше, чем у прогноза
  «доля дней роста» (Brier skill > 0); затем на отложенном периоде AUC > 0,5 и Brier skill > 0;
- прогноз полезен для торговли, если правило на его основе даёт на разработке Шарп выше, чем
  у VoteTrend, а на отложенном периоде — положительный результат;
- прогноз волатильности на 7 дней полезен, если его R² вне выборки выше, чем у простой модели
  HAR (на вчерашней, недельной и месячной волатильности), на обоих периодах.
Модель для отложенного периода выбирается по периоду разработки до его запуска.
"""

import json

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import features as F

DEV = ("2020-01-01", "2024-12-31")
HOLDOUT = ("2025-01-01", "2026-11-30")
STUDY = ("2018-06-01", "2024-12-31")
COST = 0.0015            # на сторону: комиссия 0,1% + проскальзывание
THRESHOLD = 0.53         # порог уверенности для правила «прогноз»
RESULTS = F.RAW.parent / "results"


# ---------- 0. проверка на подглядывание в будущее ----------

def leakage_check(cutoffs: tuple[str, ...] = ("2019-03-10", "2022-06-15", "2024-11-20")) -> bool:
    """Признаки, собранные по данным до даты обрезки, должны совпасть с полной сборкой."""
    full = F.build(save=False).set_index(["date", "asset"])
    columns = [c for c in full.columns if not c.startswith("y_") and c != "is_eth"]
    original = F.read_raw
    ok = True
    for cutoff in cutoffs:
        day = pd.Timestamp(cutoff, tz="UTC")
        limit = day + pd.Timedelta(days=1)  # данные только по конец дня обрезки — ни минуты после

        def truncated(name, _limit=limit):
            frame = original(name)
            return None if frame is None else frame[frame["date"] < _limit].copy()

        F.read_raw = truncated
        try:
            part = F.build(save=False, end=day + pd.Timedelta(days=1)).set_index(["date", "asset"])
        finally:
            F.read_raw = original
        common = part.index.intersection(full.index)
        a, b = part.loc[common, columns], full.loc[common, columns]
        differs = ~((a - b).abs().le(1e-9) | (a.isna() & b.isna()))
        bad = differs.sum()
        bad = bad[bad > 0]
        print(f"обрезка {cutoff}: строк {len(common):,}, признаков с расхождением: {len(bad)}"
              + (f" -> {', '.join(bad.index[:8])}" if len(bad) else ""))
        ok &= bad.empty
    print("Подглядывания в будущее не найдено." if ok else "НАЙДЕНО подглядывание в будущее — исправить до запуска моделей.")
    return ok


# ---------- 1. изучение: какие признаки вообще что-то значат ----------

def ic_table(data: pd.DataFrame, target: str, columns: list[str]) -> pd.DataFrame:
    """Ранговая корреляция признака с будущим по годам и монетам; устойчивость знака."""
    part = data[(data["date"] >= STUDY[0]) & (data["date"] <= STUDY[1])]
    rows = []
    for column in columns:
        cells = []
        for (asset, year), g in part.groupby(["asset", part["date"].dt.year]):
            g = g[[column, target]].dropna()
            if len(g) >= 150 and g[column].nunique() > 5:
                cells.append(g[column].corr(g[target], method="spearman"))
        if len(cells) < 3:
            continue
        cells = np.array(cells)
        mean = cells.mean()
        rows.append({"признак": column, "группа": F.GROUPS.get(column.split("_")[0], ""), "IC": mean,
                     "t": mean / (cells.std(ddof=1) / np.sqrt(len(cells))) if cells.std(ddof=1) > 0 else 0,
                     "тот же знак": f"{int((np.sign(cells) == np.sign(mean)).sum())}/{len(cells)}"})
    return pd.DataFrame(rows).set_index("признак").sort_values("IC", key=np.abs, ascending=False)


def event_study(data: pd.DataFrame, top: int = 40) -> pd.DataFrame:
    """Новости вокруг сильнейших дневных движений BTC: шум до движения или после?"""
    news = F.read_raw("news_bitcoin")
    news["date"] = news["date"].dt.floor("D")
    news = news.groupby("date").last()
    news["vol_z"] = F.dev_z(np.log(news["articles"] + 1)).shift(0)
    news["tone_dev"] = news["tone"] - news["tone"].rolling(30, min_periods=20).mean()
    btc = data[(data["asset"] == "BTC") & (data["date"] >= STUDY[0]) & (data["date"] <= STUDY[1])].set_index("date")
    ret = btc["px_ret_1"].dropna()
    out = {}
    for label, days in (("падения", ret.nsmallest(top).index), ("взлёты", ret.nlargest(top).index)):
        table = {}
        for offset in range(-5, 6):
            when = days + pd.Timedelta(days=offset)
            table[offset] = {"статей, откл.": news["vol_z"].reindex(when).mean(), "тон, откл.": news["tone_dev"].reindex(when).mean()}
        out[label] = pd.DataFrame(table).T
    return pd.concat(out, axis=1)


def study() -> None:
    data = F.load()
    columns = F.feature_columns(data)
    pd.set_option("display.width", 220, "display.max_rows", 200, "display.float_format", "{:.3f}".format)
    print("Покрытие данных: первый день, когда признак есть у BTC\n")
    btc = data[data["asset"] == "BTC"]
    first = {g: btc.loc[btc[[c for c in columns if c.startswith(g + "_")]].notna().any(axis=1), "date"].min()
             for g in F.GROUPS}
    for group, day in first.items():
        print(f"  {F.GROUPS[group]:48s} с {day:%Y-%m-%d}" if pd.notna(day) else f"  {F.GROUPS[group]:48s} нет данных")
    for target, title in (("y_ret1", "доходность на следующий день"), ("y_ret7", "доходность за 7 дней"),
                          ("y_lrv7", "волатильность следующих 7 дней")):
        table = ic_table(data, target, columns)
        print(f"\nСвязь признаков с целью «{title}», {STUDY[0][:4]}–{STUDY[1][:4]}, по годам и монетам (первые 15 по силе):")
        print(table.head(15).to_string())
    print("\nНовости о биткоине вокруг 40 сильнейших падений и взлётов (день 0 — день движения):")
    print(event_study(data).to_string())


# ---------- 2. модели и пошаговая проверка ----------

def make_model(kind: str):
    if kind == "logit":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.05, max_iter=2000))
    if kind == "lgbm":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=250, learning_rate=0.02, num_leaves=7, min_child_samples=120,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.6, reg_lambda=10.0, verbose=-1)
    if kind == "har":
        return make_pipeline(SimpleImputer(strategy="median"), LinearRegression())
    if kind == "lgbm_reg":
        from lightgbm import LGBMRegressor
        return LGBMRegressor(n_estimators=300, learning_rate=0.02, num_leaves=7, min_child_samples=120,
                             subsample=0.8, subsample_freq=1, colsample_bytree=0.6, reg_lambda=10.0, verbose=-1)
    raise ValueError(kind)


HAR = ["px_lrv1", "px_lrv7", "px_lrv30", "is_eth"]
HAR_IV = HAR + ["iv_log", "iv_missing", "mac_vix"]  # плюс подразумеваемая волатильность опционов и VIX


def with_iv(data: pd.DataFrame) -> pd.DataFrame:
    data = data.copy()
    data["iv_log"] = np.log(data["iv_dvol"])
    data["iv_missing"] = data["iv_log"].isna().astype(float)
    return data


def walk_forward(data: pd.DataFrame, columns: list[str], target: str, kind: str, period: tuple[str, str],
                 horizon: int, step: int = 30, min_train_days: int = 700) -> pd.DataFrame:
    data = data.dropna(subset=[target])
    start, end = pd.Timestamp(period[0], tz="UTC"), pd.Timestamp(period[1], tz="UTC")
    out = []
    for cut in pd.date_range(start, end, freq=f"{step}D"):
        train = data[data["date"] <= cut - pd.Timedelta(days=horizon + 1)]  # метки известны к моменту cut
        test = data[(data["date"] >= cut) & (data["date"] < cut + pd.Timedelta(days=step)) & (data["date"] <= end)]
        if test.empty or train["date"].nunique() < min_train_days:
            continue
        y = train[target]
        if kind == "base":
            pred = np.full(len(test), y.mean())
        else:
            model = make_model(kind)
            model.fit(train[columns], y)
            pred = model.predict_proba(test[columns])[:, 1] if hasattr(model, "predict_proba") else model.predict(test[columns])
        out.append(pd.DataFrame({"date": test["date"].reset_index(drop=True), "asset": test["asset"].values,
                                 "pred": pred, "y": test[target].values}))
    return pd.concat(out, ignore_index=True)


def block_bootstrap_auc(preds: pd.DataFrame, reps: int = 300, block: int = 30, seed: int = 7) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    dates = np.sort(preds["date"].unique())
    groups = {d: idx for d, idx in preds.groupby("date").indices.items()}
    n_blocks = int(np.ceil(len(dates) / block))
    scores = []
    for _ in range(reps):
        starts = rng.integers(0, max(1, len(dates) - block), n_blocks)
        rows = np.concatenate([groups[d] for s in starts for d in dates[s:s + block]])
        sample = preds.iloc[rows]
        if sample["y"].nunique() == 2:
            scores.append(roc_auc_score(sample["y"], sample["pred"]))
    return float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5))


def score_classifier(preds: pd.DataFrame, base: pd.DataFrame) -> dict:
    brier = ((preds["pred"] - preds["y"]) ** 2).mean()
    brier_base = ((base["pred"] - base["y"]) ** 2).mean()
    low, high = block_bootstrap_auc(preds)
    return {"AUC": roc_auc_score(preds["y"], preds["pred"]), "AUC 2,5%": low, "AUC 97,5%": high,
            "точность %": ((preds["pred"] >= 0.5) == (preds["y"] == 1)).mean() * 100,
            "Brier skill %": (1 - brier / brier_base) * 100,
            "доля роста %": preds["y"].mean() * 100}


def r2(pred: pd.Series, y: pd.Series) -> float:
    return 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()


# ---------- 3. торговая проверка ----------

def portfolio(data: pd.DataFrame, held: pd.DataFrame, period: tuple[str, str]) -> dict:
    """held: колонки BTC, ETH (0/1) — позиция на следующий день по решению на закрытие дня."""
    returns = data.pivot(index="date", columns="asset", values="y_ret1")
    held = held.reindex(returns.index).fillna(0.0)
    change = held.diff().abs().fillna(held.abs())
    daily = ((np.exp(returns) - 1) * held - change * COST).mean(axis=1)
    daily = daily.loc[period[0]:period[1]].dropna()
    equity = (1 + daily).cumprod()
    years = len(daily) / 365
    drawdown = (equity / equity.cummax() - 1).min()
    return {"итог %": (equity.iloc[-1] - 1) * 100, "в год %": (equity.iloc[-1] ** (1 / years) - 1) * 100,
            "просадка %": drawdown * 100, "Шарп": daily.mean() / daily.std() * np.sqrt(365),
            "в рынке %": held.loc[period[0]:period[1]].mean().mean() * 100}


def trading_table(data: pd.DataFrame, p1: pd.DataFrame, p7: pd.DataFrame, period: tuple[str, str]) -> pd.DataFrame:
    votes = data.pivot(index="date", columns="asset", values="px_votes")
    prob1 = p1.pivot(index="date", columns="asset", values="pred")
    prob7 = p7.pivot(index="date", columns="asset", values="pred")
    rules = {
        "держать 50/50": votes.notna().astype(float),
        "VoteTrend": (votes >= 2).astype(float),
        f"прогноз на день ≥ {THRESHOLD}": (prob1 >= THRESHOLD).astype(float),
        f"прогноз на неделю ≥ {THRESHOLD}": (prob7 >= THRESHOLD).astype(float),
        "VoteTrend и прогноз на день ≥ 0,5": ((votes >= 2) & (prob1.reindex(votes.index) >= 0.5)).astype(float),
    }
    return pd.DataFrame({name: portfolio(data, held, period) for name, held in rules.items()}).T


# ---------- запуск ----------

def run(period: tuple[str, str], configs: dict | None = None, save_as: str = "dev") -> dict:
    data = F.load()
    core = F.feature_columns(data, F.CORE_GROUPS)
    full = F.feature_columns(data, F.FULL_GROUPS)
    price = F.feature_columns(data, ("px", "vol"))
    sets = {"цена и объёмы": price, "основные (с 2018)": core, "все, вкл. фьючерсы и опционы": full}
    pd.set_option("display.width", 230, "display.float_format", "{:.2f}".format)
    RESULTS.mkdir(parents=True, exist_ok=True)
    chosen = {}

    for horizon in (1, 7):
        target = f"y_up{horizon}"
        base = walk_forward(data, full, target, "base", period, horizon)
        rows, preds = {}, {}
        candidates = [(name, kind) for name in sets for kind in ("logit", "lgbm")]
        if configs:
            candidates = [tuple(configs[f"up{horizon}"])]
        for set_name, kind in candidates:
            p = walk_forward(data, sets[set_name], target, kind, period, horizon)
            p = p.merge(base[["date", "asset"]], on=["date", "asset"])
            b = base.merge(p[["date", "asset"]], on=["date", "asset"])
            rows[f"{kind} · {set_name}"] = score_classifier(p, b)
            preds[(set_name, kind)] = p
        table = pd.DataFrame(rows).T
        print(f"\nНаправление цены через {horizon} дн., {period[0]} — {period[1]} (BTC и ETH вместе):")
        print(table.to_string())
        best = max(preds, key=lambda key: rows[f"{key[1]} · {key[0]}"]["Brier skill %"])
        chosen[f"up{horizon}"] = list(best)
        preds[best].to_feather(RESULTS / f"{save_as}_up{horizon}.feather")
        if horizon == 1:
            p1 = preds[best]
        else:
            p7 = preds[best]

    print(f"\nТорговые правила на прогнозах лучших моделей (издержки {COST * 100:.2f}% на сторону):")
    print(trading_table(data, p1, p7, period).to_string())

    vdata = with_iv(data)
    har = walk_forward(vdata, HAR, "y_lrv7", "har", period, 7)
    vol_candidates = {"HAR": (HAR, "har"), "HAR + опционы и VIX": (HAR_IV, "har"), "lgbm · все признаки": (full, "lgbm_reg")}
    if configs:
        vol_candidates = {k: v for k, v in vol_candidates.items() if k in ("HAR", configs["vol7"])}
    vol_rows, vol_preds = {}, {}
    since_iv = pd.Timestamp("2022-01-01", tz="UTC")
    for name, (columns, kind) in vol_candidates.items():
        p = har if name == "HAR" else walk_forward(vdata, columns, "y_lrv7", kind, period, 7)
        p = p.merge(har[["date", "asset"]], on=["date", "asset"])
        late = p[p["date"] >= since_iv]
        vol_rows[name] = {"R²": r2(p["pred"], p["y"]), "корреляция": p["pred"].corr(p["y"]),
                          "R² с 2022 (есть опционы)": r2(late["pred"], late["y"])}
        vol_preds[name] = p
    best_vol = max(vol_rows, key=lambda name: vol_rows[name]["R²"])
    chosen["vol7"] = best_vol
    vol_preds[best_vol].to_feather(RESULTS / f"{save_as}_vol7.feather")
    print("\nВолатильность следующих 7 дней (логарифм годовой), R² вне выборки:")
    print(pd.DataFrame(vol_rows).T.to_string())
    return chosen


def fit() -> None:
    """Обучить модель диапазона на неделю на всей истории и откалибровать по ошибкам вне выборки."""
    from scipy.stats import norm

    from .live import FEATURES, WEEK

    data = F.load()
    train = data.dropna(subset=FEATURES + ["y_lrv7"])
    model = LinearRegression().fit(train[FEATURES], train["y_lrv7"])

    # Калибровка для каждого срока: насколько реальные изменения цены за h дней превышали
    # прогнозную волатильность (прогноз сделан вне выборки, на дату начала срока).
    oos = [pd.read_feather(RESULTS / f"{name}_vol7.feather") for name in ("dev", "holdout")
           if (RESULTS / f"{name}_vol7.feather").exists()]
    from .live import HORIZON_DAYS, effective_sigma

    rets = data[["date", "asset", "y_ret1", "px_ret_1"]].sort_values(["asset", "date"]).copy()
    # Обычная волатильность на дату t — только по прошлому: медиана 30-дневной за предыдущий год.
    rets["vol_long"] = rets.groupby("asset")["px_ret_1"].transform(
        lambda s: (s.rolling(30, min_periods=20).std() * np.sqrt(365)).rolling(365, min_periods=180).median())
    horizons, coverage, dist = {}, {}, {}
    quantiles = [round(float(q), 3) for q in np.arange(0.01, 0.99, 0.01)] + [0.99, 0.995, 0.999]
    for h in HORIZON_DAYS:
        rets[f"r{h}"] = rets.groupby("asset")["y_ret1"].transform(lambda s, h=h: s.rolling(h, min_periods=h).sum().shift(-(h - 1)))
    if oos:
        oos = pd.concat(oos, ignore_index=True).merge(rets, on=["date", "asset"])
        for h in HORIZON_DAYS:
            part = oos.dropna(subset=[f"r{h}"] + (["vol_long"] if h > 30 else []))
            sigma = np.array([effective_sigma(np.exp(p), v, h) for p, v in zip(part["pred"], part["vol_long"])])
            z = (part[f"r{h}"].abs() / sigma).to_numpy()
            horizons[str(h)] = {"68": float(np.quantile(z, 0.68)), "90": float(np.quantile(z, 0.90))}
            # Полное распределение |изменение| / σ: из него считается вероятность любого уровня цены.
            dist[str(h)] = {"q": quantiles, "z": [float(np.quantile(z, q)) for q in quantiles]}
            coverage[str(h)] = len(z)
        source = f"ошибки вне выборки, {coverage['7']:,} прогнозов"
    else:
        for h in HORIZON_DAYS:
            horizons[str(h)] = {"68": float(norm.ppf(0.84)), "90": float(norm.ppf(0.95))}
            dist[str(h)] = {"q": quantiles, "z": [float(norm.ppf(0.5 + q / 2)) for q in quantiles]}
        source = "нормальное распределение (нет прогнозов вне выборки — сначала выполните evaluate)"
    multipliers = horizons["7"]

    fitted = np.exp(model.predict(train[FEATURES]))
    regime = {}
    for asset in train["asset"].unique():
        recent = fitted[(train["asset"] == asset).to_numpy()][-365:]
        regime[asset] = {f"p{q}": float(np.percentile(recent, q)) for q in (20, 50, 80)}

    payload = {
        "kind": "HAR, логарифм волатильности следующих 7 дней",
        "features": FEATURES,
        "coef": [float(c) for c in model.coef_],
        "intercept": float(model.intercept_),
        "trained_until": f"{train['date'].max():%Y-%m-%d}",
        "rows": int(len(train)),
        "multipliers": multipliers,
        "horizons": horizons,
        "dist": dist,
        "calibration": source,
        "regime": regime,
    }
    path = F.RAW.parent / "weekly_range_model.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Модель сохранена: {path}")
    print(f"  обучена на {len(train):,} неделях по {payload['trained_until']}")
    print(f"  калибровка: {source}")
    for h, m in horizons.items():
        print(f"  срок {h:>3} дн.: 68% — ±{m['68']:.2f}σ, 90% — ±{m['90']:.2f}σ (у нормального распределения ±0,99σ и ±1,64σ), "
              f"прогнозов {coverage.get(h, 0):,}")
    for asset, r in regime.items():
        print(f"  {asset}: волатильность за последний год — 20% дней ниже {r['p20']:.0%}, медиана {r['p50']:.0%}, 20% выше {r['p80']:.0%} годовых")


def universe_check(top_crypto: int = 15, top_stocks: int = 10, days: int = 400) -> None:
    """Годится ли модель, обученная на BTC и ETH, для других монет и акций: попадание в диапазоны за год."""
    from concurrent.futures import ThreadPoolExecutor

    from . import market
    from .live import FEATURES, load_model

    model = load_model(F.RAW.parent / "weekly_range_model.json")
    listing = market.universe()
    crypto = [a for a in listing if a["kind"] == "crypto" and a["base"] not in ("BTC", "ETH")][:top_crypto]
    stocks = [a for a in listing if a["kind"] == "stock"][: top_stocks * 3]
    chosen = crypto + stocks

    def one(asset: dict) -> pd.DataFrame | None:
        hourly = market.history(asset["symbol"], "1h", days)
        if len(hourly) < 24 * 120:
            return None  # меньше четырёх месяцев истории — не оцениваем
        hourly = hourly.sort_values("date")
        r = np.log(hourly["close"]).diff()
        day = hourly["date"].dt.floor("D")
        var = (r ** 2).groupby(day).sum().where(r.groupby(day).count() >= 20)
        close = hourly.groupby(day)["close"].last()
        frame = pd.DataFrame({"var": var, "close": close}).iloc[1:-1]
        x = pd.DataFrame({
            "px_lrv1": 0.5 * np.log(frame["var"] * 365),
            "px_lrv7": 0.5 * np.log(frame["var"].rolling(7, min_periods=5).mean() * 365),
            "px_lrv30": 0.5 * np.log(frame["var"].rolling(30, min_periods=20).mean() * 365),
            "is_eth": 0.0,
        })[FEATURES]
        sigma = np.exp(model["intercept"] + x.to_numpy() @ np.array(model["coef"]))
        lc = np.log(frame["close"])
        out = pd.DataFrame({"sigma": sigma, "r1": lc.shift(-1) - lc, "r7": lc.shift(-7) - lc}, index=frame.index)
        out = out.replace([np.inf, -np.inf], np.nan).dropna()
        out["kind"], out["name"] = asset["kind"], asset["name"]
        return out

    with ThreadPoolExecutor(4) as pool:
        frames = [f for f in pool.map(one, chosen) if f is not None]
    data = pd.concat(frames)
    data = data[data["kind"].eq("crypto") | data["name"].isin(data.loc[data["kind"] == "stock", "name"].unique()[:top_stocks])]
    rows = {}
    for kind, part in data.groupby("kind"):
        row = {"бумаг": part["name"].nunique(), "наблюдений": len(part)}
        for h in (1, 7):
            z = part[f"r{h}"].abs() / (part["sigma"] * np.sqrt(h / 365))
            m = model["horizons"][str(h)]
            row[f"{h} дн.: в 68%"] = (z <= m["68"]).mean() * 100
            row[f"{h} дн.: в 90%"] = (z <= m["90"]).mean() * 100
        rows["монеты" if kind == "crypto" else "акции и фонды"] = row
    pd.set_option("display.width", 200, "display.float_format", "{:.1f}".format)
    print(f"Попадание в диапазоны модели BTC/ETH за последние {days} дней (должно быть около 68% и 90%):\n")
    print(pd.DataFrame(rows).T.to_string())
    print("\nМонеты:", ", ".join(data.loc[data["kind"] == "crypto", "name"].unique()))
    print("Акции:", ", ".join(data.loc[data["kind"] == "stock", "name"].unique()))

    # Поправка ширины для каждого вида: во сколько раз диапазон нужно расширить, чтобы попадание
    # было 68% и 90%. Монеты почти не требуют поправки, токены акций — требуют.
    path = F.RAW.parent / "weekly_range_model.json"
    scales = {}
    for kind, part in data.groupby("kind"):
        ratios = []
        for h in (1, 7):
            z = part[f"r{h}"].abs() / (part["sigma"] * np.sqrt(h / 365))
            m = model["horizons"][str(h)]
            ratios += [np.quantile(z, 0.68) / m["68"], np.quantile(z, 0.90) / m["90"]]
        scales[kind] = round(float(np.mean(ratios)), 3)
    scales["crypto"] = max(1.0, scales.get("crypto", 1.0))  # BTC и ETH откалиброваны на своей истории
    model["kind_scale"] = scales
    model["kind_scale_note"] = f"по {len(data):,} наблюдениям за {days} дней на популярных монетах и токенах акций"
    path.write_text(json.dumps(model, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nПоправка ширины диапазона сохранена в модель: {scales}")


def evaluate() -> None:
    chosen = run(DEV, save_as="dev")
    (RESULTS / "chosen.json").write_text(json.dumps(chosen, ensure_ascii=False), encoding="utf-8")
    print("\nВыбрано по периоду разработки для отложенной проверки:", chosen)


def holdout() -> None:
    chosen = json.loads((RESULTS / "chosen.json").read_text(encoding="utf-8"))
    print("Модели, выбранные заранее:", chosen)
    run(HOLDOUT, configs=chosen, save_as="holdout")
