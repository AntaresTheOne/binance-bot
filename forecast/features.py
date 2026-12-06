"""Таблица признаков по дням для BTC и ETH — без заглядывания вперёд.

Строка с датой t описывает день t (с 00:00 до 24:00 UTC). Прогноз делается на закрытие дня t
на будущее (t+1, t+7). Правила, чтобы не подглядеть в будущее:
- биржевые данные (свечи, фьючерсы, ставки финансирования, открытый интерес, опционы) берутся
  только за день t включительно — к закрытию дня они известны;
- внебиржевые данные (ончейн, настроения, новости, внимание, макро) сдвигаются ещё на день назад,
  потому что их публикуют с задержкой: в строке t стоят значения за день t-1.
"""

import numpy as np
import pandas as pd

from .sources import ASSETS, RAW

OTHER = {"BTC": "ETH", "ETH": "BTC"}
WIKI = {"BTC": "wiki_bitcoin", "ETH": "wiki_ethereum"}
NEWS = {"BTC": "news_bitcoin", "ETH": "news_ethereum"}
GROUPS = {
    "px": "цена и тренд", "vol": "объёмы и сделки", "fut": "фьючерсы: финансирование, интерес, лонги/шорты",
    "iv": "подразумеваемая волатильность опционов", "oc": "ончейн и капитализация", "sent": "индекс страха и жадности",
    "mkt": "рынок в целом: стейблкоины, другая монета", "att": "внимание: Википедия",
    "news": "новости мира (GDELT)", "mac": "макро: акции, доллар, золото, ставки",
}
CORE_GROUPS = ("px", "vol", "oc", "sent", "mkt", "att", "news", "mac")  # есть с 2018 года
FULL_GROUPS = CORE_GROUPS + ("fut", "iv")                                # фьючерсы и опционы — позже
DATASET = RAW.parent / "dataset.feather"


def read_raw(name: str) -> pd.DataFrame | None:
    path = RAW / f"{name}.feather"
    if not path.exists():
        return None
    frame = pd.read_feather(path)
    frame["date"] = pd.to_datetime(frame["date"], utc=True)
    return frame


def read_daily(name: str, calendar: pd.DatetimeIndex) -> pd.DataFrame:
    frame = read_raw(name)
    if frame is None:
        return pd.DataFrame(index=calendar)
    frame["date"] = frame["date"].dt.floor("D")
    return frame.groupby("date").last().reindex(calendar)


def dev_z(series: pd.Series, window: int = 30) -> pd.Series:
    """Отклонение от собственного среднего за окно (для рядов в логарифмах)."""
    return series - series.rolling(window, min_periods=window // 2).mean()


def trading_day_series(name: str, calendar: pd.DatetimeIndex) -> pd.DataFrame:
    """Биржевые индексы США: доходности считаются по торговым дням, выходные заполняются пятницей."""
    frame = read_raw(name)
    if frame is None:
        return pd.DataFrame(index=calendar)
    series = frame.assign(date=frame["date"].dt.floor("D")).groupby("date")["close"].last()
    out = pd.DataFrame({"level": series, "ret1": np.log(series).diff(), "ret5": np.log(series).diff(5),
                        "chg5": series.diff(5)})
    return out.reindex(calendar, method="ffill", limit=4)


def asset_frame(asset: str, calendar: pd.DatetimeIndex) -> pd.DataFrame:
    f = pd.DataFrame(index=calendar)
    spot = read_daily(f"spot_1d_{asset}", calendar)
    close = spot["close"]
    lc = np.log(close)

    # ---- цена и тренд ----
    for n in (1, 3, 7, 14, 30, 90, 180):
        f[f"px_ret_{n}"] = lc.diff(n)
    smas = {n: close.rolling(n).mean() for n in (50, 100, 200)}
    for n, sma in smas.items():
        f[f"px_sma{n}"] = lc - np.log(sma)
    f["px_votes"] = sum((close > sma).astype(float) for sma in smas.values()).where(smas[200].notna())
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    f["px_rsi14"] = 100 - 100 / (1 + gain / loss)
    f["px_dd90"] = close / close.rolling(90).max() - 1
    f["px_dd365"] = close / close.rolling(365, min_periods=200).max() - 1
    f["px_range"] = np.log(spot["high"] / spot["low"])
    f["px_clv"] = (spot["close"] - spot["low"]) / (spot["high"] - spot["low"])

    hourly = read_raw(f"spot_1h_{asset}").sort_values("date")
    hourly["r"] = np.log(hourly["close"]).diff()
    day = hourly["date"].dt.floor("D")
    daily_var = (hourly["r"] ** 2).groupby(day).sum()
    hours = hourly["r"].groupby(day).count()
    daily_var = daily_var.where(hours >= 20).reindex(calendar)
    f["px_lrv1"] = 0.5 * np.log(daily_var * 365)
    f["px_lrv7"] = 0.5 * np.log(daily_var.rolling(7, min_periods=5).mean() * 365)
    f["px_lrv30"] = 0.5 * np.log(daily_var.rolling(30, min_periods=20).mean() * 365)
    f["px_rv_ratio"] = f["px_lrv7"] - f["px_lrv30"]

    # ---- объёмы и сделки ----
    qv = spot["quote_volume"]
    f["vol_qv_z30"] = dev_z(np.log(qv))
    f["vol_trades_z30"] = dev_z(np.log(spot["trades"]))
    f["vol_taker_buy"] = spot["taker_buy_quote"] / qv
    f["vol_taker_buy_7"] = f["vol_taker_buy"].rolling(7).mean()
    f["vol_trade_size_z90"] = dev_z(np.log(qv / spot["trades"]), 90)

    # ---- фьючерсы ----
    fut = read_daily(f"fut_1d_{asset}", calendar)
    if "quote_volume" in fut:
        f["fut_taker_buy"] = fut["taker_buy_quote"] / fut["quote_volume"]
        f["fut_taker_buy_7"] = f["fut_taker_buy"].rolling(7).mean()
        f["fut_spot_volume"] = np.log(fut["quote_volume"] / qv)
    premium = read_daily(f"premium_1d_{asset}", calendar)
    if "close" in premium:
        f["fut_basis"] = premium["close"]
        f["fut_basis_7"] = premium["close"].rolling(7).mean()
    funding = read_raw(f"funding_{asset}")
    if funding is not None:
        per_day = funding.groupby(funding["date"].dt.floor("D"))["rate"].sum().reindex(calendar)
        f["fut_funding"] = per_day
        f["fut_funding_7"] = per_day.rolling(7, min_periods=5).mean()
        f["fut_funding_30"] = per_day.rolling(30, min_periods=20).mean()
    metrics = read_daily(f"metrics_{asset}", calendar)
    if "oi_usd" in metrics:
        metrics = metrics.where(metrics["snapshots"] >= 200)  # неполные дни не используем
        loi = np.log(metrics["oi_usd"])
        f["fut_oi_chg1"] = loi.diff()
        f["fut_oi_chg7"] = loi.diff(7)
        f["fut_oi_chg30"] = loi.diff(30)
        f["fut_ls_top_pos"] = metrics["ls_top_positions"]
        f["fut_ls_top_acc"] = metrics["ls_top_accounts"]
        f["fut_ls_all"] = metrics["ls_all_accounts"]
        f["fut_ls_all_chg7"] = metrics["ls_all_accounts"].diff(7)
        f["fut_taker_ls"] = metrics["taker_ls"]
        f["fut_taker_ls_7"] = metrics["taker_ls"].rolling(7, min_periods=5).mean()

    # ---- опционы ----
    implied = read_daily(f"dvol_{asset}", calendar)
    if "dvol" in implied:
        iv = implied["dvol"] / 100
        f["iv_dvol"] = iv
        f["iv_vrp"] = iv - np.exp(f["px_lrv30"])
        f["iv_chg7"] = np.log(iv).diff(7)

    # ---- другая монета (биржевые данные, без сдвига) ----
    other = read_daily(f"spot_1d_{OTHER[asset]}", calendar)["close"]
    f["mkt_other_ret1"] = np.log(other).diff()
    f["mkt_other_ret7"] = np.log(other).diff(7)
    btc = close if asset == "BTC" else other
    eth = other if asset == "BTC" else close
    f["mkt_ethbtc_ret7"] = np.log(eth / btc).diff(7)

    # ---- внебиржевые данные: сдвиг на день ----
    lag = pd.DataFrame(index=calendar)
    chain = read_daily(f"onchain_{asset}", calendar)
    mcap = chain.get("CapMrktCurUSD")
    if mcap is not None:
        mvrv = chain["CapMVRVCur"]
        lag["oc_mvrv"] = mvrv
        lag["oc_mvrv_z365"] = (mvrv - mvrv.rolling(365, min_periods=180).mean()) / mvrv.rolling(365, min_periods=180).std()
        lag["oc_adr_z30"] = dev_z(np.log(chain["AdrActCnt"]))
        lag["oc_tx_z30"] = dev_z(np.log(chain["TxCnt"]))
        if "FeeTotNtv" in chain:
            lag["oc_fees_z30"] = dev_z(np.log(chain["FeeTotNtv"]))
        if "FlowInExUSD" in chain and "FlowOutExUSD" in chain:
            lag["oc_netflow_7"] = (chain["FlowInExUSD"] - chain["FlowOutExUSD"]).rolling(7).sum() / mcap
        if "SplyExNtv" in chain:
            lag["oc_exsupply_chg30"] = np.log(chain["SplyExNtv"]).diff(30)
        if "HashRate" in chain and chain["HashRate"].notna().sum() > 365:
            lag["oc_hash_chg30"] = np.log(chain["HashRate"]).diff(30)
        lag["oc_mcap"] = mcap  # нужен ниже для открытого интереса; из признаков исключается

    fng = read_daily("fear_greed", calendar).get("fng")
    if fng is not None:
        lag["sent_fng"] = fng / 100
        lag["sent_fng_chg7"] = fng.diff(7) / 100

    stable = read_daily("stablecoins", calendar).get("stable_usd")
    if stable is not None:
        lag["mkt_stable_chg7"] = np.log(stable).diff(7)
        lag["mkt_stable_chg30"] = np.log(stable).diff(30)

    wiki = read_daily(WIKI[asset], calendar).get("views")
    if wiki is not None:
        lag["att_wiki_z30"] = dev_z(np.log(wiki + 1))
    wiki_all = read_daily("wiki_cryptocurrency", calendar).get("views")
    if wiki_all is not None:
        lag["att_wiki_crypto_z30"] = dev_z(np.log(wiki_all + 1))

    news = read_daily(NEWS[asset], calendar)
    if "articles" in news:
        lag["news_vol_z30"] = dev_z(np.log(news["articles"] + 1))
        lag["news_share_z30"] = dev_z(np.log((news["articles"] + 1) / news["all_articles"]))
        lag["news_tone"] = news["tone"]
        lag["news_tone_7"] = news["tone"].rolling(7, min_periods=5).mean()
        lag["news_tone_chg"] = lag["news_tone_7"] - news["tone"].rolling(30, min_periods=20).mean()
    crypto = read_daily("news_crypto", calendar)
    risk = read_daily("news_crypto_risk", calendar)
    if "articles" in crypto and "articles" in risk:
        lag["news_crypto_tone_7"] = crypto["tone"].rolling(7, min_periods=5).mean()
        lag["news_risk_share_z30"] = dev_z(np.log((risk["articles"] + 1) / (crypto["articles"] + 1)))

    for name in ("spx", "ndx", "dxy", "gold"):
        macro = trading_day_series(f"macro_{name}", calendar)
        if "ret5" in macro:
            lag[f"mac_{name}_ret5"] = macro["ret5"]
    spx = trading_day_series("macro_spx", calendar)
    if "ret1" in spx:
        lag["mac_spx_ret1"] = spx["ret1"]
    vix = trading_day_series("macro_vix", calendar)
    if "level" in vix:
        lag["mac_vix"] = vix["level"] / 100
        lag["mac_vix_chg5"] = vix["chg5"] / 100
    tnx = trading_day_series("macro_tnx", calendar)
    if "chg5" in tnx:
        lag["mac_tnx_chg5"] = tnx["chg5"]

    lag = lag.shift(1)
    if "oc_mcap" in lag and "fut_oi_chg1" in f:
        f["fut_oi_mcap"] = metrics["oi_usd"] / lag["oc_mcap"]
    f = f.join(lag.drop(columns=["oc_mcap"], errors="ignore"))

    # ---- цели: будущее, в признаки не входят ----
    f["y_ret1"] = lc.shift(-1) - lc
    f["y_ret3"] = lc.shift(-3) - lc
    f["y_ret7"] = lc.shift(-7) - lc
    for h in (1, 3, 7):
        f[f"y_up{h}"] = (f[f"y_ret{h}"] > 0).astype(float).where(f[f"y_ret{h}"].notna())
    future_var = daily_var.rolling(7, min_periods=6).mean().shift(-7)
    f["y_lrv7"] = 0.5 * np.log(future_var * 365)

    f["is_eth"] = 1.0 if asset == "ETH" else 0.0
    f["asset"] = asset
    return f


def build(save: bool = True, end: pd.Timestamp | None = None) -> pd.DataFrame:
    btc = read_raw("spot_1d_BTC")
    last_closed = btc["date"].max() - pd.Timedelta(days=1)  # последняя свеча может быть ещё открыта
    if end is not None:
        last_closed = min(last_closed, end)
    calendar = pd.date_range("2017-08-17", last_closed.tz_convert(None).normalize(), freq="D", tz="UTC")
    frames = [asset_frame(asset, calendar) for asset in ASSETS]
    data = pd.concat(frames).rename_axis("date").reset_index()
    data = data.replace([np.inf, -np.inf], np.nan)
    if save:
        data.to_feather(DATASET)
    return data


def load() -> pd.DataFrame:
    return pd.read_feather(DATASET) if DATASET.exists() else build()


def feature_columns(data: pd.DataFrame, groups=FULL_GROUPS) -> list[str]:
    columns = [c for c in data.columns if c.split("_")[0] in groups]
    return columns + ["is_eth"]
