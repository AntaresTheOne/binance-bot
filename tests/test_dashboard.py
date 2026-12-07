"""Тесты панели. Сеть не используется: цены подменены, базы создаются во временной папке."""

import json
import sqlite3
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dashboard.data import MarketCache, Paths, bot_status, build_state, fmt_percent, fmt_price, pair_signal  # noqa: E402
from news_guard.store import Store  # noqa: E402

NOW = datetime(2026, 11, 19, 12, 0, tzinfo=timezone.utc)


def no_network(pair):
    raise OSError("в тестах сеть не используется")


def candles(closes: list[float], end: datetime = NOW) -> pd.DataFrame:
    """Дневные свечи, последняя из которых ещё не закрыта."""
    start = end.replace(hour=0, minute=0) - timedelta(days=len(closes) - 1)
    dates = [start + timedelta(days=i) for i in range(len(closes))]
    return pd.DataFrame({"date": dates, "close": closes, "close_time": [d + timedelta(days=1) for d in dates]})


class SignalTest(unittest.TestCase):
    def test_rising_market_is_uptrend(self):
        signal = pair_signal("BTC/USDT", candles([100 + i for i in range(260)]), NOW)
        self.assertTrue(signal["uptrend"])
        self.assertEqual(signal["votes"], 3)
        self.assertLess(signal["distance_pct"], 0)  # уровень смены сигнала ниже цены

    def test_falling_market_is_downtrend(self):
        signal = pair_signal("BTC/USDT", candles([400 - i for i in range(260)]), NOW)
        self.assertFalse(signal["uptrend"])
        self.assertEqual(signal["votes"], 0)
        self.assertGreater(signal["distance_pct"], 0)

    def test_flip_level_is_the_middle_average(self):
        signal = pair_signal("BTC/USDT", candles([400 - i for i in range(260)]), NOW)
        self.assertEqual(signal["flip_level"], sorted(signal["smas"].values())[1])

    def test_unfinished_day_is_not_used_for_the_signal(self):
        closes = [100.0] * 259 + [10_000.0]  # всплеск в ещё не закрытом дне
        signal = pair_signal("BTC/USDT", candles(closes), NOW)
        self.assertEqual(signal["price"], 10_000.0)
        self.assertEqual(signal["last_close"], 100.0)
        self.assertFalse(signal["uptrend"])
        self.assertEqual(len(signal["series"]["dates"]), len(signal["series"]["sma200"]))

    def test_buy_level_drifts_down_when_price_stands_still(self):
        from dashboard.data import flat_projection

        closes = pd.Series([400.0 - i for i in range(260)])        # падение с 400 до 141
        flat = flat_projection(closes, 141.0)
        self.assertLess(flat["levels"]["90"], flat["levels"]["30"])  # уровень покупки снижается сам,
        self.assertIsNone(flat["days_to_flip"])                      # но к застывшей цене лишь подходит
        self.assertEqual(flat_projection(closes, 175.0)["days_to_flip"], 32)  # чуть выше — сигнал через месяц
        self.assertEqual(flat_projection(closes[:100], 141.0), {"levels": {}, "days_to_flip": None})

    def test_downtrend_explains_what_the_robot_waits_for(self):
        from dashboard.data import headline

        signal = pair_signal("BTC/USDT", candles([400 - i for i in range(260)]), NOW)
        self.assertEqual(signal["flip_window"], 100)  # средняя из трёх при ровном падении — за 100 дней
        self.assertGreater(signal["distance_now_pct"], 0)
        text = " ".join(headline([signal], {"open": [], "closed": []}, {"vetoes": []}, {"running": True})["notes"])
        self.assertIn("средней цены за 100 дней", text)
        self.assertIn("выше цены", text)
        self.assertIn("через месяц он будет", text)

    def test_number_formatting_is_russian(self):
        self.assertEqual(fmt_price(77791.09), "77 791")
        self.assertEqual(fmt_price(0.5234), "0,52")
        self.assertEqual(fmt_percent(19.84), "+19,8%")
        self.assertEqual(fmt_percent(-3.21), "−3,2%")


class StateTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.paths = Paths(
            config=root / "config.json", trades_db=root / "trades.sqlite", bot_log=root / "bot.log",
            news_db=root / "news.sqlite", news_state=root / "news_state.json", candles=root,
            forecast_model=root / "weekly_range_model.json",
        )
        self.paths.config.write_text(json.dumps({
            "strategy": "VoteTrend", "dry_run": True, "dry_run_wallet": 1000, "stake_currency": "USDT",
            "exchange": {"pair_whitelist": ["BTC/USDT"]},
        }), encoding="utf-8")
        self.fetch = lambda pair: candles([100 + i for i in range(260)])

    def state(self):
        return build_state(self.paths, MarketCache(), NOW, self.fetch, no_network, no_network)

    def test_works_with_nothing_but_config(self):
        state = self.state()
        self.assertEqual(state["wallet"]["balance"], 1000)
        self.assertFalse(state["bot"]["running"])
        self.assertEqual(state["headline"]["title"], "Робот остановлен")
        self.assertEqual(state["trades"], {"open": [], "closed": []})
        json.dumps(state)  # всё состояние должно сериализоваться

    def test_survives_market_outage(self):
        def broken(pair):
            raise OSError("нет сети")
        state = build_state(self.paths, MarketCache(), NOW, broken, no_network, no_network)
        self.assertEqual(state["pairs"], [])
        self.assertEqual(state["market_source"], "нет данных о ценах")

    def test_trades_and_balance(self):
        db = sqlite3.connect(self.paths.trades_db)
        db.execute("CREATE TABLE trades (id INTEGER, pair TEXT, is_open INTEGER, amount REAL, stake_amount REAL, "
                   "open_rate REAL, close_rate REAL, open_date TEXT, close_date TEXT, close_profit REAL, "
                   "close_profit_abs REAL, exit_reason TEXT, stop_loss REAL)")
        db.execute("INSERT INTO trades VALUES (1,'BTC/USDT',0,1,300,300,330,'2026-10-01 00:00:00','2026-10-20 00:00:00',0.1,30,'trend_lost',225)")
        db.execute("INSERT INTO trades VALUES (2,'BTC/USDT',1,2,700,350,NULL,'2026-11-10 00:00:00',NULL,NULL,NULL,NULL,262)")
        db.commit()
        db.close()
        state = self.state()
        price = state["pairs"][0]["price"]
        self.assertEqual(state["stats"], {"open": 1, "closed": 1, "wins": 1, "losses": 0})
        self.assertAlmostEqual(state["wallet"]["balance"], 1000 + 30 + (price - 350) * 2)
        self.assertEqual(state["trades"]["closed"][0]["open_date"], "2026-10-01T00:00:00+00:00")

    def test_bot_heartbeat_is_read_from_the_log(self):
        beat = (NOW - timedelta(seconds=40)).astimezone().strftime("%Y-%m-%d %H:%M:%S")
        self.paths.bot_log.write_text(
            f"{beat},123 - freqtrade.worker - INFO - Bot heartbeat. PID=1, version='2026.10', state='RUNNING'\n",
            encoding="utf-8")
        status = bot_status(self.paths.bot_log, NOW)
        self.assertTrue(status["running"])
        self.assertEqual(status["age_seconds"], 40)
        self.assertFalse(bot_status(self.paths.bot_log, NOW + timedelta(minutes=10))["running"])

    def test_vetoes_are_merged_per_scope_and_shape_the_headline(self):
        store = Store(self.paths.news_db)
        self.addCleanup(store.close)
        for key in ("a", "b"):
            store.add_items([{"id": key, "source": "S", "title": f"Fed shock {key}", "summary": "",
                              "url": "javascript:alert(1)", "published_at": NOW}], NOW)
            store.save_score(key, {"relevant": True, "direction": "bearish", "severity": "high", "confidence": "high",
                                   "assets": ["MARKET"], "horizon_hours": 24, "reason": "ставка"}, "opus", NOW)
            store.add_veto(key, "global", NOW + timedelta(hours=24 if key == "a" else 12), "ставка", NOW)
        beat = NOW.astimezone().strftime("%Y-%m-%d %H:%M:%S")
        self.paths.bot_log.write_text(f"{beat},1 - x - INFO - Bot heartbeat. PID=1, state='RUNNING'\n", encoding="utf-8")

        state = self.state()
        self.assertEqual(len(state["news"]["vetoes"]), 1)
        self.assertEqual(state["news"]["vetoes"][0]["more"], 1)
        self.assertIn("запрещён новостным вето", state["headline"]["notes"][0])
        # Ссылки с посторонними схемами в панель не попадают.
        self.assertTrue(all(item["url"] == "" for item in state["news"]["items"]))
        self.assertTrue(all(item["veto"] for item in state["news"]["items"]))


def hourly_prices(days: int, hourly_vol: float, end: datetime = NOW, seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    start = end.replace(hour=0, minute=0) - timedelta(days=days)
    dates = pd.date_range(start, end, freq="1h", tz="UTC", inclusive="left")
    close = 50_000 * np.exp(np.cumsum(rng.normal(0, hourly_vol, len(dates))))
    return pd.DataFrame({"date": dates, "close": close})


MODEL = {
    # «Идеальная» модель: прогноз волатильности = её значение за последний месяц.
    "coef": [0.0, 0.0, 1.0, 0.0], "intercept": 0.0,
    "multipliers": {"68": 1.0, "90": 1.8},
    "regime": {"BTC": {"p20": 0.30, "p50": 0.45, "p80": 0.60}},
}


class WeeklyRangeTest(unittest.TestCase):
    def test_range_matches_realized_volatility(self):
        from forecast.live import har_inputs, weekly_range

        hourly = hourly_prices(40, 0.01)  # 1% в час -> около 94% годовых
        inputs = har_inputs(hourly, pd.Timestamp(NOW).floor("D"))
        self.assertEqual(str(inputs["as_of"].date()), "2026-11-18")  # текущий незакрытый день не учитывается
        result = weekly_range(MODEL, "BTC", inputs, anchor=100.0)
        self.assertAlmostEqual(result["vol_year"], 0.01 * np.sqrt(24 * 365), delta=0.1)
        lo68, hi68 = result["bands"]["68"]
        lo90, hi90 = result["bands"]["90"]
        self.assertTrue(lo90 < lo68 < 100.0 < hi68 < hi90)
        self.assertAlmostEqual(np.log(hi68 / 100.0), result["vol_week"], places=6)  # множитель 1,0
        self.assertAlmostEqual(np.log(100.0 / lo68), np.log(hi68 / 100.0), places=9)  # симметрично в логарифмах
        self.assertEqual(result["regime"], "высокая")
        self.assertEqual(result["until"], "2026-11-25")

    def test_level_probabilities(self):
        from forecast.live import prob_above

        normal_q = [0.5, 0.68, 0.9, 0.99]
        normal_z = [0.674, 0.994, 1.645, 2.576]  # |z| нормального распределения
        result = {"vol_year": 0.5, "dist": {"7": {"q": normal_q, "z": normal_z}}}
        sigma = 0.5 * np.sqrt(7 / 365)
        p = lambda level: prob_above(result, 7, 100.0, level)
        self.assertAlmostEqual(p(100.0), 0.5)                                   # текущая цена — 50/50
        self.assertAlmostEqual(p(100 * np.exp(1.645 * sigma)), 0.05, places=3)  # верх 90%-го диапазона
        self.assertAlmostEqual(p(100 * np.exp(-1.645 * sigma)), 0.95, places=3) # низ — симметрично
        self.assertAlmostEqual(p(110.0) + (1 - p(100 / 1.1)), 2 * p(110.0))     # симметрия в логарифмах
        self.assertGreater(p(105.0), p(110.0))                                  # дальше уровень — меньше шанс
        self.assertAlmostEqual(p(1000.0), 0.005)                                # за краем таблицы — её последний хвост
        self.assertIsNone(prob_above(result, 1, 100.0, 110.0))                  # нет распределения для срока

    def test_too_little_history_gives_no_forecast(self):
        from forecast.live import har_inputs

        self.assertIsNone(har_inputs(hourly_prices(10, 0.01), pd.Timestamp(NOW).floor("D")))


class CandlesTest(unittest.TestCase):
    def test_all_timeframes_end_at_the_latest_known_price(self):
        from dashboard.data import daily_candles, hourly_candles

        daily = candles([100 + i for i in range(260)])
        out = daily_candles(daily, NOW)
        self.assertEqual(len(out["1d"]["t"]), 259)                  # все 259 закрытых дней (лимит — 365)
        self.assertEqual(out["1d"]["c"][-1], 358.0)                 # последний закрытый день
        self.assertEqual(out["1w"]["c"][-1], out["1d"]["c"][-1])    # неделя заканчивается тем же днём
        self.assertTrue(out["1w"]["partial"])                       # 19.11.2026 — четверг, неделя не закончилась
        self.assertEqual(out["1w"]["end"], out["1d"]["end"])
        self.assertEqual(out["1w"]["t"][-1], "2026-11-16T00:00:00+00:00")  # недели начинаются с понедельника

        hourly = hourly_prices(40, 0.002)
        out = hourly_candles(hourly, NOW)
        self.assertEqual(len(out["1h"]["t"]), 168)
        self.assertEqual(out["4h"]["c"][-1], out["1h"]["c"][-1])
        self.assertEqual(out["1h"]["end"], "2026-11-19T12:00:00+00:00")
        # Последняя 4-часовая свеча (08:00–12:00) полная и собрана из последних четырёх часовых.
        self.assertFalse(out["4h"]["partial"])
        self.assertEqual(out["4h"]["t"][-1], "2026-11-19T08:00:00+00:00")
        self.assertEqual(out["4h"]["o"][-1], out["1h"]["o"][-4])
        self.assertEqual(out["4h"]["h"][-1], max(out["1h"]["h"][-4:]))
        self.assertEqual(out["4h"]["l"][-1], min(out["1h"]["l"][-4:]))


class DashboardForecastTest(StateTest):
    def test_forecast_in_state(self):
        self.paths.forecast_model.write_text(json.dumps(MODEL), encoding="utf-8")
        state = build_state(self.paths, MarketCache(), NOW, self.fetch, lambda pair: hourly_prices(40, 0.002), no_network)
        self.assertEqual(state["forecast_status"], "ok")
        forecast = state["pairs"][0]["forecast"]
        self.assertEqual(forecast["regime"], "спокойная")
        self.assertEqual(forecast["anchor"], state["pairs"][0]["last_close"])
        self.assertIn(forecast["flip_position"], ("выше", "ниже", "внутри"))
        json.dumps(state)

    def test_missing_model_is_explained(self):
        state = build_state(self.paths, MarketCache(), NOW, self.fetch, lambda pair: hourly_prices(40, 0.002), no_network)
        self.assertIsNone(state["pairs"][0]["forecast"])
        self.assertIn("python -m forecast fit", state["forecast_status"])

    def test_hourly_outage_is_explained(self):
        self.paths.forecast_model.write_text(json.dumps(MODEL), encoding="utf-8")

        def broken(pair):
            raise OSError("нет сети")

        state = build_state(self.paths, MarketCache(), NOW, self.fetch, broken, no_network)
        self.assertIsNone(state["pairs"][0]["forecast"])
        self.assertEqual(state["forecast_status"], "Нет свежих часовых цен для прогноза")


class HorizonTest(unittest.TestCase):
    def test_long_horizons_revert_to_usual_volatility(self):
        from forecast.live import effective_sigma

        week = effective_sigma(0.9, 0.4, 7)
        self.assertAlmostEqual(week, 0.9 * np.sqrt(7 / 365))           # до месяца — текущая волатильность
        year = effective_sigma(0.9, 0.4, 365)
        self.assertLess(year, 0.9 * np.sqrt(1.0))                       # за год — ближе к обычной
        self.assertGreater(year, 0.4 * np.sqrt(1.0))
        self.assertAlmostEqual(effective_sigma(0.5, None, 365), 0.5)    # нет обычной — берётся текущая

    def test_long_run_volatility(self):
        from forecast.live import long_run_vol

        rng = np.random.default_rng(1)
        close = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.02, 500))))
        self.assertAlmostEqual(long_run_vol(close), 0.02 * np.sqrt(365), delta=0.05)
        self.assertIsNone(long_run_vol(close.head(40)))                 # мало истории


class MarketClassifyTest(unittest.TestCase):
    def info(self, base, groups):
        return {"baseAsset": base, "permissionSets": [["SPOT", *groups]]}

    def test_kinds(self):
        from forecast.market import classify, display_name

        coin_groups = ["TRD_GRP_015", "TRD_GRP_016"]
        ticker = {"lastPrice": "130", "highPrice": "135", "lowPrice": "128"}
        self.assertEqual(classify(self.info("NVDAB", ["TRD_GRP_017"]), ticker), "stock")
        self.assertEqual(classify(self.info("BNB", coin_groups), ticker), "crypto")     # монета с «B» на конце
        self.assertEqual(classify(self.info("ARB", coin_groups), ticker), "crypto")
        self.assertEqual(classify(self.info("PAXG", coin_groups), ticker), "stock")     # золото — к акциям и фондам
        self.assertIsNone(classify(self.info("EUR", coin_groups), ticker))              # фиатная валюта
        self.assertIsNone(classify(self.info("BTCUP", coin_groups), ticker))            # токен с плечом
        stable = {"lastPrice": "1.0001", "highPrice": "1.0004", "lowPrice": "0.9998"}
        self.assertIsNone(classify(self.info("FDUSD", coin_groups), stable))             # стейблкоин
        self.assertEqual(display_name("NVDAB", "stock"), "NVDA")
        self.assertEqual(display_name("PAXG", "stock"), "PAXG")


LISTING = [
    {"symbol": "BTCUSDT", "base": "BTC", "name": "BTC", "kind": "crypto", "price": 358.0, "change_pct": 1.0, "volume_usd": 1e9},
    {"symbol": "NVDABUSDT", "base": "NVDAB", "name": "NVDA", "kind": "stock", "price": 358.0, "change_pct": -1.0, "volume_usd": 1e7},
]


class MarketAssetTest(StateTest):
    def asset(self, symbol, cache=None):
        from dashboard.data import market_asset

        self.paths.forecast_model.write_text(json.dumps({**MODEL, "kind_scale": {"crypto": 1.04, "stock": 1.13}}), encoding="utf-8")
        return market_asset(symbol, cache or MarketCache(), self.paths, NOW, self.fetch,
                            lambda pair: hourly_prices(40, 0.002), no_network, lambda: LISTING)

    def test_any_listed_pair(self):
        stock = self.asset("nvdabusdt")
        self.assertEqual((stock["name"], stock["kind"], stock["robot"]), ("NVDA", "stock", False))
        self.assertEqual(stock["forecast"]["width_scale"], 1.13)   # поправка для токенов акций
        self.assertEqual(set(stock["candles"]), {"1d", "1w", "1h", "4h"})  # месячных нет — сеть недоступна
        btc = self.asset("BTCUSDT")
        self.assertEqual(btc["forecast"]["width_scale"], 1.0)      # BTC откалиброван на своей истории
        json.dumps(stock)

    def test_unknown_or_malformed_symbols_are_rejected(self):
        for symbol in ("SOLUSDT", "../../etc/passwd", "BTC", "BTCUSDT; DROP"):
            self.assertIsNone(self.asset(symbol))

    def test_cached_between_calls(self):
        cache = MarketCache()
        first = self.asset("BTCUSDT", cache)
        self.assertIs(self.asset("BTCUSDT", cache), first)


def kline_frame(count: int, step: timedelta, end: datetime) -> pd.DataFrame:
    dates = [end - step * (count - 1 - i) for i in range(count)]  # последняя свеча открыта в `end`
    close = [100.0 + i for i in range(count)]
    return pd.DataFrame({"date": pd.to_datetime(dates, utc=True), "open": close, "high": [c + 1 for c in close],
                         "low": [c - 1 for c in close], "close": close, "volume": [5e6] * count,
                         "close_time": pd.to_datetime([d + step for d in dates], utc=True)})


class FullChartTest(unittest.TestCase):
    def test_long_history_with_volume(self):
        from dashboard.data import market_candles

        asked = []

        def history(symbol, interval, count):
            asked.append((symbol, interval, count))
            return kline_frame(min(count, 3400), timedelta(days=1), datetime.now(timezone.utc) - timedelta(hours=2))

        cache = MarketCache()
        payload = market_candles("btcusdt", "1d", 99999, cache, lambda: LISTING, history)
        self.assertEqual(asked, [("BTCUSDT", "1d", 4000)])           # запрос ограничен сверху
        self.assertEqual(len(payload["c"]), 3400)
        self.assertEqual(payload["v"][0], 5e6)                        # объёмы идут вместе со свечами
        self.assertTrue(payload["partial"])                           # текущий день ещё идёт
        self.assertIs(market_candles("BTCUSDT", "1d", 99999, cache, lambda: LISTING, history), payload)
        json.dumps(payload)

    def test_past_window_for_zoomed_in_candles(self):
        from dashboard.data import market_candles

        asked = []

        def history(symbol, interval, count, end_ms=None):
            asked.append((interval, count, end_ms))
            end = datetime.fromtimestamp(end_ms / 1000, timezone.utc) if end_ms else datetime.now(timezone.utc)
            return kline_frame(count, timedelta(hours=1), end - timedelta(hours=1))

        cache = MarketCache()
        end_ms = int(datetime(2021, 5, 1, tzinfo=timezone.utc).timestamp() * 1000)
        payload = market_candles("BTCUSDT", "1h", 300, cache, lambda: LISTING, history, end_ms=end_ms)
        self.assertEqual(asked, [("1h", 300, end_ms)])                # окно в прошлом, а не последние свечи
        self.assertFalse(payload["live"])
        self.assertTrue(payload["t"][-1].startswith("2021-04-30"))
        market_candles("BTCUSDT", "1h", 300, cache, lambda: LISTING, history, end_ms=end_ms)
        self.assertEqual(len(asked), 1)                               # прошлое кэшируется
        market_candles("BTCUSDT", "1h", 300, cache, lambda: LISTING, history, end_ms=10 ** 15)
        self.assertEqual(asked[-1], ("1h", 300, None))               # время из будущего — просто последние свечи

    def test_bad_requests_are_rejected(self):
        from dashboard.data import market_candles

        def history(*args):
            raise AssertionError("сеть не должна вызываться")

        for symbol, interval in (("SOLUSDT", "1d"), ("BTCUSDT", "2d"), ("../x", "1h"), ("BTCUSDT", "1s")):
            self.assertIsNone(market_candles(symbol, interval, 100, MarketCache(), lambda: LISTING, history))

    def test_live_prices_only_for_listed_pairs(self):
        from dashboard.data import market_prices

        seen = []

        def tickers(symbols):
            seen.append(symbols)
            return [{"symbol": s, "lastPrice": "358.5", "priceChangePercent": "-1.25"} for s in symbols]

        prices = market_prices(["btcusdt", "SOLUSDT", "../x", "NVDABUSDT"], MarketCache(), lambda: LISTING, tickers)
        self.assertEqual(seen, [["BTCUSDT", "NVDABUSDT"]])
        self.assertEqual(prices["BTCUSDT"], {"price": 358.5, "change_pct": -1.25})
        self.assertEqual(market_prices(["SOLUSDT"], MarketCache(), lambda: LISTING, tickers), {})


def futures_frame(closes, oi, buy_share=0.5, start=datetime(2026, 11, 1, tzinfo=timezone.utc)):
    dates = pd.date_range(start, periods=len(closes), freq="5min")
    closes = np.asarray(closes, float)
    return pd.DataFrame({"date": dates, "high": closes * 1.001, "low": closes * 0.999, "close": closes,
                         "volume": 100.0, "taker_buy_volume": 100.0 * buy_share, "oi": np.asarray(oi, float)})


class LiquidationTest(unittest.TestCase):
    def run_model(self, frame, extra=None):
        from forecast.liquidations import simulate

        return simulate(frame, frame["date"].iloc[0], pd.Timedelta(hours=1), bins=200, extra=extra)

    def test_new_positions_create_levels_on_both_sides(self):
        frame = futures_frame([100.0] * 24, [1000.0] * 12 + [1100.0] * 12, buy_share=0.75)
        r = self.run_model(frame)
        longs, shorts, centers = r["now_longs"], r["now_shorts"], r["centers"]
        self.assertAlmostEqual(longs.sum() + shorts.sum(), 100 * 100.0, delta=1)   # 100 монет по 100 $
        self.assertAlmostEqual(longs.sum() / (longs.sum() + shorts.sum()), 0.75, places=2)
        self.assertTrue((centers[longs > 0] < 100).all())   # длинные ликвидируются ниже цены
        self.assertTrue((centers[shorts > 0] > 100).all())  # короткие — выше
        self.assertAlmostEqual(float(centers[longs > 0].min()), 100 * (1 - 1 / 10 + 0.004), delta=0.6)  # самое далёкое — плечо 10x

    def test_price_reaching_a_level_liquidates_it(self):
        closes = [100.0] * 12 + [85.0] * 12   # падение на 15% проходит все уровни длинных
        frame = futures_frame(closes, [1000.0] * 6 + [1100.0] * 18, buy_share=1.0)
        r = self.run_model(frame)
        self.assertEqual(r["now_longs"].sum(), 0)
        self.assertGreater(r["longs"][0].sum(), 0)          # в первый час уровни были

    def test_closed_positions_shrink_levels(self):
        frame = futures_frame([100.0] * 24, [1000.0] * 6 + [1100.0] * 6 + [1050.0] * 12)
        r = self.run_model(frame)
        self.assertAlmostEqual(r["now_longs"].sum() + r["now_shorts"].sum(), 100 * 100.0 * 1050 / 1100, delta=1)

    def test_after_the_archive_levels_are_only_removed(self):
        frame = futures_frame([100.0] * 24, [1000.0] * 12 + [1100.0] * 12, buy_share=0.5)
        extra = futures_frame([100.0, 92.0, 99.0], [0, 0, 0], start=frame["date"].iloc[-1] + pd.Timedelta(minutes=5))
        r = self.run_model(frame, extra)
        centers = r["centers"]
        self.assertEqual(r["now_longs"][centers >= 92.0 * 0.999].sum(), 0)  # 25x, 50x, 100x закрыты
        self.assertGreater(r["now_longs"].sum(), 0)                          # 10x (≈90,4) остался
        self.assertEqual(len(r["times"]), len(r["longs"]))

    def test_dashboard_wrapper(self):
        from dashboard.data import market_liquidations
        from forecast.liquidations import NoFutures

        frame = futures_frame([100.0 + (i % 7) for i in range(400)], np.linspace(1000, 1400, 400))

        def archive(symbol, days):
            if symbol == "NVDABUSDT":
                raise NoFutures(symbol)
            return frame

        def spot(*args):
            raise OSError("нет сети")

        cache = MarketCache()
        payload = market_liquidations("btcusdt", 7, cache, lambda: LISTING, archive, spot)
        self.assertEqual(payload["symbol"], "BTCUSDT")
        self.assertEqual(len(payload["edges"]), payload["bins"] + 1)
        import base64
        self.assertEqual(len(base64.b64decode(payload["longs"])), payload["columns"] * payload["bins"])
        json.dumps(payload)
        self.assertIn("error", market_liquidations("NVDABUSDT", 7, cache, lambda: LISTING, archive, spot))
        self.assertIsNone(market_liquidations("BTCUSDT", 5, cache, lambda: LISTING, archive, spot))
        self.assertIsNone(market_liquidations("SOLUSDT", 7, cache, lambda: LISTING, archive, spot))


if __name__ == "__main__":
    unittest.main()
