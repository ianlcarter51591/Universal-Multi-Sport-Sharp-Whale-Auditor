"""Pinnacle price check (sharp_price), PLAY logging / closing value (audit_log) and the PLAYS board view."""
import copy
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import audit_log as al
import sharp_price as sp
from board_scan import scan_board
from test_app_ui import UiCase, game, resp, router

NOW = pd.Timestamp("2026-12-04T18:00:00Z")


def g_with_pin(dk_spread=-3.5, dk_price=-110, pin_spread=-3.5, pin_prices=(-105, -105), ml_dk=(-170, 145), ml_pin=(-160, 150),
               start="2026-12-05T00:30:00Z"):
    def book(key, spread, prices, ml):
        return {"key": key, "title": key.title(), "last_update": "2026-12-04T17:59:00Z", "markets": [
            {"key": "spreads", "outcomes": [{"name": "Boston Celtics", "price": prices[0], "point": spread},
                                            {"name": "New York Knicks", "price": prices[1], "point": -spread}]},
            {"key": "h2h", "outcomes": [{"name": "Boston Celtics", "price": ml[0]}, {"name": "New York Knicks", "price": ml[1]}]}]}
    return {"id": "evt1", "away_team": "Boston Celtics", "home_team": "New York Knicks", "commence_time": start,
            "bookmakers": [book("draftkings", dk_spread, (dk_price, dk_price), ml_dk), book("pinnacle", pin_spread, pin_prices, ml_pin)]}


def dk_outs(g, market):
    return next(m for m in g["bookmakers"][0]["markets"] if m["key"] == market)["outcomes"]


class TestEvaluate(unittest.TestCase):
    def test_same_line_value(self):
        g = g_with_pin()
        e = sp.evaluate(g, "h2h", "New York Knicks", None, 145, "NBA", dk_outs(g, "h2h"))
        q = sp.devig(np.array([160 / 260, 100 / 250]))[1]            # Pinnacle no-vig (Shin) for the Knicks
        self.assertAlmostEqual(e["PIN_FAIR_%"], round(100 * q, 1))
        self.assertAlmostEqual(e["PIN_EV_%"], round(100 * (q * 2.45 - 1), 1))
        self.assertEqual(e["PLAY"], "")                              # 145 vs fair ~151: no value

    def test_play_when_dk_beats_pinnacle(self):
        g = g_with_pin(ml_dk=(-200, 170))
        e = sp.evaluate(g, "h2h", "New York Knicks", None, 170, "NBA", dk_outs(g, "h2h"))
        self.assertEqual(e["PLAY"], "PLAY")
        self.assertGreater(e["GAP_PP"], 0)

    def test_better_number_adds_half_point_value_and_key_numbers(self):
        g = g_with_pin(dk_spread=-3.0, pin_spread=-3.5)
        nba = sp.evaluate(g, "spreads", "Boston Celtics", -3.0, -110, "NBA", dk_outs(g, "spreads"))
        nfl = sp.evaluate(g, "spreads", "Boston Celtics", -3.0, -110, "NFL", dk_outs(g, "spreads"))
        self.assertAlmostEqual(nba["PIN_FAIR_%"], 51.4)              # 50% + 1.4 for one half point
        self.assertAlmostEqual(nfl["PIN_FAIR_%"], 54.0)              # off the 3 in the NFL: 4 points
        self.assertEqual(nba["NUMBER_PTS"], 0.5)
        dog = sp.evaluate(g, "spreads", "New York Knicks", 3.0, -110, "NFL", dk_outs(g, "spreads"))
        self.assertAlmostEqual(dog["PIN_FAIR_%"], 46.0)              # the dog gets the worse number
        self.assertEqual(dog["NUMBER_PTS"], -0.5)

    def test_no_comparison_without_pinnacle_or_table(self):
        g = g_with_pin(dk_spread=-3.0, pin_spread=-3.5)
        self.assertIsNone(sp.evaluate(g, "spreads", "Boston Celtics", -3.0, -110, "NHL", dk_outs(g, "spreads"))["PIN_FAIR_%"])
        g2 = g_with_pin(dk_spread=-6.0)
        self.assertIsNone(sp.evaluate(g2, "spreads", "Boston Celtics", -6.0, -110, "NBA", dk_outs(g2, "spreads"))["PIN_FAIR_%"])
        g3 = {**g, "bookmakers": g["bookmakers"][:1]}
        self.assertEqual(sp.evaluate(g3, "h2h", "Boston Celtics", None, -170, "NBA", dk_outs(g3, "h2h"))["PLAY"], "")

    def test_totals_direction(self):
        self.assertEqual(sp.better_points("totals", "Over", 220.5, 221.5), 1.0)
        self.assertEqual(sp.better_points("totals", "Under", 220.5, 221.5), -1.0)
        self.assertAlmostEqual(sp.half_point_value("NBA", "totals", 221.5, 1.0), 0.024)


class TestScanAndLog(unittest.TestCase):
    def test_scan_marks_play_and_pin_toward(self):
        old = g_with_pin(ml_pin=(-140, 130))
        hist = sp.pin_rows([old], "NBA", (NOW - pd.Timedelta(hours=3)).isoformat())
        g = g_with_pin(ml_dk=(-200, 170), ml_pin=(-160, 150))       # Pinnacle moved toward the Knicks? no: away (130 -> 150)
        _, sides = scan_board([g], "NBA", [], pd.DataFrame(), NOW, pin_history=hist)
        k = sides[(sides["MARKET"] == "h2h") & (sides["SELECTION"] == "New York Knicks")].iloc[0]
        self.assertEqual(k["PLAY"], "PLAY")
        self.assertLess(k["PIN_TOWARD"], 0)
        c = sides[(sides["MARKET"] == "h2h") & (sides["SELECTION"] == "Boston Celtics")].iloc[0]
        self.assertGreater(c["PIN_TOWARD"], 0)
        ranked = sp.rank(sides)
        self.assertEqual(ranked.iloc[0]["SELECTION"], "New York Knicks")

    def test_play_logged_once_with_closing_value(self):
        g = g_with_pin(ml_dk=(-200, 170))
        _, sides = scan_board([g], "NBA", [], pd.DataFrame(), NOW)
        log, n = al.record_plays(al.empty(), sides, "NBA", NOW.isoformat())
        self.assertEqual(n, 1)
        self.assertTrue(log["SIGNAL_ID"].iloc[0].endswith("|PLAY"))
        self.assertEqual(al.record_plays(log, sides, "NBA", NOW.isoformat())[1], 0)
        later = g_with_pin(ml_dk=(-210, 175), ml_pin=(-180, 165))   # Pinnacle drifts away from the Knicks before the start
        log = sp.update_pin_close(log, [later], "NBA", NOW + pd.Timedelta(hours=1))
        q_close = sp.devig(np.array([180 / 280, 100 / 265]))[1]
        self.assertAlmostEqual(log["LAST_PIN_FAIR"].iloc[0], round(100 * q_close, 2))
        log = al.finalize_clv(log, pd.Timestamp("2026-12-05T01:00:00Z"))
        self.assertAlmostEqual(log["CLV_EV"].iloc[0], round(100 * (log["LAST_PIN_FAIR"].iloc[0] / 100 * 2.70 - 1), 2), places=2)
        self.assertEqual(al.source(log).iloc[0], "Pinnacle PLAY")

    def test_play_and_whale_rows_stay_separate_when_merged(self):
        g = g_with_pin(ml_dk=(-200, 170))
        _, sides = scan_board([g], "NBA", [], pd.DataFrame(), NOW)
        log, _ = al.record_plays(al.empty(), sides, "NBA", NOW.isoformat())
        whale = log.assign(SIGNAL_ID="evt1|h2h|New York Knicks", TIER="LEAN")
        self.assertEqual(len(al.merge_logs(log, whale)), 2)

    def test_play_verdict(self):
        self.assertIn("No PLAY", al.play_verdict(al.empty())[0])
        rows = pd.DataFrame({"SIGNAL_ID": [f"e{i}|h2h|X|PLAY" for i in range(40)], "TIER": "PLAY", "STATUS": "Graded",
                             "RESULT": ["Hit", "Miss"] * 20, "SIG_PRICE": 110, "CLV_EV": [2.0] * 30 + [-1.0] * 10,
                             "COMMENCE": "2026-12-01T00:00:00Z", "LEAGUE": "NBA", "GAME": "A @ B", "MARKET": "h2h", "SELECTION": "X"})
        out = " ".join(al.play_verdict(rows))
        self.assertIn("real edge", out)
        self.assertIn("75%", out)


class TestPlaysView(UiCase):
    def test_board_opens_on_plays_when_pinnacle_is_loaded(self):
        g = game()
        g["commence_time"] = (pd.Timestamp.now(tz="UTC") + pd.Timedelta(hours=3)).strftime("%Y-%m-%dT%H:%M:%SZ")   # inside the window
        g["bookmakers"] = [b for b in g["bookmakers"] if b["key"] == "draftkings"] + [copy.deepcopy(g_with_pin(ml_pin=(-200, 190))["bookmakers"][1])]
        g["bookmakers"][0]["markets"][2]["outcomes"][1]["price"] = 200      # DraftKings Knicks +200 vs Pinnacle fair ~+195
        fake = self.run_app(get=lambda url, **k: router(url, games=[g], **k))
        plays = [c[1][0] for c in self.calls(fake, "dataframe") if "PIN_EV_%" in c[1][0].columns and "VERDICT" in c[1][0].columns]
        self.assertTrue(plays)
        self.assertIn("PLAY", plays[0].iloc[0]["VERDICT"])
        sig = pd.read_csv(Path(self.tmp.name) / "auditor_signals.csv")
        self.assertIn("PLAY", set(sig["TIER"]))
        self.assertTrue((Path(self.tmp.name) / sp.PIN_HISTORY_NAME).exists())
        price_box = [c[2] for c in self.calls(fake, "metric") if c[2].get("label") == "Verdict (Pinnacle price)"]
        self.assertEqual(len(price_box), 1)                              # the audit tab leads with the price verdict
        self.assertTrue(price_box[0]["delta"].endswith("% per bet"))

    def test_best_bets_and_ten_book_request(self):
        g = game()
        g["commence_time"] = (pd.Timestamp.now(tz="UTC") + pd.Timedelta(hours=3)).strftime("%Y-%m-%dT%H:%M:%SZ")
        g["bookmakers"] = [b for b in g["bookmakers"] if b["key"] == "draftkings"] + [copy.deepcopy(g_with_pin(ml_pin=(-200, 190))["bookmakers"][1])]
        g["bookmakers"][0]["markets"][2]["outcomes"][1]["price"] = 230      # DraftKings Knicks +230 vs Pinnacle fair ~+195
        seen = []
        from test_auditor import FakeSt
        fk = FakeSt(None, "KEY", "x", None)
        fk.session_state["aud_pinnacle"] = True                             # the sidebar box (on by default in the real app)
        fake = self.run_app(fake=fk, get=lambda url, **k: (seen.append((url, (k.get("params") or {}).get("bookmakers"))), router(url, games=[g], **k))[1])
        books = [b for u, b in seen if u.endswith("/odds/") and "/events/" not in u]
        self.assertEqual(books[0], ",".join(sp.CONSENSUS_BOOKS))           # Pinnacle + 8 books, one request
        best = [c[1][0] for c in self.calls(fake, "dataframe") if "SCANNED" in c[1][0].columns]
        self.assertTrue(best)
        self.assertIn("PLAY", best[0].iloc[0]["VERDICT"])
        self.assertIn(best[0].iloc[0]["STAKE_U"], (0.25, 0.5, 0.75, 1.0))

    def test_book_key_refused_falls_back_to_two_books(self):
        seen = []

        def get(url, **k):
            b = (k.get("params") or {}).get("bookmakers")
            seen.append(b)
            if url.endswith("/odds/") and "/events/" not in url and b and b.count(",") > 1:
                return resp(status=422, payload={"message": "Invalid bookmaker"})
            return router(url, **k)
        from test_auditor import FakeSt
        fk = FakeSt(None, "KEY", "x", None)
        fk.session_state["aud_pinnacle"] = True
        self.run_app(fake=fk, get=get)
        self.assertIn("draftkings,pinnacle", seen)

    def test_price_box_says_no_pinnacle_without_it(self):
        fake = self.run_app()
        box = [c[2] for c in self.calls(fake, "metric") if c[2].get("label") == "Verdict (Pinnacle price)"][0]
        self.assertIn("NO PINNACLE", box["value"])


if __name__ == "__main__":
    unittest.main()
