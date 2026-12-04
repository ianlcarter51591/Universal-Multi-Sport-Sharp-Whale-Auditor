"""Tests for board_scan.py (scan every selection, one row per market, pair table)."""
import copy
import unittest
from datetime import datetime

import pandas as pd

import board_scan as bs
import dk_splits as dk
from test_auditor import DK_UI_HTML, GAME

NOW = pd.Timestamp("2026-11-04 12:00", tz="UTC")


def future(g=GAME, days=1):
    g = copy.deepcopy(g)
    g["commence_time"] = (NOW + pd.Timedelta(days=days)).isoformat()
    return g


def split_rows():
    return dk.parse_dk_html(DK_UI_HTML, datetime(2026, 11, 4, 12, 0))


class TestScan(unittest.TestCase):
    def test_one_row_per_market_and_all_sides_kept(self):
        best, allsides = bs.scan_board([future()], "NBA", split_rows(), pd.DataFrame(columns=["TS"]), NOW)
        self.assertEqual(len(best), 3)
        self.assertEqual(len(allsides), 6)
        sp = best[best["MARKET"] == "spreads"].iloc[0]
        self.assertEqual(sp["SELECTION"], "Boston Celtics")           # 62% handle on 30% of tickets
        self.assertEqual(sp["TIER"], "LEAN")                           # no line history yet: capped at LEAN
        self.assertEqual(sp["GAP"], 32.0)
        self.assertEqual(sp["PICK"], "Boston Celtics -3.5 (-110)")
        self.assertEqual(sp["CHECKS"], "2/5")
        self.assertIn("To become SHARP it needs", sp["NOTE"])

    def test_best_row_is_the_side_with_the_money(self):
        best, _ = bs.scan_board([future()], "NBA", split_rows(), pd.DataFrame(columns=["TS"]), NOW)
        self.assertEqual(best[best["MARKET"] == "h2h"].iloc[0]["SELECTION"], "Boston Celtics")
        self.assertEqual(best[best["MARKET"] == "totals"].iloc[0]["SELECTION"], "Under")

    def test_started_games_are_skipped(self):
        best, allsides = bs.scan_board([future(days=-1)], "NBA", split_rows(), pd.DataFrame(columns=["TS"]), NOW)
        self.assertTrue(best.empty and allsides.empty)

    def test_no_splits_means_no_data_not_made_up_numbers(self):
        best, _ = bs.scan_board([future()], "NBA", [], pd.DataFrame(columns=["TS"]), NOW)
        self.assertTrue((best["TIER"] == "NO DATA").all())
        self.assertTrue(best["TICKETS_%"].isna().all())

    def test_unmatched_game_is_no_data(self):
        g = future()
        g["away_team"], g["home_team"] = "Miami Heat", "Chicago Bulls"
        best, _ = bs.scan_board([g], "NBA", split_rows(), pd.DataFrame(columns=["TS"]), NOW)
        self.assertTrue((best["TIER"] == "NO DATA").all())

    def history_and_splits(self, g, signal_hours):
        h = pd.DataFrame([{"TS": (NOW - pd.Timedelta(hours=5)).isoformat(), "EVENT_ID": "evt1", "LEAGUE": "NBA", "GAME": "x",
                           "COMMENCE": g["commence_time"], "MARKET": "spreads", "SELECTION": "Boston Celtics", "LINE": -2.0, "PRICE": -110}])
        sh_rows = [{"TS": (NOW - pd.Timedelta(hours=x)).isoformat(), "EVENT_ID": "evt1", "MARKET": "spreads", "SELECTION": "Boston Celtics",
                    "TICKETS": 30.0, "HANDLE": 62.0, "COMMENCE": g["commence_time"]} for x in signal_hours]
        return h, pd.DataFrame(sh_rows, columns=["TS", "EVENT_ID", "MARKET", "SELECTION", "TICKETS", "HANDLE", "COMMENCE"])

    def test_line_confirms_money_but_signal_not_yet_held_stays_lean(self):
        g = future()
        h, _ = self.history_and_splits(g, [])
        best, _ = bs.scan_board([g], "NBA", split_rows(), h, NOW)
        sp = best[best["MARKET"] == "spreads"].iloc[0]
        self.assertEqual(sp["TOWARD"], 1.5)                            # -2 -> -3.5 is toward Boston
        self.assertEqual(sp["TIER"], "LEAN")

    def test_held_signal_plus_key_number_cross_is_sharp(self):
        g = future()
        h, shh = self.history_and_splits(g, [3.0, 1.0])               # signal present for 3 hours of readings
        best, _ = bs.scan_board([g], "NBA", split_rows(), h, NOW, shh)
        sp = best[best["MARKET"] == "spreads"].iloc[0]
        self.assertEqual(sp["TIER"], "SHARP")                          # -2 -> -3.5 crossed the key number 3

    def test_new_flickering_signal_is_filtered(self):
        g = future()
        h, _ = self.history_and_splits(g, [])
        old = pd.DataFrame([{"TS": (NOW - pd.Timedelta(hours=3)).isoformat(), "EVENT_ID": "evt1", "MARKET": "spreads", "SELECTION": "Boston Celtics",
                             "TICKETS": 48.0, "HANDLE": 50.0, "COMMENCE": g["commence_time"]}])     # no signal 3 hours ago
        best, _ = bs.scan_board([g], "NBA", split_rows(), h, NOW, old)
        sp = best[best["MARKET"] == "spreads"].iloc[0]
        self.assertEqual(sp["TIER"], "FILTERED")
        self.assertIn("new or flickering", sp["NOTE"])

    def test_news_game_is_filtered(self):
        g = future()
        best, _ = bs.scan_board([g], "NBA", split_rows(), pd.DataFrame(columns=["TS"]), NOW, None, {"evt1"})
        self.assertTrue((best["TIER"].isin(["FILTERED", "PASS"])).all())
        self.assertEqual(best[best["MARKET"] == "spreads"].iloc[0]["TIER"], "FILTERED")

    def test_start_window_filter(self):
        g = future(days=0)
        g["commence_time"] = (NOW + pd.Timedelta(minutes=20)).isoformat()
        best, _ = bs.scan_board([g], "NBA", split_rows(), pd.DataFrame(columns=["TS"]), NOW)
        self.assertEqual(best[best["MARKET"] == "spreads"].iloc[0]["TIER"], "FILTERED")

    def test_pair_table_marks_whale_side(self):
        _, allsides = bs.scan_board([future()], "NBA", split_rows(), pd.DataFrame(columns=["TS"]), NOW)
        p = bs.pair_table(allsides, "evt1", "spreads")
        self.assertEqual(len(p), 2)
        self.assertEqual(p.loc[p["PICK"].str.startswith("Boston"), "WHALE SIDE"].iloc[0], "◀ money is here")
        self.assertEqual(p.loc[p["PICK"].str.startswith("New York"), "WHALE SIDE"].iloc[0], "")
        self.assertTrue(bs.pair_table(allsides, "nope", "spreads").empty)

    def test_pick_label(self):
        self.assertEqual(bs.pick_label("totals", "Over", 221.5, -105), "Over 221.5 (-105)")
        self.assertEqual(bs.pick_label("h2h", "Knicks", None, 145), "Knicks (+145)")


if __name__ == "__main__":
    unittest.main()


class TestBoardLinks(unittest.TestCase):
    def test_board_rows_carry_the_deepest_draftkings_link(self):
        import bet_links as bl
        g = future()
        book = next(b for b in g["bookmakers"] if b["key"] == "draftkings")
        book["link"] = "https://sportsbook.draftkings.com/event/1"
        book["markets"][0]["outcomes"][0]["link"] = "https://sportsbook.draftkings.com/addToBetslip?o=1"
        _, all_sides = bs.scan_board([g], "NBA", split_rows(), pd.DataFrame(columns=["TS"]), NOW)
        self.assertIn("slip", set(all_sides["LINK_KIND"]))
        self.assertIn("event", set(all_sides["LINK_KIND"]))        # sides with no link of their own fall back to the game link
        self.assertTrue(all_sides["LINK"].str.startswith("https://").all())

    def test_no_links_in_payload_falls_back_to_home(self):
        import bet_links as bl
        _, all_sides = bs.scan_board([future()], "NBA", split_rows(), pd.DataFrame(columns=["TS"]), NOW)
        self.assertEqual(set(all_sides["LINK_KIND"]), {"home"})
        self.assertEqual(set(all_sides["LINK"]), {bl.DK_HOME})
