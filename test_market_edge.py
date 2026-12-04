"""Tests for market_edge.py (DraftKings vs other books) and its use in audit_log."""
import unittest

import pandas as pd

import audit_log as al
import market_edge as me

NOW = pd.Timestamp("2026-11-04 12:00", tz="UTC")
START = (NOW + pd.Timedelta(days=1)).isoformat()


def book(key, home_price, away_price, point=-3.5, market="spreads", upd=None):
    m = {"key": market, "outcomes": [{"name": "Home", "price": home_price, "point": point}, {"name": "Away", "price": away_price, "point": -point}]}
    if upd:
        m["last_update"] = upd
    return {"key": key, "title": key.title(), "markets": [m]}


def game(*books, start=START):
    return {"id": "e1", "commence_time": start, "bookmakers": list(books)}


class TestMath(unittest.TestCase):
    def test_decimal(self):
        self.assertAlmostEqual(me.decimal_odds(-110), 1.909090, places=5)
        self.assertAlmostEqual(me.decimal_odds(150), 2.5)
        self.assertTrue(pd.isna(me.decimal_odds(50)))

    def test_devig_even_market(self):
        g = game(book("draftkings", -110, -110), book("fanduel", -110, -110), book("betmgm", -110, -110), book("caesars", -110, -110))
        p, w, n = me.consensus(me.reference_rows(g, "spreads", "Home", -3.5, "draftkings", NOW))
        self.assertAlmostEqual(p, 0.5)
        self.assertEqual((w, n), (3.0, 3))

    def test_pinnacle_weighs_three(self):
        g = game(book("draftkings", 100, -120), book("pinnacle", 110, -130), book("fanduel", -130, 110))
        rows = me.reference_rows(g, "spreads", "Home", -3.5, "draftkings", NOW)
        p, w, _ = me.consensus(rows)
        q_pin = (1 / 2.1) / (1 / 2.1 + 130 / 230)
        q_fd = (130 / 230) / (130 / 230 + 1 / 2.1)
        self.assertAlmostEqual(p, (3 * q_pin + q_fd) / 4, places=6)
        self.assertEqual(w, 4.0)

    def test_off_market_flag_and_ev(self):
        g = game(book("draftkings", 110, -130), book("pinnacle", -110, -110), book("fanduel", -110, -110))
        e = me.edge(g, "spreads", "Home", -3.5, 110, "draftkings", NOW)
        self.assertEqual(e["FAIR_%"], 50.0)
        self.assertAlmostEqual(e["VS_MKT_EV_%"], 5.0, places=1)       # 0.5 * 2.10 - 1
        self.assertTrue(e["OFF_MARKET"])
        self.assertFalse(me.edge(g, "spreads", "Away", 3.5, -130, "draftkings", NOW)["OFF_MARKET"])

    def test_needs_enough_weight(self):
        g = game(book("draftkings", 110, -130), book("fanduel", -110, -110), book("betmgm", -110, -110))
        e = me.edge(g, "spreads", "Home", -3.5, 110, "draftkings", NOW)
        self.assertGreater(e["VS_MKT_EV_%"], 2.0)
        self.assertFalse(e["OFF_MARKET"])                              # weight 2 < 3
        self.assertEqual(e["REF_BOOKS"], 2)

    def test_different_line_exchange_stale_and_missing_are_skipped(self):
        stale = (NOW - pd.Timedelta(hours=3)).isoformat()
        soon = (NOW + pd.Timedelta(hours=2)).isoformat()
        g = game(book("draftkings", 110, -130), book("fanduel", -110, -110, point=-4.5), book("betfair_ex_us", -110, -110),
                 book("betmgm", -110, -110, upd=stale), {"key": "caesars", "title": "Caesars", "markets": []}, start=soon)
        why = {r["KEY"]: r["WHY"] for r in me.reference_rows(g, "spreads", "Home", -3.5, "draftkings", NOW)}
        self.assertEqual(why["fanduel"], "different line")
        self.assertEqual(why["betfair_ex_us"], "exchange / lay price")
        self.assertEqual(why["betmgm"], "stale price")
        self.assertEqual(why["caesars"], "market not listed")
        self.assertIsNone(me.edge(g, "spreads", "Home", -3.5, 110, "draftkings", NOW)["VS_MKT_EV_%"])

    def test_old_price_is_fine_when_game_is_far_away(self):
        stale = (NOW - pd.Timedelta(hours=3)).isoformat()
        g = game(book("draftkings", 110, -130), book("fanduel", -110, -110, upd=stale))
        self.assertTrue(me.reference_rows(g, "spreads", "Home", -3.5, "draftkings", NOW)[0]["USED"])

    def test_no_reference_books(self):
        self.assertIsNone(me.edge(game(book("draftkings", 110, -130)), "spreads", "Home", -3.5, 110, "draftkings", NOW)["FAIR_%"])

    def test_merge_books_adds_missing_only(self):
        a = [game(book("draftkings", 110, -130))]
        b = [game(book("pinnacle", -110, -110), book("draftkings", 999, 999))]
        out = me.merge_books(a, b)
        self.assertEqual([x["key"] for x in out[0]["bookmakers"]], ["draftkings", "pinnacle"])
        self.assertEqual(out[0]["bookmakers"][0]["markets"][0]["outcomes"][0]["price"], 110)
        self.assertEqual(len(a[0]["bookmakers"]), 1)                    # input not changed


def side(**kw):
    r = {"EVENT_ID": "e1", "GAME": "A @ B", "COMMENCE": START, "MARKET": "spreads", "SELECTION": "Home", "TIER": "PASS", "SCORE": 10.0, "TICKETS_%": 50.0,
         "HANDLE_%": 50.0, "LINE": -3.5, "PRICE": 110, "VS_MKT_EV_%": 5.0, "OFF_MARKET": True}
    r.update(kw)
    return r


class TestLogSources(unittest.TestCase):
    def test_off_market_side_is_logged_once_even_when_not_in_best(self):
        log, n = al.record(al.empty(), pd.DataFrame([side(SELECTION="Away", OFF_MARKET=False)]), "NBA", NOW.isoformat(), extra=pd.DataFrame([side()]))
        self.assertEqual(n, 1)
        self.assertEqual(log.iloc[0]["OFF_MARKET"], "Y")
        self.assertEqual(log.iloc[0]["OFF_EV"], 5.0)
        self.assertEqual(al.source(log).iloc[0], "Off-market only")
        log2, n2 = al.record(log, pd.DataFrame([side(SELECTION="Away", OFF_MARKET=False)]), "NBA", NOW.isoformat(), extra=pd.DataFrame([side()]))
        self.assertEqual((n2, len(log2)), (0, 1))

    def test_pass_row_upgrades_to_lean_and_becomes_both(self):
        log, _ = al.record(al.empty(), pd.DataFrame([side()]), "NBA", NOW.isoformat(), extra=pd.DataFrame([side()]))
        up = side(TIER="LEAN", SCORE=55.0, **{"TICKETS_%": 30.0, "HANDLE_%": 62.0})
        log, n = al.record(log, pd.DataFrame([up]), "NBA", (NOW + pd.Timedelta(hours=1)).isoformat(), extra=pd.DataFrame([up]))
        self.assertEqual((n, len(log)), (0, 1))
        self.assertEqual(log.iloc[0]["TIER"], "LEAN")
        self.assertEqual(al.source(log).iloc[0], "Off-market + whale")
        self.assertEqual(log.iloc[0]["SIG_PRICE"], 110)                 # signal price stays the one first seen

    def test_summary_by_source_and_plain_whale(self):
        a = side(SELECTION="Home")
        w = side(SELECTION="Away", TIER="LEAN", OFF_MARKET=False, VS_MKT_EV_=None)
        log, _ = al.record(al.empty(), pd.DataFrame([a, w]), "NBA", NOW.isoformat(), extra=pd.DataFrame([a, w]))
        s = al.summary(log, "SOURCE").set_index("SOURCE")
        self.assertEqual(set(s.index), {"Off-market only", "Whale only"})
        self.assertEqual(s.loc["Whale only", "SIGNALS"], 1.0)

    def test_old_log_without_new_columns_still_loads(self):
        old = al.empty().drop(columns=["OFF_EV", "OFF_MARKET"])
        old.loc[0] = [None] * len(old.columns)
        old.loc[0, ["SIGNAL_ID", "TIER"]] = ["x", "LEAN"]
        n = al.normalize(old)
        self.assertIn("OFF_MARKET", n.columns)
        self.assertEqual(al.source(n).iloc[0], "Whale only")


if __name__ == "__main__":
    unittest.main()
