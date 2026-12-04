"""Parlay tab: no-vig leg probabilities from the board, ticket building and pricing.
Run: python -m unittest -v test_parlay_ui"""
from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

import parlay as pl
import parlay_ui as pu


class FakeSt:
    def __init__(self):
        self.session_state = {}


def sides():
    rows = []
    for ev, game, mk, a, b in (("e1", "BOS @ MIA", "spreads", -110, -110), ("e1", "BOS @ MIA", "totals", -105, -115), ("e2", "NYK @ PHI", "h2h", -200, 170)):
        for i, price in enumerate((a, b)):
            rows.append({"EVENT_ID": ev, "GAME": game, "MARKET": mk, "PICK": f"{mk}-{i} ({price})", "PRICE": price, "WHEN": "Fri", "TIER": "LEAN" if i == 0 else "PASS", "CHECKS": "2/5"})
    return pd.DataFrame(rows)


class TestPool(unittest.TestCase):
    def test_no_vig_probabilities_sum_to_one_per_market(self):
        pool = pu.legs_from_board(sides())
        self.assertEqual(len(pool), 6)
        s = pool.assign(k=pool["LABEL"].str.split(" [|] ", regex=True).str[0] + pool["LABEL"].str.extract(r"\| (\w+)-")[0]).groupby("k")["P_MARKET"].sum()
        self.assertTrue(np.allclose(s, 1.0))
        fav = pool[pool["LABEL"].str.contains("h2h-0")].iloc[0]
        self.assertAlmostEqual(fav["P_MARKET"], (2 / 3) / ((2 / 3) + 100 / 270), places=6)

    def test_empty_board_gives_empty_pool(self):
        self.assertTrue(pu.legs_from_board(pd.DataFrame()).empty)
        self.assertEqual(list(pu.legs_from_board(None).columns), pu.POOL_COLUMNS)


class TestTicket(unittest.TestCase):
    def test_add_dedupes_and_prices(self):
        st = FakeSt()
        self.assertTrue(pu.add_leg(st, "A", 0.52, -110, 0.5, "BOS @ MIA"))
        self.assertFalse(pu.add_leg(st, "A", 0.52, -110, 0.5, "BOS @ MIA"))
        pu.add_leg(st, "B", 0.52, -110, 0.5, "NYK @ PHI")
        legs = [pl.Leg(l["label"], l["p_model"], l["odds"], l["p_market"], l["game"]) for l in st.session_state["parlay_legs"]]
        r = pl.evaluate(legs)
        self.assertAlmostEqual(r["p_joint"], 0.52 ** 2)
        self.assertGreater(r["ev_pct"], -10)

    def test_market_probabilities_are_negative_ev(self):
        pool = pu.legs_from_board(sides())
        legs = [pl.Leg(r.LABEL, r.P_MARKET, r.ODDS, r.P_MARKET, r.GAME) for r in pool.iloc[[0, 4]].itertuples()]
        self.assertEqual(pl.evaluate(legs)["verdict"], "PASS")


if __name__ == "__main__":
    unittest.main()


class TestLinks(unittest.TestCase):
    def test_best_link_prefers_deepest(self):
        import bet_links as bl
        o = {"link": "https://sportsbook.draftkings.com/addToBetslip?x=1"}
        self.assertEqual(bl.best_link(o, {"link": "https://m"}, {"link": "https://e"}), (o["link"], "slip"))
        self.assertEqual(bl.best_link({}, {"link": None}, {"link": "https://e"}), ("https://e", "event"))
        self.assertEqual(bl.best_link({"link": "javascript:x"}, None, None), (bl.DK_HOME, "home"))

    def test_leg_keeps_link_and_manual_leg_falls_back(self):
        import bet_links as bl
        st = FakeSt()
        pu.add_leg(st, "A", 0.5, -110, 0.5, "g", "https://sportsbook.draftkings.com/addToBetslip?x=1", "slip")
        pu.add_leg(st, "B", 0.5, -110, None, "g")
        a, b = st.session_state["parlay_legs"]
        self.assertEqual((a["kind"], b["link"], b["kind"]), ("slip", bl.DK_HOME, "home"))
        self.assertEqual(bl.real_links([(a["link"], a["kind"]), (b["link"], b["kind"])]), 1)

    def test_open_all_html_only_includes_http_links_and_escapes(self):
        import bet_links as bl
        h = bl.open_all_html(["https://a.example/x?y=1", "javascript:alert(1)", "</script>"])
        self.assertIn("https://a.example/x?y=1", h)
        self.assertNotIn("javascript:alert", h)
        self.assertEqual(h.count("</script>"), 1)

    def test_pool_carries_links(self):
        s = sides()
        s["LINK"], s["LINK_KIND"] = "https://l", "slip"
        self.assertTrue((pu.legs_from_board(s)["LINK"] == "https://l").all())
        self.assertTrue((pu.legs_from_board(sides())["LINK_KIND"] == "home").all())
