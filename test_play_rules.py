"""New PLAY rule: Shin devig, Kelly cutoff and stake, timing / thin-market / consensus gates, old-vs-new logging, best bets."""
import unittest

import numpy as np
import pandas as pd

import audit_log as al
import sharp_price as sp
from line_history import implied_prob
from test_sharp_price import NOW, dk_outs, g_with_pin


class TestDevig(unittest.TestCase):
    def test_methods_and_long_shot_bias(self):
        imp = np.array([implied_prob(-400), implied_prob(336)])
        mult, power, shin = (sp.devig(imp, m) for m in ("mult", "power", "shin"))
        for q in (mult, power, shin):
            self.assertAlmostEqual(q.sum(), 1.0, places=9)
        self.assertAlmostEqual(mult[1], 0.2228, places=4)
        self.assertAlmostEqual(shin[1], 0.2147, places=3)
        self.assertAlmostEqual(power[1], 0.2104, places=3)
        self.assertLess(shin[1], mult[1])                             # the dog loses the margin mult wrongly gave it
        even = sp.devig(np.array([implied_prob(-110)] * 2))
        np.testing.assert_allclose(even, [0.5, 0.5])                  # symmetric market: every method agrees

    def test_margin(self):
        self.assertAlmostEqual(sp.margin_pct([{"price": -110}, {"price": -110}]), 4.76, places=2)


class TestVerdict(unittest.TestCase):
    def base(self, **k):
        r = {"PIN_EV_%": 3.0, "KELLY_%": 3.3, "STAKE_U": 0.75, "PIN_MARGIN_%": 2.5, "HOURS_TO_START": 3.0, "REF_BOOKS": 6, "VS_MKT_EV_%": 1.0}
        r.update(k)
        return sp.finalize(r, "NBA")

    def test_gates_in_order(self):
        self.assertEqual(self.base()["PLAY"], "PLAY")
        self.assertEqual(sp.finalize({**self.base(), "KELLY_%": 0.4}, "NBA")["PLAY"], "THIN")
        self.assertEqual(sp.finalize({**self.base(), "PIN_MARGIN_%": 6.0}, "NBA")["PLAY"], "THIN MKT")
        early = sp.finalize({**self.base(), "HOURS_TO_START": 20.0}, "NBA")
        self.assertEqual(early["PLAY"], "EARLY")
        self.assertIsNone(early["STAKE_U"])
        self.assertEqual(sp.finalize({**self.base(), "HOURS_TO_START": 20.0}, "NFL")["PLAY"], "PLAY")      # NFL window is 48h
        self.assertEqual(sp.finalize({**self.base(), "VS_MKT_EV_%": -0.5}, "NBA")["PLAY"], "SPLIT")
        self.assertEqual(sp.finalize({**self.base(), "VS_MKT_EV_%": -0.5, "REF_BOOKS": 2}, "NBA")["PLAY"], "PLAY")   # too few books to veto
        self.assertEqual(sp.finalize({**self.base(), "PIN_EV_%": -1.0}, "NBA")["PLAY"], "")
        self.assertIn("Kelly", sp.finalize({**self.base(), "KELLY_%": 0.4}, "NBA")["WHY"])

    def test_kelly_and_stake_from_evaluate(self):
        g = g_with_pin(ml_dk=(-200, 170))                             # DK Knicks +170 vs Pinnacle +150
        e = sp.evaluate(g, "h2h", "New York Knicks", None, 170, "NBA", dk_outs(g, "h2h"), NOW)
        dec = 2.70
        self.assertAlmostEqual(e["KELLY_%"], round(e["PIN_EV_%"] / (dec - 1), 2), places=1)
        self.assertEqual(e["PLAY"], "PLAY")
        self.assertIn(e["STAKE_U"], (0.25, 0.5, 0.75, 1.0))
        self.assertAlmostEqual(e["HOURS_TO_START"], 6.5)
        self.assertEqual(e["PLAY_OLD"], "PLAY")

    def test_long_shot_needs_more_edge(self):
        # same 1.5% EV: a PLAY near even money, THIN at +425
        self.assertEqual(sp.finalize({**self.base(), "PIN_EV_%": 1.5, "KELLY_%": 1.5 / 0.909}, "NBA")["PLAY"], "PLAY")
        self.assertEqual(sp.finalize({**self.base(), "PIN_EV_%": 1.5, "KELLY_%": 1.5 / 4.25}, "NBA")["PLAY"], "THIN")


class TestLogAndBest(unittest.TestCase):
    def sides(self):
        return pd.DataFrame({"EVENT_ID": ["e1", "e1", "e2", "e3"], "GAME": ["A @ B", "A @ B", "C @ D", "E @ F"],
                             "COMMENCE": ["2026-12-05T00:30:00Z"] * 4, "MARKET": ["h2h", "spreads", "h2h", "totals"],
                             "SELECTION": ["A", "A", "C", "Over"], "LINE": [None, 3.5, None, 220.5], "PRICE": [150, -105, 120, -110],
                             "TICKETS_%": None, "HANDLE_%": None, "PIN_EV_%": [4.0, 2.0, 1.2, 0.8], "PIN_FAIR_%": [42.0, 53.0, 46.0, 52.8],
                             "KELLY_%": [2.7, 2.1, 1.0, 0.9], "STAKE_U": [0.75, 0.5, 0.25, None], "WHY": ["", "", "", "Kelly"],
                             "PLAY": ["PLAY", "PLAY", "PLAY", "THIN"], "PLAY_OLD": ["PLAY", "PLAY", "PLAY", "THIN"]})

    def test_best_bets_one_per_game(self):
        b = sp.best_bets(self.sides())
        self.assertEqual(list(b["EVENT_ID"]), ["e1", "e2"])          # e1's spread dropped (same game), THIN never listed
        self.assertEqual(b.iloc[0]["MARKET"], "h2h")

    def test_both_rules_logged_and_compared(self):
        s = self.sides().assign(PLAY=["PLAY", "", "EARLY", "THIN"], PLAY_OLD=["PLAY", "PLAY", "", ""])
        log, n = al.record_plays(al.empty(), s, "NBA", NOW.isoformat())
        self.assertEqual(n, 2)
        self.assertEqual(sorted(log["PLAY_RULE"]), ["both", "old"])
        later = s.assign(PLAY=["PLAY", "PLAY", "", ""])                # the spread now passes the new rule too
        log2, n2 = al.record_plays(log, later, "NBA", NOW.isoformat())
        self.assertEqual(n2, 0)
        self.assertEqual(sorted(log2["PLAY_RULE"]), ["both", "both"])
        graded = log.assign(STATUS="Graded", RESULT=["Hit", "Miss"], CLV_EV=[2.0, -1.0])
        c = al.rule_compare(graded).set_index("RULE")
        self.assertEqual(c.loc["New rule (Shin, Kelly, timing, consensus)", "SIGNALS"], 1)
        self.assertEqual(c.loc["Old rule (1% EV)", "SIGNALS"], 2)
        self.assertEqual(c.loc["Only the old rule (new rule skipped)", "SIGNALS"], 1)
        legacy = graded.assign(PLAY_RULE=pd.NA)                         # logged before the new rule: counts as old
        self.assertEqual(list(al.rule_compare(legacy)["RULE"]), ["Old rule (1% EV)", "Only the old rule (new rule skipped)"])

    def test_consensus_books_cost_one_credit(self):
        self.assertEqual(len(sp.CONSENSUS_BOOKS), 10)
        self.assertEqual(sp.CONSENSUS_BOOKS[:2], ("draftkings", "pinnacle"))


if __name__ == "__main__":
    unittest.main()
