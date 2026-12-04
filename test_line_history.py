"""Tests for line_history.py (saved readings -> measured movement)."""
import unittest

import numpy as np
import pandas as pd

import line_history as lh

START = pd.Timestamp("2026-11-12 00:00", tz="UTC")


def hist(points, market="spreads", sel="Boston Celtics"):
    """points: (hours before start, line, price)"""
    return pd.DataFrame([{"TS": (START - pd.Timedelta(hours=h)).isoformat(), "EVENT_ID": "e1", "LEAGUE": "NBA", "GAME": "A @ B",
                          "COMMENCE": START.isoformat(), "MARKET": market, "SELECTION": sel, "LINE": ln, "PRICE": pr} for h, ln, pr in points])


class TestMoves(unittest.TestCase):
    def test_signs(self):
        self.assertEqual(lh.toward_move("spreads", "X", -3, -110, -4, -110), -1)           # favourite shortened: toward
        self.assertEqual(lh.toward_move("spreads", "X", 3, -110, 4, -110), 1)              # dog got more points: away
        self.assertEqual(lh.toward_move("totals", "Over", 220, -110, 222, -110), -2)
        self.assertEqual(lh.toward_move("totals", "Under", 220, -110, 222, -110), 2)
        self.assertLess(lh.toward_move("h2h", "X", None, +150, None, +130), 0)             # price shortened = toward
        self.assertTrue(np.isnan(lh.toward_move("spreads", "X", None, -110, -3, -110)))

    def test_implied_prob(self):
        self.assertAlmostEqual(lh.implied_prob(-110), 110 / 210)
        self.assertAlmostEqual(lh.implied_prob(+100), 0.5)
        self.assertTrue(np.isnan(lh.implied_prob(50)))


class TestMovement(unittest.TestCase):
    def test_full_story(self):
        h = hist([(48, -3.0, -110), (30, -3.5, -110), (5, -3.5, -110)])
        mv = lh.movement(h, "e1", "spreads", "Boston Celtics", START.isoformat(), START - pd.Timedelta(hours=2), -4.0, -110)
        self.assertTrue(mv.has_history)
        self.assertEqual(mv.move, -1.0)
        self.assertEqual(mv.early_move, -0.5)           # two readings 24h+ out
        self.assertTrue(mv.in_closing)
        self.assertEqual(mv.late_move, -0.5)            # since the last reading before the closing window
        self.assertEqual(mv.open_line, -3.0)

    def test_outside_closing_window_late_is_zero(self):
        h = hist([(48, -3.0, -110)])
        mv = lh.movement(h, "e1", "spreads", "Boston Celtics", START.isoformat(), START - pd.Timedelta(hours=10), -3.5, -110)
        self.assertFalse(mv.in_closing)
        self.assertEqual(mv.late_move, 0.0)
        self.assertIsNone(mv.early_move)                # only one reading 24h+ out

    def test_no_history(self):
        mv = lh.movement(pd.DataFrame(columns=lh.COLUMNS), "e1", "spreads", "X", START.isoformat(), START - pd.Timedelta(hours=5), -3, -110)
        self.assertFalse(mv.has_history)
        self.assertIsNone(mv.move)
        mv = lh.movement(hist([(5, -3, -110)], sel="Other"), "e1", "spreads", "X", START.isoformat(), START - pd.Timedelta(hours=5), -3, -110)
        self.assertFalse(mv.has_history)


class TestStorage(unittest.TestCase):
    def test_append_new_dedupes_unchanged_readings(self):
        h = hist([(5, -3.0, -110)])
        same = hist([(4.9, -3.0, -110)])
        out, n = lh.append_new(h, same)
        self.assertEqual(n, 0)
        moved = hist([(4.9, -3.5, -110)])
        out, n = lh.append_new(h, moved)
        self.assertEqual(n, 1)
        self.assertEqual(len(out), 2)
        stale = hist([(3.0, -3.0, -110)])                # unchanged but 2 hours later than the saved reading
        out, n = lh.append_new(h, stale)
        self.assertEqual(n, 1)

    def test_append_first_rows_and_h2h_without_line(self):
        out, n = lh.append_new(pd.DataFrame(columns=lh.COLUMNS), hist([(5, None, 150)], market="h2h"))
        self.assertEqual(n, 1)
        out, n = lh.append_new(out, hist([(4.9, None, 150)], market="h2h"))
        self.assertEqual(n, 0)

    def test_prune_old_games(self):
        h = hist([(5, -3, -110)])
        old = h.assign(EVENT_ID="old", COMMENCE=(START - pd.Timedelta(days=9)).isoformat())
        out = lh.prune(pd.concat([h, old], ignore_index=True), START)
        self.assertEqual(list(out["EVENT_ID"]), ["e1"])

    def test_rows_from_games(self):
        from test_auditor import GAME
        df = lh.rows_from_games([GAME], "NBA", START.isoformat())
        self.assertEqual(len(df), 6)                     # 3 markets x 2 selections from DraftKings
        self.assertEqual(set(df["MARKET"]), {"spreads", "totals", "h2h"})
        self.assertTrue(df.loc[df["MARKET"] == "h2h", "LINE"].isna().all())


if __name__ == "__main__":
    unittest.main()
