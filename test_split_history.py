"""Tests for split_history.py (persistence of the money signal)."""
import unittest

import pandas as pd

import split_history as sh

NOW = pd.Timestamp("2026-11-04 12:00", tz="UTC")


def hist(readings, sel="Boston Celtics"):
    """readings: (minutes ago, tickets, handle)"""
    return pd.DataFrame([{"TS": (NOW - pd.Timedelta(minutes=m)).isoformat(), "EVENT_ID": "e1", "MARKET": "spreads", "SELECTION": sel,
                          "TICKETS": t, "HANDLE": h, "COMMENCE": (NOW + pd.Timedelta(days=1)).isoformat()} for m, t, h in readings], columns=sh.COLUMNS)


class TestSignal(unittest.TestCase):
    def test_is_signal(self):
        self.assertTrue(sh.is_signal(30, 62))
        self.assertFalse(sh.is_signal(30, 40))                # gap too small
        self.assertFalse(sh.is_signal(8, 50))                 # not enough tickets
        self.assertFalse(sh.is_signal(None, 50))


class TestPersistence(unittest.TestCase):
    def p(self, readings):
        return sh.persistence(hist(readings), "e1", "spreads", "Boston Celtics", NOW)

    def test_held_for_half_an_hour(self):
        self.assertTrue(self.p([(90, 30, 62), (45, 31, 61), (10, 30, 60)]))

    def test_not_watched_long_enough_is_unknown(self):
        self.assertIsNone(self.p([(10, 30, 62)]))
        self.assertIsNone(sh.persistence(pd.DataFrame(columns=sh.COLUMNS), "e1", "spreads", "Boston Celtics", NOW))
        self.assertIsNone(sh.persistence(hist([(90, 30, 62)], sel="Other"), "e1", "spreads", "Boston Celtics", NOW))

    def test_signal_that_just_appeared_is_not_persistent(self):
        self.assertFalse(self.p([(120, 48, 50), (60, 47, 51), (10, 30, 62)]))       # no signal for 2 hours, only 10 minutes old

    def test_flicker_breaks_the_run(self):
        self.assertFalse(self.p([(120, 30, 62), (90, 30, 62), (60, 48, 50), (20, 30, 62)]))

    def test_hole_in_the_readings_breaks_the_run(self):
        self.assertFalse(self.p([(600, 30, 62), (590, 30, 62), (10, 30, 62)]))      # app was closed ~10 hours: can't vouch for the gap


class TestStorage(unittest.TestCase):
    def sides(self, t=30.0, h=62.0, ts=NOW):
        return pd.DataFrame([{"EVENT_ID": "e1", "MARKET": "spreads", "SELECTION": "Boston Celtics", "TICKETS_%": t, "HANDLE_%": h, "COMMENCE": "x"},
                             {"EVENT_ID": "e1", "MARKET": "totals", "SELECTION": "Over", "TICKETS_%": None, "HANDLE_%": None, "COMMENCE": "x"}])

    def test_rows_from_sides_skips_missing_splits(self):
        self.assertEqual(len(sh.rows_from_sides(self.sides(), NOW.isoformat())), 1)
        self.assertTrue(sh.rows_from_sides(pd.DataFrame(), NOW.isoformat()).empty)

    def test_append_dedupes_unchanged_and_keeps_changes(self):
        h = hist([(5, 30, 62)])
        out, n = sh.append_new(h, sh.rows_from_sides(self.sides(), NOW.isoformat()))
        self.assertEqual(n, 0)
        out, n = sh.append_new(h, sh.rows_from_sides(self.sides(h=70.0), NOW.isoformat()))
        self.assertEqual(n, 1)
        old = hist([(45, 30, 62)])
        out, n = sh.append_new(old, sh.rows_from_sides(self.sides(), NOW.isoformat()))
        self.assertEqual(n, 1)                                  # unchanged but 45 minutes old: saved again

    def test_prune(self):
        h = hist([(5, 30, 62)])
        h["COMMENCE"] = (NOW - pd.Timedelta(days=9)).isoformat()
        self.assertTrue(sh.prune(h, NOW).empty)


if __name__ == "__main__":
    unittest.main()
