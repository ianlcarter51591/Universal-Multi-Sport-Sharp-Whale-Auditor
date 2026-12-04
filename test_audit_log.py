"""Tests for audit_log.py (signal log, CLV, grading, summary)."""
import unittest

import numpy as np
import pandas as pd

import audit_log as al

NOW = pd.Timestamp("2026-11-04 12:00", tz="UTC")
LATER = NOW + pd.Timedelta(days=2)


def best_row(**kw):
    r = {"EVENT_ID": "e1", "GAME": "Boston Celtics @ New York Knicks", "COMMENCE": (NOW + pd.Timedelta(days=1)).isoformat(), "MARKET": "spreads",
         "SELECTION": "Boston Celtics", "TIER": "LEAN", "SCORE": 55.0, "TICKETS_%": 30.0, "HANDLE_%": 62.0, "LINE": -3.0, "PRICE": -110}
    r.update(kw)
    return r


def event(home_pts, away_pts, done=True):
    return {"id": "e1", "completed": done, "home_team": "New York Knicks", "away_team": "Boston Celtics",
            "scores": [{"name": "New York Knicks", "score": str(home_pts)}, {"name": "Boston Celtics", "score": str(away_pts)}]}


class TestRecord(unittest.TestCase):
    def test_only_lean_and_sharp_are_logged_once(self):
        best = pd.DataFrame([best_row(), best_row(MARKET="totals", SELECTION="Under", TIER="PASS"), best_row(MARKET="h2h", SELECTION="Boston Celtics", TIER="NO DATA")])
        log, n = al.record(al.empty(), best, "NBA", NOW.isoformat())
        self.assertEqual((n, len(log)), (1, 1))
        log, n = al.record(log, best, "NBA", NOW.isoformat())
        self.assertEqual((n, len(log)), (0, 1))
        self.assertEqual(log.iloc[0]["STATUS"], "Pending")
        self.assertEqual(log.iloc[0]["SIG_LINE"], -3.0)

    def test_update_closing_changes_last_not_signal(self):
        log, _ = al.record(al.empty(), pd.DataFrame([best_row()]), "NBA", NOW.isoformat())
        cur = pd.DataFrame([{"EVENT_ID": "e1", "MARKET": "spreads", "SELECTION": "Boston Celtics", "LINE": -4.0, "PRICE": -115}])
        log = al.update_closing(log, cur, NOW + pd.Timedelta(hours=5))
        self.assertEqual((log.iloc[0]["SIG_LINE"], log.iloc[0]["LAST_LINE"], log.iloc[0]["LAST_PRICE"]), (-3.0, -4.0, -115))
        after = al.update_closing(log, cur.assign(LINE=-9.0), LATER)       # game already started: closing line is frozen
        self.assertEqual(after.iloc[0]["LAST_LINE"], -4.0)


class TestFilteredPicks(unittest.TestCase):
    def test_filtered_picks_are_logged_and_upgraded_when_they_clear(self):
        log, n = al.record(al.empty(), pd.DataFrame([best_row(TIER="FILTERED", LINE=-3.0)]), "NBA", NOW.isoformat())
        self.assertEqual((n, log.iloc[0]["TIER"]), (1, "FILTERED"))
        later = (NOW + pd.Timedelta(minutes=40)).isoformat()
        log, n = al.record(log, pd.DataFrame([best_row(TIER="LEAN", LINE=-3.5, SCORE=70.0)]), "NBA", later)
        self.assertEqual((n, len(log), log.iloc[0]["TIER"], log.iloc[0]["SIG_LINE"], log.iloc[0]["FIRST_SEEN"]), (0, 1, "LEAN", -3.5, later))
        again, _ = al.record(log, pd.DataFrame([best_row(TIER="FILTERED", LINE=-5.0)]), "NBA", later)      # a LEAN pick is not downgraded
        self.assertEqual(again.iloc[0]["TIER"], "LEAN")

    def test_verdict_ignores_filtered_picks_but_compares_them(self):
        def make(tier, hits, misses):
            return [{"SIGNAL_ID": f"{tier}{i}", "TIER": tier, "MARKET": "spreads", "STATUS": "Graded", "RESULT": "Hit" if i < hits else "Miss", "CLV": 0.0}
                    for i in range(hits + misses)]
        log = al.normalize(pd.DataFrame(make("LEAN", 40, 20) + make("FILTERED", 12, 18)))
        text = " ".join(al.verdict(log))
        self.assertIn("Filtered-out picks hit 40%", text)
        self.assertIn("removing weaker picks", text)
        self.assertEqual(int(al.summary(log, "TIER").set_index("TIER").loc["LEAN", "GRADED"]), 60)
        only_filtered = al.normalize(pd.DataFrame(make("FILTERED", 3, 2)))
        self.assertIn("No signals", al.verdict(only_filtered)[0])


class TestClvAndGrade(unittest.TestCase):
    def logged(self, **kw):
        log, _ = al.record(al.empty(), pd.DataFrame([best_row(**kw)]), "NBA", NOW.isoformat())
        return log

    def test_clv_spread_beat_the_close(self):
        log = self.logged()
        log.loc[0, ["LAST_LINE"]] = -4.0                                  # you got -3, it closed -4
        self.assertEqual(al.finalize_clv(log, LATER).iloc[0]["CLV"], 1.0)
        log.loc[0, ["LAST_LINE"]] = -2.0
        self.assertEqual(al.finalize_clv(log, LATER).iloc[0]["CLV"], -1.0)

    def test_clv_waits_for_the_game_to_start(self):
        log = self.logged()
        log.loc[0, ["LAST_LINE"]] = -4.0
        self.assertTrue(np.isnan(al.finalize_clv(log, NOW).iloc[0]["CLV"]))

    def test_clv_totals_and_moneyline(self):
        log = self.logged(MARKET="totals", SELECTION="Over", LINE=220.0)
        log.loc[0, "LAST_LINE"] = 222.0
        self.assertEqual(al.finalize_clv(log, LATER).iloc[0]["CLV"], 2.0)   # bet over 220, closed 222
        log = self.logged(MARKET="h2h", SELECTION="Boston Celtics", LINE=np.nan, PRICE=150)
        log.loc[0, "LAST_PRICE"] = 130
        self.assertGreater(al.finalize_clv(log, LATER).iloc[0]["CLV"], 0)

    def test_result_for_spread_total_h2h(self):
        r = al.result_for
        self.assertEqual(r("spreads", "Boston Celtics", -3.0, event(100, 105)), "Hit")      # Boston wins by 5, covers -3
        self.assertEqual(r("spreads", "Boston Celtics", -3.0, event(100, 103)), "Push")
        self.assertEqual(r("spreads", "Boston Celtics", -3.0, event(100, 101)), "Miss")
        self.assertEqual(r("spreads", "New York Knicks", 3.5, event(100, 103)), "Hit")
        self.assertEqual(r("totals", "Over", 205.5, event(100, 106)), "Hit")
        self.assertEqual(r("totals", "Under", 205.5, event(100, 106)), "Miss")
        self.assertEqual(r("totals", "Over", 206.0, event(100, 106)), "Push")
        self.assertEqual(r("h2h", "Boston Celtics", None, event(100, 99)), "Miss")
        self.assertEqual(r("h2h", "Draw", None, event(100, 100)), "Hit")
        self.assertIsNone(r("spreads", "Somebody Else", -3, event(100, 99)))
        self.assertIsNone(r("spreads", "Boston Celtics", -3, {"home_team": "a", "away_team": "b", "scores": None}))

    def test_grade_only_completed_events_at_signal_line(self):
        log = self.logged()
        log.loc[0, "LAST_LINE"] = -4.0
        graded, n = al.grade(log, [event(100, 105, done=False)], LATER)
        self.assertEqual((n, graded.iloc[0]["STATUS"]), (0, "Pending"))
        graded, n = al.grade(log, [event(100, 105)], LATER)
        self.assertEqual((n, graded.iloc[0]["RESULT"], graded.iloc[0]["STATUS"], graded.iloc[0]["CLV"]), (1, "Hit", "Graded", 1.0))
        again, n = al.grade(graded, [event(100, 90)], LATER)                # already graded: untouched
        self.assertEqual((n, again.iloc[0]["RESULT"]), (0, "Hit"))


class TestSummary(unittest.TestCase):
    def make(self, hits, misses, tier="LEAN"):
        rows = [{"SIGNAL_ID": f"{tier}{i}", "TIER": tier, "MARKET": "spreads", "STATUS": "Graded", "RESULT": "Hit" if i < hits else "Miss",
                 "CLV": 1.0 if i % 2 == 0 else -1.0} for i in range(hits + misses)]
        return al.normalize(pd.DataFrame(rows))

    def test_wilson(self):
        lo, hi = al.wilson(60, 100)
        self.assertTrue(50 < lo < 60 < hi < 70)
        self.assertTrue(np.isnan(al.wilson(0, 0)[0]))

    def test_summary_by_tier(self):
        s = al.summary(self.make(30, 20), "TIER")
        self.assertEqual((s.iloc[0]["GRADED"], s.iloc[0]["HIT_%"]), (50.0, 60.0))
        self.assertEqual(s.iloc[0]["BEAT_CLOSE_%"], 50.0)

    def test_verdict_cautious_when_small_and_clear_when_large(self):
        self.assertIn("Too early", al.verdict(self.make(6, 4))[0])
        self.assertIn("No signals", al.verdict(al.empty())[0])
        big_good = " ".join(al.verdict(self.make(180, 100)))
        self.assertIn("above the 52.4% break-even", big_good)
        big_bad = " ".join(al.verdict(self.make(100, 180)))
        self.assertIn("clearly below", big_bad)
        mid = " ".join(al.verdict(self.make(30, 22)))
        self.assertIn("can't be told apart", mid)


if __name__ == "__main__":
    unittest.main()
