"""Tests for scoring.py (five checks, tiers, noise filters, pair warning)."""
import unittest

import scoring as sc
from line_history import Movement


def mv(move, early=None, late=None, in_closing=False, hours=10.0, open_line=-3.0):
    return Movement(True, 3, "t", open_line, move, early, late, in_closing, hours)


def run(ticket=25.0, handle=70.0, move=-2.0, market="totals", line=221.5, ctx=None, m=None, **kw):
    return sc.score_selection("NBA", market, line, ticket, handle, m if m is not None else mv(move, **kw), None, ctx or sc.Context(price=-110.0))


def results(r):
    return {row["Check"].split(".")[0]: row["Result"] for row in r.rows}


class TestHelpers(unittest.TestCase):
    def test_money_and_size_strength(self):
        self.assertEqual(sc.money_strength(50, 55), 0.0)
        self.assertEqual(sc.money_strength(30, 65), 1.0)
        self.assertAlmostEqual(sc.money_strength(30, 50), 0.5)
        self.assertEqual(sc.size_strength(1.0), 0.0)
        self.assertAlmostEqual(sc.size_strength(1.5), 0.5)
        self.assertEqual(sc.size_strength(4.0), 1.0)
        self.assertIsNone(sc.size_strength(None))

    def test_relative_bet_size(self):
        self.assertAlmostEqual(sc.relative_bet_size(30, 62, 70, 38), (62 / 30) / (38 / 70))
        self.assertIsNone(sc.relative_bet_size(0, 10, 50, 50))
        self.assertEqual(sc.relative_bet_size(30, 62, 70, 0), float("inf"))

    def test_crossed_key(self):
        keys = (3, 4, 5, 7, 10)
        self.assertTrue(sc.crossed_key(-2.5, -3.5, keys))          # across 3
        self.assertTrue(sc.crossed_key(-2.5, -3.0, keys))          # onto 3
        self.assertTrue(sc.crossed_key(3.5, 2.5, keys))            # underdog +3.5 -> +2.5 crosses +3
        self.assertFalse(sc.crossed_key(-3.5, -2.5, keys))         # moved away
        self.assertFalse(sc.crossed_key(-3.5, -3.5, keys))
        self.assertFalse(sc.crossed_key(None, -3.5, keys))

    def test_pair_warning(self):
        self.assertIsNone(sc.pair_warning([30, 70], [62, 38]))
        self.assertIn("add up to", sc.pair_warning([30, 55], [62, 38]))
        self.assertIsNone(sc.pair_warning([30, 40, 30], [30, 40, 30]))


class TestChecks(unittest.TestCase):
    def test_all_five_yes(self):
        r = run(ctx=sc.Context(price=-110.0, persistence=True))
        self.assertEqual(r.points, 5)
        self.assertEqual(set(results(r).values()), {sc.YES})
        self.assertEqual(r.score, 5.0)

    def test_money_only_is_two_of_five_and_unknowns_are_labelled(self):
        r = sc.score_selection("NBA", "totals", 221.5, 20.0, 80.0, None)
        self.assertEqual(r.points, 2)
        res = results(r)
        self.assertEqual((res["1"], res["2"], res["3"], res["4"], res["5"]), (sc.YES, sc.YES, sc.UNKNOWN, sc.UNKNOWN, sc.UNKNOWN))

    def test_check_four_is_no_without_a_money_signal(self):
        r = run(ticket=48.0, handle=52.0)
        self.assertEqual(results(r)["4"], sc.NO)

    def test_check_three_threshold(self):
        self.assertEqual(results(run(move=-0.5))["3"], sc.NO)
        self.assertEqual(results(run(move=-1.0))["3"], sc.YES)
        self.assertEqual(results(sc.score_selection("NBA", "h2h", None, 55, 85, mv(-3.0)))["3"], sc.YES)      # 3 prob. points on a moneyline
        self.assertEqual(results(sc.score_selection("NBA", "h2h", None, 55, 85, mv(-1.0)))["3"], sc.NO)

    def test_check_five_tells(self):
        self.assertEqual(results(run(ticket=55.0, handle=85.0, move=-2.0, early=0.0, late=0.0))["5"], sc.NO)         # public side, nothing timed
        self.assertEqual(results(run(ticket=55.0, handle=85.0, move=-2.0, early=-1.0, late=0.0))["5"], sc.YES)       # early move toward
        self.assertEqual(results(run(ticket=55.0, handle=85.0, move=-2.0, early=0.0, late=-1.0, in_closing=True))["5"], sc.YES)
        spread = sc.score_selection("NBA", "spreads", -3.5, 55.0, 85.0, mv(-1.5, early=0.0, late=0.0, open_line=-2.0))
        self.assertEqual(results(spread)["5"], sc.YES)                                                               # crossed the 3
        self.assertEqual(results(sc.score_selection("NBA", "totals", 221.5, 55.0, 85.0, mv(-2.0)))["5"], sc.UNKNOWN) # timing not measurable yet

    def test_rows_and_filters_shape(self):
        r = run()
        self.assertEqual((len(r.rows), len(r.filters)), (5, 6))
        self.assertEqual([row["Check"][0] for row in r.rows], list("12345"))


class TestTiers(unittest.TestCase):
    def test_no_splits_is_no_data(self):
        self.assertEqual(sc.score_selection("NBA", "spreads", -3.5, None, None, mv(-2.0)).tier, "NO DATA")

    def test_money_alone_is_lean_and_says_what_is_missing(self):
        r = sc.score_selection("NBA", "totals", 221.5, 20.0, 80.0, None)
        self.assertEqual(r.tier, "LEAN")
        self.assertTrue(any("To become SHARP it needs" in n for n in r.notes))
        self.assertTrue(r.needs)

    def test_sharp_needs_checks_1_3_4_and_5(self):
        held = sc.Context(price=-110.0, persistence=True)
        self.assertEqual(run(ctx=held).tier, "SHARP")
        self.assertEqual(run(ctx=sc.Context(price=-110.0, persistence=None)).tier, "LEAN")                     # not held yet
        self.assertEqual(run(ticket=55.0, handle=85.0, ctx=held, early=0.0, late=0.0).tier, "LEAN")            # no tell
        self.assertEqual(run(move=-0.4, ctx=held).tier, "LEAN")                                               # line barely moved

    def test_sharp_has_nothing_left_to_need(self):
        r = run(ctx=sc.Context(price=-110.0, persistence=True))
        self.assertEqual((r.tier, r.needs), ("SHARP", []))

    def test_money_with_the_line_against_it_is_pass(self):
        r = run(move=+2.0, ctx=sc.Context(price=-110.0, persistence=True))
        self.assertEqual(r.tier, "PASS")
        self.assertTrue(any("other way" in n for n in r.notes))

    def test_small_gap_passes(self):
        self.assertEqual(run(ticket=48.0, handle=52.0, move=0.0).tier, "PASS")

    def test_manual_move_used_only_without_history(self):
        r = sc.score_selection("NBA", "totals", 221.5, 25.0, 70.0, None, manual_move=-2.0)
        self.assertEqual(r.toward, 2.0)
        self.assertTrue(any("typed in" in n for n in r.notes))
        r = sc.score_selection("NBA", "totals", 221.5, 25.0, 70.0, mv(-1.0), manual_move=-5.0)
        self.assertEqual(r.toward, 1.0)

    def test_tie_break_strength_orders_equal_checks(self):
        a = sc.score_selection("NBA", "totals", 221.5, 30.0, 62.0, None)
        b = sc.score_selection("NBA", "totals", 221.5, 60.0, 76.0, None)
        self.assertEqual(a.points, b.points)
        self.assertGreater(a.money, b.money)


class TestFilters(unittest.TestCase):
    def test_longshot_price_is_filtered(self):
        r = run(market="h2h", ctx=sc.Context(price=5000.0))
        self.assertEqual(r.tier, "FILTERED")
        self.assertIn("outside", r.blocked[0])
        self.assertEqual(run(market="h2h", ctx=sc.Context(price=-250.0)).tier, "LEAN")
        self.assertEqual(run().tier, "LEAN")

    def test_tiny_ticket_share_is_filtered(self):
        r = run(ticket=8.0, handle=50.0)
        self.assertEqual(r.tier, "FILTERED")
        self.assertIn("handful of bets", r.blocked[0])

    def test_half_posted_splits_are_filtered(self):
        self.assertEqual(run(ctx=sc.Context(price=-110.0, degenerate=True)).tier, "FILTERED")
        self.assertEqual(run(ctx=sc.Context(price=-110.0, pair_bad=True)).tier, "FILTERED")

    def test_unstable_signal_is_filtered_but_unknown_is_not(self):
        self.assertEqual(run(ctx=sc.Context(price=-110.0, persistence=False)).tier, "FILTERED")
        self.assertEqual(run(ctx=sc.Context(price=-110.0, persistence=None)).tier, "LEAN")

    def test_close_to_start_and_news(self):
        self.assertEqual(run(hours=0.2).tier, "FILTERED")
        self.assertEqual(run(ctx=sc.Context(price=-110.0, news=True)).tier, "FILTERED")

    def test_filters_do_not_relabel_picks_that_were_never_candidates(self):
        r = run(ticket=48.0, handle=50.0, market="h2h", move=0.0, ctx=sc.Context(price=5000.0))
        self.assertEqual(r.tier, "PASS")
        self.assertTrue(any(f["Status"].startswith("⛔") for f in r.filters))

    def test_no_data_is_not_filtered(self):
        self.assertEqual(sc.score_selection("NBA", "h2h", None, None, None, None, None, sc.Context(price=5000.0)).tier, "NO DATA")


if __name__ == "__main__":
    unittest.main()
