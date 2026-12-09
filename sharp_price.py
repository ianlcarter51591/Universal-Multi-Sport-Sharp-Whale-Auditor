"""
Pinnacle price check: is DraftKings paying more than the sharpest book says a side is worth?

This is the Auditor's main signal (the five whale checks are now context). It is the same idea that has held up in the
NBA prop app: trust Pinnacle's price, and bet DraftKings only when it is better than Pinnacle's fair price.

Math
----
Pinnacle fair chance (Shin devig of Pinnacle's market; the old rule used the multiplicative split, kept as PLAY_OLD):
    multiplicative  q(side) = imp(side) / sum(imp)            spreads the margin evenly, so it over-rates long shots
    Shin            q(side) = (sqrt(z^2 + 4 (1 - z) imp(side)^2 / S) - z) / (2 (1 - z)),  S = sum(imp), z solved so sum(q) = 1
                    (books load more margin on the long shot; Shin takes it back from there: a +400 dog drops ~1 point)
If DraftKings hangs a different spread / total than Pinnacle (within MAX_LINE_DIFF points), q_pin is moved by the value
of the half points DraftKings gives you (HALF_POINT_PP, win-chance points per half point; NFL / college football spreads
use more for half points touching 3 and 7):
    p_fair = clip(q_pin + sum over half-point steps of value(step) * sign(better), 0.01, 0.99)
    better (points DraftKings' number is better for this side):  spreads  dk_line - pin_line
                                                                 Over     pin_total - dk_total      Under  dk_total - pin_total
Sports with no half-point table (NHL, MLB, soccer) are only compared at the same line.
    PIN_EV_%  = 100 * (p_fair * decimal(price_DK) - 1)      what a 1-unit bet at DraftKings is worth if Pinnacle is right
    GAP_PP    = 100 * (p_fair - q_dk)                       how much higher Pinnacle rates the side than DraftKings does (no-vig)
Bet size: full Kelly fraction of bankroll for the edge, which grows with value and shrinks with the price's variance:
    KELLY_% = 100 * (p_fair * dec - 1) / (dec - 1) = PIN_EV_% / (dec - 1)
    (1% EV at -110 is a 1.1% Kelly; 1.5% EV at +425 is only 0.35%: the same EV on a long shot is mostly noise)
    STAKE_U = KELLY_% / UNIT_KELLY rounded to quarter units, between 1/4 and 1 unit
Verdict (PLAY), in order:
    ''        no Pinnacle price, or PIN_EV_% < 0
    THIN      KELLY_% < MIN_KELLY                                       (fair or slightly better: not worth a bet)
    THIN MKT  Pinnacle's margin (overround) > MAX_PIN_MARGIN %          (Pinnacle isn't taking real money on it yet: small games)
    EARLY     more than WINDOW_HOURS[league] before the start          (Pinnacle's early number is soft: re-check closer)
    SPLIT     3+ reference books (market_edge consensus, Pinnacle x3) and DraftKings is NOT a value against them
    PLAY      everything passes
PLAY_OLD keeps the old rule (multiplicative devig, PIN_EV_% >= 1) so the Signal log can grade old vs new side by side.
PIN_TOWARD (from the saved Pinnacle line history, same units as the whale board: points, or probability points for
moneylines): positive = Pinnacle has moved toward this side since the app first saw it. A PLAY with Pinnacle moving its
way is the strongest kind (DraftKings is slow to follow a sharp move).
Closing value (graded picks): CLV_EV_% = 100 * (Pinnacle fair chance at the signal line, last reading before the start
* decimal(signal price) - 1). Positive on average = the picks beat the sharpest closing price, the best early sign of a
real edge (it shows up long before win / loss does).
"""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from line_history import COLUMNS as HIST_COLUMNS, implied_prob, movement, rows_from_games

PIN_KEY = "pinnacle"
PIN_HISTORY_NAME = "auditor_pin_history.csv"
PLAY_EV = 1.0                 # old rule: EV cutoff (multiplicative devig)
MAX_LINE_DIFF = 1.5
DEVIG = "shin"
MIN_KELLY = 1.0               # % of bankroll (full Kelly) needed for a PLAY: = 1.1% EV at -110
UNIT_KELLY = 4.0              # full-Kelly % that earns 1 unit (quarter-Kelly-ish staking), floor 1/4 unit
MAX_PIN_MARGIN = 4.5          # % overround above which Pinnacle's market is too thin to trust
WINDOW_HOURS: Dict[str, float] = {"NFL": 48.0, "NCAA Football": 48.0, "NBA": 12.0, "NCAA Basketball": 12.0, "NHL": 12.0, "MLB": 12.0}
DEFAULT_WINDOW_HOURS = 24.0
CONS_MIN_BOOKS = 3
# Exactly 10 keys = the same 1 credit per market as DraftKings + Pinnacle (The Odds API bills per 10 bookmakers)
CONSENSUS_BOOKS = ("draftkings", "pinnacle", "fanduel", "betmgm", "williamhill_us", "betrivers", "fanatics", "espnbet", "betonlineag", "bovada")
# win-chance points per half point: (spreads, totals); spreads in football get extra value around 3 and 7 (KEY_HALF_POINT)
HALF_POINT_PP: Dict[str, Tuple[float, float]] = {
    "NFL": (1.5, 1.5), "NCAA Football": (1.3, 1.2), "NBA": (1.4, 1.2), "NCAA Basketball": (1.5, 1.2),
}
KEY_HALF_POINT: Dict[str, Dict[float, float]] = {"NFL": {3.0: 4.0, 7.0: 2.5}, "NCAA Football": {3.0: 3.0, 7.0: 2.0}}
EMPTY: Dict[str, Any] = {"PIN_LINE": None, "PIN_PRICE": None, "PIN_FAIR_%": None, "DK_FAIR_%": None, "GAP_PP": None,
                         "PIN_EV_%": None, "NUMBER_PTS": None, "PLAY": "", "KELLY_%": None, "STAKE_U": None, "PIN_MARGIN_%": None,
                         "HOURS_TO_START": None, "PIN_EV_OLD_%": None, "PLAY_OLD": "", "WHY": ""}
VERDICT_ORDER = {"PLAY": 5, "EARLY": 4, "SPLIT": 3, "THIN MKT": 2, "THIN": 1}


def decimal_odds(american: Any) -> float:
    """Decimal odds of an American price (nan if invalid)."""
    p = implied_prob(american)
    return float("nan") if not np.isfinite(p) or p <= 0 else 1.0 / p


def pinnacle(game: Mapping[str, Any]) -> Optional[Mapping[str, Any]]:
    """Pinnacle's bookmaker entry for a game, or None."""
    return next((b for b in game.get("bookmakers", []) if b.get("key") == PIN_KEY), None)


def _market(book: Optional[Mapping[str, Any]], market: str) -> Optional[Mapping[str, Any]]:
    return None if book is None else next((m for m in book.get("markets", []) if m.get("key") == market), None)


def devig(imp: np.ndarray, method: str = DEVIG) -> np.ndarray:
    """No-vig chances from implied chances: 'mult' (proportional), 'power' (imp^k, sum 1) or 'shin' (see module docstring)."""
    imp = np.asarray(imp, dtype=float)
    s = imp.sum()
    if method == "mult" or s <= 1.0 + 1e-9:
        return imp / s
    if method == "power":
        lo, hi = 1.0, 10.0
        for _ in range(80):
            k = 0.5 * (lo + hi)
            lo, hi = (k, hi) if (imp ** k).sum() > 1.0 else (lo, k)
        q = imp ** (0.5 * (lo + hi))
        return q / q.sum()
    shin = lambda z: (np.sqrt(z * z + 4.0 * (1.0 - z) * imp * imp / s) - z) / (2.0 * (1.0 - z))
    lo, hi = 0.0, 0.4
    for _ in range(80):                                                    # sum(shin(z)) falls as z grows
        z = 0.5 * (lo + hi)
        lo, hi = (z, hi) if shin(z).sum() > 1.0 else (lo, z)
    q = shin(0.5 * (lo + hi))
    return q / q.sum()


def _novig_all(outcomes: Sequence[Mapping[str, Any]], method: str = DEVIG) -> Optional[np.ndarray]:
    """No-vig chances of every outcome of one book's market (None when a price is unreadable or fewer than 2 sides)."""
    imp = np.array([implied_prob(o.get("price")) for o in outcomes], dtype=float)
    if len(imp) < 2 or not np.isfinite(imp).all() or imp.sum() <= 0:
        return None
    return devig(imp, method)


def margin_pct(outcomes: Sequence[Mapping[str, Any]]) -> Optional[float]:
    """A book's overround in % (sum of implied chances - 1), None when unreadable."""
    imp = np.array([implied_prob(o.get("price")) for o in outcomes], dtype=float)
    return None if len(imp) < 2 or not np.isfinite(imp).all() else float(100.0 * (imp.sum() - 1.0))


def better_points(market: str, selection: str, dk_line: float, pin_line: float) -> float:
    """Points by which DraftKings' number is better for this side than Pinnacle's (negative = worse)."""
    if market == "spreads":
        return float(dk_line) - float(pin_line)
    over = str(selection).strip().lower().endswith("over")
    return float(pin_line) - float(dk_line) if over else float(dk_line) - float(pin_line)


def half_point_value(league: str, market: str, pin_line: float, better: float) -> Optional[float]:
    """Win-chance (fraction) gained from `better` points vs Pinnacle's line, or None when this league / market has no
    half-point table. Walks Pinnacle's number toward DraftKings' in half points; a football spread step that lands on or
    leaves 3 or 7 is worth KEY_HALF_POINT instead of the base value."""
    if league not in HALF_POINT_PP or market not in ("spreads", "totals"):
        return None
    base = HALF_POINT_PP[league][0 if market == "spreads" else 1]
    steps = int(round(abs(better) / 0.5))
    if steps == 0:
        return 0.0
    path = float(pin_line) + np.sign(better) * 0.5 * np.arange(steps + 1)
    ends = np.abs(np.vstack([path[:-1], path[1:]]))
    vals = np.full(steps, base, dtype=float)
    for k, v in (KEY_HALF_POINT.get(league, {}) if market == "spreads" else {}).items():
        vals = np.where(np.isclose(ends, k).any(axis=0), np.maximum(vals, v), vals)
    return float(np.sign(better) * vals.sum() / 100.0)


def _fair(game: Mapping[str, Any], market: str, selection: str, dk_line: Any, league: str,
          method: str = DEVIG) -> Optional[Tuple[float, Any, Any, float]]:
    """(Pinnacle fair chance 0-1 at DraftKings' line, Pinnacle line, Pinnacle price, points better) or None."""
    m = _market(pinnacle(game), market)
    if m is None:
        return None
    outs = m.get("outcomes", [])
    q_pin = _novig_all(outs, method)
    side = next((i for i, o in enumerate(outs) if o.get("name") == selection), None)
    if q_pin is None or side is None:
        return None
    pin_line, pin_price = outs[side].get("point"), outs[side].get("price")
    p, better = float(q_pin[side]), 0.0
    if market in ("spreads", "totals"):
        try:
            better = better_points(market, selection, float(dk_line), float(pin_line))
        except (TypeError, ValueError):
            return None
        if abs(better) > MAX_LINE_DIFF + 1e-9:
            return None
        if abs(better) > 1e-9:
            adj = half_point_value(league, market, float(pin_line), better)
            if adj is None:
                return None
            p = float(np.clip(p + adj, 0.01, 0.99))
    return p, pin_line, pin_price, better


def evaluate(game: Mapping[str, Any], market: str, selection: str, dk_line: Any, dk_price: Any, league: str,
             dk_outcomes: Sequence[Mapping[str, Any]], now: Optional[pd.Timestamp] = None) -> Dict[str, Any]:
    """PIN_LINE, PIN_PRICE, PIN_FAIR_%, DK_FAIR_%, GAP_PP, PIN_EV_%, NUMBER_PTS, KELLY_%, STAKE_U, PIN_MARGIN_%, HOURS_TO_START,
    PIN_EV_OLD_% / PLAY_OLD (old rule) and a first-pass PLAY for one DraftKings selection. finalize() adds the consensus check."""
    out = dict(EMPTY)
    f = _fair(game, market, selection, dk_line, league)
    if f is None:
        return out
    p, pin_line, pin_price, better = f
    dec = decimal_odds(dk_price)
    f_old = _fair(game, market, selection, dk_line, league, "mult")
    ev_old = 100.0 * (f_old[0] * dec - 1.0) if f_old is not None and np.isfinite(dec) else float("nan")
    m = _market(pinnacle(game), market)
    marg = margin_pct(m.get("outcomes", [])) if m else None
    start = pd.to_datetime(game.get("commence_time"), utc=True, errors="coerce")
    hours = (start - now).total_seconds() / 3600.0 if now is not None and pd.notna(start) else None
    q_dk_all = _novig_all(dk_outcomes)
    dk_side = next((i for i, o in enumerate(dk_outcomes) if o.get("name") == selection), None)
    q_dk = float(q_dk_all[dk_side]) if q_dk_all is not None and dk_side is not None else float("nan")
    ev = 100.0 * (p * dec - 1.0) if np.isfinite(dec) else float("nan")
    out.update({"PIN_LINE": pin_line, "PIN_PRICE": pin_price, "PIN_FAIR_%": round(100.0 * p, 1),
                "DK_FAIR_%": None if not np.isfinite(q_dk) else round(100.0 * q_dk, 1),
                "GAP_PP": None if not np.isfinite(q_dk) else round(100.0 * (p - q_dk), 1),
                "PIN_EV_%": None if not np.isfinite(ev) else round(ev, 1),
                "NUMBER_PTS": round(better, 1) if market in ("spreads", "totals") else None,
                "PIN_MARGIN_%": None if marg is None else round(marg, 1), "HOURS_TO_START": None if hours is None else round(hours, 1),
                "PIN_EV_OLD_%": None if not np.isfinite(ev_old) else round(ev_old, 1),
                "PLAY_OLD": "" if not np.isfinite(ev_old) else "PLAY" if ev_old >= PLAY_EV else "THIN" if ev_old >= 0 else ""})
    if np.isfinite(ev) and dec > 1.0:
        kelly = ev / (dec - 1.0)
        out["KELLY_%"] = round(kelly, 2)
        out["STAKE_U"] = float(np.clip(np.round(kelly / UNIT_KELLY * 4.0) / 4.0, 0.25, 1.0))
    return finalize(out, league)


def finalize(row: Mapping[str, Any], league: str) -> Dict[str, Any]:
    """The PLAY verdict and WHY from KELLY_%, PIN_MARGIN_%, HOURS_TO_START and (when present) the market consensus REF_BOOKS /
    VS_MKT_EV_% (market_edge). Re-run it after the consensus columns are merged in."""
    out = dict(row)
    ev, kelly = out.get("PIN_EV_%"), out.get("KELLY_%")
    if ev is None or kelly is None or not np.isfinite(float(ev)) or float(ev) < 0:
        out.update(PLAY="", WHY="")
        return out
    marg, hours = out.get("PIN_MARGIN_%"), out.get("HOURS_TO_START")
    books, vs = out.get("REF_BOOKS"), out.get("VS_MKT_EV_%")
    window = WINDOW_HOURS.get(league, DEFAULT_WINDOW_HOURS)
    if float(kelly) < MIN_KELLY:
        v, why = "THIN", f"Kelly {float(kelly):.2f}% < {MIN_KELLY:g}%: too small an edge for the price"
    elif marg is not None and float(marg) > MAX_PIN_MARGIN:
        v, why = "THIN MKT", f"Pinnacle margin {float(marg):.1f}% > {MAX_PIN_MARGIN:g}%: not a sharp market yet"
    elif hours is not None and float(hours) > window:
        v, why = "EARLY", f"{float(hours):.0f}h to start (> {window:g}h): Pinnacle's early number is soft, re-check closer"
    elif books is not None and pd.notna(books) and int(books) >= CONS_MIN_BOOKS and vs is not None and pd.notna(vs) and float(vs) < 0:
        v, why = "SPLIT", f"{int(books)} books disagree (consensus EV {float(vs):+.1f}%)"
    else:
        v, why = "PLAY", ""
    out.update(PLAY=v, WHY=why)
    if v != "PLAY":
        out["STAKE_U"] = None
    return out


def fair_at(game: Mapping[str, Any], market: str, selection: str, line: Any, league: str) -> Optional[float]:
    """Pinnacle fair chance (0-1) of `selection` at `line` (adjusted for a different number like evaluate), or None."""
    f = _fair(game, market, selection, line, league)
    return None if f is None else f[0]


# --- Pinnacle line history (movement) -----------------------------------------------------------------------------------
def pin_rows(games: Sequence[Mapping[str, Any]], league: str, ts: str) -> pd.DataFrame:
    """Line-history rows from Pinnacle's prices only (same columns as the DraftKings history)."""
    only = [{**g, "bookmakers": [b for b in g.get("bookmakers", []) if b.get("key") == PIN_KEY]} for g in games]
    only = [g for g in only if g["bookmakers"]]
    return rows_from_games(only, league, ts, preferred=PIN_KEY) if only else pd.DataFrame(columns=HIST_COLUMNS)


def pin_toward(pin_history: Optional[pd.DataFrame], game: Mapping[str, Any], market: str, selection: str,
               now: pd.Timestamp) -> Optional[float]:
    """How far Pinnacle has moved TOWARD this side since the app first saw it (positive = toward), or None."""
    m = _market(pinnacle(game), market)
    o = None if m is None else next((o for o in m.get("outcomes", []) if o.get("name") == selection), None)
    if o is None or pin_history is None or pin_history.empty:
        return None
    mv = movement(pin_history, game["id"], market, selection, game["commence_time"], now, o.get("point"), o.get("price"))
    return None if mv.move is None else round(-float(mv.move), 2)


def rank(all_sides: pd.DataFrame) -> pd.DataFrame:
    """PLAY rows first (then EARLY, SPLIT, THIN MKT, THIN), biggest Kelly edge first; ties go to Pinnacle moving toward the side,
    then the whale money gap."""
    if all_sides is None or all_sides.empty or "PIN_EV_%" not in all_sides.columns:
        return pd.DataFrame(columns=getattr(all_sides, "columns", []))
    d = all_sides[all_sides["PLAY"].isin(list(VERDICT_ORDER))].copy()
    d["_p"] = d["PLAY"].map(VERDICT_ORDER).fillna(0)
    d["_steam"] = (pd.to_numeric(d.get("PIN_TOWARD"), errors="coerce").fillna(0) > 0).astype(int)
    d["_ev"] = pd.to_numeric(d["KELLY_%"] if "KELLY_%" in d.columns else d["PIN_EV_%"], errors="coerce")
    d["_gap"] = pd.to_numeric(d.get("GAP"), errors="coerce").fillna(0)
    d = d.sort_values(["_p", "_ev", "_steam", "_gap"], ascending=False)
    return d.drop(columns=["_p", "_steam", "_ev", "_gap"]).reset_index(drop=True)


def play_label(row: Mapping[str, Any]) -> str:
    """'🔥 PLAY + steam', '💰 PLAY', '⏳ EARLY', '⚖️ SPLIT', '🚧 THIN MARKET', '➖ THIN' or ''."""
    p = row.get("PLAY", "")
    steam = pd.notna(row.get("PIN_TOWARD")) and float(row.get("PIN_TOWARD") or 0) > 0
    return {"PLAY": "🔥 PLAY + steam" if steam else "💰 PLAY", "EARLY": "⏳ EARLY", "SPLIT": "⚖️ SPLIT",
            "THIN MKT": "🚧 THIN MARKET", "THIN": "➖ THIN"}.get(p, "")


BEST_MAX = 5
BEST_PER_GAME = 1


def best_bets(sides: pd.DataFrame, n: int = BEST_MAX) -> pd.DataFrame:
    """Today's best bets: PLAY rows only, biggest Kelly first, one per game (a spread and a moneyline on the same team are one
    bet), at most `n`."""
    if sides is None or sides.empty or "PLAY" not in sides.columns:
        return pd.DataFrame(columns=getattr(sides, "columns", []))
    d = sides[sides["PLAY"].eq("PLAY")].copy()
    if d.empty:
        return d
    d["_k"] = pd.to_numeric(d["KELLY_%"], errors="coerce")
    d = d.sort_values("_k", ascending=False).drop_duplicates("EVENT_ID", keep="first").head(n)
    return d.drop(columns="_k").reset_index(drop=True)


def update_pin_close(signals: pd.DataFrame, games: Sequence[Mapping[str, Any]], league: str, now: pd.Timestamp) -> pd.DataFrame:
    """Refresh LAST_PIN_FAIR (Pinnacle's fair chance at each pending pick's SIGNAL line) for games that haven't started."""
    if signals is None or signals.empty or not games:
        return signals
    log = signals.copy()
    by_id = {str(g.get("id")): g for g in games}
    start = pd.to_datetime(log["COMMENCE"], utc=True, errors="coerce")
    live = log["STATUS"].eq("Pending") & (start > now) & log["EVENT_ID"].astype(str).isin(by_id) & log["LEAGUE"].astype(str).eq(league)
    for i in log.index[live]:
        f = fair_at(by_id[str(log.at[i, "EVENT_ID"])], str(log.at[i, "MARKET"]), str(log.at[i, "SELECTION"]), log.at[i, "SIG_LINE"], league)
        if f is not None:
            log.at[i, "LAST_PIN_FAIR"] = round(100.0 * f, 2)
    return log
