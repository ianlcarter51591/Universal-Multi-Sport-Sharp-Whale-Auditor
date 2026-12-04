"""
Pinnacle price check: is DraftKings paying more than the sharpest book says a side is worth?

This is the Auditor's main signal (the five whale checks are now context). It is the same idea that has held up in the
NBA prop app: trust Pinnacle's price, and bet DraftKings only when it is better than Pinnacle's fair price.

Math
----
Pinnacle fair chance (multiplicative devig of Pinnacle's two-way market):
    q_pin(side) = implied(price_pin(side)) / sum over Pinnacle's sides of implied(price_pin(.))
If DraftKings hangs a different spread / total than Pinnacle (within MAX_LINE_DIFF points), q_pin is moved by the value
of the half points DraftKings gives you (HALF_POINT_PP, win-chance points per half point; NFL / college football spreads
use more for half points touching 3 and 7):
    p_fair = clip(q_pin + sum over half-point steps of value(step) * sign(better), 0.01, 0.99)
    better (points DraftKings' number is better for this side):  spreads  dk_line - pin_line
                                                                 Over     pin_total - dk_total      Under  dk_total - pin_total
Sports with no half-point table (NHL, MLB, soccer) are only compared at the same line.
    PIN_EV_%  = 100 * (p_fair * decimal(price_DK) - 1)      what a 1-unit bet at DraftKings is worth if Pinnacle is right
    GAP_PP    = 100 * (p_fair - q_dk)                       how much higher Pinnacle rates the side than DraftKings does (no-vig)
Verdict:    PLAY  PIN_EV_% >= PLAY_EV   (DraftKings beats Pinnacle's fair price by enough to cover noise)
            THIN  0 <= PIN_EV_% < PLAY_EV (fair or slightly better: not worth it alone)
            ''    anything else, or no Pinnacle price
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
PLAY_EV = 1.0
MAX_LINE_DIFF = 1.5
# win-chance points per half point: (spreads, totals); spreads in football get extra value around 3 and 7 (KEY_HALF_POINT)
HALF_POINT_PP: Dict[str, Tuple[float, float]] = {
    "NFL": (1.5, 1.5), "NCAA Football": (1.3, 1.2), "NBA": (1.4, 1.2), "NCAA Basketball": (1.5, 1.2),
}
KEY_HALF_POINT: Dict[str, Dict[float, float]] = {"NFL": {3.0: 4.0, 7.0: 2.5}, "NCAA Football": {3.0: 3.0, 7.0: 2.0}}
EMPTY: Dict[str, Any] = {"PIN_LINE": None, "PIN_PRICE": None, "PIN_FAIR_%": None, "DK_FAIR_%": None, "GAP_PP": None,
                         "PIN_EV_%": None, "NUMBER_PTS": None, "PLAY": ""}


def decimal_odds(american: Any) -> float:
    """Decimal odds of an American price (nan if invalid)."""
    p = implied_prob(american)
    return float("nan") if not np.isfinite(p) or p <= 0 else 1.0 / p


def pinnacle(game: Mapping[str, Any]) -> Optional[Mapping[str, Any]]:
    """Pinnacle's bookmaker entry for a game, or None."""
    return next((b for b in game.get("bookmakers", []) if b.get("key") == PIN_KEY), None)


def _market(book: Optional[Mapping[str, Any]], market: str) -> Optional[Mapping[str, Any]]:
    return None if book is None else next((m for m in book.get("markets", []) if m.get("key") == market), None)


def _novig_all(outcomes: Sequence[Mapping[str, Any]]) -> Optional[np.ndarray]:
    """No-vig chances of every outcome of one book's market (None when a price is unreadable or fewer than 2 sides)."""
    imp = np.array([implied_prob(o.get("price")) for o in outcomes], dtype=float)
    if len(imp) < 2 or not np.isfinite(imp).all() or imp.sum() <= 0:
        return None
    return imp / imp.sum()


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


def _fair(game: Mapping[str, Any], market: str, selection: str, dk_line: Any, league: str) -> Optional[Tuple[float, Any, Any, float]]:
    """(Pinnacle fair chance 0-1 at DraftKings' line, Pinnacle line, Pinnacle price, points better) or None."""
    m = _market(pinnacle(game), market)
    if m is None:
        return None
    outs = m.get("outcomes", [])
    q_pin = _novig_all(outs)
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
             dk_outcomes: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """PIN_LINE, PIN_PRICE, PIN_FAIR_%, DK_FAIR_%, GAP_PP, PIN_EV_%, NUMBER_PTS, PLAY for one DraftKings selection."""
    out = dict(EMPTY)
    f = _fair(game, market, selection, dk_line, league)
    if f is None:
        return out
    p, pin_line, pin_price, better = f
    dec = decimal_odds(dk_price)
    q_dk_all = _novig_all(dk_outcomes)
    dk_side = next((i for i, o in enumerate(dk_outcomes) if o.get("name") == selection), None)
    q_dk = float(q_dk_all[dk_side]) if q_dk_all is not None and dk_side is not None else float("nan")
    ev = 100.0 * (p * dec - 1.0) if np.isfinite(dec) else float("nan")
    out.update({"PIN_LINE": pin_line, "PIN_PRICE": pin_price, "PIN_FAIR_%": round(100.0 * p, 1),
                "DK_FAIR_%": None if not np.isfinite(q_dk) else round(100.0 * q_dk, 1),
                "GAP_PP": None if not np.isfinite(q_dk) else round(100.0 * (p - q_dk), 1),
                "PIN_EV_%": None if not np.isfinite(ev) else round(ev, 1),
                "NUMBER_PTS": round(better, 1) if market in ("spreads", "totals") else None,
                "PLAY": "" if not np.isfinite(ev) else "PLAY" if ev >= PLAY_EV else "THIN" if ev >= 0 else ""})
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
    """PLAY rows first, best value first; ties go to Pinnacle moving toward the side, then the whale money gap."""
    if all_sides is None or all_sides.empty or "PIN_EV_%" not in all_sides.columns:
        return pd.DataFrame(columns=getattr(all_sides, "columns", []))
    d = all_sides[all_sides["PLAY"].isin(["PLAY", "THIN"])].copy()
    d["_p"] = d["PLAY"].eq("PLAY").astype(int)
    d["_steam"] = (pd.to_numeric(d.get("PIN_TOWARD"), errors="coerce").fillna(0) > 0).astype(int)
    d["_ev"] = pd.to_numeric(d["PIN_EV_%"], errors="coerce")
    d["_gap"] = pd.to_numeric(d.get("GAP"), errors="coerce").fillna(0)
    d = d.sort_values(["_p", "_ev", "_steam", "_gap"], ascending=False)
    return d.drop(columns=["_p", "_steam", "_ev", "_gap"]).reset_index(drop=True)


def play_label(row: Mapping[str, Any]) -> str:
    """'🔥 PLAY + steam', '💰 PLAY', '➖ THIN' or ''."""
    p = row.get("PLAY", "")
    steam = pd.notna(row.get("PIN_TOWARD")) and float(row.get("PIN_TOWARD") or 0) > 0
    return {"PLAY": "🔥 PLAY + steam" if steam else "💰 PLAY", "THIN": "➖ THIN"}.get(p, "")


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
