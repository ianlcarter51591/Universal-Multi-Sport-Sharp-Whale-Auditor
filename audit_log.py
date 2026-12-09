"""
Signal log: does the Auditor's "LEAN / SHARP" actually beat the market?

Every LEAN or SHARP pick found by a board scan is saved once, with the line and price at that moment (SIG_*). Each later
scan before the game refreshes LAST_* (the last line the app saw, used as the closing line). After the game:
  CLV     = -(movement from the signal line to the closing line), in the selection's frame (see line_history):
            positive = you would have beaten the close; spreads/totals in points, h2h in probability points.
  RESULT  = graded at the SIGNAL line from The Odds API scores: Hit / Miss / Push.
Hit rate gets a 95% Wilson interval; below MIN_GRADED picks everything is labelled "too early". At -110 a bettor needs
52.4% to break even.
PLAY picks (sharp_price: DraftKings' price beats Pinnacle's fair price) are logged as their own rows (TIER = PLAY, id ends
in |PLAY) at the line and price when they first showed up, with PIN_EV (value at that moment) and PIN_FAIR. Before the game
LAST_PIN_FAIR tracks Pinnacle's fair chance at the signal line; after it starts
  CLV_EV  = 100 * (LAST_PIN_FAIR / 100 * decimal(SIG_PRICE) - 1): positive = the bet beat Pinnacle's closing price.
Limit: the "closing line" is only the last line this app saw, so it is only as good as how often the app was opened.
"""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from line_history import toward_move

SIGNALS_NAME = "auditor_signals.csv"
COLUMNS = ["SIGNAL_ID", "FIRST_SEEN", "LEAGUE", "EVENT_ID", "GAME", "COMMENCE", "MARKET", "SELECTION", "TIER", "SCORE", "TICKETS", "HANDLE",
           "SIG_LINE", "SIG_PRICE", "LAST_TS", "LAST_LINE", "LAST_PRICE", "STATUS", "RESULT", "CLV", "OFF_EV", "OFF_MARKET", "FLAGS", "LOGGED_BY",
           "PIN_EV", "PIN_FAIR", "LAST_PIN_FAIR", "CLV_EV", "PLAY_RULE", "KELLY", "STAKE_U", "WHY"]
CHECK_NAMES = ("1. Money gap", "2. Bigger bets", "3. Line moved", "4. Held 30 min", "5. Market tell")
SIGNAL_TIERS = ("LEAN", "SHARP", "FILTERED")
PLAY_TIER = "PLAY"        # FILTERED picks are logged too, so the log can show whether the filters help
REAL_TIERS = ("LEAN", "SHARP")
MIN_GRADED = 50
BREAKEVEN_PCT = 52.38
Z95 = 1.959964


def empty() -> pd.DataFrame:
    """Empty signal log."""
    return pd.DataFrame(columns=COLUMNS)


def normalize(df: Optional[pd.DataFrame]) -> pd.DataFrame:
    """Signal log with every column present and numbers as numbers."""
    if df is None or df.empty:
        return empty()
    out = df.copy()
    for c in COLUMNS:
        if c not in out.columns:
            out[c] = pd.NA
    out = out[COLUMNS]
    numeric = ("SCORE", "TICKETS", "HANDLE", "SIG_LINE", "SIG_PRICE", "LAST_LINE", "LAST_PRICE", "CLV", "OFF_EV", "PIN_EV", "PIN_FAIR",
               "LAST_PIN_FAIR", "CLV_EV", "KELLY", "STAKE_U")
    for c in COLUMNS:
        out[c] = pd.to_numeric(out[c], errors="coerce") if c in numeric else out[c].astype(object)   # text columns stay text even when all empty
    return out.drop_duplicates("SIGNAL_ID", keep="last").reset_index(drop=True)


def signal_id(event_id: Any, market: Any, selection: Any) -> str:
    """Stable id of one pick."""
    return f"{event_id}|{market}|{selection}"


def record(signals: pd.DataFrame, best: pd.DataFrame, league: str, now_iso: str, extra: Optional[pd.DataFrame] = None,
           logged_by: str = "app") -> Tuple[pd.DataFrame, int]:
    """Add LEAN / SHARP / FILTERED picks from a board scan that are not logged yet, plus any OFF_MARKET side in `extra` (all scanned sides) so the
    log can compare the two sources. A pending FILTERED pick that later becomes LEAN / SHARP is upgraded (its signal line and price become the ones
    at that moment); a pending off-market-only (PASS) pick that later becomes LEAN / SHARP only changes label and scores. (log, number added)."""
    log = normalize(signals)
    if best is None or best.empty:
        return log, 0
    pick = best[best["TIER"].isin(SIGNAL_TIERS)].copy()
    if extra is not None and not extra.empty and "OFF_MARKET" in extra.columns:
        off = extra[extra["OFF_MARKET"].fillna(False).astype(bool)]
        if not off.empty:
            pick = pd.concat([pick, off], ignore_index=True)
            pick = pick.drop_duplicates(["EVENT_ID", "MARKET", "SELECTION"], keep="first")
    if pick.empty:
        return log, 0
    pick["_id"] = [signal_id(e, m, s) for e, m, s in zip(pick["EVENT_ID"], pick["MARKET"], pick["SELECTION"])]
    known = set(log["SIGNAL_ID"])
    up = pick[pick["_id"].isin(known) & pick["TIER"].isin(REAL_TIERS)]
    if not up.empty:
        for i in log.index[log["SIGNAL_ID"].isin(up["_id"]) & ~log["TIER"].isin(REAL_TIERS + ("FILTERED",)) & log["STATUS"].eq("Pending")]:
            r = up[up["_id"] == log.at[i, "SIGNAL_ID"]].iloc[0]
            log.loc[i, ["TIER", "SCORE", "TICKETS", "HANDLE", "FLAGS"]] = [r["TIER"], r["SCORE"], r["TICKETS_%"], r["HANDLE_%"], r.get("FLAGS", pd.NA)]
        idx = log.index[log["SIGNAL_ID"].isin(up["_id"]) & log["TIER"].eq("FILTERED") & log["STATUS"].eq("Pending")]
        for i in idx:
            r = up[up["_id"] == log.at[i, "SIGNAL_ID"]].iloc[0]
            log.loc[i, ["TIER", "SCORE", "TICKETS", "HANDLE", "SIG_LINE", "SIG_PRICE", "FIRST_SEEN", "FLAGS"]] = [
                r["TIER"], r["SCORE"], r["TICKETS_%"], r["HANDLE_%"], r["LINE"], r["PRICE"], now_iso, r.get("FLAGS", pd.NA)]
    fresh = pick[~pick["_id"].isin(known)]
    if fresh.empty:
        return log, 0
    add = pd.DataFrame({
        "SIGNAL_ID": fresh["_id"].to_numpy(),
        "FIRST_SEEN": now_iso, "LEAGUE": league, "EVENT_ID": fresh["EVENT_ID"].to_numpy(), "GAME": fresh["GAME"].to_numpy(),
        "COMMENCE": fresh["COMMENCE"].to_numpy(), "MARKET": fresh["MARKET"].to_numpy(), "SELECTION": fresh["SELECTION"].to_numpy(),
        "TIER": fresh["TIER"].to_numpy(), "SCORE": fresh["SCORE"].to_numpy(), "TICKETS": fresh["TICKETS_%"].to_numpy(),
        "HANDLE": fresh["HANDLE_%"].to_numpy(), "SIG_LINE": fresh["LINE"].to_numpy(), "SIG_PRICE": fresh["PRICE"].to_numpy(),
        "LAST_TS": now_iso, "LAST_LINE": fresh["LINE"].to_numpy(), "LAST_PRICE": fresh["PRICE"].to_numpy(),
        "STATUS": "Pending", "RESULT": pd.NA, "CLV": np.nan,
        "OFF_EV": fresh["VS_MKT_EV_%"].to_numpy() if "VS_MKT_EV_%" in fresh.columns else np.nan,
        "OFF_MARKET": np.where(fresh["OFF_MARKET"].fillna(False).astype(bool), "Y", "") if "OFF_MARKET" in fresh.columns else "",
        "FLAGS": fresh["FLAGS"].to_numpy() if "FLAGS" in fresh.columns else pd.NA, "LOGGED_BY": logged_by})
    return normalize(pd.concat([log, add], ignore_index=True)), len(add)


def play_rule(new: pd.Series, old: pd.Series) -> pd.Series:
    """'both' / 'new' / 'old' / '' per side: which PLAY rule (new: Shin + Kelly + timing + consensus; old: 1% EV) calls it a PLAY."""
    n, o = new.fillna("").astype(str).eq(PLAY_TIER), old.fillna("").astype(str).eq(PLAY_TIER)
    return pd.Series(np.select([n & o, n, o], ["both", "new", "old"], ""), index=new.index, dtype=object)


def record_plays(signals: pd.DataFrame, all_sides: pd.DataFrame, league: str, now_iso: str, logged_by: str = "app") -> Tuple[pd.DataFrame, int]:
    """Log every side that is a PLAY under the new OR the old rule (PLAY_RULE says which), not logged yet, as its own row at this
    line and price, so the Signal log can grade both rules on the same picks. (log, number added). A side logged by one rule that
    later qualifies under the other is upgraded to 'both'."""
    log = normalize(signals)
    if all_sides is None or all_sides.empty or "PLAY" not in all_sides.columns:
        return log, 0
    old = all_sides["PLAY_OLD"] if "PLAY_OLD" in all_sides.columns else pd.Series("", index=all_sides.index)
    rule = play_rule(all_sides["PLAY"], old)
    p = all_sides.assign(PLAY_RULE=rule)[rule != ""].copy()
    if not p.empty:
        ids = [signal_id(e, m, s) + "|PLAY" for e, m, s in zip(p["EVENT_ID"], p["MARKET"], p["SELECTION"])]
        known = dict(zip(log["SIGNAL_ID"], log["PLAY_RULE"].fillna("").astype(str)))
        for sid, r in zip(ids, p["PLAY_RULE"]):
            k = (known.get(sid) or "old") if sid in known else None          # rows logged before the new rule: old
            if k is not None and k != "both" and r != k:
                log.loc[log["SIGNAL_ID"] == sid, "PLAY_RULE"] = "both"
    if p.empty:
        return log, 0
    p["_id"] = [signal_id(e, m, s) + "|PLAY" for e, m, s in zip(p["EVENT_ID"], p["MARKET"], p["SELECTION"])]
    p = p[~p["_id"].isin(set(log["SIGNAL_ID"]))].drop_duplicates("_id")
    if p.empty:
        return log, 0
    add = pd.DataFrame({
        "SIGNAL_ID": p["_id"].to_numpy(), "FIRST_SEEN": now_iso, "LEAGUE": league, "EVENT_ID": p["EVENT_ID"].to_numpy(),
        "GAME": p["GAME"].to_numpy(), "COMMENCE": p["COMMENCE"].to_numpy(), "MARKET": p["MARKET"].to_numpy(),
        "SELECTION": p["SELECTION"].to_numpy(), "TIER": PLAY_TIER, "SCORE": np.nan, "TICKETS": p["TICKETS_%"].to_numpy(),
        "HANDLE": p["HANDLE_%"].to_numpy(), "SIG_LINE": p["LINE"].to_numpy(), "SIG_PRICE": p["PRICE"].to_numpy(),
        "LAST_TS": now_iso, "LAST_LINE": p["LINE"].to_numpy(), "LAST_PRICE": p["PRICE"].to_numpy(), "STATUS": "Pending",
        "RESULT": pd.NA, "CLV": np.nan, "OFF_EV": np.nan, "OFF_MARKET": "", "FLAGS": p["FLAGS"].to_numpy() if "FLAGS" in p.columns else pd.NA,
        "LOGGED_BY": logged_by, "PIN_EV": p["PIN_EV_%"].to_numpy(), "PIN_FAIR": p["PIN_FAIR_%"].to_numpy(),
        "LAST_PIN_FAIR": p["PIN_FAIR_%"].to_numpy(), "CLV_EV": np.nan, "PLAY_RULE": p["PLAY_RULE"].to_numpy(),
        "KELLY": p["KELLY_%"].to_numpy() if "KELLY_%" in p.columns else np.nan,
        "STAKE_U": p["STAKE_U"].to_numpy() if "STAKE_U" in p.columns else np.nan, "WHY": p["WHY"].to_numpy() if "WHY" in p.columns else ""})
    return normalize(pd.concat([log, add], ignore_index=True)), len(add)


def update_closing(signals: pd.DataFrame, all_sides: pd.DataFrame, now: pd.Timestamp) -> pd.DataFrame:
    """Refresh LAST_* of pending signals whose game has not started, from the latest scan."""
    log = normalize(signals)
    if log.empty or all_sides is None or all_sides.empty:
        return log
    cur = all_sides[["EVENT_ID", "MARKET", "SELECTION", "LINE", "PRICE"]].rename(columns={"LINE": "N_LINE", "PRICE": "N_PRICE"})
    m = log.merge(cur, on=["EVENT_ID", "MARKET", "SELECTION"], how="left")
    live = ((pd.to_datetime(log["COMMENCE"], utc=True, errors="coerce") > now) & log["STATUS"].eq("Pending")).to_numpy() & m["N_PRICE"].notna().to_numpy()
    if not live.any():
        return log
    log.loc[live, "LAST_LINE"] = m.loc[live, "N_LINE"].to_numpy()
    log.loc[live, "LAST_PRICE"] = m.loc[live, "N_PRICE"].to_numpy()
    log.loc[live, "LAST_TS"] = now.isoformat()
    return log


def _clv(row: pd.Series) -> float:
    """Closing-line value of one pick (positive = beat the close)."""
    mv = toward_move(row["MARKET"], row["SELECTION"], row["SIG_LINE"], row["SIG_PRICE"], row["LAST_LINE"], row["LAST_PRICE"])
    return float(-mv) if np.isfinite(mv) else float("nan")


def finalize_clv(signals: pd.DataFrame, now: pd.Timestamp) -> pd.DataFrame:
    """Compute CLV for every pick whose game has started."""
    log = normalize(signals)
    if log.empty:
        return log
    started = (pd.to_datetime(log["COMMENCE"], utc=True, errors="coerce") <= now).to_numpy()
    if started.any():
        log.loc[started, "CLV"] = log[started].apply(_clv, axis=1).to_numpy()
        price = pd.to_numeric(log["SIG_PRICE"], errors="coerce")
        dec = np.where(price > 0, 1.0 + price / 100.0, 1.0 + 100.0 / price.abs())
        clv_ev = 100.0 * (pd.to_numeric(log["LAST_PIN_FAIR"], errors="coerce") / 100.0 * dec - 1.0)
        log.loc[started, "CLV_EV"] = clv_ev[started].round(2).to_numpy()
    return log


def _points(event: Mapping[str, Any], team: str) -> Optional[float]:
    for s in event.get("scores") or []:
        if s.get("name") == team:
            try:
                return float(s.get("score"))
            except (TypeError, ValueError):
                return None
    return None


def result_for(market: str, selection: str, line: Any, event: Mapping[str, Any]) -> Optional[str]:
    """Hit / Miss / Push for a pick at its signal line, or None when it can't be graded."""
    home, away = event.get("home_team"), event.get("away_team")
    hs, as_ = _points(event, home), _points(event, away)
    if hs is None or as_ is None:
        return None
    sel = str(selection)
    if market == "spreads":
        if sel == home:
            margin = hs - as_
        elif sel == away:
            margin = as_ - hs
        else:
            return None
        edge = margin + float(line)
    elif market in ("totals", "team_totals"):
        low = sel.strip().lower()
        edge = (hs + as_) - float(line) if low.endswith("over") else float(line) - (hs + as_) if low.endswith("under") else None
        if edge is None:
            return None
    elif market == "h2h":
        if sel.lower() == "draw":
            return "Hit" if hs == as_ else "Miss"
        if sel not in (home, away):
            return None
        edge = (hs - as_) if sel == home else (as_ - hs)
        return "Hit" if edge > 0 else "Miss"
    else:
        return None
    return "Hit" if edge > 0 else "Miss" if edge < 0 else "Push"


def grade(signals: pd.DataFrame, scores: Sequence[Mapping[str, Any]], now: pd.Timestamp) -> Tuple[pd.DataFrame, int]:
    """Grade pending picks from completed events. (log, number graded)."""
    log = finalize_clv(signals, now)
    if log.empty or not scores:
        return log, 0
    done = {e["id"]: e for e in scores if e.get("completed") and e.get("id")}
    n = 0
    for i in log.index[log["STATUS"].eq("Pending")]:
        ev = done.get(log.at[i, "EVENT_ID"])
        if ev is None:
            continue
        res = result_for(log.at[i, "MARKET"], log.at[i, "SELECTION"], log.at[i, "SIG_LINE"], ev)
        if res:
            log.at[i, "RESULT"], log.at[i, "STATUS"] = res, "Graded"
            n += 1
    return log, n


def wilson(hits: float, n: float) -> Tuple[float, float]:
    """95% Wilson interval for a hit rate, as percentages."""
    if n <= 0:
        return float("nan"), float("nan")
    h, z = hits / n, Z95
    denom = 1.0 + z ** 2 / n
    centre = (h + z ** 2 / (2 * n)) / denom
    half = z * np.sqrt(h * (1 - h) / n + z ** 2 / (4 * n ** 2)) / denom
    return 100.0 * (centre - half), 100.0 * (centre + half)


def _summarize(group: pd.DataFrame) -> Dict[str, float]:
    decided = group[group["RESULT"].isin(["Hit", "Miss"])]
    hits, n = float((decided["RESULT"] == "Hit").sum()), float(len(decided))
    lo, hi = wilson(hits, n)
    clv = pd.to_numeric(group["CLV"], errors="coerce").dropna()
    clv_ev = pd.to_numeric(group["CLV_EV"], errors="coerce").dropna() if "CLV_EV" in group.columns else pd.Series(dtype=float)
    return {"SIGNALS": float(len(group)), "GRADED": n, "HIT_%": 100.0 * hits / n if n else np.nan, "LOW_%": lo, "HIGH_%": hi,
            "BEAT_CLOSE_%": 100.0 * float((clv > 0).mean()) if len(clv) else np.nan, "CLV_COUNT": float(len(clv)),
            "ROI_%": _profit(group)[1], "PIN_CLV_EV_%": float(clv_ev.mean()) if len(clv_ev) else np.nan,
            "BEAT_PIN_%": 100.0 * float((clv_ev > 0).mean()) if len(clv_ev) else np.nan}


def source(log: pd.DataFrame) -> pd.Series:
    """Why each pick was logged: both, off-market only (money gap did not qualify), whale only, or filtered as noise."""
    off = log["OFF_MARKET"].eq("Y")
    real = log["TIER"].isin(REAL_TIERS)
    play = log["TIER"].eq(PLAY_TIER)
    return pd.Series(np.select([play, off & real, off & ~real, real, log["TIER"].eq("FILTERED")],
                               ["Pinnacle PLAY", "Off-market + whale", "Off-market only", "Whale only", "Filtered"], "Other"), index=log.index)


def _profit(group: pd.DataFrame) -> Tuple[float, float]:
    """(units won, ROI %) at 1 unit per graded pick at its signal price (pushes return the stake)."""
    g = group[group["RESULT"].isin(["Hit", "Miss", "Push"])]
    if g.empty:
        return 0.0, np.nan
    price = pd.to_numeric(g["SIG_PRICE"], errors="coerce").fillna(-110.0).to_numpy(float)
    win = np.where(price > 0, price / 100.0, 100.0 / np.abs(np.where(price == 0, -100.0, price)))
    units = np.where(g["RESULT"].eq("Hit"), win, np.where(g["RESULT"].eq("Miss"), -1.0, 0.0))
    return float(units.sum()), 100.0 * float(units.sum()) / len(g)


def by_check(signals: pd.DataFrame) -> pd.DataFrame:
    """
    For each of the five checks: picks where it was Yes vs No (LEAN / SHARP / FILTERED with recorded flags), with hit %,
    ROI at the signal price and beat-the-close %. A check that matters shows Yes clearly above No; one that doesn't is a
    candidate to drop or down-weight. Picks logged before flags were recorded are left out.
    """
    log = normalize(signals)
    cols = ["CHECK", "WHEN", "SIGNALS", "GRADED", "HIT_%", "LOW_%", "HIGH_%", "ROI_%", "BEAT_CLOSE_%", "CLV_COUNT"]
    flags = log["FLAGS"].fillna("").astype(str)
    log = log[flags.str.len().eq(len(CHECK_NAMES)) & log["TIER"].isin(SIGNAL_TIERS)]
    rows: List[Dict[str, Any]] = []
    for i, name in enumerate(CHECK_NAMES):
        f = log["FLAGS"].astype(str).str[i]
        for code, label in (("Y", "Yes"), ("N", "No")):
            g = log[f.eq(code)]
            if g.empty:
                continue
            rows.append({"CHECK": name, "WHEN": label, **_summarize(g), "ROI_%": _profit(g)[1]})
    return pd.DataFrame(rows, columns=cols)


def by_score(signals: pd.DataFrame) -> pd.DataFrame:
    """Results by checks met (2/5, 3/5, ...), with ROI at the signal price."""
    log = normalize(signals)
    log = log[log["TIER"].isin(SIGNAL_TIERS) & log["SCORE"].notna()]
    cols = ["CHECKS_MET", "SIGNALS", "GRADED", "HIT_%", "LOW_%", "HIGH_%", "ROI_%", "BEAT_CLOSE_%", "CLV_COUNT"]
    rows = [{"CHECKS_MET": f"{int(k)}/{len(CHECK_NAMES)}", **_summarize(g), "ROI_%": _profit(g)[1]} for k, g in log.groupby("SCORE")]
    return pd.DataFrame(rows, columns=cols)


def pick_key(log: pd.DataFrame) -> pd.Series:
    """Source-independent id of a pick (league, game day in ET, game, market, selection): the app and the collector use
    different event ids for the same game."""
    day = pd.to_datetime(log["COMMENCE"], utc=True, errors="coerce").dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d")
    return (log["LEAGUE"].astype(str) + "|" + day.fillna("") + "|" + log["GAME"].astype(str) + "|" + log["MARKET"].astype(str)
            + "|" + log["SELECTION"].astype(str) + np.where(log["TIER"].astype(str).eq(PLAY_TIER), "|PLAY", ""))


def merge_logs(app_log: pd.DataFrame, collector_log: pd.DataFrame) -> pd.DataFrame:
    """One view of both logs: a pick logged by both keeps the graded copy, else the earliest sighting."""
    a, c = normalize(app_log), normalize(collector_log)
    a["LOGGED_BY"] = a["LOGGED_BY"].fillna("app")
    c["LOGGED_BY"] = c["LOGGED_BY"].fillna("collector")
    if c.empty:
        return a
    both = pd.concat([a, c], ignore_index=True)
    both["_g"] = both["STATUS"].eq("Graded")
    both["_t"] = pd.to_datetime(both["FIRST_SEEN"], utc=True, errors="coerce")
    both["_k"] = pick_key(both)
    both = both.sort_values(["_g", "_t"], ascending=[False, True]).drop_duplicates("_k", keep="first")
    return normalize(both.drop(columns=["_g", "_t", "_k"]).sort_values("FIRST_SEEN"))


def summary(signals: pd.DataFrame, by: str = "TIER") -> pd.DataFrame:
    """Hit rate with interval and share of picks that beat the close, by TIER or MARKET."""
    log = normalize(signals)
    cols = [by, "SIGNALS", "GRADED", "HIT_%", "LOW_%", "HIGH_%", "ROI_%", "BEAT_CLOSE_%", "CLV_COUNT", "PIN_CLV_EV_%", "BEAT_PIN_%"]
    if log.empty:
        return pd.DataFrame(columns=cols)
    if by == "SOURCE":
        log = log.assign(SOURCE=source(log))
    rows = [{by: k, **_summarize(g)} for k, g in log.groupby(by, sort=True)]
    return pd.DataFrame(rows, columns=cols)


def rule_compare(signals: pd.DataFrame) -> pd.DataFrame:
    """Old vs new PLAY rule on the logged PLAY picks: hit %, ROI at 1 unit, and value against Pinnacle's closing price. Picks logged
    before the new rule existed count as old-rule picks."""
    log = normalize(signals)
    p = log[log["TIER"].eq(PLAY_TIER)]
    cols = ["RULE", "SIGNALS", "GRADED", "HIT_%", "ROI_%", "PIN_CLV_EV_%", "BEAT_PIN_%"]
    if p.empty:
        return pd.DataFrame(columns=cols)
    r = p["PLAY_RULE"].fillna("").astype(str).replace("", "old")
    groups = [("New rule (Shin, Kelly, timing, consensus)", p[r.isin(["new", "both"])]), ("Old rule (1% EV)", p[r.isin(["old", "both"])]),
              ("Only the old rule (new rule skipped)", p[r.eq("old")])]
    return pd.DataFrame([{"RULE": k, **{c: v for c, v in _summarize(g).items() if c in cols}} for k, g in groups if not g.empty], columns=cols)


def play_verdict(signals: pd.DataFrame) -> List[str]:
    """Plain-English reading of the Pinnacle PLAY picks: closing value first (it shows an edge long before win / loss does)."""
    log = normalize(signals)
    p = log[log["TIER"].eq(PLAY_TIER)]
    if p.empty:
        return ["No PLAY picks logged yet. They're saved automatically whenever the Board shows one (Pinnacle must be on)."]
    s = _summarize(p)
    out = [f"PLAY picks: {int(s['SIGNALS'])} logged, {int(s['GRADED'])} graded."]
    n_clv = int(pd.to_numeric(p["CLV_EV"], errors="coerce").notna().sum())
    if n_clv >= 30:
        good = s["PIN_CLV_EV_%"] > 0
        out.append(f"Against Pinnacle's closing price they averaged {s['PIN_CLV_EV_%']:+.1f}% ({s['BEAT_PIN_%']:.0f}% of {n_clv} beat it). "
                   + ("That's what a real edge looks like: keep betting them." if good else "That's no edge yet: don't raise stakes."))
    elif n_clv:
        out.append(f"Closing value so far {s['PIN_CLV_EV_%']:+.1f}% on {n_clv} picks: too few to judge (about 30 needed).")
    if s["GRADED"] >= MIN_GRADED and np.isfinite(s["ROI_%"]):
        out.append(f"Win/loss: {s['HIT_%']:.1f}% hits, ROI {s['ROI_%']:+.1f}% at the prices taken.")
    return out


def verdict(signals: pd.DataFrame) -> List[str]:
    """Cautious plain-English reading of the log."""
    all_log = normalize(signals)
    log = all_log[all_log["TIER"].isin(REAL_TIERS)]
    if log.empty:
        return ["No signals logged yet (whale). Open the Board tab on game days: every LEAN / SHARP pick is saved automatically."]
    s = _summarize(log)
    out: List[str] = []
    if s["GRADED"] < MIN_GRADED:
        out.append(f"Too early to judge: {int(s['GRADED'])} graded pick(s). Treat the tables as noise until about {MIN_GRADED}.")
    if s["CLV_COUNT"] >= 20 and np.isfinite(s["BEAT_CLOSE_%"]):
        out.append(f"{s['BEAT_CLOSE_%']:.0f}% of {int(s['CLV_COUNT'])} picks beat the closing line (50% is what luck gives; sustained 55%+ is a real edge).")
    if s["GRADED"] >= MIN_GRADED:
        if s["LOW_%"] > BREAKEVEN_PCT:
            out.append(f"Hit rate {s['HIT_%']:.1f}% with a 95% range of {s['LOW_%']:.1f}-{s['HIGH_%']:.1f}%: above the {BREAKEVEN_PCT:.1f}% break-even at -110.")
        elif s["HIGH_%"] < BREAKEVEN_PCT:
            out.append(f"Hit rate {s['HIT_%']:.1f}% (range {s['LOW_%']:.1f}-{s['HIGH_%']:.1f}%): clearly below the {BREAKEVEN_PCT:.1f}% break-even. The weights may need changing.")
        else:
            out.append(f"Hit rate {s['HIT_%']:.1f}% (range {s['LOW_%']:.1f}-{s['HIGH_%']:.1f}%): can't be told apart from the {BREAKEVEN_PCT:.1f}% break-even yet.")
    src = source(all_log)
    om, wh = _summarize(all_log[src.isin(["Off-market + whale", "Off-market only"])]), _summarize(all_log[src.eq("Whale only")])
    if om["CLV_COUNT"] >= 20 and wh["CLV_COUNT"] >= 20:
        out.append(f"Beat-the-close rate: off-market picks {om['BEAT_CLOSE_%']:.0f}% ({int(om['CLV_COUNT'])}) vs whale-only picks {wh['BEAT_CLOSE_%']:.0f}% ({int(wh['CLV_COUNT'])}): "
                   + ("off-market is the stronger source so far." if om["BEAT_CLOSE_%"] > wh["BEAT_CLOSE_%"] else "the whale signal is holding up at least as well."))
    f = _summarize(all_log[all_log["TIER"].eq("FILTERED")])
    if f["GRADED"] >= MIN_GRADED / 2 and s["GRADED"] >= MIN_GRADED / 2 and np.isfinite(f["HIT_%"]):
        out.append(f"Filtered-out picks hit {f['HIT_%']:.0f}% ({int(f['GRADED'])} graded) vs {s['HIT_%']:.0f}% for the picks that passed: "
                   + ("the filters are removing weaker picks." if f["HIT_%"] < s["HIT_%"] else "the filters are not helping yet; consider loosening them."))
    return out
