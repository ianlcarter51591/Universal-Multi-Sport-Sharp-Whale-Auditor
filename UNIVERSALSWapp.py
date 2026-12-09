"""Universal Sharp & Whale Action Auditor: Streamlit UI.

Tabs: Board (every game scored at once), Audit a game (one selection in detail, both sides of the market), Parlay (price a ticket), Signal log
(does LEAN / SHARP beat the closing line and the result?).

Odds: The Odds API. Handle / bet splits: free DraftKings Network page. Line history and the signal log are saved to a
private GitHub Gist when GITHUB_GIST_TOKEN is set (otherwise to local files that reset when Streamlit Cloud restarts).
Secrets (first match wins): .streamlit/secrets.toml, then environment variables: ODDS_API_KEY, GITHUB_GIST_TOKEN.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional

import pandas as pd
import streamlit as st

REQUIRED_FILES = ("auditor_core.py", "dk_splits.py", "cloud_store.py", "persist.py", "line_history.py", "scoring.py", "board_scan.py", "audit_log.py", "split_history.py", "parlay.py", "parlay_ui.py", "bet_links.py", "market_edge.py", "row_click.py", "collector.py", "sharp_price.py")
_missing = [f for f in REQUIRED_FILES if not (Path(__file__).resolve().parent / f).exists()]
if _missing:
    st.error("These files are missing from the app folder in GitHub: " + ", ".join(_missing) + ". Upload them next to this file and reboot the app.")
    st.stop()

import audit_log
import cloud_store
import collector
import persist
import split_history as sh
import market_edge
import sharp_price
import row_click
import parlay_ui
from auditor_core import (
    EVENT_ONLY_MARKETS,
    FEATURED_MARKETS,
    SPORT_CONFIG,
    OddsAPIError,
    SplitReading,
    fetch_event_market,
    fetch_featured_odds,
    fetch_scores,
    format_commence,
    format_price,
    game_label,
    market_outcomes,
    match_split_rows,
    outcome_label,
    pick_bookmaker,
    read_split,
)
from board_scan import evaluate_market, pair_table, scan_board
from dk_splits import DKResult, DKSplitsError, coverage_report, describe_report, fetch_dk_splits, parse_dk_override
from line_history import COLUMNS as HIST_COLUMNS, HISTORY_NAME, KEY as HIST_KEY, append_new, movement, prune, rows_from_games
from scoring import TOTAL_CHECKS, Context, pair_warning, score_selection

# --- Theme palette (swap these to restyle the whole app) ---------------------
WHITE = "#FFFFFF"
EMERALD = "#047857"        # body text on white (contrast ~5.5:1)
EMERALD_DEEP = "#065F46"   # alerts / emphasis on pale green
EMERALD_LIGHT = "#34D399"  # text on onyx surfaces (contrast ~9:1)
ONYX = "#0F0F0F"           # highlight surfaces: inputs, table header, accents
MINT = "#ECFDF5"           # soft hover / card tint


def build_css() -> str:
    """Return the global stylesheet: white page, emerald text, onyx highlights."""
    return f"""
<style>
/* Page + sidebar + top bar: force light surfaces regardless of system theme */
.stApp, [data-testid="stAppViewContainer"], .main,
[data-testid="stSidebar"], [data-testid="stHeader"] {{
    background-color: {WHITE} !important;
}}
[data-testid="stSidebar"] {{ border-right: 2px solid {ONYX}; }}
[data-testid="stHeader"] * {{ color: {ONYX} !important; fill: {ONYX} !important; }}

/* Emerald text everywhere on white */
.stApp, .stApp p, .stApp span, .stApp label, .stApp li, .stApp small,
.stApp h1, .stApp h2, .stApp h3, .stApp h4,
[data-testid="stWidgetLabel"] *, [data-testid="stCaptionContainer"] *,
[data-testid="stMetricLabel"] *, [data-testid="stMetricValue"] *,
[data-testid="stMarkdownContainer"] * {{
    color: {EMERALD} !important;
}}
.stApp h1, .stApp h2, .stApp h3 {{ color: {EMERALD_DEEP} !important; }}

/* Onyx inputs / dropdowns with light-emerald text */
.stApp [data-baseweb="select"] > div,
.stApp [data-baseweb="input"] > div,
.stApp [data-baseweb="base-input"],
.stApp [data-testid="stNumberInput"] input,
.stApp [data-testid="stTextInput"] input {{
    background-color: {ONYX} !important;
    border-color: {ONYX} !important;
}}
.stApp [data-baseweb="select"] *,
.stApp [data-baseweb="input"] *,
.stApp [data-baseweb="base-input"] *,
.stApp [data-testid="stNumberInput"] *,
.stApp [data-testid="stTextInput"] input {{
    color: {EMERALD_LIGHT} !important;
    fill: {EMERALD_LIGHT} !important;
}}
/* Open dropdown list */
[data-baseweb="popover"] ul, [data-baseweb="popover"] li,
[data-baseweb="menu"], [data-baseweb="menu"] li {{
    background-color: {ONYX} !important;
    color: {EMERALD_LIGHT} !important;
}}
[data-baseweb="popover"] li:hover, [data-baseweb="menu"] li[aria-selected="true"] {{
    background-color: {EMERALD} !important;
    color: {WHITE} !important;
}}

/* Sliders, checkboxes, expanders */
[data-testid="stSlider"] [role="slider"] {{ background-color: {ONYX} !important; }}
[data-testid="stSliderThumbValue"], [data-testid="stSliderThumbValue"] * {{
    color: {ONYX} !important;
}}
[data-testid="stExpander"] details {{
    border: 1px solid {ONYX} !important; background: {WHITE} !important;
}}
[data-testid="stExpander"] summary * {{ color: {EMERALD} !important; }}

/* Alerts: pale mint card, onyx edge, readable emerald text */
[data-testid="stAlert"] {{
    background-color: {MINT} !important; border-left: 5px solid {ONYX} !important;
}}
[data-testid="stAlert"] * {{ color: {EMERALD_DEEP} !important; }}

/* Code blocks (diagnostics): onyx surface, light-emerald text */
[data-testid="stCode"], [data-testid="stCode"] pre, [data-testid="stCode"] code {{
    background-color: {ONYX} !important; color: {EMERALD_LIGHT} !important;
}}

/* Metric cards with an onyx highlight bar */
[data-testid="stMetric"] {{
    background: {MINT}; border-left: 5px solid {ONYX};
    padding: 0.6rem 0.9rem; border-radius: 4px;
}}

/* Checklist table: onyx header, emerald rows */
[data-testid="stTable"] table {{ border-collapse: collapse; width: 100%; }}
[data-testid="stTable"] th, [data-testid="stTable"] th * {{
    background-color: {ONYX} !important; color: {WHITE} !important;
}}
[data-testid="stTable"] td, [data-testid="stTable"] td * {{
    color: {EMERALD} !important; border-color: {ONYX}33 !important;
}}
[data-testid="stTable"] tr:hover td {{ background-color: {MINT} !important; }}
</style>
"""


CSS = build_css()


PRICE_ICON = {"PLAY": "💰 PLAY", "THIN": "➖ THIN", "EARLY": "⏳ EARLY", "SPLIT": "⚖️ SPLIT", "THIN MKT": "🚧 THIN MARKET", "": "🚫 NO VALUE"}
TIER_ICON = {"SHARP": "🔥 SHARP", "LEAN": "👀 LEAN", "PASS": "🚫 PASS", "FILTERED": "🧹 FILTERED", "NO DATA": "⛔ NO DATA"}


@dataclass(frozen=True)
class ManualInputs:
    """Sidebar overrides. Nothing is used unless its box is ticked: the app never invents splits or movement."""

    use_splits: bool
    ticket_pct: float
    handle_pct: float
    use_move: bool
    line_movement: float


# --- Cached API wrappers (exceptions are NOT cached by Streamlit) -------------
@st.cache_data(ttl=600, show_spinner="Pulling live odds...")
def cached_featured(sport_api_key: str, api_key: str, bookmakers: str = "") -> tuple[list[dict[str, Any]], Optional[str]]:
    """Cached bulk odds pull (10 min); `bookmakers` limits it to those books (used for the optional Pinnacle reference)."""
    return fetch_featured_odds(sport_api_key, api_key, bookmakers or None)


@st.cache_data(ttl=600, show_spinner="Pulling team totals...")
def cached_event_market(sport_api_key: str, event_id: str, api_key: str, market: str) -> tuple[list[dict[str, Any]], Optional[str]]:
    """Cached single-event market pull (costs extra API credits)."""
    return fetch_event_market(sport_api_key, event_id, api_key, market)


@st.cache_data(ttl=300, show_spinner="Pulling DraftKings handle / bet splits...")
def cached_dk_splits(label: str, event_group: int) -> DKResult:
    """Cached DraftKings Network splits pull (page refreshes every few minutes)."""
    return fetch_dk_splits(label, event_group)


def load_secret(name: str) -> str:
    """Read a key from Streamlit secrets, then the environment, else ''."""
    try:
        value = st.secrets.get(name, "")
    except Exception:  # no secrets.toml configured
        value = ""
    return str(value or os.environ.get(name, ""))


def render_sidebar() -> tuple[str, str, str, ManualInputs]:
    """Draw the sidebar; return (league, odds key, DraftKings override text, manual inputs)."""
    odds_default = load_secret("ODDS_API_KEY")
    with st.sidebar:
        st.header("⚙️ Configuration & Feed")
        league = st.selectbox("Select League / Sport", list(SPORT_CONFIG.keys()))
        with st.expander("🔑 API key", expanded=not odds_default):
            st.caption("Auto-loaded from secrets / environment when set. Type here only to override.")
            odds_key = st.text_input("The Odds API Key", value=odds_default, type="password")
        override = st.text_input("DraftKings page URL or tb_eg id (optional)", value="",
                                 help="Only needed if a league's splits don't load: pick the league on the DraftKings Network page and paste the address.")
        with st.expander("✍️ Manual overrides (only when you tick them)"):
            use_splits = st.checkbox("Use manual splits")
            ticket_pct = st.slider("Public Ticket % (% of Bets)", min_value=0.0, max_value=100.0, value=50.0)
            handle_pct = st.slider("Public Handle % (% of Money)", min_value=0.0, max_value=100.0, value=50.0)
            use_move = st.checkbox("Use manual line movement")
            move = st.number_input("Line movement from open (negative = toward this pick)", value=0.0, step=0.5)
        st.checkbox("Compare against Pinnacle (DraftKings + Pinnacle)", key="aud_pinnacle", value=True,
                    help="Needed for PLAY picks. One request for DraftKings, Pinnacle and 8 more books (still 3 credits per league, cached "
                         "10 minutes: The Odds API bills per 10 books): Pinnacle is the sharpest price and the reference, the other books are "
                         "the consensus check. Untick to load every US book instead (no PLAY picks then).")
        status = cloud_store.status()
        (st.caption if status["level"] == "ok" else st.warning)(("💾 " if status["level"] == "ok" else "⚠️ ") + status["text"])
        level, text = collector.status_line(get_collector()["status"], pd.Timestamp.now(tz="UTC"))
        (st.caption if level == "ok" else st.info if level == "none" else st.warning)(("🤖 " if level == "ok" else "⚠️ ") + text)
    return league, odds_key, override, ManualInputs(bool(use_splits), float(ticket_pct), float(handle_pct), bool(use_move), float(move))


def market_label(market: str) -> str:
    """Selector label; flags markets that cost an extra API call."""
    return f"{market} (extra API credit)" if market in EVENT_ONLY_MARKETS else market


# --- Splits -------------------------------------------------------------------
def load_splits(league: str, override: str) -> tuple[list[dict[str, Any]], str, str]:
    """Rows from the DraftKings Network page for the league. (rows, status text, diagnostics); rows empty on failure."""
    cfg = SPORT_CONFIG[league]
    label, eg, note = cfg.dk_label, cfg.dk_event_group, ""
    if override.strip():
        parsed = parse_dk_override(override, cfg.dk_label)
        if parsed is None:
            note = "Could not find a tb_eg id in the pasted text; using the built-in league id. "
        else:
            label, eg = parsed
    try:
        result = cached_dk_splits(label, eg)
    except DKSplitsError as exc:
        return [], f"{note}Splits unavailable: {exc}", describe_report(exc.report)
    stamp = next((r.get("fetched_at") for r in result.rows if r.get("fetched_at")), None)
    return list(result.rows), f"{note}Splits: **DraftKings Network** (all jurisdictions)" + (f" | updated {stamp}" if stamp else ""), describe_report(result.report)


def reading_for(rows: list[dict[str, Any]], game: dict[str, Any], market: str, selection: str) -> tuple[Optional[SplitReading], str]:
    """Splits for one selection, or (None, why not)."""
    if not rows:
        return None, "No splits were loaded."
    event_rows = match_split_rows(rows, game["away_team"], game["home_team"], game["commence_time"])
    if not event_rows:
        return None, f"No DraftKings Network splits matched {game['away_team']} @ {game['home_team']} ({format_commence(game['commence_time'])}). It may not be posted yet."
    reading = read_split(event_rows, market, selection, game["away_team"], game["home_team"])
    if reading is None:
        return None, f"DraftKings Network has no handle + bets splits for {market} on this selection."
    return reading, ""


# --- Stored data ----------------------------------------------------------------
COLLECTOR_REFRESH_MIN = 10.0


def get_collector() -> dict:
    """The background collector's files (re-read every COLLECTOR_REFRESH_MIN minutes). Read-only: the app never writes them."""
    now = pd.Timestamp.now(tz="UTC")
    cached = st.session_state.get("aud_collector")
    if cached is None or (now - cached["_at"]).total_seconds() / 60.0 >= COLLECTOR_REFRESH_MIN:
        try:
            cached = {**collector.load_for_app(), "_at": now}
        except Exception:
            cached = {"history": pd.DataFrame(columns=HIST_COLUMNS), "splits": pd.DataFrame(columns=sh.COLUMNS),
                      "signals": audit_log.empty(), "status": {}, "_at": now}
        st.session_state["aud_collector"] = cached
    return cached


def with_collector(history: pd.DataFrame, split_hist: pd.DataFrame, games: list) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Line and split history for scoring: the app's own readings plus the collector's, matched to this league's games."""
    col = get_collector()
    ch = collector.remap_to_games(col["history"], games)
    cs = collector.remap_to_games(col["splits"], games)
    h = pd.concat([history, ch[HIST_COLUMNS]], ignore_index=True) if ch is not None and not ch.empty else history
    s = pd.concat([split_hist, cs[sh.COLUMNS]], ignore_index=True) if cs is not None and not cs.empty else split_hist
    return h, s


def all_signals() -> pd.DataFrame:
    """The app's signal log merged with the collector's (one row per pick)."""
    col_sig = collector.remap_to_games(get_collector()["signals"], st.session_state.get("aud_games") or [])   # clicks open the right game
    return audit_log.merge_logs(get_signals(), col_sig)

def get_history() -> pd.DataFrame:
    """Saved line readings (loaded once per session)."""
    if "aud_history" not in st.session_state:
        st.session_state["aud_history"] = persist.load(HISTORY_NAME, HIST_COLUMNS)
    return st.session_state["aud_history"]


def get_pin_history() -> pd.DataFrame:
    """Saved Pinnacle line readings (loaded once per session): used for PIN_TOWARD (is Pinnacle moving toward a side?)."""
    if "aud_pin_history" not in st.session_state:
        st.session_state["aud_pin_history"] = persist.load(sharp_price.PIN_HISTORY_NAME, HIST_COLUMNS)
    return st.session_state["aud_pin_history"]


def store_pin_history(history: pd.DataFrame) -> None:
    """Save Pinnacle line readings."""
    st.session_state["aud_pin_history"] = persist.save(sharp_price.PIN_HISTORY_NAME, history, ["TS"] + HIST_KEY, HIST_COLUMNS)


def get_signals() -> pd.DataFrame:
    """Saved signal log (loaded once per session)."""
    if "aud_signals" not in st.session_state:
        st.session_state["aud_signals"] = audit_log.normalize(persist.load(audit_log.SIGNALS_NAME, audit_log.COLUMNS))
    return st.session_state["aud_signals"]


def get_split_history() -> pd.DataFrame:
    """Saved ticket / handle readings (loaded once per session)."""
    if "aud_splits" not in st.session_state:
        st.session_state["aud_splits"] = persist.load(sh.SPLIT_NAME, sh.COLUMNS)
    return st.session_state["aud_splits"]


def store_split_history(history: pd.DataFrame) -> None:
    """Save ticket / handle readings."""
    st.session_state["aud_splits"] = persist.save(sh.SPLIT_NAME, history, ["TS"] + sh.KEY, sh.COLUMNS)


def store_history(history: pd.DataFrame) -> None:
    """Save line readings (permanent storage merges anything it already held)."""
    st.session_state["aud_history"] = persist.save(HISTORY_NAME, history, ["TS"] + HIST_KEY, HIST_COLUMNS)


def store_signals(signals: pd.DataFrame, force: bool = False) -> None:
    """Save the signal log."""
    st.session_state["aud_signals"] = audit_log.normalize(persist.save(audit_log.SIGNALS_NAME, signals, ["SIGNAL_ID"], audit_log.COLUMNS, force))


# --- Best bets ------------------------------------------------------------------
BEST_KEEP_HOURS = 8.0


def league_of(sides: pd.DataFrame) -> str:
    """The league of a scan's sides ('' when unknown)."""
    return str(sides["LEAGUE"].dropna().iloc[0]) if "LEAGUE" in sides.columns and sides["LEAGUE"].notna().any() else ""


def best_bets_today(store: dict, now: pd.Timestamp) -> pd.DataFrame:
    """Best bets across every league scanned in this session in the last BEST_KEEP_HOURS hours, games not started, one per game,
    biggest Kelly first, at most sharp_price.BEST_MAX."""
    frames = [d.assign(SCANNED=ts.tz_convert("America/New_York").strftime("%-I:%M %p")) for ts, d in store.values()
              if now - ts <= pd.Timedelta(hours=BEST_KEEP_HOURS) and not d.empty]
    if not frames:
        return pd.DataFrame()
    d = pd.concat(frames, ignore_index=True)
    d = d[pd.to_datetime(d["COMMENCE"], utc=True, errors="coerce") > now]
    return sharp_price.best_bets(d)


def render_best_bets(sides: pd.DataFrame, league: str) -> None:
    """🏆 Best bets: this scan's PLAYs plus other leagues scanned earlier this session (one per game, biggest edge first)."""
    now = pd.Timestamp.now(tz="UTC")
    store = st.session_state.setdefault("aud_best", {})
    if league:
        store[league] = (now, sharp_price.best_bets(sides, 50))
    best = best_bets_today(store, now)
    st.markdown("### 🏆 Best bets")
    if best.empty:
        st.caption("No PLAY right now in the leagues scanned this session. That's a normal answer: the rule only fires when DraftKings is "
                   "clearly off Pinnacle and the rest of the market, close to game time. ⏳ EARLY rows below may turn into PLAYs later.")
        return
    show = best.assign(VERDICT=[sharp_price.play_label(r) for r in best.to_dict("records")])
    cols = [c for c in ["VERDICT", "STAKE_U", "LEAGUE", "WHEN", "GAME", "PICK", "KELLY_%", "PIN_EV_%", "VS_MKT_EV_%", "REF_BOOKS",
                        "PIN_TOWARD", "SCANNED"] if c in show.columns]
    st.dataframe(show[cols], use_container_width=True, hide_index=True)
    st.caption(f"Up to {sharp_price.BEST_MAX}, one per game, from every league you've scanned in the last {BEST_KEEP_HOURS:g} hours (SCANNED = "
               "when). STAKE_U is the suggested size (quarter-Kelly-style, ¼ to 1 unit). Re-check the price on DraftKings before betting, "
               "and re-scan a league whose SCANNED time is old.")


# --- Tabs -----------------------------------------------------------------------
def render_board(best: pd.DataFrame, split_status: str, split_rows: list, diag: str, hist_rows: int, all_sides: Optional[pd.DataFrame] = None) -> None:
    """PLAY picks first (DraftKings beats Pinnacle), then the whale views."""
    (st.caption if split_rows else st.warning)(split_status)
    if best.empty:
        st.info("No upcoming games to scan.")
        return
    sides = all_sides if all_sides is not None else pd.DataFrame()
    has_pin = "PIN_FAIR_%" in sides.columns and sides["PIN_FAIR_%"].notna().any()
    plays = sharp_price.rank(sides) if has_pin else pd.DataFrame()
    tiers = best["TIER"].value_counts()
    n_play = int((plays["PLAY"] == "PLAY").sum()) if len(plays) else 0
    cols5 = st.columns(5)
    for col, label, value in zip(cols5, ("PLAY", "Pinnacle priced", "Whale LEAN / SHARP", "Markets scanned", "Line readings saved"),
                                 (n_play, int(sides["PIN_FAIR_%"].notna().sum()) if has_pin else 0,
                                  int(tiers.get("SHARP", 0) + tiers.get("LEAN", 0)), len(best), hist_rows)):
        with col:
            st.metric(label, value)
    if not split_rows:
        st.warning("No real splits loaded, so every whale market shows NO DATA. Nothing is scored from made-up numbers.")
    plays_view = "💰 PLAYS (DraftKings beats Pinnacle)"
    views = ["Whale LEAN and SHARP", "Filtered as noise", "Everything (whale board)"]
    if "OFF_MARKET" in sides.columns:
        views.append("Off-market (DraftKings pays more than other books)")
    views = [plays_view] + views if has_pin else views + [plays_view]     # PLAYS first whenever Pinnacle prices are loaded
    if has_pin:
        render_best_bets(sides, league_of(sides))
    show = st.selectbox("Show", views)
    if show.startswith("💰"):
        if not has_pin:
            st.warning("No Pinnacle prices loaded. Tick **Compare against Pinnacle** in the sidebar (PLAY picks need it), or Pinnacle hasn't "
                       "priced these games yet.")
            return
        if plays.empty:
            st.info("No side is priced at or better than Pinnacle's fair price right now. That's normal: DraftKings' main lines are usually "
                    "a few points worse than Pinnacle. Check again closer to game time, after news, or in another league.")
            return
        payload = plays.assign(VERDICT=[sharp_price.play_label(r) for r in plays.to_dict("records")]).reset_index(drop=True)
        cols = ["VERDICT", "STAKE_U", "WHEN", "GAME", "MARKET", "PICK", "KELLY_%", "PIN_EV_%", "WHY", "VS_MKT_EV_%", "REF_BOOKS",
                "PIN_FAIR_%", "DK_FAIR_%", "PIN_LINE", "PIN_PRICE", "NUMBER_PTS", "PIN_TOWARD", "PLAY_OLD", "GAP", "TIER"]
        cols = [c for c in cols if c in payload.columns]
        row_click.clickable_table(st, payload[cols], payload, open_in_audit, "aud_plays", use_container_width=True, hide_index=True)
        st.caption(f"How to read it: 💰 PLAY = DraftKings beats Pinnacle's fair price (Shin no-vig) by a Kelly edge of {sharp_price.MIN_KELLY:g}%+ "
                   f"(about 1% EV at -110, more for long shots), inside the betting window, in a market Pinnacle prices tightly, and the other "
                   "books (VS_MKT_EV_%, REF_BOOKS) don't disagree. STAKE_U = suggested units. ⏳ EARLY = value but too far from the start: re-check "
                   "closer. ⚖️ SPLIT = Pinnacle says value, the rest of the market doesn't. 🚧 THIN MARKET = Pinnacle's margin is wide (small game). "
                   "WHY says which check stopped it. PLAY_OLD = the old 1%-EV rule, kept so the Signal log can compare the two. "
                   "🔥 = Pinnacle has also moved toward this side since the app first saw it (DraftKings is slow to follow). "
                   "➖ THIN = about fair: not a bet on its own. PIN_FAIR_% = Pinnacle's chance for the side, adjusted for any "
                   "half points DraftKings gives you (NUMBER_PTS = points better (+) or worse (-) than Pinnacle's line). DK_FAIR_% = "
                   "DraftKings' own no-vig chance. GAP / TIER = the whale money signal, for context only. Every PLAY is logged at this price, "
                   "and the Signal log shows whether they beat Pinnacle's closing price, the quickest honest test of an edge.")
        st.caption("Before betting: check the price is still there, and skip games with late injury news (Pinnacle may already know, "
                   "DraftKings may have pulled the line). 1 unit each; DraftKings can limit accounts that win this way.")
        return
    if show.startswith("Off-market"):
        view = sides[sides["OFF_MARKET"].fillna(False).astype(bool)].sort_values("VS_MKT_EV_%", ascending=False)
        if view.empty:
            st.info(f"No side is {market_edge.OFF_MARKET_EV:g}%+ better at DraftKings than at the other books right now.")
    else:
        view = best if show.startswith("Everything") else best[best["TIER"].isin(["FILTERED"] if show == "Filtered as noise" else ["LEAN", "SHARP"])]
    if view.empty and split_rows and not show.startswith("Off-market"):
        st.info("Nothing reaches LEAN right now. Choose Everything to see the full board.")
    cols = ["WHEN", "GAME", "MARKET", "PICK", "TICKETS_%", "HANDLE_%", "GAP", "BET_SIZE_X", "TOWARD", "CHECKS", "TIER", "PIN_EV_%", "FAIR_%", "VS_MKT_EV_%", "REF_BOOKS", "NOTE"]
    payload = view.reset_index(drop=True)
    row_click.clickable_table(st, payload[[c for c in cols if c in payload.columns]], payload, open_in_audit, "aud_board", use_container_width=True, hide_index=True)
    st.caption("Whale board (context, not proven to win on its own): one row per game and market, showing the side with the money. CHECKS = how many of 5 "
               "yes/no checks are met: (1) money gap of 15+ points, (2) bigger bets, (3) the line moved toward the pick, (4) the signal held 30 "
               "minutes, (5) a market tell. LEAN = the money is on this side. SHARP = money, line move, 30-minute hold and a tell all agree. "
               "FILTERED = it would be LEAN / SHARP but failed a noise filter. PIN_EV_% = the Pinnacle value check for that side.")
    if diag:
        with st.expander("🔧 Splits diagnostics"):
            st.code(diag)
    with st.expander("🧪 DraftKings league coverage check"):
        if st.button("Check every league"):
            with st.spinner("Checking leagues..."):
                st.table(coverage_report({n: (c.dk_label, c.dk_event_group) for n, c in SPORT_CONFIG.items()}, fetch=cached_dk_splits))


def open_in_audit(row: Mapping[str, Any]) -> str:
    """Click handler for Board / Signal log rows: remember the pick so the Audit tab selects its game, market and side."""
    t = row_click.target_from_row(row)
    if not t["event_id"] or not t["market"]:
        raise RuntimeError("that row has no game or market.")
    st.session_state["audit_target"] = t
    return f"Opened {t['pick']} ({t['game']}) in the 🔍 Audit a game tab. Open that tab to see the full audit."


def render_audit(league: str, games: list[dict[str, Any]], odds_key: str, split_rows: list, all_sides: pd.DataFrame,
                 history: pd.DataFrame, split_hist: pd.DataFrame, news_ids: list, manual: ManualInputs, now: pd.Timestamp) -> None:
    """One selection in detail."""
    cfg = SPORT_CONFIG[league]
    target = st.session_state.get("audit_target") or {}
    ids = [str(g.get("id")) for g in games]
    if target and target["event_id"] not in ids:
        st.warning(f"{target['pick']} ({target['game']}) is no longer on this league's board (it may have started). Showing the first game instead.")
    game_idx = st.selectbox("Select Matchup to Audit", range(len(games)), format_func=lambda i: game_label(games[i]),
                            index=ids.index(target["event_id"]) if target.get("event_id") in ids else 0)
    game = games[game_idx]
    on_target = bool(target) and str(game.get("id")) == target["event_id"]
    book = pick_bookmaker(game.get("bookmakers", []))
    if book is None:
        st.error("No active bookmaker odds available for this game.")
        return
    st.caption(f"Active Book Feed: **{book['title']}** | Last Updated: {book.get('last_update', 'N/A')}")
    market_dict = market_outcomes(book)
    markets = [m for m in FEATURED_MARKETS if m in market_dict] + list(EVENT_ONLY_MARKETS)
    market = st.selectbox("Select Market Type", markets, format_func=market_label,
                          index=markets.index(target["market"]) if on_target and target["market"] in markets else 0)
    if market in EVENT_ONLY_MARKETS:
        try:
            ev_books, _ = cached_event_market(cfg.api_key, game["id"], odds_key, market)
        except OddsAPIError as exc:
            st.error(str(exc))
            return
        ev_book = pick_bookmaker(ev_books)
        outcomes = market_outcomes(ev_book).get(market, []) if ev_book else []
        if not outcomes:
            st.warning(f"No {market} currently posted for this game.")
            return
    else:
        outcomes = market_dict[market]
    pick_idx = row_click.outcome_index(outcomes, target["selection"], target["line"]) if on_target and market == target["market"] else 0
    chosen_idx = st.selectbox("Select Specific Selection", range(len(outcomes)), format_func=lambda i: outcome_label(outcomes[i]), index=pick_idx)
    chosen = outcomes[chosen_idx]
    line, price, name = chosen.get("point"), chosen.get("price"), chosen["name"]

    featured = market in FEATURED_MARKETS and not manual.use_splits
    if featured:
        event_rows = match_split_rows(split_rows, game["away_team"], game["home_team"], game["commence_time"]) if split_rows else []
        ev = evaluate_market(game, market, outcomes, event_rows, history, split_hist, now, league, news_ids)[chosen_idx]
        reading, mv, sc = ev.reading, ev.movement, ev.scored
        ticket, handle = (reading.ticket_pct, reading.handle_pct) if reading else (None, None)
        if reading is not None:
            source = "Splits: **DraftKings Network**" + (f" | updated {reading.fetched_at}" if reading.fetched_at else "")
        else:
            source = reading_for(split_rows, game, market, name)[1]
    else:
        ticket, handle = (manual.ticket_pct, manual.handle_pct) if manual.use_splits else (None, None)
        source = "Splits: **manual** (override on)." if manual.use_splits else "No splits are published for team totals; tick manual splits in the sidebar to score one."
        mv = None if market in EVENT_ONLY_MARKETS or manual.use_move else movement(history, game["id"], market, name, game["commence_time"], now, line, price)
        sc = score_selection(league, market, line, ticket, handle, mv, manual.line_movement if manual.use_move else None,
                             Context(price=None if price is None else float(price), news=game["id"] in news_ids))
    (st.caption if ticket is not None else st.warning)(source)

    st.divider()
    priced = market in FEATURED_MARKETS and book.get("key") == "draftkings"
    pe = sharp_price.evaluate(game, market, name, line, price, league, outcomes, now) if priced else dict(sharp_price.EMPTY)
    if priced and pe["PIN_FAIR_%"] is not None:
        pe = sharp_price.finalize({**pe, **market_edge.edge(game, market, name, line, price, "draftkings", now)}, league)
    c0, c1, c2, c3 = st.columns(4)
    gap_text = "n/a" if ticket is None else f"{handle - ticket:+.1f}% vs Public Bets"
    with c0:
        st.metric(label="Verdict (Pinnacle price)", value=PRICE_ICON.get(pe["PLAY"], "🚫 NO VALUE") if pe["PIN_EV_%"] is not None else "⛔ NO PINNACLE",
                  delta="n/a" if pe["PIN_EV_%"] is None else f"{pe['PIN_EV_%']:+.1f}% per bet", delta_color="off")
    with c1:
        st.metric(label="Whale verdict (context)", value=TIER_ICON[sc.tier], delta=f"{sc.points}/{TOTAL_CHECKS} checks met", delta_color="off")
    with c2:
        st.metric(label="Handle vs. Ticket Gap" + ("" if ticket is None else f" ({ticket:.0f}% bets)"),
                  value="n/a" if handle is None else f"{handle:.0f}% Handle", delta=gap_text)
    with c3:
        st.metric(label="Current Line & Price", value=format_price(price), delta=f"Line/Spread: {line if line is not None else 'N/A'}", delta_color="off")

    if market in FEATURED_MARKETS and not manual.use_splits:
        pair = pair_table(all_sides, game["id"], market)
        if not pair.empty:
            st.markdown("### ⚖️ Both sides of this market")
            st.dataframe(pair, use_container_width=True, hide_index=True)
            warn = pair_warning(pd.to_numeric(pair["TICKETS_%"], errors="coerce").dropna().tolist(), pd.to_numeric(pair["HANDLE_%"], errors="coerce").dropna().tolist())
            st.caption(warn or "In a two-way market the sides mirror each other: the money is on the side with the positive gap.")
    if priced:
        st.markdown("### 💰 Pinnacle price check")
        if pe["PIN_FAIR_%"] is None:
            st.caption("Pinnacle has no comparable price for this side (not priced, or its line is more than "
                       f"{sharp_price.MAX_LINE_DIFF:g} points away). Tick Compare against Pinnacle in the sidebar if it's off.")
        else:
            msg = (f"Pinnacle: {pe['PIN_FAIR_%']:.1f}% fair chance (its line {pe['PIN_LINE'] if pe['PIN_LINE'] is not None else 'moneyline'} "
                   f"at {format_price(pe['PIN_PRICE'])}). At DraftKings' {format_price(price)} that is **{pe['PIN_EV_%']:+.1f}%** per bet.")
            stake = f" Suggested stake **{pe['STAKE_U']:g}u** (Kelly {pe['KELLY_%']:.2f}%)." if pe.get("STAKE_U") else ""
            (st.success if pe["PLAY"] == "PLAY" else st.info if pe["PLAY"] else st.caption)(
                (f"{PRICE_ICON.get(pe['PLAY'], '')}. " if pe["PLAY"] else "No value. ") + msg + stake
                + (f" Why not a PLAY: {pe['WHY']}." if pe.get("WHY") else "")
                + (f" (Old 1% rule: {pe['PLAY_OLD'] or 'no value'}.)" if pe.get("PLAY_OLD") != pe["PLAY"] else ""))
        refs = pd.DataFrame(market_edge.reference_rows(game, market, name, line, "draftkings", now))
        st.markdown("### 📡 Other books on this pick")
        if refs.empty:
            st.caption("No other books are listed for this game.")
        else:
            e = market_edge.edge(game, market, name, line, price, "draftkings", now)
            if e["VS_MKT_EV_%"] is None:
                st.caption("Not enough comparable books to say whether DraftKings is off the market.")
            else:
                (st.success if e["OFF_MARKET"] else st.caption)(f"Other books put this side at {e['FAIR_%']:.1f}%; at DraftKings' price that is {e['VS_MKT_EV_%']:+.1f}% EV "
                                                                 f"({e['REF_BOOKS']} books" + (", OFF-MARKET)." if e["OFF_MARKET"] else ")."))
            st.dataframe(refs.drop(columns=["KEY"]).round(1), use_container_width=True, hide_index=True)
    st.markdown("### 🧹 Noise filters")
    st.table(pd.DataFrame(sc.filters))
    st.markdown("### 📋 The five checks")
    st.table(pd.DataFrame(sc.rows))
    for note in sc.notes:
        st.caption("• " + note)
    st.caption("The verdict that decides a bet is the Pinnacle price (first box): 💰 PLAY = DraftKings pays at least "
               f"{sharp_price.PLAY_EV:g}% more than Pinnacle's fair price. The whale verdict (FILTERED / LEAN / SHARP) is context only: a PLAY "
               "can show FILTERED (for example a +397 moneyline is outside the whale filter's price band) and is still a PLAY. "
               "SHARP = checks 1, 3, 4 and 5 all met. LEAN = check 1 plus at least one more. A pick that fails a noise filter shows as FILTERED.")
    if mv is not None and mv.has_history:
        st.caption(f"First line this app saw: {mv.open_line} at {mv.open_ts} ({mv.n_points} readings). That is not necessarily the true opener.")


def render_log(league: str, odds_key: str, now: pd.Timestamp) -> None:
    """Signal log, validation tables and grading."""
    signals = all_signals()
    st.markdown("### 📒 Does the Auditor beat the market?")
    st.markdown("**💰 PLAY picks (DraftKings beats Pinnacle)**")
    for line in audit_log.play_verdict(signals):
        (st.success if "real edge" in line else st.info)(line)
    cmp_rules = audit_log.rule_compare(signals)
    if not cmp_rules.empty:
        st.markdown("**New vs old PLAY rule** (PIN_CLV_EV_% = average value against Pinnacle's last price before the start: the fair "
                    "test, long before win / loss settles. Give it ~100 graded picks per row.)")
        st.dataframe(cmp_rules.round(1), use_container_width=True, hide_index=True)
    st.markdown("**🐋 Whale signals**")
    n_col = int(signals["LOGGED_BY"].eq("collector").sum()) if not signals.empty else 0
    st.caption(f"{len(signals)} picks: {len(signals) - n_col} logged by this app, {n_col} by the background collector.")
    for line in audit_log.verdict(signals):
        st.info(line)
    if not signals.empty:
        st.markdown("**By tier** (LOW / HIGH = 95% range; BEAT_CLOSE_% = picks whose line was better than the last line the app saw; "
                    "PIN_CLV_EV_% = average value against Pinnacle's last price before the start, BEAT_PIN_% = share above zero)")
        st.dataframe(audit_log.summary(signals, "TIER").round(1), use_container_width=True, hide_index=True)
        st.markdown("**By source** (why the pick was logged: off-market price, whale money, both, or filtered as noise)")
        st.dataframe(audit_log.summary(signals, "SOURCE").round(1), use_container_width=True, hide_index=True)
        st.markdown("**By market**")
        st.dataframe(audit_log.summary(signals, "MARKET").round(1), use_container_width=True, hide_index=True)
        st.markdown("**By check** (which of the five checks pick winners: a useful check shows Yes clearly above No; "
                    "trust it only after ~100 graded picks per row)")
        st.dataframe(audit_log.by_check(signals).round(1), use_container_width=True, hide_index=True)
        st.markdown("**By checks met**")
        st.dataframe(audit_log.by_score(signals).round(1), use_container_width=True, hide_index=True)
    if st.button("Grade finished games (free, from ESPN)"):
        graded, n, err = collector.grade_free(get_signals(), now)
        if err:
            try:
                scores, _ = fetch_scores(SPORT_CONFIG[league].api_key, odds_key)
                graded, n2 = audit_log.grade(graded, scores, now)
                n += n2
                err += " (fell back to The Odds API scores for " + league + ": 2 credits)"
            except OddsAPIError as exc:
                err += f"; Odds API fallback failed: {exc}"
            st.warning(err)
        store_signals(graded, force=True)
        st.success(f"Graded {n} pick(s).")
    if not signals.empty:
        recent_sig = signals.sort_values("FIRST_SEEN", ascending=False).head(200).reset_index(drop=True)
        row_click.clickable_table(st, recent_sig, recent_sig, open_in_audit, "aud_log", use_container_width=True, hide_index=True)
        st.download_button("Download signal log (CSV)", signals.to_csv(index=False), file_name="auditor_signals.csv")
    st.caption("This app logs picks while it is open; the background collector logs them every 30 minutes and grades them itself. "
               "The 'closing line' is the last line seen before the start. FLAGS = the five checks in order (Y yes, N no, ? not yet known).")


def main() -> None:
    """Page entry point."""
    st.set_page_config(page_title="Universal Sharp & Whale Action Auditor", page_icon="⚡", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    st.title("⚡ Universal Sharp & Whale Action Auditor")
    st.markdown("**PLAY** = DraftKings is paying more than **Pinnacle** (the sharpest book) says the side is worth. "
                "Handle / bet splits from **DraftKings Network** and the five whale checks are shown as context.")

    cloud_store.configure(load_secret("GITHUB_GIST_TOKEN"))
    league, odds_key, override, manual = render_sidebar()
    cfg = SPORT_CONFIG[league]
    if not odds_key:
        st.warning("⚠️ No Odds API key found. Add ODDS_API_KEY to .streamlit/secrets.toml (or your environment), or enter it under 🔑 API key in the sidebar.")
        return
    use_pin = bool(st.session_state.get("aud_pinnacle"))
    try:
        try:                       # 10 books (Pinnacle + 8 for the consensus) cost the same 1 credit per market as DraftKings + Pinnacle
            games, remaining = cached_featured(cfg.api_key, odds_key, ",".join(sharp_price.CONSENSUS_BOOKS) if use_pin else "")
        except OddsAPIError:
            if not use_pin:
                raise
            games, remaining = cached_featured(cfg.api_key, odds_key, "draftkings,pinnacle")     # a book key refused: the old pair
    except OddsAPIError as exc:
        st.error(str(exc))
        return
    if remaining is not None:
        st.sidebar.caption(f"Odds API credits remaining: {remaining}")
    if not games:
        st.info(f"No upcoming games found for {league}. Check API quota or schedule.")
        return

    now = pd.Timestamp.now(tz="UTC")
    history, added = append_new(get_history(), rows_from_games(games, league, now.isoformat()))
    if added:
        store_history(prune(history, now))
        history = get_history()
    with st.sidebar:
        labels = {g["id"]: game_label(g) for g in games}
        news_ids = list(st.multiselect("Games with injury / lineup news", list(labels), format_func=lambda i: labels[i],
                                       help="Moves after news are everyone's money, not sharp money: marked games are filtered out.") or [])
    split_rows, split_status, diag = load_splits(league, override)
    split_hist = get_split_history()
    st.session_state["aud_games"] = games
    scan_hist, scan_splits = with_collector(history, split_hist, games)
    pin_hist, n_pin = append_new(get_pin_history(), sharp_price.pin_rows(games, league, now.isoformat()))
    if n_pin:
        store_pin_history(prune(pin_hist, now))
        pin_hist = get_pin_history()
    best, all_sides = scan_board(games, league, split_rows, scan_hist, now, scan_splits, news_ids, pin_history=pin_hist)
    split_hist, n_split = sh.append_new(split_hist, sh.rows_from_sides(all_sides, now.isoformat()))
    if n_split:
        store_split_history(sh.prune(split_hist, now))

    before = get_signals()
    signals, n_new = audit_log.record(before, best, league, now.isoformat(), extra=all_sides)
    signals, n_play = audit_log.record_plays(signals, all_sides, league, now.isoformat())
    signals = audit_log.update_closing(signals, all_sides, now)
    signals = audit_log.finalize_clv(sharp_price.update_pin_close(signals, games, league, now), now)
    n_new += n_play
    if n_new or not signals.equals(before):
        store_signals(signals)

    tab_board, tab_audit, tab_parlay, tab_log = st.tabs(["🏆 Board", "🔍 Audit a game", "🎟️ Parlay", "📒 Signal log"])
    with tab_board:
        render_board(best, split_status, split_rows, diag, len(history), all_sides)
    with tab_audit:
        render_audit(league, games, odds_key, split_rows, all_sides, scan_hist, scan_splits, news_ids, manual, now)
    with tab_parlay:
        parlay_ui.render_parlay(st, all_sides)
    with tab_log:
        render_log(league, odds_key, now)
    cloud_store.flush()


if __name__ == "__main__":
    main()
