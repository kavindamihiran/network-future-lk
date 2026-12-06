"""Network Future LK: a next-year internet report card for every town of Sri Lanka, read at each town's centre.

Run locally:  streamlit run app/streamlit_app.py
All forecasts are precomputed by src/forecast.py into app/data/, so the app needs no ML libraries.
"""
from __future__ import annotations

import json
from functools import partial
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

DATA = Path(__file__).parent / "data"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import importlib  # noqa: E402

import predictor as _predictor  # noqa: E402
import time_series as _time_series  # noqa: E402

# src/ is outside the app folder, so a redeploy that keeps the process alive would keep the old modules: reload them
_predictor, _time_series = importlib.reload(_predictor), importlib.reload(_time_series)
from predictor import Predictor, defaults_from_row, features_from_inputs  # noqa: E402  (shared with src/forecast.py)
from time_series import clean_series, fit_arima  # noqa: E402  (ARIMA per area, shared with src/time_series.py)
SL_BOUNDS = dict(west=77.5, east=84.0, south=4.5, north=11.0)
SL_CENTER, SL_ZOOM = dict(lat=7.85, lon=80.7), 6.35
# chart colours: mid tones that read on both the light and the dark theme
GOOD, MID, BAD, GREY, TEAL = "#16a34a", "#d97706", "#dc2626", "#94a3b8", "#0d9488"
GRID = "rgba(128,128,128,0.22)"
# page colours (cards, text, icons): CSS variables that follow the current theme, defined in the style block below
INK, MUTED, LINE, CARD = "var(--nf-ink)", "var(--nf-muted)", "var(--nf-line)", "var(--nf-card)"
T_GOOD, T_MID, T_BAD, T_TEAL, T_PURPLE = "var(--nf-good)", "var(--nf-mid)", "var(--nf-bad)", "var(--nf-teal)", "var(--nf-purple)"

st.set_page_config(page_title="Network Future LK", page_icon=str(Path(__file__).parent / "assets" / "logo.svg"),
                   layout="wide")

# ------------------------------------------------------------------ icons (inline SVG, no emoji)
def icon(name: str, color: str = INK, size: int = 18) -> str:
    paths = {
        "logo": '<path d="M2 20h20"/><path d="M5 20v-4"/><path d="M9 20v-8"/><path d="M13 20v-11"/><path d="M17 20V5"/>'
                '<path d="M15.5 6.5 17 5l1.5 1.5"/>',
        "up": '<path d="M12 19V5"/><path d="m5 12 7-7 7 7"/>',
        "upload": '<path d="M12 15V3"/><path d="m7 8 5-5 5 5"/><path d="M5 21h14"/>',
        "alert": '<path d="M10.3 3.9 1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z"/><path d="M12 9v4"/><path d="M12 17h.01"/>',
        "check": '<circle cx="12" cy="12" r="10"/><path d="m8 12 3 3 5-6"/>',
        "cross": '<circle cx="12" cy="12" r="10"/><path d="m15 9-6 6"/><path d="m9 9 6 6"/>',
        "pin": '<path d="M12 22s7-6.1 7-12a7 7 0 0 0-14 0c0 5.9 7 12 7 12z"/><circle cx="12" cy="10" r="2.5"/>',
        "speed": '<path d="M12 14 16 9"/><path d="M3.3 17a9 9 0 1 1 17.4 0"/>',
        "info": '<circle cx="12" cy="12" r="10"/><path d="M12 16v-4"/><path d="M12 8h.01"/>',
    }
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" '
            f'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" '
            f'style="vertical-align:-3px;stroke:{color}">{paths[name]}</svg>')  # in style, so CSS variables work


st.markdown(f"""
<style>
/* Streamlit sets color-scheme on the app to match its light or dark theme, so light-dark() follows it live */
.stApp {{
  --nf-ink: light-dark(#0f172a, #f1f5f9); --nf-muted: light-dark(#64748b, #a3acb9);
  --nf-line: light-dark(#e2e8f0, #313744); --nf-card: light-dark(#ffffff, #1a1d26);
  --nf-hero: light-dark(#f0fdfa, #102a2a);
  --nf-good: light-dark(#15803d, #4ade80); --nf-mid: light-dark(#b45309, #fbbf24); --nf-bad: light-dark(#b91c1c, #f87171);
  --nf-teal: light-dark(#0f766e, #2dd4bf); --nf-purple: light-dark(#7c3aed, #a78bfa); --nf-indigo: light-dark(#4338ca, #a5b4fc);
  --nf-teal-bg: light-dark(#ccfbf1, rgba(45,212,191,.16)); --nf-teal-fg: light-dark(#115e59, #5eead4);
  --nf-good-bg: light-dark(#dcfce7, rgba(74,222,128,.16)); --nf-good-fg: light-dark(#166534, #86efac);
  --nf-mid-bg: light-dark(#fef3c7, rgba(251,191,36,.16)); --nf-mid-fg: light-dark(#92400e, #fcd34d);
  --nf-low-bg: light-dark(#f1f5f9, rgba(148,163,184,.18)); --nf-low-fg: light-dark(#475569, #cbd5e1);
  --nf-bad-bg: light-dark(#fee2e2, rgba(248,113,113,.16)); --nf-indigo-bg: light-dark(#e0e7ff, rgba(165,180,252,.16));
  --nf-band1: light-dark(#fee2e2, rgba(248,113,113,.22)); --nf-band2: light-dark(#fef3c7, rgba(251,191,36,.22));
  --nf-band3: light-dark(#ecfccb, rgba(163,230,53,.20)); --nf-band4: light-dark(#dcfce7, rgba(74,222,128,.22));
  --nf-band5: light-dark(#ccfbf1, rgba(45,212,191,.22));
}}
.block-container {{padding-top: 1.6rem; max-width: 1400px;}}
.nf-head {{display:flex; align-items:center; gap:12px; margin-bottom:2px}}
.nf-head h1 {{font-size:1.65rem; margin:0}}
.nf-sub {{color:{MUTED}; margin:0 0 10px 0}}
.nf-card {{border:1px solid {LINE}; border-radius:12px; padding:14px 16px; background:{CARD}; margin-bottom:10px}}
.nf-card h3 {{font-size:1.05rem; margin:0 0 4px 0; color:{INK}}}
.nf-card b, .nf-card strong {{color:{INK}}}
.nf-chance {{font-size:1.05rem; font-weight:700; min-width:3.2em; text-align:right}}
.nf-row {{display:flex; align-items:center; gap:10px; padding:7px 0; border-top:1px solid {LINE}}}
.nf-row:first-of-type {{border-top:none}}
.nf-q {{flex:1; color:{INK}; font-size:.93rem}}
.nf-q small {{display:block; color:{MUTED}; font-size:.78rem}}
.nf-pill {{font-size:.72rem; font-weight:600; padding:2px 8px; border-radius:999px; white-space:nowrap}}
.nf-big {{font-size:1.5rem; font-weight:700; color:{INK}}}
.nf-muted {{color:{MUTED}; font-size:.85rem}}
.nf-bar {{height:7px; border-radius:4px; background:{LINE}; overflow:hidden; margin-top:4px}}
.nf-bar > div {{height:100%}}
.nf-stat {{border:1px solid {LINE}; border-radius:12px; padding:12px 14px; background:{CARD}}}
.nf-stat b {{font-size:1.35rem; color:{INK}}}
/* the section tabs look and feel like buttons, so visitors see they can switch sections */
.nf-tabs-hint {{color:{MUTED}; font-size:.85rem; margin:4px 0 6px 0}}
.stTabs [role="tablist"] {{gap:10px; flex-wrap:wrap; border-bottom:none; padding:2px 2px 10px 2px}}
.stTabs [role="tablist"]::after, .stTabs .react-aria-SelectionIndicator {{display:none}}
.stTabs [data-testid="stTab"] {{height:auto; padding:10px 20px; border:1px solid {LINE}; border-radius:10px;
  background:{CARD}; color:{INK}; box-shadow:0 1px 3px rgba(0,0,0,.12); transition:all .15s ease}}
.stTabs [data-testid="stTab"] p {{font-size:1.05rem; font-weight:600}}
.stTabs [data-testid="stTab"]:hover {{border-color:{T_TEAL}; background:var(--nf-teal-bg); color:{INK}}}
.stTabs [data-testid="stTab"][aria-selected="true"] {{background:#0f766e; border-color:#0f766e; color:#fff;
  box-shadow:0 2px 6px rgba(15,118,110,.35)}}
.stTabs [data-testid="stTab"][aria-selected="true"] p {{color:#fff}}
</style>""", unsafe_allow_html=True)


# ------------------------------------------------------------------ data
def data_version() -> tuple:
    """Changes whenever a data file changes, so the cache below never serves an old copy after a redeploy."""
    return tuple((f.name, f.stat().st_size, f.stat().st_mtime_ns) for f in sorted(DATA.iterdir()) if f.is_file())


@st.cache_data
def load(version: tuple):
    areas = pd.read_parquet(DATA / "areas.parquet")
    towns = pd.read_parquet(DATA / "towns.parquet")
    hist = pd.read_parquet(DATA / "history.parquet")
    nat = pd.read_parquet(DATA / "national.parquet")
    meta = json.load(open(DATA / "meta.json"))
    ins = json.load(open(DATA / "insights.json"))
    tsf = pd.read_parquet(DATA / "ts_forecast.parquet").set_index(["net_type", "quadkey"])
    tsm = json.load(open(DATA / "ts_metrics.json"))
    return areas, towns, hist, nat, meta, ins, tsf, tsm


areas, towns, hist, nat, meta, ins, tsf, tsm = load(data_version())
T_LAST = int(hist["t"].max())


def ts_html(mean_log: float, se_log: float, last_mbps: float, order: str, note: str = "") -> str:
    """One line describing the ARIMA time-series forecast (fitted to this area's own history only)."""
    if not np.isfinite(mean_log):
        return f'<p class="nf-muted" style="margin:8px 0 0 0">Time-series model (ARIMA): not enough history for this town centre.</p>'
    z = 1.2816
    q50, q10, q90 = np.expm1(mean_log), np.expm1(mean_log - z * se_log), np.expm1(mean_log + z * se_log)
    from scipy.stats import norm
    p_up = 1 - norm.cdf((np.log1p(last_mbps) - mean_log) / max(se_log, 1e-3))
    lv, cov, mae = arima_conf()
    bg, fg = PILL_COLORS[lv]
    return (f'<div class="nf-row" style="border-top:1px dashed {LINE};margin-top:4px">{icon("speed", T_PURPLE, 20)}'
            f'<div class="nf-q">Second opinion: download about {q50:.0f} Mbps in {meta["target"]}'
            f'<small>ARIMA{order}, a simpler model that looks only at this town centre\'s own past speeds{note}. '
            f'Likely between {q10:.0f} and {q90:.0f} Mbps; chance download goes up {pct(p_up)}. Less reliable than the '
            f'main forecast.</small></div>'
            f'<span class="nf-pill" style="background:{bg};color:{fg};text-align:center;line-height:1.25" '
            f'title="In testing its 80% range held the real speed only {cov:.0%} of the time (typical error {mae:.0f} Mbps)">'
            f'{lv} confidence<br><span style="font-weight:400">range right {cov:.0%}</span></span></div>')


def pct(p: float) -> str:
    """A chance as text. The models are never fully sure, so never show a flat 0% or 100%."""
    return "under 1%" if p < .005 else "over 99%" if p > .995 else f"{p:.0%}"


Q = meta["questions"]
NET_LABEL = {"mobile": "Mobile", "fixed": "Fixed broadband", "all": "Both networks"}
QUESTION_UI = {
    "speed_up": dict(label="Will download speed go up?", short="Download going up", icon="up", good_high=True,
                     yes="Download speed likely to go up", no="Download speed may not go up",
                     chance="chance download goes up", top="Most likely to get faster download",
                     bottom="Least likely to get faster download", town_text="towns likely to get faster download"),
    "upload_up": dict(label="Will upload speed go up?", short="Upload going up", icon="upload", good_high=True,
                      yes="Upload speed likely to go up", no="Upload speed may not go up",
                      chance="chance upload goes up", top="Most likely to get faster upload",
                      bottom="Least likely to get faster upload", town_text="towns likely to get faster upload"),
    "slowest20": dict(label="Risk of being in Sri Lanka's slowest 20%", short="Slowest 20% risk", icon="alert",
                      good_high=False, yes="At risk: likely among the slowest 20%",
                      no="Not likely among the slowest 20%", chance="chance of being in the slowest 20%",
                      top="Lowest risk of being in the slowest 20%", bottom="Highest risk of being in the slowest 20%",
                      town_text="towns at risk of being among the slowest 20%"),
}
SLOWEST_MEANS = "by download speed, compared with every measured area on the same network"


def is_yes(d, k: str):
    """The yes answer for each town centre (speed up also needs the speed estimate to rise)."""
    return d["likely_up"].astype(bool) if k == "speed_up" else d[f"p_{k}"] >= .5


def quarter_name(t: int) -> str:
    return f"{2019 + t // 4} Q{t % 4 + 1}"


def use_for(mbps: float) -> str:
    if mbps < 10:
        return "Basic browsing and messaging"
    if mbps < 25:
        return "Video calls and standard video"
    if mbps < 50:
        return "HD streaming and working from home"
    if mbps < 100:
        return "4K streaming and several users at once"
    return "Very fast: heavy use by a whole household"


PILL_COLORS = {"High": ("var(--nf-good-bg)", "var(--nf-good-fg)"), "Medium": ("var(--nf-mid-bg)", "var(--nf-mid-fg)"),
               "Low": ("var(--nf-low-bg)", "var(--nf-low-fg)")}
MIN_LIFT = 0.05  # accuracy counts as good only if it beats "always give the usual answer" by 5+ points


def level_of(pct: float) -> str:
    pct = round(pct, 2)  # judge the figure the user sees
    return "High" if pct >= 0.80 else "Medium" if pct >= 0.65 else "Low"


RARE = 0.25  # an outcome rarer than this makes plain accuracy misleading


def confidence(key: str, band: str, p: float) -> tuple[str, float, str, str]:
    """(level, value, short label, full explanation) for one yes/no answer, from the most meaningful test result.

    Common outcomes: accuracy, when answers this sure beat always giving the usual answer by MIN_LIFT; otherwise the
    stricter balanced accuracy. Rare outcomes (slowest 20%): accuracy is inflated by the many easy "no"s, so a "yes"
    shows its precision (how often such a flag came true) and a "no" shows how often such a "no" turned out wrong,
    each against the usual rate."""
    q = Q[key]
    c = next((c for c in q["confidence"] if c["band"] == band), None)
    if c is None:
        return "Low", float("nan"), "", "not tested"
    base = (q.get("outcome") or {}).get("base_rate")
    if base is not None and min(base, 1 - base) < RARE and c.get("yes_precision") is not None:
        if p >= .5:
            v = c["yes_precision"]
            return (level_of(v), v, "precision", f"precision: {v:.0%} of answers like this came true in testing, "
                    f"against {base:.0%} for any area")
        v = c["no_missed"]
        lv = "High" if v <= base / 3 else "Medium" if v <= base * 2 / 3 else "Low"
        return (lv, v, "missed", f"{v:.0%} of answers like this turned out wrong in testing, against {base:.0%} "
                f"for any area")
    acc, maj = c["accuracy"], c["majority_in_band"]
    if acc - maj >= MIN_LIFT:
        return level_of(acc), acc, "right in tests", f"right {acc:.0%} of the time in testing"
    bal = min(q["test"][q["model"]]["balanced_accuracy"], acc)
    return (level_of(bal), bal, "balanced accuracy", f"balanced accuracy {bal:.0%} in testing (accuracy here mostly "
            f"came from the usual answer)")


def conf_short(key: str, band: str, p: float) -> str:
    """A compact confidence for small spaces such as the map hover, e.g. "High confidence (6% missed)"."""
    lv, val, short, _ = confidence(key, band, p)
    return f"{lv} confidence ({val:.0%} {short})" if np.isfinite(val) else f"{lv} confidence"


def conf_short(key: str, band: str, p: float) -> str:
    """Short confidence label for tables, the same words as the pills."""
    lv, val, short, _ = confidence(key, band, p)
    return f"{lv}: {val:.0%} {short}" if np.isfinite(val) else lv


def pill(band: str, key: str, p: float) -> str:
    lv, val, short, long = confidence(key, band, p)
    bg, fg = PILL_COLORS[lv]
    num = f"<br><span style='font-weight:400'>{val:.0%} {short}</span>" if np.isfinite(val) else ""
    return (f'<span class="nf-pill" style="background:{bg};color:{fg};text-align:center;line-height:1.25" title="{long}">'
            f'{lv} confidence{num}</span>')


LEVEL_INK = {"High": T_GOOD, "Medium": T_MID, "Low": MUTED}


def chance_html(key: str, band: str, p: float) -> str:
    """A chance coloured by its confidence, with the test result on hover (for compact lists)."""
    lv, _, _, long = confidence(key, band, p)
    return f'<span class="nf-chance" style="color:{LEVEL_INK[lv]}" title="{lv} confidence: {long}">{pct(p)}</span>'


SP = meta["speed"]


def speed_conf_html() -> str:
    """Confidence for the ML speed figure: how often its range held in testing (details on hover)."""
    cov, ape = SP["range_coverage"], SP["model"]["median_ape"]
    lv = level_of(cov)
    bg, fg = PILL_COLORS[lv]
    tip = f'In testing the likely range held the real speed for {cov:.0%} of areas; the about figure was typically off by {ape:.0%}'
    return (f'<p style="margin:4px 0"><span class="nf-pill" style="background:{bg};color:{fg}" title="{tip}">'
            f'{lv} confidence &middot; range right {cov:.0%} in tests</span></p>')


def arima_conf() -> tuple[str, float, float]:
    a = tsm["speed"].get("ARIMA (per area)", {})
    cov = a.get("range_coverage", float("nan"))
    return (level_of(cov) if np.isfinite(cov) else "Low"), cov, a.get("median_ae_mbps", float("nan"))


def answer_html(k: str, p: float, conf: str, q50: float, down_now: float, up_now: float,
                before: float | None = None) -> str:
    """One yes/no answer for a town centre, saying exactly what the chance is a chance of."""
    ui = QUESTION_UI[k]
    yes = p >= .5
    good = yes if ui["good_high"] else not yes
    txt, mark = (ui["yes"] if yes else ui["no"]), icon("check" if good else "cross", T_GOOD if good else T_BAD, 20)
    # the yes/no model and the speed estimate can disagree when the outlook is close: say so plainly
    if k == "speed_up" and yes != (q50 > down_now):
        txt, mark = "Download speed likely to stay about the same", icon("info", T_MID, 20)
    was = f" (was {pct(before)})" if before is not None and abs(before - p) >= 0.005 else ""
    if k == "speed_up":
        detail = f"{down_now:.0f} Mbps now; {ui['chance']} by {meta['target']}: {pct(p)}{was}"
    elif k == "upload_up":
        detail = f"{up_now:.0f} Mbps now; {ui['chance']} by {meta['target']}: {pct(p)}{was} (no Mbps forecast for upload)"
    else:
        detail = f"slowest 20% {SLOWEST_MEANS}; chance in {meta['target']}: {pct(p)}{was}"
    return f'<div class="nf-row">{mark}<div class="nf-q">{txt}<small>{detail}</small></div>{pill(conf, k, p)}</div>'


def colour_for(key: str, p: float) -> float:
    """0 = bad (red) ... 1 = good (green) for colouring towns."""
    return 1 - p if key == "slowest20" else p


SCALE = [[0, BAD], [0.5, "#facc15"], [1, GOOD]]

# ------------------------------------------------------------------ header
st.markdown(f'<div class="nf-head">{icon("logo", T_TEAL, 34)}<h1>Network Future LK</h1></div>'
            f'<p class="nf-sub">Your town\'s internet one year from now: forecasts for <b>{meta["target"]}</b> '
            f'from speed tests up to {meta["latest"]}.</p>', unsafe_allow_html=True)

AREA_AVG_NOTE = "Average of all speed tests here, every provider and plan; your own plan's limit still applies."

st.markdown('<p class="nf-tabs-hint">Choose a section:</p>', unsafe_allow_html=True)
tab_home, tab_map, tab_try, tab_list, tab_ins, tab_how = st.tabs(
    ["Overview", "Map", "Try it yourself", "Priority list", "Insights", "How it works"])

# ------------------------------------------------------------------ tab 1: overview (first-time visitors land here)
with tab_home:
    n_towns = towns["town"].nunique()
    tm = towns[towns["net_type"] == "mobile"]

    def bubble(name: str, bg: str = "var(--nf-teal-bg)", fg: str = T_TEAL, size: int = 40) -> str:
        """An icon in a round coloured badge."""
        return (f'<span style="display:inline-flex;width:{size}px;height:{size}px;border-radius:50%;background:{bg};'
                f'align-items:center;justify-content:center;flex:none">{icon(name, fg, size // 2)}</span>')

    # --- hero: welcome + how it works in 3 steps (left), preview map (right)
    h1, h2 = st.columns([1.25, 1], gap="medium")
    steps_ = [("speed", "Speed tests", f"Public Ookla tests from 2019 to {meta['latest']}"),
              ("logo", "Models learn", "Machine learning finds how towns' speeds change"),
              ("check", "Forecast", f"Each town's outlook for {meta['target']}, with a tested confidence")]
    arrow = f'<span style="color:{MUTED};font-size:1.4rem;align-self:center">&rarr;</span>'
    strip = arrow.join(f'<div style="flex:1;text-align:center">{bubble(ic, size=48)}<div style="font-weight:700;color:{INK};'
                       f'margin-top:6px">{t}</div><div class="nf-muted" style="font-size:.8rem">{x}</div></div>'
                       for ic, t, x in steps_)
    h1.markdown(f'''<div class="nf-card" style="padding:22px 24px;background:linear-gradient(135deg,var(--nf-hero) 0%,var(--nf-card) 60%)">
<h3 style="font-size:1.45rem">{icon("logo", T_TEAL, 26)} Welcome to Network Future LK</h3>
<p style="margin:8px 0 18px 0;color:{INK};font-size:1.02rem">What will your town's internet be like a year from now?
This app forecasts <b>{meta["target"]}</b> for <b>{n_towns} towns</b> across Sri Lanka, on both mobile and fixed broadband.</p>
<div style="display:flex;gap:8px">{strip}</div></div>''', unsafe_allow_html=True)
    mf = go.Figure(go.Scattermap(
        lat=tm["lat"], lon=tm["lon"], mode="markers",
        marker=dict(size=8 + 14 * np.sqrt(tm["population"] / tm["population"].max()),
                    color=[colour_for("speed_up", v) for v in tm["p_speed_up"]], colorscale=SCALE, cmin=0, cmax=1, opacity=0.9)))
    mf.update_layout(map=dict(style="carto-positron", center=SL_CENTER, zoom=5.35), margin=dict(l=0, r=0, t=0, b=0), height=300,
                     dragmode=False, hovermode=False)
    with h2.container(border=True):
        st.plotly_chart(mf, width="stretch", config=dict(displayModeBar=False, scrollZoom=False), key="home_map")
        st.caption(f"Each dot is a town (mobile). **Green** = download likely faster in {meta['target']}, "
                   f"**red** = unlikely. Open the **Map** tab to explore your town.")

    # --- three questions
    st.markdown("#### Three questions answered for every town")
    q_text = {"speed_up": "Will download be faster next year? Also gives an \"about N Mbps\" figure and what that speed is good for.",
              "upload_up": "Will upload (sending files, video calls, posting) be faster next year?",
              "slowest20": f"Is the town likely to be among Sri Lanka's slowest 20% ({SLOWEST_MEANS})?"}
    q_col = {"speed_up": ("var(--nf-good-bg)", T_GOOD), "upload_up": ("var(--nf-indigo-bg)", "var(--nf-indigo)"),
             "slowest20": ("var(--nf-bad-bg)", T_BAD)}
    for col, (k, ui) in zip(st.columns(3), QUESTION_UI.items()):
        col.markdown(f'<div class="nf-stat" style="height:100%;display:flex;gap:12px">{bubble(ui["icon"], *q_col[k])}'
                     f'<div><b style="font-size:1rem">{ui["label"]}</b><div class="nf-muted" style="margin-top:4px">{q_text[k]}'
                     f'</div></div></div>', unsafe_allow_html=True)

    # --- at a glance: stat cards, then three small charts
    st.markdown(f"#### At a glance: {meta['latest']} to {meta['target']}")
    n_up = int(is_yes(tm, "speed_up").sum())
    stats = [("pin", f"{len(tm)}", "towns with a mobile forecast"),
             ("speed", f"{tm['down_mbps'].median():.0f} Mbps", f"typical town's mobile download now ({meta['latest']})"),
             ("up", f"{tm['speed_q50'].median():.0f} Mbps", f"typical town's mobile download in {meta['target']}"),
             ("check", f"{n_up} of {len(tm)}", "towns likely to get faster mobile download")]
    for col, (ic, v, lab) in zip(st.columns(4), stats):
        col.markdown(f'<div class="nf-stat" style="display:flex;gap:12px;align-items:center">{bubble(ic)}'
                     f'<div><b>{v}</b><div class="nf-muted">{lab}</div></div></div>', unsafe_allow_html=True)

    v1, v2 = st.columns(2, gap="medium")
    with v1.container(border=True):
        nets = ["mobile", "fixed"]
        out = []
        for n_ in nets:
            d_ = towns[towns["net_type"] == n_]
            y_ = is_yes(d_, "speed_up")
            out.append((int(y_.sum()), int((~y_).sum())))
        df_ = go.Figure()
        df_.add_trace(go.Bar(y=[NET_LABEL[n] for n in nets], x=[o[0] for o in out], name="Likely faster", orientation="h",
                             marker_color=GOOD, text=[o[0] for o in out], textposition="inside"))
        df_.add_trace(go.Bar(y=[NET_LABEL[n] for n in nets], x=[o[1] for o in out], name="Not likely faster", orientation="h",
                             marker_color=GREY, text=[o[1] for o in out], textposition="inside"))
        df_.update_layout(barmode="stack", title=f"How many towns will get faster download?", height=250,
                          margin=dict(l=0, r=0, t=40, b=0), xaxis=dict(title="towns", gridcolor=GRID),
                          legend=dict(orientation="h", y=-0.5))
        st.plotly_chart(df_, width="stretch", config=dict(displayModeBar=False), key="home_outlook")
    with v2.container(border=True):
        now_ = [towns.loc[towns["net_type"] == n, "down_mbps"].median() for n in nets]
        fut_ = [towns.loc[towns["net_type"] == n, "speed_q50"].median() for n in nets]
        sf = go.Figure()
        sf.add_trace(go.Bar(x=[NET_LABEL[n] for n in nets], y=now_, name=f"Now ({meta['latest']})", marker_color=GREY,
                            text=[f"{v:.0f}" for v in now_], textposition="outside"))
        sf.add_trace(go.Bar(x=[NET_LABEL[n] for n in nets], y=fut_, name=f"Forecast ({meta['target']})", marker_color=TEAL,
                            text=[f"{v:.0f}" for v in fut_], textposition="outside"))
        sf.update_layout(barmode="group", title="Typical town download speed (Mbps)", height=250,
                         margin=dict(l=0, r=0, t=40, b=0),
                         yaxis=dict(gridcolor=GRID, range=[0, max(now_ + fut_) * 1.25]), legend=dict(orientation="h", y=-0.2))
        st.plotly_chart(sf, width="stretch", config=dict(displayModeBar=False), key="home_speeds")

    # --- speed ladder: what a speed is good for, with the typical mobile town now and next year
    bands = [(0, 10, "Browsing & messaging", "var(--nf-band1)"), (10, 25, "Video calls", "var(--nf-band2)"),
             (25, 50, "HD streaming, work from home", "var(--nf-band3)"), (50, 100, "4K, several users", "var(--nf-band4)"),
             (100, 200, "Whole household, heavy use", "var(--nf-band5)")]

    def ladder_pos(mbps: float) -> float:
        """Where a speed sits on the ladder, 0..100%, each band taking an equal share."""
        for i, (lo, hi, _, _) in enumerate(bands):
            if mbps < hi or i == len(bands) - 1:
                return 100 * (i + min(max((mbps - lo) / (hi - lo), 0), 1)) / len(bands)

    segs = "".join(f'<div style="flex:1;background:{c};padding:8px 6px;font-size:.78rem;color:{INK};text-align:center;'
                   f'border-right:2px solid {CARD}"><b>{lo}{"+" if hi == 200 else "–" + str(hi)} Mbps</b><br>{lab}</div>'
                   for lo, hi, lab, c in bands)
    marks = "".join(f'<div style="position:absolute;left:{ladder_pos(v)}%;top:0;transform:translateX(-50%);text-align:center">'
                    f'<div style="background:{c};color:#fff;font-size:.75rem;font-weight:700;padding:2px 8px;border-radius:999px;'
                    f'white-space:nowrap">{lab}: {v:.0f}</div><div style="width:2px;height:12px;background:{c};margin:0 auto"></div></div>'
                    for v, lab, c in ((tm["down_mbps"].median(), "Now", "#64748b"), (tm["speed_q50"].median(), meta["target"], "#0f766e")))
    st.markdown(f'''<div class="nf-card"><h3>{icon("speed", T_TEAL)} What is that speed good for?</h3>
<p class="nf-muted" style="margin:0 0 6px 0">The typical town's mobile download, now and forecast, on a ladder of everyday uses.</p>
<div style="position:relative;height:36px">{marks}</div>
<div style="display:flex;border-radius:10px;overflow:hidden">{segs}</div></div>''', unsafe_allow_html=True)

    st.markdown("&nbsp;", unsafe_allow_html=True)
    g1, g2 = st.columns([1.3, 1])
    guide = [("pin", "Map", "Start here. Pick your town to see its report card for next year, plus its speed history."),
             ("speed", "Try it yourself", "Type in your own speed-test results and watch the forecast change."),
             ("alert", "Priority list", "Towns most at risk of being among the slowest 20%, ranked for planners."),
             ("up", "Insights", "Four national trends: growth, catching up, the Colombo gap, and provinces."),
             ("info", "How it works", "The models, how they were tested, and how accurate they are.")]
    rows = "".join(f'<div class="nf-row">{icon(ic, T_TEAL, 20)}<div class="nf-q"><b>{nm}</b><small>{tx}</small></div></div>'
                   for ic, nm, tx in guide)
    g1.markdown(f'<div class="nf-card"><h3>Where to go next</h3>{rows}'
                f'<p class="nf-muted" style="margin:8px 0 0 0">Click a tab name at the top of the page to open it.</p></div>',
                unsafe_allow_html=True)
    lv_text = {"High": "right 80% of the time or more in testing", "Medium": "right 65 to 80% of the time",
               "Low": "right under 65% of the time: treat it as a rough hint"}
    pills = "".join(f'<div class="nf-row"><span class="nf-pill" style="background:{PILL_COLORS[lv][0]};color:{PILL_COLORS[lv][1]}">'
                    f'{lv} confidence</span><div class="nf-q" style="font-size:.88rem">{tx}</div></div>' for lv, tx in lv_text.items())
    g2.markdown(f'''<div class="nf-card"><h3>How to read the results</h3>
<p class="nf-muted" style="margin:0 0 4px 0">A <b>chance</b> (for example 72%) says how likely the answer is. A label next
to it says how far to trust it, based on how answers like it did in testing:</p>{pills}
<p class="nf-muted" style="margin:8px 0 0 0">Speeds in Mbps describe a town's centre (an area about 2.4 km wide).
{AREA_AVG_NOTE}</p></div>''', unsafe_allow_html=True)
    st.caption("A forecast, not a guarantee. Data: Ookla Open Data (CC BY-NC-SA 4.0), GeoNames towns, geoBoundaries districts.")

# ------------------------------------------------------------------ tab 2: town map
with tab_map:
    c1, c2, c3 = st.columns([1, 1.5, 1.2])
    net = c1.segmented_control("Network", ["mobile", "fixed"], format_func=NET_LABEL.get, default="mobile", required=True) or "mobile"
    qkey = c2.segmented_control("Show", list(QUESTION_UI), format_func=lambda k: QUESTION_UI[k]["short"],
                                default="speed_up", required=True) or "speed_up"
    tw = towns[towns["net_type"] == net].sort_values("population", ascending=False)
    town_opts = ["All of Sri Lanka"] + sorted(tw["town"])
    if st.session_state.get("map_town") not in town_opts:  # e.g. town not listed for the other network
        st.session_state["map_town"] = "All of Sri Lanka"
    town = c3.selectbox("Town", town_opts, key="map_town")
    qi = QUESTION_UI[qkey]

    left, right = st.columns([1.65, 1])
    p = tw[f"p_{qkey}"]
    # the hover follows the "Show" choice: upload figures for upload, download figures otherwise
    if qkey == "upload_up":
        hover = "<b>%{text}</b><br>area average upload now %{customdata[2]:.0f} Mbps<br>"
    else:
        hover = f"<b>%{{text}}</b><br>area average download now %{{customdata[0]:.0f}} Mbps<br>about %{{customdata[1]:.0f}} Mbps in {meta['target']}<br>"
    hover += f"{qi['chance']}: %{{customdata[3]}}<br>%{{customdata[4]}}<extra></extra>"
    fig = go.Figure()
    fig.add_trace(go.Scattermap(
        lat=tw["lat"], lon=tw["lon"], mode="markers+text", text=tw["town"], textposition="top center",
        textfont=dict(size=10, color="#334155"),
        marker=dict(size=11 + 16 * np.sqrt(tw["population"] / tw["population"].max()), color=[colour_for(qkey, v) for v in p],
                    colorscale=SCALE, cmin=0, cmax=1, opacity=0.9),
        customdata=list(zip(tw["down_mbps"], tw["speed_q50"], tw["up_mbps"], [pct(v) for v in p],
                            [conf_short(qkey, b, v) for b, v in zip(tw[f"conf_{qkey}"], p)])),
        hovertemplate=hover,
        selected=dict(marker=dict(opacity=0.9)), unselected=dict(marker=dict(opacity=0.9))))
    if town == "All of Sri Lanka":
        center, zoom = SL_CENTER, SL_ZOOM
    else:
        trow = tw[tw["town"] == town].iloc[0]
        fig.add_trace(go.Scattermap(lat=[trow["lat"]], lon=[trow["lon"]], mode="markers", hoverinfo="skip",
                                    marker=dict(size=38, color="#0f172a", opacity=0.25)))
        center, zoom = dict(lat=float(trow["lat"]), lon=float(trow["lon"])), 9.0
    fig.update_layout(map=dict(style="carto-positron", center=center, zoom=zoom, bounds=SL_BOUNDS),
                      margin=dict(l=0, r=0, t=0, b=0), height=640, showlegend=False,
                      hoverlabel=dict(bgcolor="white", bordercolor="#64748b", align="left", font=dict(size=12, color="#0f172a")))
    def pick_town_from_map(names):
        """Clicking a town on the map selects it in the Town dropdown, like picking it there."""
        pts = st.session_state["town_map"].selection.points
        hit = [pt for pt in pts if pt.get("curve_number") == 0 and pt.get("point_index") is not None]
        if hit:
            st.session_state["map_town"] = names[hit[0]["point_index"]]

    left.plotly_chart(fig, width="stretch", config=dict(displayModeBar=False, scrollZoom=True),
                      key="town_map", on_select=partial(pick_town_from_map, tw["town"].tolist()),
                      selection_mode="points")
    colour_means = (f"risk of being in the slowest 20% ({SLOWEST_MEANS}) in {meta['target']}: green = low risk, red = high risk"
                    if qkey == "slowest20" else f"{qi['chance']} by {meta['target']}: green = likely, red = unlikely")
    left.caption(f"Colour = {colour_means}. Dot size = population. Each town is its centre: the ~2.4 km area nearest "
                 f"the town. Click a town or pick it from the list for its report card.")

    with right:
        if town == "All of Sri Lanka":
            yes = is_yes(tw, qkey)
            good_first = qi["good_high"]
            best = tw.sort_values(f"p_{qkey}", ascending=not good_first).head(5)
            worst = tw.sort_values(f"p_{qkey}", ascending=good_first).head(5)

            def town_rows(d):
                if qkey == "upload_up":
                    now = lambda r: f"upload now {r.up_mbps:.0f} Mbps"  # noqa: E731
                else:
                    now = lambda r: f"download now {r.down_mbps:.0f} Mbps, about {r.speed_q50:.0f} in {meta['target']}"  # noqa: E731
                return "".join(f'<div class="nf-row"><div class="nf-q">{r.town}<small>{now(r)}</small></div>'
                               f'{chance_html(qkey, getattr(r, "conf_" + qkey), getattr(r, "p_" + qkey))}</div>'
                               for r in d.itertuples())
            if qkey == "upload_up":
                share_up = yes.mean()
                stats = (f'<div><span class="nf-muted">Typical town\'s upload now ({meta["latest"]})</span>'
                         f'<div class="nf-big">{tw["up_mbps"].median():.0f} Mbps</div></div>'
                         f'<div><span class="nf-muted">Upload in {meta["target"]} (forecast)</span>'
                         f'<div class="nf-big" style="color:{T_GOOD if share_up >= .5 else T_BAD}">'
                         f'{share_up:.0%} of towns faster</div></div>')
            else:
                stats = (f'<div><span class="nf-muted">Typical town\'s download now ({meta["latest"]})</span>'
                         f'<div class="nf-big">{tw["down_mbps"].median():.0f} Mbps</div></div>'
                         f'<div><span class="nf-muted">Download in {meta["target"]} (forecast)</span>'
                         f'<div class="nf-big" style="color:{T_TEAL}">about {tw["speed_q50"].median():.0f} Mbps</div></div>')
            st.markdown(f"""<div class="nf-card"><h3>{icon("pin", T_TEAL)} Sri Lanka, {NET_LABEL[net].lower()}</h3>
<div style="display:flex;gap:24px;margin:8px 0">{stats}</div>
<p class="nf-muted" style="margin:0">{int(yes.sum())} of {len(tw)} {qi["town_text"]} by {meta["target"]}.</p>{"" if qkey == "upload_up" else speed_conf_html()}</div>
<div class="nf-card"><h3 style="color:{T_GOOD}">{qi["top"]}</h3>{town_rows(best)}
<h3 style="color:{T_BAD};margin-top:14px">{qi["bottom"]}</h3>{town_rows(worst)}
<p class="nf-muted" style="margin:8px 0 0 0">Percent = {qi["chance"]} by {meta["target"]}. Its colour = confidence from
testing: <b style="color:{LEVEL_INK["High"]}">high</b>, <b style="color:{LEVEL_INK["Medium"]}">medium</b>,
<b style="color:{LEVEL_INK["Low"]}">low</b> (hover for details).</p></div>""", unsafe_allow_html=True)
        else:
            r = tw[tw["town"] == town].iloc[0]
            where = "at the town centre" if r["centre_km"] < 1.5 else f"nearest measured area, {r['centre_km']:.0f} km from the centre"
            tsr = tsf.loc[(r["net_type"], r["quadkey"])] if (r["net_type"], r["quadkey"]) in tsf.index else None
            has_ts = tsr is not None and np.isfinite(tsr["arima_path4"])
            h = hist[(hist["net_type"] == r["net_type"]) & (hist["quadkey"] == r["quadkey"])].sort_values("t")
            hn = hist[hist["net_type"] == r["net_type"]]

            def stat(label, big, sub="", colour=INK):
                # each stat spans the parent's three grid rows (label, number, note) so both columns line up
                return (f'<div style="display:grid;grid-row:span 3;grid-template-rows:subgrid;min-width:0">'
                        f'<span class="nf-muted" style="align-self:end">{label}</span>'
                        f'<div class="nf-big" style="color:{colour}">{big}</div>'
                        f'<span class="nf-muted">{sub}</span></div>')

            note = f'<p class="nf-muted" style="margin:0 0 6px 0;font-size:.85em">{AREA_AVG_NOTE}</p>'
            # the card follows the "Show" choice: its headline numbers, main answer and chart are about that question
            if qkey == "upload_up":
                p_ = r["p_upload_up"]
                stats = (stat(f"Area average upload now ({meta['latest']})", f"{r['up_mbps']:.0f} Mbps",
                              f"Download {r['down_mbps']:.0f} Mbps, latency {r['lat_ms']:.0f} ms")
                         + stat(f"Upload in {meta['target']}", f"{pct(p_)} chance",
                                "that upload goes up (a chance, not a speed in Mbps)", T_GOOD if p_ >= .5 else T_BAD))
                extra = note
            elif qkey == "slowest20":
                cut_now = hn[(hn["t"] == T_LAST) & (hn["tests"] >= meta["min_tests"])]["down_mbps"].quantile(.2)
                p_ = r["p_slowest20"]
                stats = (stat(f"Area average download now ({meta['latest']})", f"{r['down_mbps']:.0f} Mbps",
                              f"Faster than {r['speed_rank']:.0%} of {NET_LABEL[net].lower()} areas")
                         + stat(f"Slowest 20% in {meta['target']}", f"{pct(p_)} chance",
                                f"Slowest 20% now = under {cut_now:.0f} Mbps download", T_BAD if p_ >= .5 else T_GOOD))
                extra = (f'<p class="nf-muted" style="margin:2px 0 6px 0">Download forecast for {meta["target"]}: about '
                         f'{r["speed_q50"]:.0f} Mbps (likely between {r["speed_q10"]:.0f} and {r["speed_q90"]:.0f}).</p>'
                         + speed_conf_html())
            else:
                stats = (stat(f"Area average download now ({meta['latest']})", f"{r['down_mbps']:.0f} Mbps",
                              f"Upload {r['up_mbps']:.0f} Mbps, latency {r['lat_ms']:.0f} ms")
                         + stat(f"Download in {meta['target']} (forecast)", f"about {r['speed_q50']:.0f} Mbps",
                                f"likely between {r['speed_q10']:.0f} and {r['speed_q90']:.0f} Mbps", T_TEAL))
                extra = (note + speed_conf_html() + f'<p class="nf-muted" style="margin:2px 0 6px 0">That download speed is good for: '
                         f'{use_for(r["speed_q50"])}</p>')
            ans = {k: answer_html(k, r[f"p_{k}"], r[f"conf_{k}"], r["speed_q50"], r["down_mbps"], r["up_mbps"]) for k in QUESTION_UI}
            others = "".join(ans[k] for k in QUESTION_UI if k != qkey)
            second = (ts_html(tsr["arima_path4"], tsr["arima_se4"], r["down_mbps"], tsr["arima_order"])
                      if qkey == "speed_up" and tsr is not None else "")
            st.markdown(f"""<div class="nf-card"><h3>{icon("pin", T_TEAL)} {town}, {NET_LABEL[net].lower()}: {qi["short"].lower()}</h3>
<span class="nf-muted">{r["district"]} district, ~2.4 km area {where}</span>
<div style="display:grid;grid-template-columns:1fr 1fr;column-gap:24px;margin:8px 0 6px 0">{stats}</div>
{extra}{ans[qkey]}{second}</div>
<div class="nf-card" style="opacity:.85"><span class="nf-muted">Other answers for {town}</span>{others}</div>""", unsafe_allow_html=True)

            hf = go.Figure()
            if qkey == "upload_up":
                med = hn.groupby("t")["up_mbps"].median()
                hf.add_trace(go.Scatter(x=[quarter_name(t) for t in med.index], y=med.values, name="Sri Lanka (typical area)",
                                        line=dict(color=GREY, dash="dot")))
                hf.add_trace(go.Scatter(x=[quarter_name(t) for t in h["t"]], y=h["up_mbps"], name=f"{town} upload",
                                        mode="lines+markers", line=dict(color="#3b82f6")))
                y_title, title = "Upload, Mbps", f"Upload speed at {town}'s centre (no Mbps forecast for upload)"
            else:
                nn = nat[nat["net_type"] == r["net_type"]].sort_values("t")
                if qkey == "slowest20":
                    cut = hn[hn["tests"] >= meta["min_tests"]].groupby("t")["down_mbps"].quantile(.2)
                    hf.add_trace(go.Scatter(x=[quarter_name(t) for t in cut.index], y=cut.values, name="Slowest 20% line",
                                            fill="tozeroy", fillcolor="rgba(185,28,28,0.08)", line=dict(color=BAD, width=1)))
                else:
                    hf.add_trace(go.Scatter(x=[quarter_name(t) for t in nn["t"]], y=nn["down_mbps"], name="Sri Lanka (typical area)",
                                            line=dict(color=GREY, dash="dot")))
                hf.add_trace(go.Scatter(x=[quarter_name(t) for t in h["t"]], y=h["down_mbps"], name=f"{town} download",
                                        mode="lines+markers", line=dict(color=TEAL)))
                hf.add_trace(go.Scatter(x=[meta["target"]] * 3, y=[r["speed_q10"], r["speed_q50"], r["speed_q90"]], mode="markers",
                                        name=f"Forecast for {meta['target']} (range held {SP['range_coverage']:.0%} in tests)",
                                        marker=dict(color=["#5eead4", TEAL, "#5eead4"], size=[8, 12, 8], symbol="diamond")))
                if qkey == "speed_up" and has_ts:
                    xs = [quarter_name(T_LAST + i) for i in range(1, 5)]
                    mean_ = np.array([tsr[f"arima_path{i}"] for i in range(1, 5)])
                    se_ = np.array([tsr[f"arima_se{i}"] for i in range(1, 5)])
                    hf.add_trace(go.Scatter(x=xs + xs[::-1], y=list(np.expm1(mean_ + 1.2816 * se_)) + list(np.expm1(mean_ - 1.2816 * se_))[::-1],
                                            fill="toself", fillcolor="rgba(139,92,246,0.16)", line=dict(width=0), hoverinfo="skip", mode="lines",
                                            name=f"Second opinion (ARIMA) range (held {arima_conf()[1]:.0%} in tests)"))
                    hf.add_trace(go.Scatter(x=[quarter_name(T_LAST)] + xs, y=[r["down_mbps"]] + list(np.expm1(mean_)),
                                            name="Second opinion (ARIMA)", mode="lines", line=dict(color="#8b5cf6", dash="dash")))
                y_title = "Download, Mbps"
                title = (f"{town}'s download against the slowest-20% line" if qkey == "slowest20"
                         else f"Download speed at {town}'s centre")
            hf.update_layout(title=dict(text=title, font=dict(size=14)), height=300, margin=dict(l=0, r=0, t=40, b=0),
                             legend=dict(orientation="h", y=-0.2), yaxis_title=y_title,
                             xaxis=dict(showgrid=False, nticks=8, categoryorder="array",
                                        categoryarray=[quarter_name(t) for t in range(T_LAST + 5)]),
                             yaxis=dict(gridcolor=GRID))
            left.plotly_chart(hf, width="stretch", config=dict(displayModeBar=False))

# ------------------------------------------------------------------ tab 4: priority list
with tab_list:
    cm = meta["centres"]["questions"]["slowest20"]["Deployed model (trained on all areas)"]
    o20 = Q["slowest20"]["outcome"]
    st.markdown(f'<div class="nf-card"><h3>{icon("alert", T_BAD)} Where to upgrade first</h3>'
                f'<p class="nf-muted" style="margin:0">Towns whose centre is most likely to be among Sri Lanka\'s slowest 20% in {meta["target"]} '
                f'({SLOWEST_MEANS}). Slow areas are rare (1 in 5), so plain accuracy flatters the model: saying "no" every time '
                f'would already be right about {1 - o20["base_rate"]:.0%} of the time. The meaningful scores from testing: '
                f'<b>precision {o20["precision"]:.0%}</b> (of the areas it flagged "at risk", this many really ended up in the slowest '
                f'20%) and <b>recall {o20["recall"]:.0%}</b> (of the areas that really ended up there, it flagged this many). '
                f'Ranking quality on town centres: ROC-AUC <b>{cm["auc"]:.2f}</b>. Use the list as an order of priority, '
                f'not a guarantee.</p></div>', unsafe_allow_html=True)
    f1, f2 = st.columns(2)
    pnet = f1.segmented_control("Network ", ["all", "mobile", "fixed"], format_func=NET_LABEL.get, default="all", required=True) or "all"
    prov = f2.selectbox("Province", ["All provinces"] + sorted(towns["province"].unique()))
    d = towns if pnet == "all" else towns[towns["net_type"] == pnet]
    d = (d if prov == "All provinces" else d[d["province"] == prov]).sort_values("p_slowest20", ascending=False)
    show = pd.DataFrame({
        "Town": d["town"], "District": d["district"], "Network": d["net_type"].map(NET_LABEL),
        f"Download now, {meta['latest']} (Mbps)": d["down_mbps"].round(1),
        f"Download in {meta['target']}, about (Mbps)": d["speed_q50"].round(1),
        "Chance of slowest 20%": (d["p_slowest20"] * 100).round(1),
        "Confidence (from testing)": [conf_short("slowest20", b, v) for b, v in zip(d["conf_slowest20"], d["p_slowest20"])]})
    mbps = st.column_config.NumberColumn(format="%.1f")
    st.dataframe(show, hide_index=True, width="stretch", height=480,
                 column_config={"Chance of slowest 20%": st.column_config.ProgressColumn(format="%.1f%%", min_value=0, max_value=100),
                                f"Download now, {meta['latest']} (Mbps)": mbps, f"Download in {meta['target']}, about (Mbps)": mbps,
                                "Confidence (from testing)": st.column_config.TextColumn(
                                    help="How answers like this did in testing. Hover a town's answer on the Map for the full wording.")})

# ------------------------------------------------------------------ tab 5: insights
with tab_ins:
    g = ins["national_growth"]
    cu, cg, pv = ins["catching_up"], ins["city_gap"], ins["provinces"]
    a1, a2 = st.columns(2)
    nd = pd.DataFrame(ins["national"])
    f = go.Figure()
    for n_, col in (("fixed", "#3b82f6"), ("mobile", "#f59e0b")):
        x = nd[nd["net_type"] == n_]
        f.add_trace(go.Scatter(x=x["year"], y=x["down_mbps"], name=NET_LABEL[n_], mode="lines+markers", line=dict(color=col)))
    f.update_layout(title="1. Internet in Sri Lanka keeps getting faster", height=330, margin=dict(l=0, r=0, t=40, b=0),
                    yaxis=dict(title="typical download, Mbps", gridcolor=GRID), legend=dict(orientation="h", y=-0.15))
    a1.plotly_chart(f, width="stretch", config=dict(displayModeBar=False))
    a1.caption(f"Mobile {g['mobile']['first']:.0f} to {g['mobile']['last']:.0f} Mbps and fixed {g['fixed']['first']:.0f} to "
               f"{g['fixed']['last']:.0f} Mbps since {g['mobile']['first_year']} ({g['mobile']['last_year']} is part-year).")
    bg = pd.DataFrame(cu["by_group"])
    f = go.Figure(go.Bar(x=bg["group"], y=bg["median_growth_pct"], marker_color=TEAL))
    f.update_layout(title="2. Slower areas grow faster the next year", height=330, margin=dict(l=0, r=0, t=40, b=0),
                    yaxis=dict(title="median 1-year growth, %", gridcolor=GRID), xaxis_title="area's speed today")
    a2.plotly_chart(f, width="stretch", config=dict(displayModeBar=False))
    a2.caption(f"Spearman {cu['spearman']:.2f}, p < 0.001 ({cu['n']:,} area-years).")
    b1, b2 = st.columns(2)
    cgd = pd.DataFrame(cg)
    f = go.Figure(go.Scatter(x=cgd["year"], y=cgd["ratio"], mode="lines+markers", line=dict(color=BAD)))
    f.update_layout(title="3. The gap between Colombo's area and distant areas", height=330, margin=dict(l=0, r=0, t=40, b=0),
                    yaxis=dict(title="speed ratio: within 30 km / 150+ km", gridcolor=GRID))
    b1.plotly_chart(f, width="stretch", config=dict(displayModeBar=False))
    lo = cgd.loc[cgd["ratio"].idxmin()]
    b1.caption(f"Narrowed to {lo['ratio']:.2f}x in {int(lo['year'])}, widened again to {cgd['ratio'].iat[-1]:.2f}x (p < 0.001 every year).")
    pm = pd.DataFrame(pv["median"])
    f = go.Figure(go.Bar(x=pm["down_mbps"], y=pm["province"], orientation="h", marker_color="#6366f1"))
    f.update_layout(title=f"4. Provinces differ ({pv['year']})", height=330, margin=dict(l=0, r=0, t=40, b=0),
                    xaxis=dict(title="median area download, Mbps", gridcolor=GRID))
    b2.plotly_chart(f, width="stretch", config=dict(displayModeBar=False))
    b2.caption(f"Kruskal-Wallis p = {pv['p']:.1e}.")

# ------------------------------------------------------------------ tab 3: try it yourself (live model predictions)
def model_version() -> tuple:
    """Changes whenever a model file or the predictor code changes, so a redeploy never keeps an old model set."""
    files = sorted((ROOT / "models").iterdir()) + [ROOT / "src" / "predictor.py"]
    return tuple((f.name, f.stat().st_size, f.stat().st_mtime_ns) for f in files if f.is_file())


@st.cache_resource(max_entries=1)
def get_predictor(version: tuple) -> Predictor:
    return Predictor(ROOT / "models")


@st.cache_data
def load_features(version: tuple) -> pd.DataFrame:
    return pd.read_parquet(DATA / "features_latest.parquet")


INPUT_LABELS = {
    "down_now": "Download now (Mbps)", "down_3m": "Download 3 months ago", "down_6m": "Download 6 months ago",
    "down_1y": "Download 1 year ago", "up_now": "Upload now (Mbps)", "up_1y": "Upload 1 year ago",
    "latency_now": "Latency now (ms)", "tests_now": "Speed tests this quarter",
}
@st.cache_data(show_spinner=False)
def live_arima(net_type: str, quadkey: str, recent: tuple) -> tuple:
    """Fit ARIMA live to the area's stored history, with the user's recent values replacing the stored ones."""
    h = hist[(hist["net_type"] == net_type) & (hist["quadkey"] == quadkey)]
    y = np.full(T_LAST + 1, np.nan)
    y[h["t"].values] = np.log1p(h["down_mbps"].values)
    for lag, v in zip((0, 1, 2, 4), recent):
        if v is not None:
            y[T_LAST - lag] = np.log1p(v)
    f = fit_arima(clean_series(y))
    return float(f["mean"][-1]), float(f["se"][-1])


with tab_try:
    st.markdown(f'<p class="nf-muted">Enter your own speed-test results. The boxes start with real {meta["latest"]} values for the '
                f'chosen town\'s centre; the trained models predict {meta["target"]} as you type.</p>', unsafe_allow_html=True)
    feat = load_features(data_version())
    c1, c2 = st.columns([1, 2])
    tnet = c1.segmented_control("Network", ["mobile", "fixed"], format_func=NET_LABEL.get, default="mobile", key="try_net", required=True) or "mobile"
    fnet = feat[feat["net_type"] == tnet]
    tnt = towns[towns["net_type"] == tnet]
    town_list = sorted(tnt["town"])
    ttown = c2.selectbox("Town ", town_list, index=town_list.index("Colombo") if "Colombo" in town_list else 0, key="try_town")
    # start from the town's centre area, the same one the map shows
    tpl = fnet[fnet["quadkey"] == tnt.loc[tnt["town"] == ttown, "quadkey"].iat[0]].iloc[0]
    base = defaults_from_row(tpl)

    inputs = {}
    main_keys = ("down_now", "down_1y", "up_now", "latency_now")
    cols = st.columns(4)
    more = st.expander("More history (optional)")
    mcols = more.columns(4)
    for i, (k, lab) in enumerate([(k, INPUT_LABELS[k]) for k in main_keys] +
                                 [(k, v) for k, v in INPUT_LABELS.items() if k not in main_keys]):
        known = np.isfinite(base[k])
        start = base[k] if known else base["down_now" if k.startswith("down") else "up_now" if k.startswith("up") else k]
        box = cols[i] if i < 4 else mcols[i - 4]
        # limits wide enough for every stored value (busy town centres log thousands of tests a quarter);
        # the starting value is kept inside them so a town never fails to open
        hi = 1_000_000.0 if k == "tests_now" else 10_000.0
        shown = float(np.clip(round(start, 1), 0.0, hi))
        val = box.number_input(lab, min_value=0.0, max_value=hi, value=shown, step=1.0,
                                       format="%.1f", key=f"in_{k}_{tnet}_{ttown}",
                                       help=None if known else "No data for this quarter at this town's centre")
        # keep "unchanged" exactly equal to the stored value so the prediction matches the map
        inputs[k] = base[k] if (known and abs(val - shown) < 1e-9) else (None if (not known and abs(val - shown) < 1e-9) else val)

    P = get_predictor(model_version())
    ref = fnet["down_mbps"].values
    r = P.predict(features_from_inputs(tpl, inputs, ref)).iloc[0]
    r0 = areas[(areas["net_type"] == tnet) & (areas["quadkey"] == tpl["quadkey"])].iloc[0]
    down_now = inputs["down_now"] if inputs["down_now"] is not None else base["down_now"]
    up_now = inputs["up_now"] if inputs["up_now"] is not None else base["up_now"]
    lines = "".join(answer_html(k, float(r[f"p_{k}"]), r[f"conf_{k}"], float(r["speed_q50"]), down_now, up_now,
                                float(r0[f"p_{k}"]))
                    for k in ("speed_up", "upload_up", "slowest20"))
    st.markdown(f"""<div class="nf-card"><h3>{icon("pin", T_TEAL)} {ttown}, {NET_LABEL[tnet].lower()}: forecast for {meta["target"]}</h3>
<div style="display:flex;gap:28px;margin:6px 0">
<div><span class="nf-muted">Download now (your number)</span><div class="nf-big">{down_now:.0f} Mbps</div></div>
<div><span class="nf-muted">Download in {meta["target"]} (forecast)</span><div class="nf-big" style="color:{T_TEAL}">about {r["speed_q50"]:.0f} Mbps</div>
<span class="nf-muted">likely between {r["speed_q10"]:.0f} and {r["speed_q90"]:.0f} Mbps (with the stored numbers: about {r0["speed_q50"]:.0f})</span></div></div>
<p class="nf-muted" style="margin:2px 0 6px 0">That download speed is good for: {use_for(r["speed_q50"])}</p>
{speed_conf_html()}{lines}
{ts_html(*live_arima(tnet, tpl["quadkey"], tuple(inputs.get(k) for k in ("down_now", "down_3m", "down_6m", "down_1y"))), down_now,
         "", ", refitted to your numbers")}</div>""", unsafe_allow_html=True)

# ------------------------------------------------------------------ tab 6: how it works
with tab_how:
    d_ = meta["data"]
    steps = [("1", "Develop", f"2019 to {d_['train_until']}", "Train baselines and complex models, tune with Optuna, "
              f"compare in a rolling backtest ({d_['backtest_blocks'][0]} to {d_['backtest_blocks'][-1]})."),
             ("2", "Test", f"{d_['test_quarters'][0]} to {d_['test_quarters'][1]}", f"Check the chosen model on "
              f"{d_['test_rows']:,} forecasts it never saw, against what really happened one year later."),
             ("3", "Forecast", f"2019 to {meta['latest']}", f"Retrain the chosen model on all data and forecast {meta['target']}.")]
    cells = "".join(f'<div class="nf-stat" style="flex:1"><span class="nf-pill" style="background:var(--nf-teal-bg);color:var(--nf-teal-fg)">Step {n}</span>'
                    f'<div style="font-weight:700;margin-top:6px">{t} <span class="nf-muted">({w})</span></div>'
                    f'<div class="nf-muted">{x}</div></div>' for n, t, w, x in steps)
    st.markdown(f'<div style="display:flex;gap:12px;margin-bottom:12px">{cells}</div>'
                f'<p class="nf-muted">Classical machine learning only: Logistic Regression and a Decision Tree as baselines; Random Forest, '
                f'LightGBM, CatBoost, voting and stacking ensembles as complex models. A 4-quarter gap between training outcomes and '
                f'evaluated quarters keeps the future out of training.</p>', unsafe_allow_html=True)

    st.markdown(f'''<div class="nf-card"><h3>{icon("info", T_TEAL)} How confidence is shown</h3>
<p class="nf-muted" style="margin:0">No forecast is 100% certain, so every predicted number carries the most meaningful
test result behind it. <b>Yes/no answers:</b> accuracy is shown when it is good, that is when answers this sure were right at
least {MIN_LIFT:.0%} more often than always giving the usual answer; otherwise the stricter balanced accuracy. <b>Rare outcomes
(slowest 20%):</b> accuracy is misleading, because saying "no" every time is already right about
{1 - Q["slowest20"]["outcome"]["base_rate"]:.0%} of the time. So an "at risk" answer shows its <b>precision</b> (how often such
flags came true; {Q["slowest20"]["outcome"]["precision"]:.0%} overall) and a "not at risk" answer shows how often such answers
were <b>missed</b> (turned out slow after all), both against the usual {Q["slowest20"]["outcome"]["base_rate"]:.0%}. The model
catches {Q["slowest20"]["outcome"]["recall"]:.0%} of the areas that really end up slowest 20% (<b>recall</b>), so a "no" is not a
guarantee. <b>Speeds:</b> the "likely A to B" range held the real speed for {SP["range_coverage"]:.0%} of test areas, and the
"about" figure was typically off by {SP["model"]["median_ape"]:.0%}. <b>ARIMA:</b> its range held only
{arima_conf()[1]:.0%} of the time. High = 80%+, Medium = 65 to 80%, Low = under 65% (for misses: High = under a third of the usual rate).</p></div>''',
                unsafe_allow_html=True)
    hq = st.segmented_control("Question", list(Q), format_func=lambda k: QUESTION_UI[k]["short"], default="speed_up", key="how_q", required=True) or "speed_up"
    q = Q[hq]
    order = ["Always the common answer", "Simple rule", "Logistic Regression (baseline)", "Decision Tree (baseline)",
             "Random Forest", "LightGBM", "CatBoost", "Soft voting ensemble", "Stacking ensemble"]
    rows = [{"Model": nm + (" (chosen)" if nm == q["model"] else ""), "Accuracy": q["test"].get(nm, {}).get("accuracy"),
             "Balanced accuracy": q["test"].get(nm, {}).get("balanced_accuracy"), "ROC-AUC": q["test"].get(nm, {}).get("auc")}
            for nm in order]
    a1, a2 = st.columns([1, 1])
    a1.markdown("**Test results**")
    tab_ = pd.DataFrame(rows)
    for c in ["Accuracy", "Balanced accuracy", "ROC-AUC"]:
        tab_[c] = [f"{v:.3f}" if isinstance(v, (int, float)) and np.isfinite(v) else "n/a" for v in tab_[c]]
    a1.dataframe(tab_, hide_index=True, width="stretch")
    a1.caption(f"Simple rule: {q['rule'].lower()}. Chosen = best complex model in the backtest. "
               f"Beat Logistic Regression in {q['bt_wins']} of {q['bt_blocks']} backtest periods.")
    bt = pd.DataFrame(q["backtest"])
    f = go.Figure()
    lines_ = [("lr", "Logistic Regression (baseline)", GREY), ("lgbm", "LightGBM", "#3b82f6"), ("cb", "CatBoost", "#f59e0b")]
    if q["deployed"] not in ("lgbm", "cb"):
        lines_.append((q["deployed"], q["model"], TEAL))
    for k_, nm, col in lines_:
        chosen = k_ == q["deployed"]
        f.add_trace(go.Scatter(x=bt["start"], y=bt[k_], name=nm + (" (chosen)" if chosen else ""), mode="lines+markers",
                               line=dict(color=col, width=3.5 if chosen else 1.5)))
    f.update_layout(title="Backtest ROC-AUC by period", height=330, margin=dict(l=0, r=0, t=40, b=0),
                    yaxis=dict(gridcolor=GRID), legend=dict(orientation="h", y=-0.2))
    a2.plotly_chart(f, width="stretch", config=dict(displayModeBar=False))

    b1, b2 = st.columns(2)
    ab = pd.DataFrame(q["ablation"]).iloc[:4]
    f = go.Figure(go.Bar(x=ab["auc"], y=ab["config"], orientation="h", marker_color=[GREY, TEAL, TEAL, TEAL],
                         text=[f"{v:.3f}" for v in ab["auc"]], textposition="outside"))
    f.update_layout(title="Time-series features matter (test ROC-AUC)", height=300, margin=dict(l=0, r=0, t=40, b=0),
                    xaxis=dict(range=[min(ab["auc"]) - 0.05, max(ab["auc"]) + 0.03], gridcolor=GRID),
                    yaxis=dict(autorange="reversed"))
    b1.plotly_chart(f, width="stretch", config=dict(displayModeBar=False))
    b1.caption("Each area's own history (lags, rolling mean and volatility, trend slope, EWM) gives the biggest gain.")
    rel = pd.DataFrame(q["reliability"])
    f = go.Figure()
    f.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=GREY, dash="dot"), name="perfect"))
    f.add_trace(go.Scatter(x=rel["mean_forecast"], y=rel["observed"], mode="lines+markers", line=dict(color=TEAL), name="chosen model"))
    f.update_layout(title="Are the chances honest? (calibration)", height=300, margin=dict(l=0, r=0, t=40, b=0),
                    xaxis=dict(title="forecast chance", range=[0, 1], gridcolor=GRID),
                    yaxis=dict(title="really happened", range=[0, 1], gridcolor=GRID), showlegend=False)
    b2.plotly_chart(f, width="stretch", config=dict(displayModeBar=False))
    hi = next((c for c in q["confidence"] if c["band"] == "High"), {})
    b2.caption(f"Close to the diagonal = trustworthy chances. High-confidence answers ({hi.get('share', 0):.0%} of areas) "
               f"were right {hi.get('accuracy', 0):.0%} of the time.")

    def explain(text: str):
        """A plain-language note on what the part above shows, closed until someone wants it."""
        with st.expander("What does this show? (in plain words)"):
            st.markdown(text)

    sp = meta["speed"]
    comp = pd.DataFrame(sp["comparison"])[["method", "mae_mbps", "within_25pct"]].assign(within_25pct=lambda c: c["within_25pct"] * 100).rename(
        columns={"method": "Speed forecast method", "mae_mbps": "Mean error (Mbps)", "within_25pct": "Within 25%"})
    st.markdown("**Speed figure: one global model vs classical time-series methods per area**")
    st.dataframe(comp, hide_index=True, width="stretch", column_config={
        "Mean error (Mbps)": st.column_config.NumberColumn(format="%.1f"), "Within 25%": st.column_config.NumberColumn(format="%.0f%%")})
    st.caption(f"Each area has only ~30 noisy quarters, so one model learned across all areas beats a model per area. "
               f"The \"likely A to B\" range covered the real speed for {sp['range_coverage']:.0%} of test areas.")
    explain('The "about N Mbps next year" figure could also be guessed simply, for example "next year = today" or "the '
            'average of the last year". This table compares those simple guesses with the machine learning model trained on '
            'all areas at once (Global LightGBM). Lower error and a higher "within 25%" are better: the ML model wins, so its '
            'figure is the one the app shows.')

    st.markdown("**Time-series models: ARIMA and ETS, one model per area**")
    qrows = []
    for k_, rows_ in tsm["questions"].items():
        qrows.append({"Question": QUESTION_UI[k_]["short"],
                      "ARIMA accuracy": rows_["ARIMA (per area)"]["accuracy"], "ARIMA ROC-AUC": rows_["ARIMA (per area)"]["auc"],
                      "ETS ROC-AUC": rows_["ETS (per area)"]["auc"], "Chosen ML model ROC-AUC": rows_["Chosen ML model"]["auc"]})
    t1, t2 = st.columns(2)
    t1.dataframe(pd.DataFrame(qrows), hide_index=True, width="stretch",
                 column_config={c: st.column_config.NumberColumn(format="%.3f") for c in
                                ["ARIMA accuracy", "ARIMA ROC-AUC", "ETS ROC-AUC", "Chosen ML model ROC-AUC"]})
    cover = {"Global LightGBM": meta["speed"]["range_coverage"]}
    srows = [{"Speed forecast": nm, "Mean error (Mbps)": f"{v['mae_mbps']:.1f}", "Median error (Mbps)": f"{v['median_ae_mbps']:.1f}",
              "80% range covered": (f"{v.get('range_coverage', cover.get(nm)):.2f}" if v.get("range_coverage", cover.get(nm)) is not None else "n/a")}
             for nm, v in tsm["speed"].items()]
    t2.dataframe(pd.DataFrame(srows), hide_index=True, width="stretch")
    top_order = max(tsm["orders"], key=tsm["orders"].get) if tsm["orders"] else ""
    st.caption(f"ARIMA(p,1,q) with drift is fitted to each area's own quarterly log speed; the order is chosen per area by AIC "
               f"(most common {top_order}). ETS is exponential smoothing with a damped trend. Their forecast distributions give the "
               f"same three answers. Compared on the same {tsm['n_areas']:,} test areas with at least 8 quarters of history. "
               f"Per-area models sometimes extrapolate a short noisy trend far too far (large mean error, normal median error). "
               f"Shown as the purple ARIMA line on each town's chart.")
    explain("ARIMA and ETS are the textbook ways to forecast a series over time. Each one was fitted to every area's own past "
            "speeds and asked the same three questions. **ROC-AUC** scores how well a model ranks areas from most to least "
            "likely (0.5 = a coin toss, 1 = perfect); **median error** is the typical miss in Mbps. The ML model scores higher "
            "and misses less, so it gives the main answers. ARIMA is still shown as a \"second opinion\": the purple dashed "
            "line on each town's chart.")

    cen = meta["centres"]
    st.markdown("**Town centres: the areas the app shows**")
    crow = []
    for nm in cen["questions"]["speed_up"]:
        row = {"Model": nm}
        for k_, res in cen["questions"].items():
            row[f"{QUESTION_UI[k_]['short']}: accuracy"] = res[nm]["accuracy"]
            row[f"{QUESTION_UI[k_]['short']}: ROC-AUC"] = res[nm]["auc"]
        crow.append(row)
    st.dataframe(pd.DataFrame(crow), hide_index=True, width="stretch",
                 column_config={c: st.column_config.NumberColumn(format="%.3f") for c in crow[0] if c != "Model"})
    st.caption(f"Each town is shown by its centre: the ~2.4 km area nearest the town. Scored on {cen['test_rows']} town-centre "
               f"test forecasts. Models retrained on town centres alone ({cen['train_rows']:,} rows instead of "
               f"{cen['all_area_train_rows']:,}) did not do better, so the app uses the models trained on every area.")
    explain(f"The models were tested on thousands of areas, but the app shows only each town's centre (the ~2.4 km area "
            f"nearest the town). This table scores them on those {cen['test_rows']} town-centre forecasts alone, so you can see "
            f"the accuracy holds for exactly what the app shows. It also tried training new models on town centres only: they "
            f"were not better, because they learn from far fewer examples, so the app keeps the models trained on every area "
            f"(the first row).")

    with st.expander("Model details: choice, tuning, significance, limits"):
        tl = q["tuned"]
        st.markdown('*In plain words: why these model types were chosen, how their settings were tuned, the statistical '
                    'tests showing the gain is real and not luck, and what the forecasts cannot tell you. The figures follow '
                    'the Question chosen above.*')
        st.markdown(f"""
- **Why gradient boosting (LightGBM, CatBoost):** handles missing history, non-linear effects and interactions such as
  "slow area next to a fast neighbourhood"; CatBoost uses district and province as categories directly.
- **Stacking:** a meta Logistic Regression combines Logistic Regression, LightGBM and CatBoost, trained only on walk-forward
  out-of-fold predictions. Weights (log-odds): {", ".join(f"{k} {v:+.2f}" for k, v in q["stack_weights"].items())}.
- **Tuning:** Optuna (TPE), {tl['lgbm_trials']} LightGBM and {tl['cb_trials']} CatBoost trials, scored by ROC-AUC on time-ordered
  validation periods, never on the test. Best LightGBM: {tl['lgbm'].get('num_leaves')} leaves, learning rate
  {tl['lgbm'].get('learning_rate', 0):.3f}, {tl['lgbm'].get('n_estimators')} trees. Best CatBoost: depth {tl['catboost'].get('depth')},
  {tl['catboost'].get('iterations')} iterations.
- **Significance:** more accurate than the simple rule (McNemar p = {q['p_vs_rule']:.1g}); ROC-AUC gain over Logistic Regression
  95% CI [{q['auc_gain_ci'][0]:+.3f}, {q['auc_gain_ci'][1]:+.3f}] (bootstrap over areas).
- **Limits:** speed tests come from volunteers, so busy areas are measured better; areas with fewer than {meta['min_tests']} tests are
  left out; forecasts describe a 2.4 km area, not one home or provider. Every Mbps figure is the average of all
  speed tests in the area, across every provider and plan (fibre, ADSL, 4G home), so fast fibre users raise it: a
  plan capped at 8 Mbps upload can sit in an area whose average is 30 Mbps. "Slowest 20%" is rare (1 in 5), so its strength is ranking.
- **Data:** Ookla Open Data (CC BY-NC-SA 4.0), GeoNames towns, geoBoundaries districts.
""")
