"""Network Future LK: a next-year internet report card for every area of Sri Lanka.

Run locally:  streamlit run app/streamlit_app.py
All forecasts are precomputed by src/forecast.py into app/data/, so the app needs no ML libraries.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

DATA = Path(__file__).parent / "data"
SL_BOUNDS = dict(west=77.5, east=84.0, south=4.5, north=11.0)
SL_CENTER, SL_ZOOM = dict(lat=7.85, lon=80.7), 6.35
GOOD, MID, BAD, GREY = "#15803d", "#d97706", "#b91c1c", "#94a3b8"
INK, MUTED, LINE = "#0f172a", "#64748b", "#e2e8f0"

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
            f'stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" '
            f'style="vertical-align:-3px">{paths[name]}</svg>')


st.markdown(f"""
<style>
.block-container {{padding-top: 1.6rem; max-width: 1400px;}}
.nf-head {{display:flex; align-items:center; gap:12px; margin-bottom:2px}}
.nf-head h1 {{font-size:1.65rem; margin:0; color:{INK}}}
.nf-sub {{color:{MUTED}; margin:0 0 10px 0}}
.nf-card {{border:1px solid {LINE}; border-radius:12px; padding:14px 16px; background:#fff; margin-bottom:10px}}
.nf-card h3 {{font-size:1.05rem; margin:0 0 4px 0; color:{INK}}}
.nf-row {{display:flex; align-items:center; gap:10px; padding:7px 0; border-top:1px solid {LINE}}}
.nf-row:first-of-type {{border-top:none}}
.nf-q {{flex:1; color:{INK}; font-size:.93rem}}
.nf-q small {{display:block; color:{MUTED}; font-size:.78rem}}
.nf-pill {{font-size:.72rem; font-weight:600; padding:2px 8px; border-radius:999px; white-space:nowrap}}
.nf-big {{font-size:1.5rem; font-weight:700; color:{INK}}}
.nf-muted {{color:{MUTED}; font-size:.85rem}}
.nf-bar {{height:7px; border-radius:4px; background:{LINE}; overflow:hidden; margin-top:4px}}
.nf-bar > div {{height:100%}}
.nf-stat {{border:1px solid {LINE}; border-radius:12px; padding:12px 14px}}
.nf-stat b {{font-size:1.35rem; color:{INK}}}
</style>""", unsafe_allow_html=True)


# ------------------------------------------------------------------ data
@st.cache_data
def load():
    areas = pd.read_parquet(DATA / "areas.parquet")
    towns = pd.read_parquet(DATA / "towns.parquet")
    hist = pd.read_parquet(DATA / "history.parquet")
    nat = pd.read_parquet(DATA / "national.parquet")
    meta = json.load(open(DATA / "meta.json"))
    ins = json.load(open(DATA / "insights.json"))
    return areas, towns, hist, nat, meta, ins


areas, towns, hist, nat, meta, ins = load()
Q = meta["questions"]
NET_LABEL = {"mobile": "Mobile", "fixed": "Fixed broadband", "all": "Both networks"}
QUESTION_UI = {
    "speed_up": dict(label="Will speed go up?", icon="up", share="share_speed_up", good_high=True,
                     yes="Speed likely to go up", no="Speed may not go up",
                     town_text="areas likely to get faster"),
    "upload_ok": dict(label="Upload good enough for video calls (10+ Mbps)?", icon="upload", share="share_upload_ok",
                      good_high=True, yes="Upload good for video calls and work from home",
                      no="Upload likely below 10 Mbps", town_text="areas with upload of 10+ Mbps"),
    "slowest20": dict(label="Risk of being in Sri Lanka's slowest 20%", icon="alert", share="risk_share",
                      good_high=False, yes="At risk: likely among the slowest 20%",
                      no="Not likely among the slowest 20%", town_text="areas at risk of being among the slowest 20%"),
}
towns["risk_share"] = towns["n_slowest20"] / towns["areas"]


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


def band_accuracy(key: str, band: str):
    for c in Q[key]["confidence"]:
        if c["band"] == band:
            return c["accuracy"]
    return None


def pill(band: str, key: str) -> str:
    colors = {"High": ("#dcfce7", "#166534"), "Medium": ("#fef3c7", "#92400e"), "Low": ("#f1f5f9", "#475569")}
    bg, fg = colors[band]
    acc = band_accuracy(key, band)
    tip = f"right {acc:.0%} of the time in testing" if acc else ""
    return f'<span class="nf-pill" style="background:{bg};color:{fg}" title="{tip}">{band} confidence</span>'


def bearing_text(lat, lon, tlat, tlon) -> str:
    dy, dx = lat - tlat, (lon - tlon) * math.cos(math.radians(tlat))
    km = math.hypot(dx, dy) * 111.0
    if km < 1.2:
        return "centre"
    ang = (math.degrees(math.atan2(dx, dy)) + 360) % 360
    dirs = ["north", "north-east", "east", "south-east", "south", "south-west", "west", "north-west"]
    return f"{km:.0f} km {dirs[int((ang + 22.5) // 45) % 8]}" if km >= 10 else f"{km:.1f} km {dirs[int((ang + 22.5) // 45) % 8]}"


def squares_geojson(d: pd.DataFrame) -> dict:
    feats = []
    for r in d.itertuples():
        ring = [[r.west, r.south], [r.east, r.south], [r.east, r.north], [r.west, r.north], [r.west, r.south]]
        feats.append(dict(type="Feature", id=f"{r.net_type}_{r.quadkey}", properties={}, geometry=dict(type="Polygon", coordinates=[ring])))
    return dict(type="FeatureCollection", features=feats)


def colour_for(key: str, p: float) -> float:
    """0 = bad (red) ... 1 = good (green) for colouring areas."""
    return 1 - p if key == "slowest20" else p


SCALE = [[0, BAD], [0.5, "#facc15"], [1, GOOD]]

# ------------------------------------------------------------------ header
st.markdown(f'<div class="nf-head">{icon("logo", "#0f766e", 34)}<h1>Network Future LK</h1></div>'
            f'<p class="nf-sub">What will the internet be like in your area one year from now? Forecasts for '
            f'<b>{meta["target"]}</b>, made from public speed-test data up to {meta["latest"]} '
            f'({meta["areas"]:,} areas of about 2.4 km, grouped by {meta["towns"]} towns).</p>', unsafe_allow_html=True)

tab_map, tab_list, tab_ins, tab_how = st.tabs(["Town map", "Priority list", "Insights", "How it works"])

# ------------------------------------------------------------------ tab 1: town map
with tab_map:
    c1, c2, c3 = st.columns([1.1, 1.6, 1.3])
    net = c1.radio("Network", ["mobile", "fixed", "all"], format_func=NET_LABEL.get, horizontal=True)
    qkey = c2.radio("Colour the map by", list(QUESTION_UI), format_func=lambda k: QUESTION_UI[k]["label"], horizontal=False)
    tw = towns[towns["net_type"] == net].sort_values("population", ascending=False)
    town_opts = ["All of Sri Lanka"] + sorted(tw["town"])
    town = c3.selectbox("Find a town", town_opts, index=0, help="Pick a town to see its areas highlighted on the map")
    qi = QUESTION_UI[qkey]
    ad = areas if net == "all" else areas[areas["net_type"] == net]

    left, right = st.columns([1.65, 1])
    fig = go.Figure()
    if town == "All of Sri Lanka":
        val = tw[qi["share"]]
        fig.add_trace(go.Scattermap(
            lat=tw["lat"], lon=tw["lon"], mode="markers+text", text=tw["town"], textposition="top center",
            textfont=dict(size=10, color="#334155"),
            marker=dict(size=8 + 22 * np.sqrt(tw["areas"] / tw["areas"].max()), color=val if qi["good_high"] else 1 - val,
                        colorscale=SCALE, cmin=0, cmax=1, opacity=0.9),
            customdata=np.stack([tw["areas"], val * 100, tw["speed_now"], tw["speed_next"]], axis=1),
            hovertemplate="<b>%{text}</b><br>%{customdata[0]} areas<br>" +
                          f"{qi['town_text']}: " + "%{customdata[1]:.0f}%<br>"
                          "typical speed now %{customdata[2]:.0f} Mbps, next year about %{customdata[3]:.0f}<extra></extra>"))
        center, zoom = SL_CENTER, SL_ZOOM
    else:
        trow = tw[tw["town"] == town].iloc[0]
        sel = ad[ad["town"] == town]
        others = tw[tw["town"] != town]
        fig.add_trace(go.Scattermap(lat=others["lat"], lon=others["lon"], mode="markers", marker=dict(size=7, color=GREY, opacity=0.45),
                                    text=others["town"], hovertemplate="%{text}<extra></extra>"))
        p = sel[f"p_{qkey}"].values
        fig.add_trace(go.Choroplethmap(
            geojson=squares_geojson(sel), locations=sel["net_type"] + "_" + sel["quadkey"], z=[colour_for(qkey, v) for v in p],
            colorscale=SCALE, zmin=0, zmax=1, marker_opacity=0.55, marker_line_width=1, marker_line_color="white", showscale=False,
            customdata=np.stack([sel["net_type"].map(NET_LABEL), sel["down_mbps"], sel["speed_q50"], p * 100], axis=1),
            hovertemplate="%{customdata[0]}<br>now %{customdata[1]:.0f} Mbps, next year about %{customdata[2]:.0f}"
                          "<br>chance: %{customdata[3]:.0f}%<extra></extra>"))
        fig.add_trace(go.Scattermap(lat=[trow["lat"]], lon=[trow["lon"]], mode="markers+text", text=[town],
                                    textposition="top center", textfont=dict(size=13, color=INK),
                                    marker=dict(size=14, color=INK), hoverinfo="skip"))
        span = max(sel["north"].max() - sel["south"].min(), sel["east"].max() - sel["west"].min(), 0.05)
        # fit the town's squares into roughly 600 px (map tiles are 512 px wide at zoom 0)
        center = dict(lat=float((sel["north"].max() + sel["south"].min()) / 2), lon=float((sel["east"].max() + sel["west"].min()) / 2))
        zoom = float(np.clip(np.log2(600 * 360 / (512 * span)), 8, 12.5))
    fig.update_layout(map=dict(style="carto-positron", center=center, zoom=zoom, bounds=SL_BOUNDS),
                      margin=dict(l=0, r=0, t=0, b=0), height=640, showlegend=False,
                      hoverlabel=dict(bgcolor="white", font_size=12, bordercolor=LINE))
    left.plotly_chart(fig, width="stretch", config=dict(displayModeBar=False, scrollZoom=True))
    left.markdown(f'<span class="nf-muted">Colour: green = good, red = poor for "{qi["label"]}". '
                  f'{"Point size = number of areas. Pick a town to light up its areas." if town == "All of Sri Lanka" else "Each square is one ~2.4 km area."}</span>',
                  unsafe_allow_html=True)

    with right:
        if town == "All of Sri Lanka":
            share_col = {"speed_up": "p_speed_up", "upload_ok": "p_upload_ok", "slowest20": "p_slowest20"}[qkey]
            nat_share = ad["likely_up"].mean() if qkey == "speed_up" else (ad[share_col] >= .5).mean()
            mean_p = ad.groupby("town")[share_col].mean()
            tw2 = tw[tw["areas"] >= 3].assign(mp=lambda d: d["town"].map(mean_p))
            good_first = qi["good_high"]
            best = tw2.sort_values([qi["share"], "mp"], ascending=[not good_first, not good_first]).head(5)
            worst = tw2.sort_values([qi["share"], "mp"], ascending=[good_first, good_first]).head(5)

            def town_rows(d):
                return "".join(f'<div class="nf-row"><div class="nf-q">{r.town}<small>{round(getattr(r, qi["share"]) * r.areas)} of {r.areas} areas</small></div>'
                               f'<b>{getattr(r, qi["share"]):.0%}</b></div>' for r in d.itertuples())
            st.markdown(f"""<div class="nf-card"><h3>{icon("pin", "#0f766e")} Sri Lanka, {NET_LABEL[net].lower()}</h3>
<div style="display:flex;gap:24px;margin:8px 0">
<div><span class="nf-muted">Typical speed now</span><div class="nf-big">{ad["down_mbps"].median():.0f} Mbps</div></div>
<div><span class="nf-muted">Next year, about</span><div class="nf-big" style="color:#0f766e">{ad["speed_q50"].median():.0f} Mbps</div></div></div>
<p class="nf-muted" style="margin:0">{nat_share:.0%} of {len(ad):,} areas: {qi["town_text"]}. Pick a town above to light up its areas.</p></div>
<div class="nf-card"><h3 style="color:{GOOD}">Best outlook</h3>{town_rows(best)}</div>
<div class="nf-card"><h3 style="color:{BAD}">Weakest outlook</h3>{town_rows(worst)}</div>""", unsafe_allow_html=True)
        else:
            sel = ad[ad["town"] == town]
            n = len(sel)

            def bar(k, good_high):
                share = sel["likely_up"].mean() if k == "speed_up" else (sel[f"p_{k}"] >= .5).mean()
                col = GOOD if (share >= .5) == good_high else BAD
                return share, f'<div class="nf-bar"><div style="width:{share * 100:.0f}%;background:{col}"></div></div>'
            s1, b1 = bar("speed_up", True)
            s2, b2 = bar("upload_ok", True)
            s3, b3 = bar("slowest20", False)
            st.markdown(f"""<div class="nf-card"><h3>{icon("pin", "#0f766e")} {town}</h3>
<span class="nf-muted">{sel["district"].mode().iat[0]} district: {n} areas ({NET_LABEL[net].lower()}) within {sel["town_km"].max():.0f} km, nearer to {town} than to any other town</span>
<div style="display:flex;gap:24px;margin:10px 0 6px 0">
<div><span class="nf-muted">Typical speed now</span><div class="nf-big">{sel["down_mbps"].median():.0f} Mbps</div></div>
<div><span class="nf-muted">Next year, about</span><div class="nf-big" style="color:#0f766e">{sel["speed_q50"].median():.0f} Mbps</div></div></div>
<div class="nf-row"><div class="nf-q">{icon("up")} Speed going up<small>{int(sel["likely_up"].sum())} of {n} areas</small>{b1}</div></div>
<div class="nf-row"><div class="nf-q">{icon("upload")} Upload 10+ Mbps<small>{(sel["p_upload_ok"] >= .5).sum()} of {n} areas</small>{b2}</div></div>
<div class="nf-row"><div class="nf-q">{icon("alert")} At risk of slowest 20%<small>{(sel["p_slowest20"] >= .5).sum()} of {n} areas</small>{b3}</div></div>
</div>""", unsafe_allow_html=True)

            # pick one area of this town
            trow = tw[tw["town"] == town].iloc[0]
            sel = sel.assign(where=[bearing_text(r.lat, r.lon, trow["lat"], trow["lon"]) for r in sel.itertuples()],
                             dist=np.hypot(sel["lat"] - trow["lat"], sel["lon"] - trow["lon"])).sort_values("dist")
            labels = {i: f"{r.where.capitalize()} of {town} ({NET_LABEL[r.net_type]})" for i, r in zip(sel.index, sel.itertuples())}
            pick = st.selectbox("Area report card", list(labels), format_func=labels.get)
            r = sel.loc[pick]

            def line(k, ui):
                p = r[f"p_{k}"]
                yes = p >= .5
                good = yes if ui["good_high"] else not yes
                txt = ui["yes"] if yes else ui["no"]
                mark = icon("check" if good else "cross", GOOD if good else BAD, 20)
                # the yes/no model and the speed estimate can disagree when the outlook is close: say so plainly
                if k == "speed_up" and (yes != (r["speed_q50"] > r["down_mbps"])):
                    txt, mark = "Speed likely to stay about the same", icon("info", MID, 20)
                return (f'<div class="nf-row">{mark}'
                        f'<div class="nf-q">{txt}<small>chance of going up {p:.0%}</small></div>{pill(r[f"conf_{k}"], k)}</div>'
                        if k == "speed_up" else
                        f'<div class="nf-row">{mark}<div class="nf-q">{txt}<small>chance {p:.0%}</small></div>{pill(r[f"conf_{k}"], k)}</div>')
            st.markdown(f"""<div class="nf-card"><h3>{icon("speed", "#0f766e")} {labels[pick]}</h3>
<div style="display:flex;gap:24px;margin:6px 0">
<div><span class="nf-muted">Now ({meta["latest"]})</span><div class="nf-big">{r["down_mbps"]:.0f} Mbps</div>
<span class="nf-muted">upload {r["up_mbps"]:.0f}, latency {r["lat_ms"]:.0f} ms</span></div>
<div><span class="nf-muted">Next year ({meta["target"]})</span><div class="nf-big" style="color:#0f766e">about {r["speed_q50"]:.0f} Mbps</div>
<span class="nf-muted">likely {r["speed_q10"]:.0f} to {r["speed_q90"]:.0f} Mbps</span></div></div>
<p class="nf-muted" style="margin:2px 0 6px 0">Good for: {use_for(r["speed_q50"])}</p>
{line("speed_up", QUESTION_UI["speed_up"])}{line("upload_ok", QUESTION_UI["upload_ok"])}{line("slowest20", QUESTION_UI["slowest20"])}
</div>""", unsafe_allow_html=True)
            h = hist[(hist["net_type"] == r["net_type"]) & (hist["quadkey"] == r["quadkey"])].sort_values("t")
            nn = nat[nat["net_type"] == r["net_type"]].sort_values("t")
            hf = go.Figure()
            hf.add_trace(go.Scatter(x=[quarter_name(t) for t in nn["t"]], y=nn["down_mbps"], name="Sri Lanka",
                                    line=dict(color=GREY, dash="dot")))
            hf.add_trace(go.Scatter(x=[quarter_name(t) for t in h["t"]], y=h["down_mbps"], name="This area",
                                    mode="lines+markers", line=dict(color="#0f766e")))
            hf.add_trace(go.Scatter(x=[meta["target"]] * 3, y=[r["speed_q10"], r["speed_q50"], r["speed_q90"]], mode="markers",
                                    name="Forecast", marker=dict(color=["#99f6e4", "#0f766e", "#99f6e4"], size=[8, 12, 8], symbol="diamond"),
                                    error_y=None))
            hf.update_layout(height=260, margin=dict(l=0, r=0, t=10, b=0), legend=dict(orientation="h", y=1.15),
                             yaxis_title="Mbps", plot_bgcolor="white", xaxis=dict(showgrid=False, nticks=8),
                             yaxis=dict(gridcolor=LINE))
            left.markdown(f"**Download speed history: {labels[pick]}**")
            left.plotly_chart(hf, width="stretch", config=dict(displayModeBar=False))

# ------------------------------------------------------------------ tab 2: priority list
with tab_list:
    pr = Q["slowest20"].get("priority") or {}
    top = pr.get("100", {})
    st.markdown(f'<div class="nf-card"><h3>{icon("alert", BAD)} Where to upgrade first</h3>'
                f'<p class="nf-muted">Areas ranked by their chance of being among Sri Lanka\'s slowest 20% next year. '
                f'In testing, <b>{top.get("model", 0):.0%}</b> of the model\'s top 100 areas really ended up in the slowest 20% '
                f'(ranking by today\'s speed alone: {top.get("rule", 0):.0%}, picking at random: {top.get("random", 0):.0%}).</p></div>',
                unsafe_allow_html=True)
    f1, f2, f3 = st.columns(3)
    pnet = f1.radio("Network ", ["all", "mobile", "fixed"], format_func=NET_LABEL.get, horizontal=True)
    prov = f2.selectbox("Province", ["All provinces"] + sorted(areas["province"].unique()))
    topn = f3.slider("Show top", 10, 200, 50, step=10)
    d = areas if pnet == "all" else areas[areas["net_type"] == pnet]
    d = d if prov == "All provinces" else d[d["province"] == prov]
    d = d.sort_values("p_slowest20", ascending=False).head(topn)
    ttab = towns[towns["net_type"] == "all"].set_index("town")
    show = pd.DataFrame({
        "Area": [f"{bearing_text(r.lat, r.lon, ttab.loc[r.town, 'lat'], ttab.loc[r.town, 'lon']).capitalize()} of {r.town}" for r in d.itertuples()],
        "District": d["district"], "Network": d["net_type"].map(NET_LABEL),
        "Speed now (Mbps)": d["down_mbps"].round(1), "Next year, about (Mbps)": d["speed_q50"].round(1),
        "Chance of slowest 20%": (d["p_slowest20"] * 100).round(0), "Confidence": d["conf_slowest20"]})
    st.dataframe(show, hide_index=True, width="stretch", height=480,
                 column_config={"Chance of slowest 20%": st.column_config.ProgressColumn(format="%.0f%%", min_value=0, max_value=100)})
    by_town = (areas.assign(risk=areas["p_slowest20"] >= .5).groupby("town")["risk"].sum().sort_values(ascending=False).head(15))
    bf = go.Figure(go.Bar(x=by_town.values[::-1], y=by_town.index[::-1], orientation="h", marker_color=BAD))
    bf.update_layout(title="Towns with the most at-risk areas (both networks)", height=420, margin=dict(l=0, r=0, t=40, b=0),
                     plot_bgcolor="white", xaxis=dict(gridcolor=LINE, title="areas at risk"))
    st.plotly_chart(bf, width="stretch", config=dict(displayModeBar=False))

# ------------------------------------------------------------------ tab 3: insights
with tab_ins:
    g = ins["national_growth"]
    cu, cg, pv = ins["catching_up"], ins["city_gap"], ins["provinces"]
    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(f'<div class="nf-stat"><span class="nf-muted">Mobile, {g["mobile"]["first_year"]} to {g["mobile"]["last_year"]}</span><br>'
                f'<b>{g["mobile"]["first"]:.0f} to {g["mobile"]["last"]:.0f} Mbps</b></div>', unsafe_allow_html=True)
    k2.markdown(f'<div class="nf-stat"><span class="nf-muted">Fixed broadband, same period</span><br>'
                f'<b>{g["fixed"]["first"]:.0f} to {g["fixed"]["last"]:.0f} Mbps</b></div>', unsafe_allow_html=True)
    k3.markdown(f'<div class="nf-stat"><span class="nf-muted">Near Colombo vs 150+ km away, {cg[-1]["year"]}</span><br>'
                f'<b>{cg[-1]["ratio"]:.2f}x faster</b></div>', unsafe_allow_html=True)
    k4.markdown(f'<div class="nf-stat"><span class="nf-muted">Slowest province ({pv["year"]})</span><br>'
                f'<b>{pv["median"][0]["province"]}, {pv["median"][0]["down_mbps"]:.0f} Mbps</b></div>', unsafe_allow_html=True)
    st.write("")
    a1, a2 = st.columns(2)
    nd = pd.DataFrame(ins["national"])
    f = go.Figure()
    for n_, col in (("fixed", "#2563eb"), ("mobile", "#f59e0b")):
        x = nd[nd["net_type"] == n_]
        f.add_trace(go.Scatter(x=x["year"], y=x["down_mbps"], name=NET_LABEL[n_], mode="lines+markers", line=dict(color=col)))
    f.update_layout(title="1. Internet in Sri Lanka keeps getting faster", height=330, margin=dict(l=0, r=0, t=40, b=0),
                    plot_bgcolor="white", yaxis=dict(title="typical download, Mbps", gridcolor=LINE), legend=dict(orientation="h", y=-0.15))
    a1.plotly_chart(f, width="stretch", config=dict(displayModeBar=False))
    a1.caption(f"Test-weighted average over areas with {meta['min_tests']}+ tests; the last year covers the quarters published so far.")
    bg = pd.DataFrame(cu["by_group"])
    f = go.Figure(go.Bar(x=bg["group"], y=bg["median_growth_pct"], marker_color="#0f766e"))
    f.update_layout(title="2. Slower areas grow faster the next year", height=330, margin=dict(l=0, r=0, t=40, b=0),
                    plot_bgcolor="white", yaxis=dict(title="median 1-year growth, %", gridcolor=LINE), xaxis_title="area's speed today")
    a2.plotly_chart(f, width="stretch", config=dict(displayModeBar=False))
    a2.caption(f"Spearman correlation between an area's gap to the national level and its next-year growth: "
               f"{cu['spearman']:.2f} (p < 0.001, {cu['n']:,} area-years). Slow areas tend to catch up, but not all of them do.")
    b1, b2 = st.columns(2)
    cgd = pd.DataFrame(cg)
    f = go.Figure(go.Scatter(x=cgd["year"], y=cgd["ratio"], mode="lines+markers", line=dict(color=BAD)))
    f.update_layout(title="3. The gap between Colombo's area and distant areas", height=330, margin=dict(l=0, r=0, t=40, b=0),
                    plot_bgcolor="white", yaxis=dict(title="speed ratio: within 30 km / 150+ km", gridcolor=LINE))
    b1.plotly_chart(f, width="stretch", config=dict(displayModeBar=False))
    lo = cgd.loc[cgd["ratio"].idxmin()]
    b1.caption(f"The gap narrowed to {lo['ratio']:.2f}x in {int(lo['year'])}, then widened again to {cgd['ratio'].iat[-1]:.2f}x. "
               f"Areas farther from Colombo are slower in every year (Spearman p < 0.001 each year).")
    pm = pd.DataFrame(pv["median"])
    f = go.Figure(go.Bar(x=pm["down_mbps"], y=pm["province"], orientation="h", marker_color="#6366f1"))
    f.update_layout(title=f"4. Provinces differ ({pv['year']})", height=330, margin=dict(l=0, r=0, t=40, b=0),
                    plot_bgcolor="white", xaxis=dict(title="median area download, Mbps", gridcolor=LINE))
    b2.plotly_chart(f, width="stretch", config=dict(displayModeBar=False))
    b2.caption(f"Kruskal-Wallis test across provinces: p = {pv['p']:.1e}. The differences are far too large to be chance.")

# ------------------------------------------------------------------ tab 4: how it works
with tab_how:
    st.markdown(f"""<div class="nf-card"><h3>{icon("info", "#0f766e")} What the app does</h3>
<p>Sri Lanka is split into small squares of about 2.4 km. For each square with at least {meta["min_tests"]} speed tests in {meta["latest"]},
one model trained on all of Sri Lanka answers three questions about {meta["target"]}. Each answer has a confidence level that was checked
against real outcomes, like a weather forecast: "High confidence" means the model was right that often in testing.</p></div>""",
                unsafe_allow_html=True)
    rows = []
    for k, q in Q.items():
        hi = next((c for c in q["confidence"] if c["band"] == "High"), {})
        rows.append({"Question": q["title"], "Model used": q["model"], "Accuracy": f"{q['accuracy']:.1%}",
                     "Simple rule": f"{q['rule_accuracy']:.1%}", "Logistic Regression": f"{q['lr_accuracy']:.1%}",
                     "Always the common answer": f"{q['majority']:.1%}", "ROC-AUC": f"{q['auc']:.3f}",
                     "High-confidence share": f"{hi.get('share', 0):.0%}", "Right when High": f"{hi.get('accuracy', 0):.1%}"})
    st.markdown(f"**Honest test**: models trained on data up to {meta['data']['train_until']}, then checked on forecasts made in "
                f"{meta['data']['test_quarters'][0]} and {meta['data']['test_quarters'][1]} against what really happened one year later "
                f"({meta['data']['test_rows']:,} area forecasts the models never saw).")
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    notes = []
    for k, q in Q.items():
        if q["model"].startswith("Logistic"):
            notes.append(f"<li><b>{q['title']}</b> The tuned LightGBM, CatBoost and ensemble were no better than Logistic Regression in the "
                         f"rolling backtest, so the simpler model is used.</li>")
        else:
            notes.append(f"<li><b>{q['title']}</b> The {q['model'].lower()} beat Logistic Regression in {q['bt_wins']} of {q['bt_blocks']} "
                         f"backtest periods (sign test p = {q['sign_p']:.3f}); ROC-AUC {q['auc']:.3f} vs {q['lr_auc']:.3f}, gain 95% CI "
                         f"[{q['auc_gain_ci'][0]:+.3f}, {q['auc_gain_ci'][1]:+.3f}].</li>")
    st.markdown(f'<div class="nf-card"><h3>Complex models vs the baseline</h3><ul style="margin:0">{"".join(notes)}</ul></div>',
                unsafe_allow_html=True)
    cc = st.columns(3)
    for col, (k, q) in zip(cc, Q.items()):
        cf = pd.DataFrame(q["confidence"])
        f = go.Figure()
        f.add_trace(go.Bar(x=cf["band"], y=cf["accuracy"], name="model right", marker_color="#0f766e",
                           text=[f"{v:.0%}" for v in cf["accuracy"]], textposition="outside"))
        f.add_trace(go.Bar(x=cf["band"], y=cf["majority_in_band"], name="always common answer", marker_color=LINE))
        f.update_layout(title=q["title"], height=300, margin=dict(l=0, r=0, t=40, b=0), barmode="group", plot_bgcolor="white",
                        yaxis=dict(range=[0, 1.1], tickformat=".0%", gridcolor=LINE), legend=dict(orientation="h", y=-0.2))
        col.plotly_chart(f, width="stretch", config=dict(displayModeBar=False))
        col.caption(f"Share of areas: " + ", ".join(f"{r.band} {r.share:.0%}" for r in cf.itertuples()) +
                    f". Better than the simple rule ({q['rule']}): McNemar p = {q['p_vs_rule']:.1g}.")
    sr = meta["speed_range"]
    st.markdown(f"""<div class="nf-card"><h3>{icon("speed", "#0f766e")} The "about X Mbps" figure</h3>
<p>A quantile LightGBM model gives a middle estimate and a range. The range is widened with conformal calibration so that
the real speed fell inside it for <b>{sr["range_coverage"]:.0%}</b> of test areas. Exact speed is hard to forecast: the middle estimate was within
25% of the real speed for {sr["model"]["within_25pct"]:.0%} of areas (assuming no change: {sr["same_as_now"]["within_25pct"]:.0%}), so the app
shows it as a rough figure with a range, not as a promise.</p></div>
<div class="nf-card"><h3>{icon("info", MUTED)} Limits</h3>
<p class="nf-muted">Ookla data comes from people who chose to run speed tests, so busy areas are measured better than quiet ones.
Areas with fewer than {meta["min_tests"]} tests are left out. Forecasts describe typical speed in a 2.4 km square, not one home or one
provider. Data: Ookla Open Data (CC BY-NC-SA 4.0), GeoNames towns, geoBoundaries districts.</p></div>""", unsafe_allow_html=True)
