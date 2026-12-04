import hashlib
import time
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from regional_momentum.core import (
    BENCHMARK_NAME,
    REGIONS,
    Params,
    load_acwi_region_weights,
    load_prices,
    load_riskfree,
    run_all,
)

ROOT = Path(__file__).parent
WEIGHTS_SNAPSHOT = ROOT / "data" / "acwi_region_weights.csv"
RISKFREE_SNAPSHOT = ROOT / "data" / "riskfree_snapshot.csv"  # saved copy, used only if the ECB is not reachable
# Fingerprint of the strategy code and the weights snapshot. It is part of every cache key below, so the app
# recalculates everything after a change to core.py or the snapshot (otherwise it would show old cached results).
CODE_VERSION = hashlib.md5(
    (ROOT / "regional_momentum" / "core.py").read_bytes() + WEIGHTS_SNAPSHOT.read_bytes()
).hexdigest()
DEFAULT = Params()
FIRST_DATE = pd.Timestamp(DEFAULT.start)
# The app runs to the last completed month-end, so no partial month enters the monthly returns.
# The notebook keeps the fixed end date of the prospectus (Params.end).
LAST_DATE = pd.Timestamp.today().normalize() - pd.offsets.MonthEnd(1)

STRATEGY, PASSIVE = "Regional Momentum", "Passive replica"
SHORT = {STRATEGY: STRATEGY, PASSIVE: PASSIVE, BENCHMARK_NAME: "MSCI ACWI"}

# Colors: one fixed color per series and per region, the same in every chart
SERIES_COLORS = {STRATEGY: "#2a78d6", PASSIVE: "#eb6834", "MSCI ACWI": "#898781"}
OVER, UNDER, NEUTRAL = "#2a78d6", "#e34948", "#f0efec"  # overweight / underweight / zero
GOOD, BAD = "#006300", "#d03b3b"
INK, INK_2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"

st.set_page_config(page_title="Regional Momentum on the MSCI ACWI", page_icon="📈", layout="wide")
alt.data_transformers.disable_max_rows()

st.markdown(f"""
<style>
.block-container {{ padding-top: 2.2rem; max-width: 1280px; }}
h1 {{ font-size: 2rem !important; font-weight: 700; letter-spacing: -0.02em; margin-bottom: 0 !important; }}
.subtitle {{ color: {INK_2}; font-size: 0.95rem; margin: 0.25rem 0 0.7rem; max-width: 60rem; }}
.pills {{ display: flex; flex-wrap: wrap; gap: 0.4rem; margin-bottom: 1.4rem; }}
.pill {{ font-size: 0.75rem; color: {INK_2}; background: #fff; border: 1px solid {GRID};
         border-radius: 999px; padding: 0.15rem 0.65rem; }}
.kpis {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 0.75rem;
         margin-bottom: 1.2rem; }}
.kpi {{ background: #fff; border: 1px solid rgba(11,11,11,0.08); border-radius: 10px; padding: 0.8rem 1rem; }}
@media (max-width: 900px) {{ .kpis {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} }}
.kpi .label {{ font-size: 0.78rem; color: {INK_2}; }}
.kpi .value {{ font-size: 1.6rem; font-weight: 650; color: {INK}; line-height: 1.25; margin: 0.15rem 0;
               white-space: nowrap; }}
.kpi .note {{ font-size: 0.75rem; color: {MUTED}; white-space: nowrap; }}
.kpi .good {{ color: {GOOD}; font-weight: 600; }}
.kpi .bad {{ color: {BAD}; font-weight: 600; }}
.section-note {{ color: {MUTED}; font-size: 0.8rem; margin-top: -0.4rem; }}
/* Period buttons 1Y ... Max: light blue, the selected one solid blue */
.st-key-period button[data-testid="stBaseButton-segmented_control"] {{
    background: #eaf2fc; color: #1c5cab; border-color: #b7d3f6; font-weight: 600; }}
.st-key-period button[data-testid="stBaseButton-segmented_control"]:hover {{
    background: #cde2fb; color: #104281; border-color: #86b6ef; }}
.st-key-period button[data-testid="stBaseButton-segmented_controlActive"] {{
    background: {SERIES_COLORS[STRATEGY]}; color: #fff; border-color: {SERIES_COLORS[STRATEGY]}; font-weight: 600; }}
.st-key-period button[data-testid="stBaseButton-segmented_controlActive"]:hover {{
    background: #256abf; color: #fff; border-color: #256abf; }}
.st-key-period button p {{ color: inherit; }}
.st-key-mini_chart [data-testid="stElementToolbar"], .st-key-mini_chart details {{ display: none !important; }}
.st-key-mini_chart .vega-embed {{ pointer-events: none; }}
/* Period sliders: laid over the mini chart, so the handles sit on it. The slider itself is invisible except
   for its two handles; the shaded area in the mini chart shows the period. */
.st-key-period_performance {{
    padding-left: 34px; margin-top: -0.9rem; margin-bottom: -40px; transform: translateY(-87px);
    position: relative; z-index: 2; }}
.st-key-period_performance [data-testid="stSlider"]{{ width: calc(100% + 4px); }}
.st-key-period_performance [data-testid="stSliderTickBar"],
.st-key-period_performance [data-testid="stSliderThumbValue"]{{ display: none; }}
.st-key-period_performance [data-baseweb="slider"] div:not([role="slider"]){{ background: none !important; }}
.st-key-period_performance [role="slider"]{{
    height: 34px !important; width: 12px !important; border-radius: 4px !important; cursor: ew-resize;
    background: #fff linear-gradient(90deg, transparent 3px, {SERIES_COLORS[STRATEGY]} 3px, {SERIES_COLORS[STRATEGY]} 4.5px,
                transparent 4.5px, transparent 7.5px, {SERIES_COLORS[STRATEGY]} 7.5px, {SERIES_COLORS[STRATEGY]} 9px,
                transparent 9px) center / 100% 14px no-repeat !important;
    border: 1.5px solid {SERIES_COLORS[STRATEGY]} !important; box-shadow: 0 1px 3px rgba(11,11,11,0.25) !important; }}
.footer {{ color: {MUTED}; font-size: 0.75rem; border-top: 1px solid {GRID}; padding-top: 0.8rem; margin-top: 1.5rem; }}
</style>
""", unsafe_allow_html=True)


@st.cache_data(ttl=24 * 3600, show_spinner="Loading prices and interest rates ...")
def market_data(end, code_version):
    # end is part of the cache key, so the data is reloaded once a new month is complete
    return load_prices(DEFAULT.start, end), riskfree_with_backup(DEFAULT.start, end)


def riskfree_with_backup(start, end):
    """Euribor from the ECB data portal. The portal sometimes answers with an error for a short time,
    so we try three times and otherwise use the saved copy in the repository."""
    for attempt in range(3):
        try:
            return load_riskfree(start, end)
        except Exception:
            time.sleep(2)
    saved = pd.read_csv(RISKFREE_SNAPSHOT, index_col="month", parse_dates=["month"])["rf"]
    return saved.loc[start:end]


@st.cache_data(show_spinner="Loading MSCI ACWI region weights from SEC filings ...")
def acwi_weights(code_version):
    if WEIGHTS_SNAPSHOT.exists():
        return pd.read_csv(WEIGHTS_SNAPSHOT, index_col="period", parse_dates=["period", "filed"])
    return load_acwi_region_weights(ROOT / "sec_cache", verbose=False)


# ---------- chart helpers ----------

def configure(chart, legend_symbol="stroke", legend_orient="top"):
    return (
        chart.properties(background="transparent")
        .configure_view(stroke=None)
        .configure_axis(labelColor=MUTED, titleColor=INK_2, gridColor=GRID, domainColor=AXIS, tickColor=AXIS,
                        labelFontSize=11, titleFontSize=11, titleFontWeight="normal")
        .configure_legend(orient=legend_orient, title=None, labelColor=INK_2, labelFontSize=12, symbolStrokeWidth=3,
                          symbolType=legend_symbol)
    )


def style(chart, height, **legend):
    return configure(chart.properties(height=height, width="container"), **legend)


def series_scale(names):
    return alt.Scale(domain=list(names), range=[SERIES_COLORS[n] for n in names])


def line_chart(wide, y_format, colors, height, dash=None, zero_line=False):
    """Lines with a vertical crosshair and a tooltip listing every series at the hovered date."""
    wide = wide.rename_axis("Date").reset_index()
    names = [c for c in wide.columns if c != "Date"]
    long = wide.melt("Date", var_name="Series", value_name="Value")
    years = (wide["Date"].iloc[-1] - wide["Date"].iloc[0]).days / 365.25
    date_format = "%Y" if years > 4 else "%b %Y" if years > 1.5 else "%b %y"
    hover = alt.selection_point(fields=["Date"], nearest=True, on="pointerover", clear="pointerout", empty=False)
    stroke_dash = (alt.StrokeDash("Series:N", legend=None,
                                  scale=alt.Scale(domain=names, range=[dash.get(n, [1, 0]) for n in names]))
                   if dash else alt.value([1, 0]))
    lines = alt.Chart(long).mark_line(strokeWidth=2).encode(
        x=alt.X("Date:T", title=None, axis=alt.Axis(grid=False, labelOverlap=True, format=date_format,
                                                     tickCount=min(12, max(4, round(years * 2))))),
        y=alt.Y("Value:Q", title=None, axis=alt.Axis(format=y_format, tickCount=6, minExtent=40),
                scale=alt.Scale(zero=False)),
        color=alt.Color("Series:N", scale=colors, legend=alt.Legend() if len(names) > 1 else None),
        strokeDash=stroke_dash,
    )
    rule = alt.Chart(wide).mark_rule(color=AXIS, strokeWidth=1).encode(
        x="Date:T",
        opacity=alt.condition(hover, alt.value(1), alt.value(0)),
        tooltip=[alt.Tooltip("Date:T", format="%d %b %Y")] + [alt.Tooltip(f"{n}:Q", format=y_format) for n in names],
    ).add_params(hover)
    points = lines.mark_point(size=60, filled=True, stroke="white", strokeWidth=2).transform_filter(hover)
    layers = [lines, rule, points]
    if zero_line:
        layers.insert(0, alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color=AXIS).encode(y="y:Q"))
    return style(alt.layer(*layers), height)


PERIOD_SLIDER = "period_performance"  # session-state key of the period slider of the performance chart


def period_navigator(series, key):
    """Mini chart of the full history with two handles on it (a slider laid over the chart by CSS, aligned to
    its time axis). The handles choose the period shown in the chart above; the period is shaded.

    Returns (start, end) as Timestamps. The slider value lives in st.session_state[key].
    """
    first, last = series.index[0].date(), series.index[-1].date()
    start, end = st.session_state.get(key) or (first, last)
    start, end = max(start, first), min(end, last)  # the sample in the sidebar may have changed
    if start >= end:
        start, end = first, last
    st.session_state[key] = (start, end)

    data = series.rename("Value").rename_axis("Date").reset_index()
    x = alt.X("Date:T", title=None, axis=alt.Axis(format="%Y", grid=False, labelOverlap=True))
    area = alt.Chart(data).mark_area(
        color=SERIES_COLORS[STRATEGY], opacity=0.10,
        line={"color": SERIES_COLORS[STRATEGY], "strokeWidth": 1, "opacity": 0.6},
    ).encode(
        x=x,
        # fixed axis width (also in the chart above and in the slider's CSS), so all three line up
        y=alt.Y("Value:Q", title=None, scale=alt.Scale(zero=False),
                axis=alt.Axis(labels=False, ticks=False, domain=False, grid=False, minExtent=40, maxExtent=40)),
    )
    shade = pd.DataFrame({"Date": [pd.Timestamp(start)], "End": [pd.Timestamp(end)]})
    window = alt.Chart(shade).mark_rect(color=SERIES_COLORS[STRATEGY], opacity=0.14).encode(x=x, x2="End:T")
    with st.container(key="mini_chart"):  # CSS hides its toolbar, which would cover the right handle
        st.altair_chart(style(alt.layer(area, window), 85), width="stretch")
    st.slider("Period", min_value=first, max_value=last, key=key, format="DD MMM YYYY",
              label_visibility="collapsed", on_change=lambda: st.session_state.update(period=None))
    start, end = st.session_state[key]
    return pd.Timestamp(start), pd.Timestamp(end)


def in_period(frame, period):
    """The rows of frame within the period (all rows for None or a period with fewer than two days)."""
    if not period:
        return frame
    part = frame.loc[period[0]:period[1]]
    return part if len(part) >= 2 else frame


def kpi(label, value, note=""):
    return f'<div class="kpi"><div class="label">{label}</div><div class="value">{value}</div><div class="note">{note}</div></div>'


def delta(diff, fmt, higher_is_better=True):
    """Difference to the MSCI ACWI with arrow and color; the arrow and sign carry the meaning, not only the color."""
    if float(f"{diff:{fmt}}".rstrip("%")) == 0:  # zero after rounding to the shown precision
        return '<span>± 0 vs. MSCI ACWI</span>'
    better = (diff > 0) == higher_is_better
    arrow = "▲" if diff > 0 else "▼"
    return f'<span class="{"good" if better else "bad"}">{arrow} {diff:{fmt}}</span> vs. MSCI ACWI'


# ---------- sidebar ----------

DEFAULTS = {
    "rebalance": DEFAULT.rebalance,
    "lookback": DEFAULT.lookback_months,
    "tilt": DEFAULT.tilt_pp,
    "cap": DEFAULT.max_rel_deviation,
    "cost": DEFAULT.cost_bps,
    "sample": (FIRST_DATE.date(), LAST_DATE.date()),
}
for key, value in DEFAULTS.items():
    st.session_state.setdefault(key, value)
st.session_state.setdefault("period", "Max")


def reset_to_default():
    st.session_state.update(DEFAULTS, period="Max")
    st.session_state.pop(PERIOD_SLIDER, None)


with st.sidebar:
    st.markdown("### Assumptions")
    rebalance = st.radio(
        "Rebalancing", ["Q", "S", "A"], key="rebalance",
        format_func={"Q": "Quarterly", "S": "Semi-annual (Jun/Dec)", "A": "Annual (Dec)"}.get,
    )
    lookback = st.select_slider("Momentum lookback (months)", options=[3, 6, 9, 12], key="lookback")
    tilt = st.slider("Tilt of the top region (pp)", 0.0, 10.0, step=0.5, key="tilt",
                     help="Ranks 1-6 get +1, +2/3, +1/3, -1/3, -2/3, -1 times this value.")
    cap = st.slider("Max. deviation from MSCI ACWI weight", 0.0, 1.0, step=0.05, key="cap",
                    format="%.2f", help="0.5 = weight stays between 0.5x and 1.5x the MSCI ACWI weight")
    cost = st.slider("Trading costs (bp of traded volume)", 0.0, 50.0, step=1.0, key="cost")
    st.markdown("### Sample")
    start, end = st.slider(
        "Period", min_value=FIRST_DATE.date(), max_value=LAST_DATE.date(), key="sample",
        format="MMM YYYY", label_visibility="collapsed",
    )
    is_default = all(st.session_state[k] == v for k, v in DEFAULTS.items())
    st.button("Set to default", icon=":material/restart_alt:", on_click=reset_to_default,
              disabled=is_default, width="stretch",
              help="Back to the base case of the prospectus: all assumptions and the full sample.")
    st.caption("Default = base case of the prospectus and the notebook.")

params = Params(
    start=str(start), end=str(end), rebalance=rebalance, lookback_months=lookback,
    tilt_pp=tilt, max_rel_deviation=cap, cost_bps=cost,
)

@st.cache_data(show_spinner="Running the backtest ...", max_entries=50)
def backtest(params, data_end, code_version):
    prices, rf = market_data(data_end, code_version)
    return run_all(prices, acwi_weights(code_version), rf, params)


res = backtest(params, str(LAST_DATE.date()), CODE_VERSION)
table, navs = res["table"], res["navs"]
strat, bench = table.loc[STRATEGY], table.loc[BENCHMARK_NAME]

# ---------- header ----------

st.title("Regional Momentum on the MSCI ACWI")
st.markdown(
    '<div class="subtitle">Six regional iShares UCITS ETFs at current MSCI ACWI weights, tilted towards the regions '
    'with the strongest past returns. All values in EUR.</div>', unsafe_allow_html=True)
rebal_name = {"Q": "quarterly", "S": "semi-annual", "A": "annual"}[rebalance]
pills = [
    f"{navs.index[0]:%b %Y} – {navs.index[-1]:%b %Y}",
    f"{'Base case' if is_default else 'Custom'}: {rebal_name} rebalancing, {lookback}m lookback, ±{tilt:g} pp tilt",
    f"{cost:g} bp costs",
]
st.markdown('<div class="pills">' + "".join(f'<span class="pill">{p}</span>' for p in pills) + "</div>",
            unsafe_allow_html=True)

# ---------- key figures ----------

cards = [
    kpi("Average return p.a.", f"{strat['Average return p.a.']:.2%}",
        delta(strat["Average return p.a."] - bench["Average return p.a."], "+.2%")),
    kpi("Volatility p.a.", f"{strat['Volatility p.a.']:.2%}",
        delta(strat["Volatility p.a."] - bench["Volatility p.a."], "+.2%", higher_is_better=False)),
    kpi("Sharpe ratio", f"{strat['Sharpe ratio']:.2f}",
        delta(strat["Sharpe ratio"] - bench["Sharpe ratio"], "+.2f")),
    kpi("Max drawdown", f"{strat['Max drawdown']:.2%}",
        delta(strat["Max drawdown"] - bench["Max drawdown"], "+.2%")),
    kpi("Alpha p.a.", f"{strat['Alpha p.a.']:.2%}", f"t-stat {strat['Alpha t-stat']:.2f}"),
    kpi("Beta", f"{strat['Beta']:.2f}", "vs. MSCI ACWI, monthly"),
    kpi("Information ratio", f"{strat['Information ratio']:.2f}", f"Tracking error {strat['Tracking error p.a.']:.2%}"),
    kpi("Turnover p.a.", f"{strat['Turnover p.a.']:.0%}", f"Costs {strat['Trading costs p.a.']:.2%} p.a."),
]
st.markdown('<div class="kpis">' + "".join(cards) + "</div>", unsafe_allow_html=True)

tab_perf, tab_pos, tab_table = st.tabs(["Performance", "Positioning", "All figures"])

# ---------- performance ----------

with tab_perf:
    last_day = navs.index[-1]
    performance_box = st.container(border=True)
    head, presets = performance_box.columns([3, 2], vertical_alignment="center")
    head.markdown("**Cumulative performance in EUR** (start of the period = 1)")
    def apply_period_button():
        years = {"1Y": 1, "3Y": 3, "5Y": 5, "10Y": 10}.get(st.session_state.period)
        first = navs.index[0]
        start = max(last_day - pd.DateOffset(years=years), first) if years else first
        st.session_state[PERIOD_SLIDER] = (start.date(), last_day.date())

    presets.segmented_control(
        "Period", ["1Y", "3Y", "5Y", "10Y", "Max"], key="period", label_visibility="collapsed", width="stretch",
        on_change=apply_period_button,
    )

    def period_note(period):
        shown = in_period(navs, period).index
        return (f'<div class="section-note" style="margin-top:0.1rem">Shown: {shown[0]:%d %b %Y} – '
                f'{shown[-1]:%d %b %Y}. Drag the handles in the mini chart to change it.</div>')

    with performance_box:
        names = list(SHORT.values())
        main_chart = st.empty()
        period = period_navigator(navs[STRATEGY], key=PERIOD_SLIDER)
        part = in_period(navs[[STRATEGY, PASSIVE, BENCHMARK_NAME]], period)
        main_chart.altair_chart(line_chart(
            (part / part.iloc[0]).rename(columns=SHORT), ".2f", series_scale(names), 330, dash={PASSIVE: [5, 4]},
        ), width="stretch")
        st.markdown(period_note(period), unsafe_allow_html=True)

    left, right = st.columns(2)
    with left, st.container(border=True, height="stretch"):
        st.markdown(f"**{STRATEGY} relative to MSCI ACWI**")
        relative = (navs[STRATEGY] / navs[BENCHMARK_NAME] - 1).rename(STRATEGY).to_frame()
        st.altair_chart(line_chart(
            relative, ".1%", alt.Scale(domain=[STRATEGY], range=[SERIES_COLORS[STRATEGY]]), 260, zero_line=True,
        ), width="stretch")

    with right, st.container(border=True, height="stretch"):
        st.markdown("**Calendar-year returns**")
        year_end = navs.groupby(navs.index.year).last()
        annual = year_end / year_end.shift(1) - 1
        annual.iloc[0] = year_end.iloc[0] / navs.iloc[0] - 1
        labels = [f"’{y % 100:02d}" for y in annual.index]
        if navs.index[-1].month < 12:
            labels[-1] += "*"
        if navs.index[0].month > 1:
            labels[0] += "*"
        annual.index = labels
        long = annual.rename(columns=SHORT).rename_axis("Year").reset_index().melt(
            "Year", var_name="Series", value_name="Return")
        order = list(SHORT.values())
        bars = alt.Chart(long).mark_bar(cornerRadiusEnd=3, stroke="white", strokeWidth=1).encode(
            x=alt.X("Year:N", title=None, sort=labels, axis=alt.Axis(labelAngle=0, grid=False)),
            xOffset=alt.XOffset("Series:N", sort=order),
            y=alt.Y("Return:Q", title=None, axis=alt.Axis(format=".0%", tickCount=6)),
            color=alt.Color("Series:N", scale=series_scale(order)),
            tooltip=["Year:N", "Series:N", alt.Tooltip("Return:Q", format=".2%")],
        )
        zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color=AXIS).encode(y="y:Q")
        st.altair_chart(style(alt.layer(bars, zero), 260, legend_symbol="square"), width="stretch")
        st.markdown('<div class="section-note">* incomplete year</div>', unsafe_allow_html=True)

# ---------- positioning ----------

with tab_pos:
    trades = res["strategy"].trades
    last = trades.iloc[-1]
    latest = pd.DataFrame({
        "Region": REGIONS,
        "MSCI ACWI weight": [last[f"base {r}"] for r in REGIONS],
        f"{lookback}m return": [last[f"signal {r}"] for r in REGIONS],
        "Target weight": [last[f"target {r}"] for r in REGIONS],
    })
    latest["Active weight"] = latest["Target weight"] - latest["MSCI ACWI weight"]
    latest = latest.sort_values(f"{lookback}m return", ascending=False)
    
    left, right = st.columns(2)
    with left, st.container(border=True, height="stretch"):
        st.markdown(f"**Latest rebalancing** · {trades.index[-1]:%d %b %Y}")
        st.markdown(f'<div class="section-note">Active weight vs. MSCI ACWI, regions ranked by {lookback}-month '
                    f'return. ACWI weights from holdings as of {last["anchor"]:%d %b %Y}.</div>',
                    unsafe_allow_html=True)
        base = alt.Chart(latest).encode(y=alt.Y("Region:N", sort=list(latest["Region"]), title=None,
                                                axis=alt.Axis(grid=False, domain=False, ticks=False, labelPadding=8,
                                                              labelColor=INK_2, labelFontSize=12)))
        bars = base.mark_bar(cornerRadiusEnd=4, height=22).encode(
            x=alt.X("Active weight:Q", title=None, axis=alt.Axis(format="+.0%", tickCount=5)),
            color=alt.condition(alt.datum["Active weight"] >= 0, alt.value(OVER), alt.value(UNDER)),
            tooltip=["Region:N",
                     alt.Tooltip(f"{lookback}m return:Q", format=".2%"),
                     alt.Tooltip("MSCI ACWI weight:Q", format=".2%"),
                     alt.Tooltip("Target weight:Q", format=".2%"),
                     alt.Tooltip("Active weight:Q", format="+.2%")],
        )
        text = dict(x="Active weight:Q", text=alt.Text("Active weight:Q", format="+.2%"))
        pos_labels = base.mark_text(fontSize=11, color=INK_2, align="left", dx=6).encode(**text).transform_filter(
            alt.datum["Active weight"] >= 0)
        neg_labels = base.mark_text(fontSize=11, color=INK_2, align="right", dx=-6).encode(**text).transform_filter(
            alt.datum["Active weight"] < 0)
        zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color=AXIS).encode(x="x:Q")
        reach = float(latest["Active weight"].abs().max()) * 1.35 or 0.01
        bars = bars.encode(x=alt.X("Active weight:Q", title=None, scale=alt.Scale(domain=[-reach, reach]),
                                   axis=alt.Axis(format="+.0%", tickCount=5)))
        st.altair_chart(style(alt.layer(bars, zero, pos_labels, neg_labels), 250), width="stretch")

    with right, st.container(border=True, height="stretch"):
        st.markdown("**Target weights** · ranked by momentum")
        shown = latest.set_index("Region")[[f"{lookback}m return", "MSCI ACWI weight", "Target weight"]]
        shown.columns = [f"{lookback}m return", "ACWI weight", "Target weight"]
        st.dataframe(
            shown, width="stretch", height=250,
            column_config={
                f"{lookback}m return": st.column_config.NumberColumn(format="percent", width="small"),
                "ACWI weight": st.column_config.ProgressColumn(format="percent", min_value=0.0, max_value=0.8,
                                                               width="small"),
                "Target weight": st.column_config.ProgressColumn(format="percent", min_value=0.0, max_value=0.8,
                                                                 width="small"),
            },
        )

    with st.container(border=True):
        st.markdown("**Active weights over time** (strategy minus passive replica)")
        active = (res["strategy"].weights - res["passive"].weights)[REGIONS].resample("ME").last().dropna(how="all")
        heat = active.rename_axis("Month").reset_index().melt("Month", var_name="Region", value_name="Active weight")
        limit = float(heat["Active weight"].abs().max()) or 0.01
        chart = alt.Chart(heat).mark_rect(stroke="white", strokeWidth=0.5).encode(
            x=alt.X("yearmonth(Month):T", title=None, axis=alt.Axis(format="%Y", grid=False, tickCount="year")),
            y=alt.Y("Region:N", sort=REGIONS, title=None, axis=alt.Axis(domain=False, ticks=False, labelPadding=8,
                                                                         labelColor=INK_2, labelFontSize=12)),
            color=alt.Color("Active weight:Q", scale=alt.Scale(domain=[-limit, 0, limit], range=[UNDER, NEUTRAL, OVER], interpolate="lab"),
                            legend=alt.Legend(format="+.0%", orient="right", title=None, gradientLength=160)),
            tooltip=[alt.Tooltip("yearmonth(Month):T", title="Month", format="%b %Y"), "Region:N",
                     alt.Tooltip("Active weight:Q", format="+.2%")],
        )
        st.altair_chart(style(chart, 230, legend_orient="right"), width="stretch")
        st.markdown('<div class="section-note">Blue = overweight, red = underweight, at each month-end.</div>',
                    unsafe_allow_html=True)

# ---------- all figures ----------

with tab_table:
    pct = ["Average return p.a.", "Geometric return p.a.", "Volatility p.a.", "Alpha p.a.",
           "Tracking error p.a.", "Max drawdown", "Turnover p.a.", "Trading costs p.a."]
    shown = table.rename(index=SHORT).T.copy().astype(object)
    for row in shown.index:
        shown.loc[row] = [("–" if pd.isna(v) else f"{v:.2%}" if row in pct else f"{v:.2f}") for v in table[row]]
    st.dataframe(shown, width="stretch", height=(len(shown) + 1) * 35 + 3)
    st.download_button("Download monthly returns (CSV)", res["returns"].to_csv().encode(),
                       file_name="regional_momentum_monthly_returns.csv", mime="text/csv")

st.markdown(
    '<div class="footer">Data: Yahoo Finance (Xetra prices of the UCITS ETFs in EUR, Frankfurt on days without Xetra trading), ECB 3-month Euribor '
    '(risk-free rate), SEC EDGAR holdings of the US-listed iShares MSCI ACWI ETF (region weights). '
    'Past performance is no guarantee of future results.</div>', unsafe_allow_html=True)
