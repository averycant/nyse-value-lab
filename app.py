"""NYSE Value Lab Streamlit app."""
from html import escape
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from backtest import simulate
from factors import METRICS, SIGNALS, peer_relative, weighted_rank

st.set_page_config(page_title="NYSE Value Lab", page_icon="📈", layout="wide")
DATA = Path(__file__).parent / "data"
COLORS = ["#E58EAB", "#AAB9F5", "#F9C684", "#8DD7C0"]
st.markdown("""
<style>
.block-container {padding-top: 3.2rem; max-width: 1320px}
.overview, .lead-metrics {display: grid; gap: .75rem}
.overview {grid-template-columns: repeat(3, minmax(0, 1fr)); margin: .55rem 0}
.lead-metrics {grid-template-columns: repeat(4, minmax(0, 1fr))}
.overview > div, .lead-card {
    background: #291D27; color: #FFFAFC; border: 1px solid #553847;
    border-radius: 12px; padding: .7rem 1rem;
}
.overview .active {background: #412331; border-color: #9D5C76}
.overview span, .lead-card span {display: block; color: #F2DBE6; font-size: .88rem; font-weight: 600}
.overview strong {font-size: 1.9rem; font-variant-numeric: tabular-nums}
.overview .active strong {color: #FFABC5}
.lead-card h2 {margin: .05rem 0 .5rem; padding: 0; font-size: 1.2rem; color: #FFFAFC}
.lead-metrics strong {font-size: 1.03rem; font-variant-numeric: tabular-nums}
@media (max-width: 640px) {
    .overview > div {padding: .55rem}
    .lead-metrics {grid-template-columns: repeat(2, minmax(0, 1fr))}
}
[data-testid="stMetric"] {
    background: #412331;
    border: 1px solid #754156;
    border-radius: 12px;
    padding: 14px 18px;
}
[data-testid="stMetricLabel"], [data-testid="stMetricLabel"] p {
    color: #F2DBE6;
    font-weight: 600;
}
[data-testid="stMetricValue"], [data-testid="stMetricValue"] span {
    color: #FFFAFC;
    font-weight: 650;
}
[data-testid="stMetricDelta"] {color: #F2DBE6}
[data-testid="stSidebar"] {border-right: 1px solid #553847}
[data-testid="stCaptionContainer"] p {color: #E1D2DD; font-size: .9rem}
[data-testid="stWidgetLabel"] p {font-weight: 600}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] strong {color: #FFC1D5}
[data-baseweb="tab"] p {font-weight: 600}
[data-baseweb="tab"][aria-selected="true"] p {color: #FFC1D5}
</style>
""", unsafe_allow_html=True)
st.title("NYSE Value Lab")
st.caption("Screen NYSE stocks by financial strength, valuation and peer-relative quality.")

@st.cache_data
def load(path, modified):
    return pd.read_csv(path, parse_dates=["fiscal_date"])

def layout(fig, height=420):
    return fig.update_layout(template="plotly_dark", height=height,
        paper_bgcolor="#171217", plot_bgcolor="#251923",
        margin=dict(l=12, r=12, t=25, b=15), legend_title_text="",
        font=dict(color="#FFFAFC", size=15),
        xaxis=dict(gridcolor="#593B4B"), yaxis=dict(gridcolor="#593B4B"))

def label(metric):
    return METRICS[metric][0]

def format_metric(key, value):
    if pd.isna(value):
        return "Unavailable"
    return f"{value:.2%}" if METRICS[key][2] else f"{value:.2f}×"

def names(column):
    return sorted(latest[column].dropna().unique())

def metric_options():
    return list(METRICS)

path = DATA / "snapshot.csv"
if not path.exists():
    st.info("Run the Colab notebook and add data/snapshot.csv to your GitHub repository to load the NYSE universe.")
    st.stop()
history = load(path, path.stat().st_mtime_ns)
history = history[~history.ticker.isin(["ASTL", "ASTL.TO"])]
latest = history.sort_values("fiscal_date").drop_duplicates("ticker", keep="last").copy()
if latest.empty:
    st.warning("The snapshot contains no eligible companies.")
    st.stop()
coverage_path = DATA / "coverage.csv"
coverage = pd.read_csv(coverage_path) if coverage_path.exists() else None
universe_count = len(coverage) if coverage is not None else len(latest)
with st.sidebar:
    st.header("Screening controls")
    st.markdown("**Universe and peers**")
    level = st.radio("Peer benchmark", ["industry", "sector"], index=1, format_func=str.title)
    sectors = st.multiselect("Sectors", names("sector"))
    sector_rows = latest[latest.sector.isin(sectors)] if sectors else latest
    industries = st.multiselect("Industries", sorted(sector_rows.industry.dropna().unique()))
    min_peers = st.slider("Minimum observations per peer metric", 3, 20, 5)
    cap_limit = max(2, int(latest.market_cap.max() / 1e9) + 1) if latest.market_cap.notna().any() else 2
    cap_bounds = st.slider("Market cap (USD billions)", 0, cap_limit, (2, cap_limit))
    exclude_special = st.checkbox("Exclude Financial Services and Real Estate", value=True)
    st.markdown("**Score thresholds**")
    f_bounds = st.slider("Piotroski F-score", 0, 9, (6, 9))
    min_rank = st.slider("Minimum weighted score", 0, 100, 55)
    st.markdown("**Factor weights**")
    weights = {key: st.slider(key, 0, 100, value)
        for key, value in {"Financial strength": 45, "Value": 35,
                           "Operating quality": 15, "Cash discipline": 5}.items()}
    st.markdown("**Signal and ratio filters**")
    must_pass = st.multiselect("Required F-score signals", list(SIGNALS),
                               format_func=SIGNALS.get)
    enabled = st.multiselect("Enable ratio filters", metric_options(), format_func=label)
    ranges = {}
    for key in enabled:
        pct = METRICS[key][2]
        scale = 100 if pct else 1
        bounds = st.slider(f"{label(key)} ({'%' if pct else '×'})",
                           -200.0 if pct else -50.0, 200.0 if pct else 100.0,
                           (-200.0, 200.0) if pct else (-50.0, 100.0),
                           step=0.1, key=f"bounds_{key}")
        ranges[key] = tuple(bound / scale for bound in bounds)
    rank_metric = st.selectbox("Peer-relative filter metric", metric_options(), format_func=label)
    min_value_rank = st.slider("Minimum peer percentile", 0, 100, 0)
    require_positive = st.checkbox("Require positive EBIT / EV and FCF yield", value=True)

peer_base = latest
if exclude_special:
    peer_base = latest[~latest.sector.isin(["Financial Services", "Real Estate"])]
benchmarked = peer_relative(peer_base, level, min_peers)
benchmarked["weighted_score"] = weighted_rank(benchmarked, weights)
mask = (benchmarked.f_score.between(*f_bounds)
        & (benchmarked.market_cap / 1e9).between(*cap_bounds)
        & (benchmarked.weighted_score >= min_rank))
if sectors:
    mask &= benchmarked.sector.isin(sectors)
if industries:
    mask &= benchmarked.industry.isin(industries)
if require_positive:
    mask &= (benchmarked.ebit_ev > 0) & (benchmarked.fcf_yield > 0)
if min_value_rank:
    mask &= benchmarked[f"{rank_metric}_pct"] >= min_value_rank
for key, bounds in ranges.items():
    mask &= benchmarked[key].between(*bounds)
for key in must_pass:
    mask &= benchmarked[key].eq(1)
candidates = benchmarked[mask].sort_values(["weighted_score", "ticker"], ascending=[False, True])
st.markdown(f"""
<div class="overview" role="group" aria-label="Screening overview">
    <div class="active"><span>Passing filters</span><strong>{len(candidates):,}</strong></div>
    <div><span>Complete F-scores</span><strong>{latest.f_score.count():,}</strong></div>
    <div><span>NYSE listings screened</span><strong>{universe_count:,}</strong></div>
</div>
""", unsafe_allow_html=True)
dates = sorted(latest.snapshot_date.str.slice(0, 10).dropna().unique())
snapshot_range = dates[0] if len(dates) == 1 else f"{dates[0]} to {dates[-1]}"
st.caption(f"Yahoo Finance · Collected {snapshot_range} · Annual fundamentals · {level.title()} benchmarks")
if len(latest) < universe_count:
    st.info(f"This snapshot contains statements for {len(latest)} of {universe_count} listed companies. "
            "Finish the Colab collection and refresh the CSV files to expand coverage.")
screen, compare, audit, test, methods = st.tabs(
    ["Screener", "Peer comparison", "F-score audit", "Backtest", "Methodology & coverage"])

with screen:
    if not any(weights.values()):
        st.warning("Set at least one factor weight above zero.")
    if candidates.empty:
        st.info("No companies meet the active screen. Try a lower minimum score or a broader peer benchmark.")
    else:
        lead = candidates.iloc[0]
        title = escape(f"{lead.ticker} · {lead['name']}")
        values = [
            ("Weighted score", f"{lead.weighted_score:.1f}/100"),
            ("Piotroski F-score", f"{lead.f_score:.0f}/9"),
            ("EBIT / EV", format_metric("ebit_ev", lead.ebit_ev)),
            ("FCF yield", format_metric("fcf_yield", lead.fcf_yield)),
        ]
        cells = "".join(f"<div><span>{title_text}</span><strong>{value}</strong></div>"
                        for title_text, value in values)
        st.markdown(f"""
<div class="lead-card">
    <span>Highest-ranked match</span>
    <h2>{title}</h2>
    <div class="lead-metrics">{cells}</div>
</div>
""", unsafe_allow_html=True)
        with st.expander("Peer breakdown"):
            if pd.notna(lead[level]):
                st.caption(f"{level.title()} benchmark · {lead[level]}")
            details = [
                {"Metric": label(key), "Value": format_metric(key, lead[key]),
                 "Peer percentile": f"{lead[f'{key}_pct']:.0f}/100"
                 if pd.notna(lead[f"{key}_pct"]) else "Unavailable"}
                for key in ("ebit_ev", "fcf_yield", "gpa", "sta")
            ]
            st.dataframe(pd.DataFrame(details), hide_index=True, width="stretch")
            watch = [description for key, description in SIGNALS.items() if lead[key] == 0]
            if watch:
                st.markdown("**Signals to review**")
                st.write("\n".join(f"- {description}" for description in watch))
    if not candidates.empty:
        chart_view = st.radio("Candidate chart", ["Ranked bars", "Ratio scatter"], horizontal=True,
                              label_visibility="collapsed")
        if chart_view == "Ranked bars":
            st.subheader("Top-ranked candidates")
            st.caption("Up to 10 matches ranked by weighted score. F denotes the Piotroski F-score.")
            top = candidates.head(10)
            figures = [
                [row["name"], row.sector, format_metric("ebit_ev", row.ebit_ev),
                 format_metric("gpa", row.gpa)]
                for _, row in top.iterrows()
            ]
            fig = go.Figure(go.Bar(
                x=top.weighted_score, y=top.ticker, orientation="h",
                marker_color=["#E58EAB"] + ["#94617C"] * (len(top) - 1),
                text=[f"{row.weighted_score:.1f}  ·  F {row.f_score:.0f}/9"
                      for row in top.itertuples()],
                textposition="outside", cliponaxis=False,
                textfont=dict(color="#FFFAFC", size=15),
                customdata=figures,
                hovertemplate=(
                    "<b>%{y} · %{customdata[0]}</b><br>%{customdata[1]}"
                    "<br>Weighted score: %{x:.1f}/100<br>EBIT / EV: %{customdata[2]}"
                    "<br>Gross profit / assets: %{customdata[3]}<extra></extra>"
                ),
            ))
            layout(fig, height=max(240, 105 + len(top) * 35))
            fig.update_layout(margin=dict(l=22, r=115, t=15, b=42))
            fig.update_xaxes(title="Weighted score", range=[0, 100], dtick=20)
            fig.update_yaxes(autorange="reversed", type="category", showgrid=False, automargin=True)
            st.plotly_chart(fig, theme=None, width="stretch")
        else:
            left, right = st.columns(2)
            with left:
                x = st.selectbox("Horizontal metric", metric_options(), format_func=label)
            with right:
                y = st.selectbox("Vertical metric", metric_options(), index=4, format_func=label)
            view = candidates.dropna(subset=list({x, y}))
            if not view.empty:
                st.subheader("Candidate map")
                st.caption(
                    f"{len(view)} of {len(candidates)} candidates plotted. Dashed lines mark the plotted "
                    "medians. Diamonds mark the three highest-ranked companies shown. Hover for details."
                )
                top = view.head(3)
                fig = go.Figure()
                for points, highlighted in ((view.iloc[3:], False), (top, True)):
                    if points.empty:
                        continue
                    details = [
                        [row.ticker, row["name"], row.sector, f"{row.f_score:.0f}/9",
                         f"{row.weighted_score:.1f}/100", format_metric(x, row[x]),
                         format_metric(y, row[y])]
                        for _, row in points.iterrows()
                    ]
                    fig.add_scatter(
                        x=points[x], y=points[y], mode="markers+text" if highlighted else "markers",
                        text=points.ticker if highlighted else None, textposition="top center",
                        textfont=dict(color="#FFFAFC", size=13),
                        marker=dict(
                            size=12 if highlighted else 7,
                            symbol="diamond" if highlighted else "circle",
                            color="#F49AB8" if highlighted else "#C3ABC8",
                            opacity=1 if highlighted else 0.62,
                            line=dict(width=1, color="#FFFAFC" if highlighted else "#251923"),
                        ),
                        customdata=details,
                        hovertemplate=(
                            "<b>%{customdata[0]}</b> · %{customdata[1]}<br>%{customdata[2]}"
                            f"<br>{label(x)}: %{{customdata[5]}}<br>{label(y)}: %{{customdata[6]}}"
                            "<br>F-score: %{customdata[3]}<br>Weighted score: %{customdata[4]}<extra></extra>"
                        ),
                        showlegend=False,
                    )
                for add_line, metric, coordinate in ((fig.add_vline, x, "x"), (fig.add_hline, y, "y")):
                    add_line(**{coordinate: view[metric].median()}, line_dash="dash",
                             line_width=1.4, line_color="#BB8197", layer="below")
                layout(fig, height=460)
                for update_axis, metric in ((fig.update_xaxes, x), (fig.update_yaxes, y)):
                    update_axis(title=label(metric), tickformat=".0%" if METRICS[metric][2] else ".2~f",
                                nticks=7, zeroline=False, automargin=True, gridcolor="#463241")
                st.plotly_chart(fig, theme=None, width="stretch")
    columns = ["ticker", "name", "sector", "industry", "f_score", "weighted_score",
               "ebit_ev", "fcf_yield", "gpa", "sta", "ebit_ev_pct"]
    display = candidates[columns].copy()
    for key in ("ebit_ev", "fcf_yield", "gpa", "sta"):
        display[key] = display[key].map(lambda value: format_metric(key, value))
    st.dataframe(display.rename(columns={"f_score": "F-score", "weighted_score": "Weighted score",
        "ebit_ev_pct": "EBIT / EV peer percentile", **{key: label(key) for key in METRICS}}),
        hide_index=True, width="stretch")
    st.download_button("Download candidates CSV", candidates.to_csv(index=False),
                       file_name="nyse_candidates.csv", mime="text/csv")

with compare:
    st.subheader("Company vs. peers")
    st.caption("Compare valuation and operating quality against sector or industry benchmarks.")
    symbols = sorted(benchmarked.ticker)
    defaults = candidates.ticker.head(2).tolist() or symbols[:2]
    selected = st.multiselect("Compare up to four companies", symbols, default=defaults, max_selections=4)
    if selected:
        cohort = benchmarked.set_index("ticker").loc[selected]
        for column, (symbol, row) in zip(st.columns(len(cohort)), cohort.iterrows()):
            value = f"{row.f_score:.0f}/9" if pd.notna(row.f_score) else "Incomplete"
            column.metric(f"{symbol} F-score", value)
        keys = st.multiselect("Peer metrics", metric_options(), default=["ebit_ev", "fcf_yield", "gpa", "sta"],
                              format_func=label)
        if keys:
            fig = go.Figure()
            details = []
            for number, (symbol, row) in enumerate(cohort.iterrows()):
                fig.add_bar(name=symbol, x=[label(key) for key in keys],
                            y=[row[f"{key}_pct"] for key in keys], marker_color=COLORS[number])
                for key in keys:
                    details.append({"Ticker": symbol, "Benchmark": row[level], "Metric": label(key),
                                    "Company": format_metric(key, row[key]),
                                    "Peer median": format_metric(key, row[f"{key}_median"]),
                                    "Observations": row[f"{key}_n"],
                                    "Percentile": row[f"{key}_pct"]})
            fig.update_layout(barmode="group", yaxis=dict(range=[0, 105], title="Peer percentile"))
            fig.add_hline(y=50, line_dash="dot")
            st.plotly_chart(layout(fig), theme=None, width="stretch")
            st.dataframe(pd.DataFrame(details), hide_index=True, width="stretch")
            st.caption("Higher percentiles indicate stronger readings in the modeled direction. Each company uses its own peer group.")
        trend = history[history.ticker.isin(selected)].sort_values("fiscal_date")
        trend_key = st.selectbox("Fiscal-year trend", ["f_score", "gpa", "roa", "gross_margin", "sta", "asset_turnover"],
                                 format_func=lambda key: "F-score" if key == "f_score" else label(key))
        fig = px.line(trend, x="fiscal_date", y=trend_key, color="ticker", markers=True,
                      color_discrete_sequence=COLORS, labels={"fiscal_date": "Fiscal year end",
                      trend_key: "F-score" if trend_key == "f_score" else label(trend_key)})
        if trend_key == "f_score":
            fig.update_yaxes(range=[0, 9.5], dtick=1)
        elif METRICS[trend_key][2]:
            fig.update_yaxes(tickformat=".0%")
        st.plotly_chart(layout(fig, 330), theme=None, width="stretch")

with audit:
    st.subheader("Piotroski signal audit")
    choices = sorted(latest.ticker)
    stock = st.selectbox("Audit a ticker", choices,
        index=choices.index(candidates.iloc[0].ticker) if not candidates.empty else 0)
    records = history[history.ticker.eq(stock)].sort_values("fiscal_date", ascending=False)
    row = records.iloc[0]
    date = row.fiscal_date.date()
    st.write(f"**{row['name']}** · {row.sector} · {row.industry} · fiscal year ended {date}")
    score = f"{row.f_score:.0f}/9" if pd.notna(row.f_score) else "Incomplete"
    passed = [description for key, description in SIGNALS.items() if row[key] == 1]
    failed = [description for key, description in SIGNALS.items() if row[key] == 0]
    st.metric("F-score", score, f"{int(row.signals_observed)} of 9 signals available", delta_color="off")
    signal_table = {"Signal": list(SIGNALS.values())}
    for _, record in records.iterrows():
        signal_table[str(record.fiscal_date.date())] = [
            "Unavailable" if pd.isna(record[key]) else "Pass" if record[key] == 1 else "Fail"
            for key in SIGNALS]
    st.dataframe(pd.DataFrame(signal_table), hide_index=True, width="stretch")
    if passed:
        st.write("**Strengths.** " + ". ".join(passed) + ".")
    if failed:
        st.write("**Weak spots.** " + ". ".join(failed) + ".")
    st.caption("*The share-count proxy uses fiscal year-end ordinary shares where available and weighted-average shares "
               "otherwise. Repurchases, dilution and corporate actions can affect this signal.")
    st.dataframe(records[["fiscal_date", "financial_currency", "revenue", "gross_profit",
                          "net_income", "cfo", "capex", "assets", "long_debt",
                          "current_assets", "current_liabilities", "shares"]],
                 hide_index=True, width="stretch")

with test:
    st.subheader("Historical F-score strategy")
    st.caption("Equal-weight portfolios rebalanced every 12 months. Benchmark: SPY.")
    st.warning("The test uses today’s NYSE universe and Yahoo’s latest versions of historical statements. "
               "Survivorship and restatement bias can affect the results. The reporting lag approximates availability. The snapshot only supports a short test window.")
    prices_path = DATA / "backtest_prices.csv"
    if prices_path.exists():
        prices = pd.read_csv(prices_path, index_col=0, parse_dates=True).sort_index()
        scored_symbols = set(history.loc[history.f_score.notna(), "ticker"])
        covered = len(scored_symbols.intersection(prices.columns))
        st.caption(f"Price coverage: {covered} of {len(scored_symbols)} tickers with historical scores.")
        if covered < len(scored_symbols):
            st.warning("Price coverage is incomplete. Rankings and returns reflect the available subset.")
        if "SPY" in prices and prices.SPY.count() >= 2:
            c1, c2, c3, c4 = st.columns(4)
            minimum = c1.slider("Backtest minimum F-score", 0, 9, 7)
            count = c2.slider("Maximum holdings", 5, 50, 20)
            lag = c3.slider("Reporting lag (days)", 90, 240, 180, step=15)
            cost = c4.slider("Cost per buy or sell (bps)", 0, 100, 10, step=5)
            months = prices.SPY.dropna().index
            sample = history
            if exclude_special:
                sample = history[~history.sector.isin(["Financial Services", "Real Estate"])]
            options = list(months)
            reports = sample.sort_values("fiscal_date")
            first = len(options) - 2
            for index, date in enumerate(options[:-1]):
                available = reports[reports.fiscal_date.le(date - pd.Timedelta(days=lag))]
                available = available.drop_duplicates("ticker", keep="last")
                eligible = available.f_score.ge(minimum) & available.ticker.isin(prices.loc[date].dropna().index)
                if eligible.sum() >= min(count, 5):
                    first = index
                    break
            bounds = st.select_slider("Backtest period", options,
                value=(options[first], options[-1]),
                format_func=lambda date: date.strftime("%b %Y"))
            try:
                curve, trades, stopped = simulate(sample, prices, *bounds, "SPY", count, minimum, lag, cost)
                if stopped:
                    st.warning(stopped)
                if trades.empty or not trades.Held.any():
                    st.info("No stocks qualified on the rebalance dates. Try a longer range or lower F-score threshold.")
                st.caption(f"Evaluated {curve.index[0]:%b %Y} to {curve.index[-1]:%b %Y} · {len(curve) - 1} months")
                c1, c2, c3 = st.columns(3)
                c1.metric("Strategy total return", f"{curve.Strategy.iloc[-1] - 1:.1%}")
                c2.metric("SPY total return", f"{curve.SPY.iloc[-1] - 1:.1%}")
                c3.metric("Worst month-end drawdown", f"{curve.Drawdown.min():.1%}")
                chart = px.line(curve[["Strategy", "SPY"]] * 100, color_discrete_sequence=COLORS,
                                labels={"value": "Value of $100", "variable": "Portfolio"})
                st.plotly_chart(layout(chart), theme=None, width="stretch")
                st.dataframe(trades, hide_index=True, width="stretch")
                st.download_button("Download backtest returns", curve.to_csv(),
                                   file_name="nyse_backtest.csv", mime="text/csv")
            except ValueError as error:
                st.info(str(error))
        else:
            st.info("The price file needs at least two SPY observations.")
    else:
        st.info("Add data/backtest_prices.csv to enable the backtest. Generate it in Colab with backtest_prices.py.")
    st.caption("Ranks by F-score, then gross profit / assets. Uses month-end dividend- and split-adjusted "
               "prices. Cash earns 0%. Stocks need a recent annual report and an entry price. Costs are charged on stock traded. The backtest "
               "uses its own controls and the sidebar setting for Financial Services and Real Estate. "
               "Current valuation ratios and the live screener's composite weights are excluded.")

with methods:
    st.metric("Statements collected", f"{len(latest):,} / {universe_count:,}")
    st.markdown("""
**Universe.** Up to 500 NYSE-listed companies at collection. The target is 350 large caps (USD 10B or more) and 150 mid-caps (USD 2B to under USD 10B). Each group is ordered by market cap.
NYSE-listed international firms may appear. The screen excludes the pitch company ASTL.

**Piotroski F-score.** Nine binary profitability, leverage/liquidity and efficiency signals.
The cash-flow and ROA signals use beginning assets. The leverage signal uses average assets.
A change in reported share count is a proxy for issuance, with a 0.5% tolerance. The collector prefers fiscal year-end ordinary shares.
A complete score requires all nine signals and typically three balance-sheet years.

**Valuation and cash discipline.** Annual EBIT / Yahoo enterprise value, annual free cash flow
(operating cash flow less absolute capex) / market cap, net income / market cap,
book equity / market cap, and cash-flow-based scaled total accruals
((net income − operating cash flow) / average assets). Yahoo market values are from collection
and use the latest annual numerators. Cross-currency valuation inputs are left blank.

**Operating quality.** Gross profit / ending total assets, net income / beginning total assets,
gross profit / revenue, and revenue / beginning total assets. Lower accruals score better.
Current ratio, leverage, debt/equity, P/E and P/B are available for additional screening.

**Ranking.** F-score is scaled to 100. Other components average peer percentiles.
Value and operating quality each need at least two underlying percentiles. Every positively
weighted component must be present. Benchmark groups are built before candidate filters,
using companies eligible under the financials and real estate setting. The peer observation
minimum applies separately to each ratio. Peer medians include the selected company when its ratio is available. Candidate labels are research signals for a
single snapshot. Historical charts show reported fiscal-year fundamentals.

**References.** Gray & Carlisle, *Quantitative Value* (2012).
Piotroski, *Value Investing: The Use of Historical Financial Statement Information
to Separate Winners from Losers* (2000). Data source: Yahoo Finance via yfinance.
""")
    if coverage is not None:
        st.dataframe(coverage, hide_index=True, width="stretch")
    st.dataframe(latest.groupby("sector", dropna=False).agg(
        Companies=("ticker", "size"), Complete_F_scores=("f_score", "count"),
        EBIT_EV_available=("ebit_ev", "count")).reset_index(), hide_index=True, width="stretch")
