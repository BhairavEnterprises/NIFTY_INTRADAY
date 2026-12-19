"""
NIFTY INTRADAY AI — v3.0 (final integrated)
9-check confluence: 8 technical + 1 option-chain.
Research only. No orders.
"""
from __future__ import annotations
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import yfinance as yf

from indicators import (calculate_indicators, calculate_renko,
                        classic_pivots, renko_summary)
from option_chain import (load_option_chain, prepare_option_chain,
                          option_chain_summary, option_chain_check)


# ============================================================
# CONFIG
# ============================================================
st.set_page_config(
    page_title="NIFTY INTRADAY AI",
    page_icon="📈",
    layout="centered",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
.stApp {
    background-color: #0b1220;
    color: #ffffff;
}

/* Compact dashboard width */
.block-container {
    max-width: 1150px;
    padding-top: 1rem;
    padding-bottom: 1rem;
    padding-left: 1.2rem;
    padding-right: 1.2rem;
}

/* Compact metrics */
[data-testid="stMetric"] {
    background: #172338;
    padding: 9px 12px;
    border-radius: 8px;
}

[data-testid="stMetricValue"] {
    font-size: 1.35rem;
}

[data-testid="stMetricLabel"] {
    font-size: 0.78rem;
}

/* Compact headings */
h1 {font-size: 1.65rem !important;}
h2 {font-size: 1.25rem !important;}
h3 {font-size: 1.05rem !important;}

/* Compact vertical spacing */
[data-testid="stVerticalBlock"] {
    gap: 0.55rem;
}

/* Signal badges */
.signal-badge {
    display: inline-block;
    padding: 9px 20px;
    border-radius: 9px;
    font-size: 21px;
    font-weight: 700;
    letter-spacing: 1px;
}

.badge-ce {
    background: #0f5132;
    color: #75e2a3;
    border: 2px solid #198754;
}

.badge-pe {
    background: #58151c;
    color: #ff9aa3;
    border: 2px solid #dc3545;
}

.badge-wait {
    background: #3b3413;
    color: #ffd75e;
    border: 2px solid #c4a000;
}
</style>
""", unsafe_allow_html=True)

TICKER = "^NSEI"
MIN_ADX = 18
MIN_CONFLUENCE = 7
CACHE_TTL = 60
FETCH_RETRIES = 3
IST = ZoneInfo("Asia/Kolkata")
MARKET_OPEN, MARKET_CLOSE = (9, 15), (15, 30)
RENKO_BOX = 45
RENKO_STRICT = False


# ============================================================
# DATA
# ============================================================
def _fetch(interval, period, retries=FETCH_RETRIES):
    for attempt in range(retries):
        try:
            df = yf.Ticker(TICKER).history(period=period, interval=interval, auto_adjust=False)
            if not df.empty:
                return df
        except Exception:
            pass
        time.sleep(0.8 * (attempt + 1))
    return pd.DataFrame()


@st.cache_data(ttl=CACHE_TTL, show_spinner=False)
def load_market_data():
    raw_5m = _fetch("5m", "5d")
    raw_15m = _fetch("15m", "5d")
    raw_1d = _fetch("1d", "10d")
    five = calculate_indicators(raw_5m).dropna(subset=["EMA50", "RSI", "ADX", "SUPERTREND"])
    fifteen = calculate_indicators(raw_15m).dropna(subset=["EMA50"])
    return five, fifteen, raw_1d, datetime.now(IST)


def get_pivots(daily):
    if daily is None or len(daily) < 2:
        return None
    p = daily.iloc[-2]
    return classic_pivots(p["High"], p["Low"], p["Close"])


# ============================================================
# SIGNAL ENGINE
# ============================================================
def evaluate_signal(five, fifteen, renko, oc_summary=None):
    last, trend = five.iloc[-1], fifteen.iloc[-1]
    renko_dir = int(renko["Direction"].iloc[-1]) if not renko.empty else 0

    ce = {
        "5m Close > EMA20":     last["Close"] > last["EMA20"],
        "5m EMA20 > EMA50":     last["EMA20"] > last["EMA50"],
        "Supertrend bullish":   last["ST_DIRECTION"] == 1,
        "15m EMA20 > EMA50":    trend["EMA20"] > trend["EMA50"],
        "RSI 50–75":            50 < last["RSI"] < 75,
        "MACD bullish":         last["MACD"] > last["MACD_SIGNAL"],
        f"ADX ≥ {MIN_ADX}":     last["ADX"] >= MIN_ADX,
        "Renko bullish":        renko_dir == 1,
    }
    pe = {
        "5m Close < EMA20":     last["Close"] < last["EMA20"],
        "5m EMA20 < EMA50":     last["EMA20"] < last["EMA50"],
        "Supertrend bearish":   last["ST_DIRECTION"] == -1,
        "15m EMA20 < EMA50":    trend["EMA20"] < trend["EMA50"],
        "RSI 25–50":            25 < last["RSI"] < 50,
        "MACD bearish":         last["MACD"] < last["MACD_SIGNAL"],
        f"ADX ≥ {MIN_ADX}":     last["ADX"] >= MIN_ADX,
        "Renko bearish":        renko_dir == -1,
    }

    total = 8
    if oc_summary:
        ce_ok, ce_r = option_chain_check(oc_summary, "BUY CE")
        pe_ok, pe_r = option_chain_check(oc_summary, "BUY PE")
        if ce_ok is not None:
            ce[f"OC: {ce_r}"] = bool(ce_ok)
            pe[f"OC: {pe_r}"] = bool(pe_ok)
            total = 9

    ce_s = int(sum(ce.values()))
    pe_s = int(sum(pe.values()))

    if ce_s >= MIN_CONFLUENCE and ce_s > pe_s:      signal = "BUY CE"
    elif pe_s >= MIN_CONFLUENCE and pe_s > ce_s:    signal = "BUY PE"
    else:                                           signal = "WAIT"

    return signal, ce_s, pe_s, ce, pe, renko_dir, total


# ============================================================
# MARKET STATE
# ============================================================
def market_state(now):
    if now.weekday() >= 5:
        return False, "Weekend"
    t = (now.hour, now.minute)
    if t < MARKET_OPEN:    return False, "Pre-market"
    if t >= MARKET_CLOSE:  return False, "Post-market"
    return True, "Market open"


# ============================================================
# CHARTS
# ============================================================
def badge(signal):
    cls = {"BUY CE": "badge-ce", "BUY PE": "badge-pe"}.get(signal, "badge-wait")
    return f'<div class="signal-badge {cls}">{signal}</div>'


def build_price_chart(five, pivots):
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True,
                        row_heights=[0.55, 0.15, 0.15, 0.15],
                        vertical_spacing=0.03,
                        subplot_titles=("", "Volume", "RSI (14)", "ADX (14)"))

    fig.add_trace(go.Candlestick(x=five.index, open=five["Open"], high=five["High"],
        low=five["Low"], close=five["Close"], name="NIFTY"), row=1, col=1)
    fig.add_trace(go.Scatter(x=five.index, y=five["EMA20"], name="EMA 20",
        line=dict(width=1, color="#f5a623")), row=1, col=1)
    fig.add_trace(go.Scatter(x=five.index, y=five["EMA50"], name="EMA 50",
        line=dict(width=1, color="#7ed321")), row=1, col=1)
    fig.add_trace(go.Scatter(x=five.index, y=five["SUPERTREND"], name="Supertrend",
        line=dict(width=1, dash="dot", color="#bd10e0")), row=1, col=1)

    if pivots:
        fig.add_hline(y=pivots["Pivot"], line_dash="dash", line_color="#9aa0b4",
                      annotation_text="Pivot", annotation_position="right", row=1, col=1)

    colors = np.where(five["Close"] >= five["Open"], "#26a69a", "#ef5350")
    fig.add_trace(go.Bar(x=five.index, y=five["Volume"], marker_color=colors,
        showlegend=False), row=2, col=1)

    fig.add_trace(go.Scatter(x=five.index, y=five["RSI"], name="RSI",
        line=dict(width=1.5, color="#4fa3ff")), row=3, col=1)
    fig.add_hline(y=70, line_dash="dot", line_color="#ef5350", row=3, col=1)
    fig.add_hline(y=30, line_dash="dot", line_color="#26a69a", row=3, col=1)

    fig.add_trace(go.Scatter(x=five.index, y=five["ADX"], name="ADX",
        line=dict(width=1.5, color="#ffb74d")), row=4, col=1)
    fig.add_hline(y=MIN_ADX, line_dash="dot", line_color="#9aa0b4", row=4, col=1)

    fig.update_layout(template="plotly_dark", height=820,
        xaxis_rangeslider_visible=False,
        margin=dict(l=10, r=10, t=40, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        hovermode="x unified")
    fig.update_yaxes(title_text="Price", row=1, col=1)
    return fig


def build_renko_chart(renko, tail=60):
    r = renko.tail(tail).reset_index(drop=True)
    fig = go.Figure(go.Candlestick(
        x=r.index, open=r["Open"],
        high=r[["Open", "Close"]].max(axis=1),
        low=r[["Open", "Close"]].min(axis=1),
        close=r["Close"],
        increasing_line_color="#26a69a",
        decreasing_line_color="#ef5350", showlegend=False))
    fig.update_layout(template="plotly_dark", height=420,
        xaxis_title=f"Brick sequence (last {len(r)})", yaxis_title="Price",
        xaxis_rangeslider_visible=False,
        margin=dict(l=10, r=10, t=10, b=10))
    return fig


# ============================================================
# MAIN
# ============================================================
st.title("📈 NIFTY INTRADAY AI")
st.caption("v3.0 · 8 technical + 1 option-chain confluence · IST-aware")
st.warning("Research only. Signals not guaranteed. No auto-orders.")

st.session_state.setdefault("signal_log", [])

# Sidebar — option chain upload
with st.sidebar:
    st.header("📊 Option Chain (optional)")
    oc_file = st.file_uploader("Upload NSE option-chain CSV", type=["csv"],
        help="nseindia.com → Option Chain → Download CSV")
    if st.button("🔄 Clear cache"):
        load_market_data.clear()
        st.rerun()

# Load data
try:
    with st.spinner("Fetching NIFTY data..."):
        five, fifteen, daily, fetched_at = load_market_data()
except Exception as e:
    st.error(f"Data fetch failed: {e}")
    st.stop()

if five.empty or fifteen.empty:
    st.error("Insufficient candle data after warm-up. Try refresh.")
    st.stop()

# Process OC (needs spot)
oc_summary, oc_chain = None, None
if oc_file is not None:
    try:
        raw_oc = load_option_chain(oc_file)
        spot = float(five["Close"].iloc[-1])
        oc_chain = prepare_option_chain(raw_oc, spot_price=spot, strike_step="auto")
        if not oc_chain.empty:
            oc_summary = option_chain_summary(oc_chain, spot=spot)
            st.sidebar.success(f"Loaded {len(oc_chain)} strikes")
        else:
            st.sidebar.warning("No strikes in ATM ± 10 range.")
    except Exception as e:
        st.sidebar.error(f"OC error: {e}")

# Freshness
now_ist = datetime.now(IST)
is_open, mstate = market_state(now_ist)
last_ts = five.index[-1]
last_ts = last_ts.tz_convert(IST) if last_ts.tz else last_ts
age_min = (now_ist - last_ts).total_seconds() / 60

cf, cs = st.columns(2)
cf.caption(f"🕒 Fetched {fetched_at.strftime('%H:%M:%S IST')} · "
           f"Candle {last_ts.strftime('%d %b %H:%M')} ({age_min:.0f}m)")
cs.caption(f"📊 {mstate}")
if age_min > 30 and is_open:
    st.warning("⚠️ Data looks stale (>30 min).")

# Renko + Signal
renko = calculate_renko(five, box_size=RENKO_BOX, strict=RENKO_STRICT)
signal, ce_s, pe_s, ce_checks, pe_checks, renko_dir, total = evaluate_signal(
    five, fifteen, renko, oc_summary)

last = five.iloc[-1]
price = float(last["Close"])
prev_c = float(five["Close"].iloc[-2]) if len(five) > 1 else price

# Metrics
c1, c2, c3, c4 = st.columns(4)
c1.metric("NIFTY Spot", f"{price:,.2f}", f"{price - prev_c:+.2f}")
c2.metric("RSI (5m)", f"{last['RSI']:.2f}")
c3.metric("ADX (5m)", f"{last['ADX']:.2f}")
c4.metric("ATR (5m)", f"{last['ATR']:.2f}")

# Badge + progress
st.markdown(badge(signal), unsafe_allow_html=True)
active = ce_s if signal == "BUY CE" else pe_s if signal == "BUY PE" else max(ce_s, pe_s)
st.progress(active / total, text=f"Confluence {active}/{total}  "
            f"(CE {ce_s}/{total} · PE {pe_s}/{total} · need ≥ {MIN_CONFLUENCE})")

# History
log = st.session_state["signal_log"]
entry = (now_ist.strftime("%H:%M"), signal, ce_s, pe_s, renko_dir, total)
if not log or log[-1][1] != signal:
    log.append(entry)

# Confirmation grid
st.subheader("Signal Confirmation")
l, r = st.columns(2)
with l:
    st.markdown("**BUY CE conditions**")
    for name, ok in ce_checks.items():
        st.write(f"{'✅' if ok else '❌'} {name}")
with r:
    st.markdown("**BUY PE conditions**")
    for name, ok in pe_checks.items():
        st.write(f"{'✅' if ok else '❌'} {name}")

# Price chart
st.subheader("NIFTY 5-Minute Multi-Panel Chart")
pivots = get_pivots(daily)
st.plotly_chart(build_price_chart(five, pivots), use_container_width=True)

# Renko section
st.subheader("Renko Confirmation")
if renko.empty:
    st.info("No Renko bricks yet — price range < box size.")
else:
    rs = renko_summary(renko)
    arrow = "🟢 Bullish" if rs["direction"] == 1 else "🔴 Bearish"
    rc1, rc2, rc3, rc4 = st.columns(4)
    rc1.metric("Direction", arrow, f"run {rs['run']}")
    rc2.metric("Last Brick", f"{rs['last_close']:,.2f}")
    rc3.metric("Box Size", f"{rs['box_size']:.1f}")
    rc4.metric("Opp. Level",
               f"{rs['opposite_level']:,.2f}" if not np.isnan(rs["opposite_level"]) else "—")
    st.plotly_chart(build_renko_chart(renko), use_container_width=True)

# Option chain panel
if oc_summary and not oc_chain.empty:
    st.subheader("Option Chain Analysis")
    s = oc_summary
    icon = {"bullish": "🟢", "bearish": "🔴", "neutral": "⚪"}.get(s["Sentiment"], "⚪")

    oc1, oc2, oc3, oc4, oc5 = st.columns(5)
    oc1.metric("PCR (Total)", f"{s['PCR']:.2f}" if not np.isnan(s["PCR"]) else "—")
    oc2.metric("PCR (ATM)", f"{s['PCR (ATM)']:.2f}" if not np.isnan(s["PCR (ATM)"]) else "—")
    oc3.metric("Max Pain", f"{s['Max Pain']:,.0f}" if not np.isnan(s["Max Pain"]) else "—")
    oc4.metric("Support", f"{s['Support (OI)']:,.0f}" if not np.isnan(s["Support (OI)"]) else "—")
    oc5.metric("Resistance", f"{s['Resistance (OI)']:,.0f}" if not np.isnan(s["Resistance (OI)"]) else "—")

    st.markdown(f"**Sentiment:** {icon} {s['Sentiment'].title()}")

    cols = ["STRIKE", "CE_OI", "CE_CHG_OI", "PE_OI", "PE_CHG_OI", "CE_LTP", "PE_LTP"]
    st.dataframe(oc_chain[cols].round(2), use_container_width=True, hide_index=True)
else:
    st.info("📊 Upload option-chain CSV in sidebar to add the 9th check.")

# Pivots
st.subheader("Classic Pivot Levels")
if pivots:
    cols = st.columns(5)
    for col, (k, v) in zip(cols, pivots.items()):
        col.metric(k, f"{v:,.2f}")
else:
    st.info("Pivot data not available.")

# Indicator table
st.subheader("Latest Indicator Values")
ind_df = pd.DataFrame({
    "Indicator": ["Close", "EMA20", "EMA50", "RSI", "ADX",
                  "MACD", "MACD Signal", "ATR", "Supertrend"],
    "Value": [last["Close"], last["EMA20"], last["EMA50"], last["RSI"],
              last["ADX"], last["MACD"], last["MACD_SIGNAL"],
              last["ATR"], last["SUPERTREND"]],
})
st.dataframe(ind_df.round(2), use_container_width=True, hide_index=True)

# History
if log:
    st.subheader("Signal History (session)")
    hist = pd.DataFrame(log, columns=["Time", "Signal", "CE", "PE", "Renko", "Total"])
    hist["Renko"] = hist["Renko"].map({1: "🟢", -1: "🔴", 0: "⚪"})
    hist["Score"] = hist["CE"].astype(str) + "/" + hist["Total"].astype(str) + " (CE)"
    hist = hist.drop(columns=["CE", "PE", "Total"])
    st.dataframe(hist, use_container_width=True, hide_index=True)

st.caption("Confluence ≠ AI probability. Renko is close-based approximation.")
st.divider()
st.caption("NIFTY INTRADAY AI · v3.0 · Signal-only")
