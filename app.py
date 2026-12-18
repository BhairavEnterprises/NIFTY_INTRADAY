"""
NIFTY INTRADAY AI — v1.1 (production)
Research dashboard. Signal-only. No order placement.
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

# ============================================================
# CONFIG
# ============================================================
st.set_page_config(page_title="NIFTY INTRADAY AI", page_icon="📈", layout="wide")

st.markdown("""
<style>
.stApp {background-color:#0b1220;color:#ffffff;}
[data-testid="stMetric"] {background:#172338;padding:14px;border-radius:10px;}
.signal-badge {
    display:inline-block; padding:14px 28px; border-radius:12px;
    font-size:26px; font-weight:700; letter-spacing:1px;
}
.badge-ce  {background:#0f5132; color:#75e2a3; border:2px solid #198754;}
.badge-pe  {background:#58151c; color:#ff9aa3; border:2px solid #dc3545;}
.badge-wait{background:#3b3413; color:#ffd75e; border:2px solid #c4a000;}
</style>
""", unsafe_allow_html=True)

# ============================================================
# CONSTANTS
# ============================================================
TICKER          = "^NSEI"
RSI_PERIOD      = 14
ATR_PERIOD      = 10
ADX_PERIOD      = 14
ST_MULT         = 3
MIN_ADX         = 18
MIN_CONFLUENCE  = 6
CACHE_TTL       = 60
FETCH_RETRIES   = 3
IST             = ZoneInfo("Asia/Kolkata")
MARKET_OPEN     = (9, 15)
MARKET_CLOSE    = (15, 30)

# ============================================================
# DATA LAYER
# ============================================================
def _fetch_history(interval: str, period: str, retries: int = FETCH_RETRIES) -> pd.DataFrame:
    """Fetch history with retries. Returns empty DataFrame on total failure."""
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            df = yf.Ticker(TICKER).history(period=period, interval=interval, auto_adjust=False)
            if not df.empty:
                return df
        except Exception as e:
            last_err = e
        time.sleep(0.8 * (attempt + 1))
    return pd.DataFrame()


@st.cache_data(ttl=CACHE_TTL, show_spinner=False)
def load_market_data():
    raw_5m  = _fetch_history("5m",  "5d")
    raw_15m = _fetch_history("15m", "5d")
    raw_1d  = _fetch_history("1d",  "10d")

    five    = add_indicators(raw_5m).dropna(subset=["EMA50", "RSI", "ADX", "SUPERTREND"])
    fifteen = add_indicators(raw_15m).dropna(subset=["EMA50"])

    return five, fifteen, raw_1d, datetime.now(IST)


# ============================================================
# INDICATORS
# ============================================================
def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df.copy()

    df = df.copy()
    close, high, low = df["Close"], df["High"], df["Low"]

    # EMAs
    df["EMA20"] = close.ewm(span=20, adjust=False).mean()
    df["EMA50"] = close.ewm(span=50, adjust=False).mean()

    # RSI (Wilder)
    delta     = close.diff()
    gain      = delta.clip(lower=0)
    loss      = -delta.clip(upper=0)
    avg_gain  = gain.ewm(alpha=1 / RSI_PERIOD, adjust=False).mean()
    avg_loss  = loss.ewm(alpha=1 / RSI_PERIOD, adjust=False).mean()
    rs        = avg_gain / avg_loss.replace(0, np.nan)
    df["RSI"] = 100 - (100 / (1 + rs))

    # MACD
    ema12             = close.ewm(span=12, adjust=False).mean()
    ema26             = close.ewm(span=26, adjust=False).mean()
    df["MACD"]        = ema12 - ema26
    df["MACD_SIGNAL"] = df["MACD"].ewm(span=9, adjust=False).mean()

    # ATR (Wilder)
    prev = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev).abs(),
        (low  - prev).abs(),
    ], axis=1).max(axis=1)
    df["ATR"] = tr.ewm(alpha=1 / ATR_PERIOD, adjust=False).mean()

    # ADX (Wilder)
    up   = high.diff()
    down = -low.diff()
    pdm  = pd.Series(np.where((up > down) & (up > 0), up, 0.0), index=df.index)
    mdm  = pd.Series(np.where((down > up) & (down > 0), down, 0.0), index=df.index)
    atr_safe = df["ATR"].replace(0, np.nan)
    pdi  = 100 * pdm.ewm(alpha=1 / ADX_PERIOD, adjust=False).mean() / atr_safe
    mdi  = 100 * mdm.ewm(alpha=1 / ADX_PERIOD, adjust=False).mean() / atr_safe
    dx   = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    df["ADX"] = dx.ewm(alpha=1 / ADX_PERIOD, adjust=False).mean()

    # Supertrend (numpy for speed)
    mid   = (high + low) / 2
    upper = (mid + ST_MULT * df["ATR"]).to_numpy()
    lower = (mid - ST_MULT * df["ATR"]).to_numpy()
    c     = close.to_numpy()
    n     = len(df)

    fu, fl = upper.copy(), lower.copy()
    for i in range(1, n):
        fu[i] = upper[i] if (upper[i] < fu[i-1] or c[i-1] > fu[i-1]) else fu[i-1]
        fl[i] = lower[i] if (lower[i] > fl[i-1] or c[i-1] < fl[i-1]) else fl[i-1]

    st_val = np.empty(n, dtype=float)
    st_dir = np.empty(n, dtype=int)
    st_dir[0], st_val[0] = 1, fl[0]
    for i in range(1, n):
        if st_dir[i-1] == 1:
            if c[i] < fl[i]:  st_dir[i], st_val[i] = -1, fu[i]
            else:             st_dir[i], st_val[i] =  1, fl[i]
        else:
            if c[i] > fu[i]:  st_dir[i], st_val[i] =  1, fl[i]
            else:             st_dir[i], st_val[i] = -1, fu[i]

    df["SUPERTREND"]   = st_val
    df["ST_DIRECTION"] = st_dir
    return df


# ============================================================
# PIVOTS
# ============================================================
def get_pivots(daily: pd.DataFrame) -> dict[str, float] | None:
    if daily is None or len(daily) < 2:
        return None
    p = daily.iloc[-2]
    h, l, c = float(p["High"]), float(p["Low"]), float(p["Close"])
    pivot = (h + l + c) / 3
    return {
        "Pivot": pivot,
        "R1": 2 * pivot - l, "R2": pivot + (h - l),
        "S1": 2 * pivot - h, "S2": pivot - (h - l),
    }


# ============================================================
# SIGNAL ENGINE
# ============================================================
def evaluate_signal(five: pd.DataFrame, fifteen: pd.DataFrame):
    last, trend = five.iloc[-1], fifteen.iloc[-1]

    ce = {
        "5m Close > EMA20":     last["Close"] > last["EMA20"],
        "5m EMA20 > EMA50":     last["EMA20"] > last["EMA50"],
        "Supertrend bullish":   last["ST_DIRECTION"] == 1,
        "15m EMA20 > EMA50":    trend["EMA20"] > trend["EMA50"],
        "RSI 50–75":            50 < last["RSI"] < 75,
        "MACD bullish":         last["MACD"] > last["MACD_SIGNAL"],
        f"ADX ≥ {MIN_ADX}":     last["ADX"] >= MIN_ADX,
    }
    pe = {
        "5m Close < EMA20":     last["Close"] < last["EMA20"],
        "5m EMA20 < EMA50":     last["EMA20"] < last["EMA50"],
        "Supertrend bearish":   last["ST_DIRECTION"] == -1,
        "15m EMA20 < EMA50":    trend["EMA20"] < trend["EMA50"],
        "RSI 25–50":            25 < last["RSI"] < 50,
        "MACD bearish":         last["MACD"] < last["MACD_SIGNAL"],
        f"ADX ≥ {MIN_ADX}":     last["ADX"] >= MIN_ADX,
    }

    ce_s = int(sum(ce.values()))
    pe_s = int(sum(pe.values()))

    if ce_s >= MIN_CONFLUENCE and ce_s > pe_s:    signal = "BUY CE"
    elif pe_s >= MIN_CONFLUENCE and pe_s > ce_s:  signal = "BUY PE"
    else:                                          signal = "WAIT"

    return signal, ce_s, pe_s, ce, pe


# ============================================================
# MARKET STATE
# ============================================================
def market_state(now: datetime) -> tuple[bool, str]:
    if now.weekday() >= 5:
        return False, "Weekend — market closed"
    t = (now.hour, now.minute)
    if t < MARKET_OPEN:  return False, "Pre-market"
    if t >= MARKET_CLOSE: return False, "Post-market"
    return True, "Market open"


# ============================================================
# UI HELPERS
# ============================================================
def badge(signal: str) -> str:
    cls = {"BUY CE": "badge-ce", "BUY PE": "badge-pe"}.get(signal, "badge-wait")
    return f'<div class="signal-badge {cls}">{signal}</div>'


def build_chart(five: pd.DataFrame, pivots: dict | None) -> go.Figure:
    fig = make_subplots(
        rows=4, cols=1, shared_xaxes=True,
        row_heights=[0.55, 0.15, 0.15, 0.15],
        vertical_spacing=0.03,
        subplot_titles=("", "Volume", "RSI (14)", "ADX (14)"),
    )

    # Row 1: candles + EMAs + supertrend
    fig.add_trace(go.Candlestick(
        x=five.index, open=five["Open"], high=five["High"],
        low=five["Low"], close=five["Close"], name="NIFTY",
    ), row=1, col=1)

    fig.add_trace(go.Scatter(x=five.index, y=five["EMA20"],
        name="EMA 20", line=dict(width=1, color="#f5a623")), row=1, col=1)
    fig.add_trace(go.Scatter(x=five.index, y=five["EMA50"],
        name="EMA 50", line=dict(width=1, color="#7ed321")), row=1, col=1)
    fig.add_trace(go.Scatter(x=five.index, y=five["SUPERTREND"],
        name="Supertrend", line=dict(width=1, dash="dot", color="#bd10e0")), row=1, col=1)

    # Pivot overlay
    if pivots:
        for name, val in pivots.items():
            if name == "Pivot":
                fig.add_hline(y=val, line_dash="dash", line_color="#9aa0b4",
                              annotation_text=name, annotation_position="right",
                              row=1, col=1)

    # Row 2: volume
    colors = np.where(five["Close"] >= five["Open"], "#26a69a", "#ef5350")
    fig.add_trace(go.Bar(x=five.index, y=five["Volume"],
        marker_color=colors, name="Vol", showlegend=False), row=2, col=1)

    # Row 3: RSI
    fig.add_trace(go.Scatter(x=five.index, y=five["RSI"],
        name="RSI", line=dict(width=1.5, color="#4fa3ff")), row=3, col=1)
    fig.add_hline(y=70, line_dash="dot", line_color="#ef5350", row=3, col=1)
    fig.add_hline(y=30, line_dash="dot", line_color="#26a69a", row=3, col=1)

    # Row 4: ADX
    fig.add_trace(go.Scatter(x=five.index, y=five["ADX"],
        name="ADX", line=dict(width=1.5, color="#ffb74d")), row=4, col=1)
    fig.add_hline(y=MIN_ADX, line_dash="dot", line_color="#9aa0b4", row=4, col=1)

    fig.update_layout(
        template="plotly_dark", height=820,
        xaxis_rangeslider_visible=False,
        margin=dict(l=10, r=10, t=40, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        hovermode="x unified",
    )
    fig.update_yaxes(title_text="Price", row=1, col=1)
    return fig


# ============================================================
# MAIN APP
# ============================================================
st.title("📈 NIFTY INTRADAY AI")
st.caption("v1.1 · 5-min analysis · 15-min trend · IST market-aware")
st.warning(
    "Research dashboard only. Signals are not guaranteed. "
    "No auto-orders. Yahoo data may be delayed/incomplete."
)

if "signal_log" not in st.session_state:
    st.session_state["signal_log"] = []

if st.button("🔄 REFRESH MARKET DATA", type="primary"):
    load_market_data.clear()

# --- Load ---
try:
    with st.spinner("Fetching NIFTY data..."):
        five, fifteen, daily, fetched_at = load_market_data()
except Exception as e:
    st.error(f"Data fetch failed: {e}")
    st.stop()

if five.empty or fifteen.empty:
    st.error("Insufficient candle data after indicator warm-up. Try refresh.")
    st.stop()

# --- Freshness + market state ---
now_ist   = datetime.now(IST)
is_open, mstate = market_state(now_ist)
last_candle_ts = five.index[-1].tz_convert(IST) if five.index[-1].tz else five.index[-1]
age_min = (now_ist - last_candle_ts).total_seconds() / 60

col_fresh, col_state = st.columns(2)
col_fresh.caption(f"🕒 Fetched: {fetched_at.strftime('%H:%M:%S IST')} · "
                  f"Last candle: {last_candle_ts.strftime('%d %b %H:%M')} "
                  f"({age_min:.0f} min old)")
col_state.caption(f"📊 {mstate}")

if age_min > 30 and is_open:
    st.warning("⚠️ Data looks stale (>30 min). Refresh or check Yahoo feed.")

# --- Signal ---
signal, ce_s, pe_s, ce_checks, pe_checks = evaluate_signal(five, fifteen)
last = five.iloc[-1]

if st.session_state["signal_log"][-1:] != [signal]:
    st.session_state["signal_log"].append(signal)

# --- Top metrics ---
price   = float(last["Close"])
prev_c  = float(five["Close"].iloc[-2]) if len(five) > 1 else price
delta   = price - prev_c

c1, c2, c3, c4 = st.columns(4)
c1.metric("NIFTY Spot", f"{price:,.2f}", f"{delta:+.2f}")
c2.metric("RSI (5m)",   f"{last['RSI']:.2f}")
c3.metric("ADX (5m)",   f"{last['ADX']:.2f}")
c4.metric("ATR (5m)",   f"{last['ATR']:.2f}")

# --- Signal badge ---
st.markdown(badge(signal), unsafe_allow_html=True)

active = ce_s if signal == "BUY CE" else pe_s if signal == "BUY PE" else max(ce_s, pe_s)
st.progress(active / 7, text=f"Confluence: {active}/7  "
                             f"(CE {ce_s}/7 · PE {pe_s}/7 · need ≥ {MIN_CONFLUENCE})")

# --- Confirmation grid ---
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

# --- Chart ---
st.subheader("NIFTY 5-Minute Multi-Panel Chart")
pivots = get_pivots(daily)
st.plotly_chart(build_chart(five, pivots), use_container_width=True)

# --- Pivots ---
st.subheader("Classic Pivot Levels")
if pivots:
    cols = st.columns(5)
    for col, (k, v) in zip(cols, pivots.items()):
        col.metric(k, f"{v:,.2f}")
else:
    st.info("Pivot data not available.")

# --- Indicator table ---
st.subheader("Latest Indicator Values")
ind_df = pd.DataFrame({
    "Indicator": ["Close", "EMA20", "EMA50", "RSI", "ADX",
                  "MACD", "MACD Signal", "ATR", "Supertrend"],
    "Value":     [last["Close"], last["EMA20"], last["EMA50"], last["RSI"],
                  last["ADX"], last["MACD"], last["MACD_SIGNAL"],
                  last["ATR"], last["SUPERTREND"]],
})
st.dataframe(ind_df.round(2), use_container_width=True, hide_index=True)

# --- Signal history ---
if st.session_state["signal_log"]:
    st.subheader("Signal History (this session)")
    st.write(" → ".join(st.session_state["signal_log"][-10:]))

st.caption(
    "Confluence score ≠ AI probability or expected return. "
    "Renko, option-chain & ML model in later versions."
)
st.divider()
st.caption("NIFTY INTRADAY AI · v1.1 · Signal-only")
