"""NIFTY Intraday AI — indicators + Renko (v2.0)"""
from __future__ import annotations
import numpy as np
import pandas as pd

DEFAULT_BOX_SIZE = 45
RSI_PERIOD, ATR_SHORT, ATR_WILDER, ADX_PERIOD, ST_MULT = 14, 10, 14, 14, 3


# ============================================================
# RENKO
# ============================================================
def calculate_renko(df: pd.DataFrame, box_size: float | str = DEFAULT_BOX_SIZE,
                    strict: bool = False) -> pd.DataFrame:
    if df.empty or "Close" not in df.columns:
        return pd.DataFrame()
    valid = df["Close"].dropna()
    if valid.empty:
        return pd.DataFrame()

    if box_size == "auto":
        atr_col = "ATR" if "ATR" in df.columns else None
        atr_last = float(df[atr_col].dropna().iloc[-1]) if atr_col and not df[atr_col].dropna().empty else 0
        box = max(25.0, round(atr_last * 2.5, 1)) if atr_last > 0 else DEFAULT_BOX_SIZE
    else:
        box = float(box_size)
    if box <= 0:
        return pd.DataFrame()

    closes = valid.to_numpy(dtype=float)
    times = valid.index.to_numpy()
    bricks: list[dict] = []
    last_brick = closes[0]
    reversal_gap = 2 * box if strict else box

    for ts, close in zip(times, closes):
        while True:
            gap = close - last_brick
            last_dir = bricks[-1]["Direction"] if bricks else 0
            same_or_first = (gap * last_dir) >= 0 if last_dir else True

            if abs(gap) >= box and same_or_first:
                direction = 1 if gap > 0 else -1
            elif abs(gap) >= reversal_gap and not same_or_first:
                direction = 1 if gap > 0 else -1
            else:
                break

            prev = last_brick
            last_brick = prev + direction * box
            bricks.append({"Time": ts, "Open": prev, "Close": last_brick, "Direction": direction})

    if not bricks:
        return pd.DataFrame()
    return pd.DataFrame(bricks).set_index(pd.RangeIndex(len(bricks), name="BrickIdx"))


def renko_summary(renko: pd.DataFrame) -> dict:
    if renko.empty:
        return {"direction": 0, "run": 0, "last_close": np.nan,
                "opposite_level": np.nan, "box_size": np.nan}
    dirs = renko["Direction"].to_numpy()
    last_dir = int(dirs[-1])
    run = 1
    for d in dirs[-2::-1]:
        if d == last_dir:
            run += 1
        else:
            break
    opp = renko[renko["Direction"] != last_dir]
    opp_level = float(opp["Close"].iloc[-1]) if not opp.empty else np.nan
    lb = renko.iloc[-1]
    box = abs(float(lb["Close"]) - float(lb["Open"]))
    return {"direction": last_dir, "run": run,
            "last_close": float(renko["Close"].iloc[-1]),
            "opposite_level": opp_level, "box_size": box}


# ============================================================
# INDICATORS
# ============================================================
def calculate_indicators(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df.copy()
    df = df.copy()
    close, high, low = df["Close"], df["High"], df["Low"]

    df["EMA20"] = close.ewm(span=20, adjust=False).mean()
    df["EMA50"] = close.ewm(span=50, adjust=False).mean()

    delta = close.diff()
    gain, loss = delta.clip(lower=0), -delta.clip(upper=0)
    rs = gain.ewm(alpha=1/RSI_PERIOD, adjust=False).mean() / \
         loss.ewm(alpha=1/RSI_PERIOD, adjust=False).mean().replace(0, np.nan)
    df["RSI"] = 100 - (100 / (1 + rs))

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    df["MACD"] = ema12 - ema26
    df["MACD_SIGNAL"] = df["MACD"].ewm(span=9, adjust=False).mean()

    prev = close.shift(1)
    tr = pd.concat([high - low, (high - prev).abs(), (low - prev).abs()], axis=1).max(axis=1)
    df["ATR"] = tr.ewm(alpha=1/ATR_SHORT, adjust=False).mean()
    atr14 = tr.ewm(alpha=1/ATR_WILDER, adjust=False).mean()

    up, dn = high.diff(), -low.diff()
    pdm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=df.index)
    mdm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=df.index)
    atr14s = atr14.replace(0, np.nan)
    pdi = 100 * pdm.ewm(alpha=1/ADX_PERIOD, adjust=False).mean() / atr14s
    mdi = 100 * mdm.ewm(alpha=1/ADX_PERIOD, adjust=False).mean() / atr14s
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    df["ADX"] = dx.ewm(alpha=1/ADX_PERIOD, adjust=False).mean()

    mid = (high + low) / 2
    upper = (mid + ST_MULT * df["ATR"]).to_numpy(dtype=float)
    lower = (mid - ST_MULT * df["ATR"]).to_numpy(dtype=float)
    c_arr = close.to_numpy(dtype=float)
    n = len(df)
    if n == 0:
        df["SUPERTREND"], df["ST_DIRECTION"] = np.nan, 0
        return df

    fu, fl = upper.copy(), lower.copy()
    for i in range(1, n):
        fu[i] = upper[i] if (upper[i] < fu[i-1] or c_arr[i-1] > fu[i-1]) else fu[i-1]
        fl[i] = lower[i] if (lower[i] > fl[i-1] or c_arr[i-1] < fl[i-1]) else fl[i-1]

    st_val, st_dir = np.empty(n, dtype=float), np.empty(n, dtype=int)
    mid0 = mid.iloc[0]
    st_dir[0] = 1 if (not np.isnan(c_arr[0]) and not np.isnan(mid0) and c_arr[0] >= mid0) else -1
    st_val[0] = fl[0] if st_dir[0] == 1 else fu[0]

    for i in range(1, n):
        if np.isnan(c_arr[i]) or np.isnan(fl[i]) or np.isnan(fu[i]):
            st_dir[i], st_val[i] = st_dir[i-1], st_val[i-1]
            continue
        if st_dir[i-1] == 1:
            st_dir[i], st_val[i] = (-1, fu[i]) if c_arr[i] < fl[i] else (1, fl[i])
        else:
            st_dir[i], st_val[i] = (1, fl[i]) if c_arr[i] > fu[i] else (-1, fu[i])

    df["SUPERTREND"], df["ST_DIRECTION"] = st_val, st_dir
    return df


def classic_pivots(high: float, low: float, close: float) -> dict[str, float]:
    h, l, c = float(high), float(low), float(close)
    p = (h + l + c) / 3.0
    return {"Pivot": float(p), "R1": float(2*p - l), "R2": float(p + (h - l)),
            "S1": float(2*p - h), "S2": float(p - (h - l))}
