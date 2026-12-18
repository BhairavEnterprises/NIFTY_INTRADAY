"""
NIFTY Intraday AI — indicator module (v2.0)
Pure functions. NaN-safe. Numpy-accelerated.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# ----------------------------
# CONFIG
# ----------------------------
DEFAULT_BOX_SIZE = 45
RSI_PERIOD       = 14
ATR_SHORT        = 10
ATR_WILDER       = 14
ADX_PERIOD       = 14
ST_MULT          = 3


# ============================================================
# RENKO
# ============================================================
def calculate_renko(
    df: pd.DataFrame,
    box_size: float | str = DEFAULT_BOX_SIZE,
    strict: bool = False,
) -> pd.DataFrame:
    """
    Close-based Renko.

    Parameters
    ----------
    df : DataFrame with 'Close' column
    box_size : float or "auto"
        "auto" → box = round(last ATR * 2.5), min 25
    strict : bool
        False → 1-box reversal (approximation, faster signals)
        True  → 2-box reversal (classic Renko)

    Returns
    -------
    DataFrame indexed by BrickIdx with columns:
    Time, Open, Close, Direction
    Empty if no bricks form.
    """
    if df.empty or "Close" not in df.columns:
        return pd.DataFrame()

    valid = df["Close"].dropna()
    if valid.empty:
        return pd.DataFrame()

    # Resolve box size
    if box_size == "auto":
        atr_col = "ATR" if "ATR" in df.columns else None
        if atr_col:
            atr_val = df[atr_col].dropna()
            atr_last = float(atr_val.iloc[-1]) if not atr_val.empty else 0
        else:
            atr_last = 0
        box = max(25.0, round(atr_last * 2.5, 1)) if atr_last > 0 else DEFAULT_BOX_SIZE
    else:
        box = float(box_size)

    if box <= 0:
        return pd.DataFrame()

    closes = valid.to_numpy(dtype=float)
    times  = valid.index.to_numpy()

    bricks: list[dict] = []
    last_brick = closes[0]
    brick_idx  = 0

    reversal_gap = 2 * box if strict else box

    for ts, close in zip(times, closes):
        while True:
            gap = close - last_brick
            if abs(gap) >= box and (gap * (1 if not bricks else bricks[-1]["Direction"])) >= 0:
                # Same direction (or first brick)
                direction = 1 if gap > 0 else -1
                prev = last_brick
                last_brick = prev + direction * box
            elif abs(gap) >= reversal_gap:
                # Reversal — needs 2 boxes in strict mode
                direction = 1 if gap > 0 else -1
                prev = last_brick
                last_brick = prev + direction * box
            else:
                break

            bricks.append({
                "Time":      ts,
                "Open":      prev,
                "Close":     last_brick,
                "Direction": direction,
            })
            brick_idx += 1

    if not bricks:
        return pd.DataFrame()

    return pd.DataFrame(bricks).set_index(pd.RangeIndex(brick_idx, name="BrickIdx"))


def renko_summary(renko: pd.DataFrame) -> dict:
    """Compact stats for dashboard cards."""
    if renko.empty:
        return {
            "direction": 0, "run": 0,
            "last_close": np.nan,
            "opposite_level": np.nan,
            "box_size": np.nan,
        }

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

    # Box size from last brick
    last_brick = renko.iloc[-1]
    box = abs(float(last_brick["Close"]) - float(last_brick["Open"]))

    return {
        "direction":      last_dir,
        "run":            run,
        "last_close":     float(renko["Close"].iloc[-1]),
        "opposite_level": opp_level,
        "box_size":       box,
    }


# ============================================================
# CORE INDICATORS
# ============================================================
def calculate_indicators(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df.copy()

    df = df.copy()
    close, high, low = df["Close"], df["High"], df["Low"]

    # EMA
    df["EMA20"] = close.ewm(span=20, adjust=False).mean()
    df["EMA50"] = close.ewm(span=50, adjust=False).mean()

    # RSI (Wilder)
    delta    = close.diff()
    gain     = delta.clip(lower=0)
    loss     = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / RSI_PERIOD, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / RSI_PERIOD, adjust=False).mean()
    rs       = avg_gain / avg_loss.replace(0, np.nan)
    df["RSI"] = 100 - (100 / (1 + rs))

    # MACD
    ema12             = close.ewm(span=12, adjust=False).mean()
    ema26             = close.ewm(span=26, adjust=False).mean()
    df["MACD"]        = ema12 - ema26
    df["MACD_SIGNAL"] = df["MACD"].ewm(span=9, adjust=False).mean()

    # True Range
    prev = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev).abs(),
        (low  - prev).abs(),
    ], axis=1).max(axis=1)

    df["ATR"] = tr.ewm(alpha=1 / ATR_SHORT, adjust=False).mean()
    atr14     = tr.ewm(alpha=1 / ATR_WILDER, adjust=False).mean()

    # ADX
    up_move   = high.diff()
    down_move = -low.diff()
    pdm = pd.Series(np.where((up_move > down_move) & (up_move > 0), up_move, 0.0),
                    index=df.index)
    mdm = pd.Series(np.where((down_move > up_move) & (down_move > 0), down_move, 0.0),
                    index=df.index)

    atr14_safe = atr14.replace(0, np.nan)
    plus_di  = 100 * pdm.ewm(alpha=1 / ADX_PERIOD, adjust=False).mean() / atr14_safe
    minus_di = 100 * mdm.ewm(alpha=1 / ADX_PERIOD, adjust=False).mean() / atr14_safe
    di_sum   = (plus_di + minus_di).replace(0, np.nan)
    dx       = 100 * (plus_di - minus_di).abs() / di_sum
    df["ADX"] = dx.ewm(alpha=1 / ADX_PERIOD, adjust=False).mean()

    # Supertrend (numpy)
    mid   = (high + low) / 2
    upper = (mid + ST_MULT * df["ATR"]).to_numpy(dtype=float)
    lower = (mid - ST_MULT * df["ATR"]).to_numpy(dtype=float)
    c_arr = close.to_numpy(dtype=float)
    n     = len(df)

    if n == 0:
        df["SUPERTREND"]   = np.nan
        df["ST_DIRECTION"] = 0
        return df

    fu, fl = upper.copy(), lower.copy()
    for i in range(1, n):
        fu[i] = upper[i] if (upper[i] < fu[i - 1] or c_arr[i - 1] > fu[i - 1]) else fu[i - 1]
        fl[i] = lower[i] if (lower[i] > fl[i - 1] or c_arr[i - 1] < fl[i - 1]) else fl[i - 1]

    st_val = np.empty(n, dtype=float)
    st_dir = np.empty(n, dtype=int)

    mid0 = mid.iloc[0]
    if not np.isnan(c_arr[0]) and not np.isnan(mid0):
        st_dir[0] = 1 if c_arr[0] >= mid0 else -1
    else:
        st_dir[0] = 1
    st_val[0] = fl[0] if st_dir[0] == 1 else fu[0]

    for i in range(1, n):
        if np.isnan(c_arr[i]) or np.isnan(fl[i]) or np.isnan(fu[i]):
            st_dir[i] = st_dir[i - 1]
            st_val[i] = st_val[i - 1]
            continue
        if st_dir[i - 1] == 1:
            if c_arr[i] < fl[i]:
                st_dir[i], st_val[i] = -1, fu[i]
            else:
                st_dir[i], st_val[i] = 1, fl[i]
        else:
            if c_arr[i] > fu[i]:
                st_dir[i], st_val[i] = 1, fl[i]
            else:
                st_dir[i], st_val[i] = -1, fu[i]

    df["SUPERTREND"]   = st_val
    df["ST_DIRECTION"] = st_dir
    return df


# ============================================================
# PIVOTS
# ============================================================
def classic_pivots(high: float, low: float, close: float) -> dict[str, float]:
    h, l, c = float(high), float(low), float(close)
    pivot = (h + l + c) / 3.0
    return {
        "Pivot": float(pivot),
        "R1":    float(2 * pivot - l),
        "R2":    float(pivot + (h - l)),
        "S1":    float(2 * pivot - h),
        "S2":    float(pivot - (h - l)),
    }
