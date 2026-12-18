"""NSE Option Chain analysis (v1.1)"""
from __future__ import annotations
import io
import numpy as np
import pandas as pd

_STRIKE_ALIASES = ["STRIKE PRICE", "STRIKE_PRICE", "STRIKE", "STRIKEPRICE"]
_RENAME = {
    "CALLS OI": "CE_OI", "CALL OI": "CE_OI", "CE OI": "CE_OI",
    "CALLS CHNG IN OI": "CE_CHG_OI", "CALL CHNG IN OI": "CE_CHG_OI", "CE CHNG IN OI": "CE_CHG_OI",
    "CALLS VOLUME": "CE_VOLUME", "CALL VOLUME": "CE_VOLUME", "CE VOLUME": "CE_VOLUME",
    "CALLS LTP": "CE_LTP", "CALL LTP": "CE_LTP", "CE LTP": "CE_LTP",
    "PUTS OI": "PE_OI", "PUT OI": "PE_OI", "PE OI": "PE_OI",
    "PUTS CHNG IN OI": "PE_CHG_OI", "PUT CHNG IN OI": "PE_CHG_OI", "PE CHNG IN OI": "PE_CHG_OI",
    "PUTS VOLUME": "PE_VOLUME", "PUT VOLUME": "PE_VOLUME", "PE VOLUME": "PE_VOLUME",
    "PUTS LTP": "PE_LTP", "PUT LTP": "PE_LTP", "PE LTP": "PE_LTP",
}
_NUMERIC_COLS = ["CE_OI", "CE_CHG_OI", "CE_VOLUME", "CE_LTP",
                 "PE_OI", "PE_CHG_OI", "PE_VOLUME", "PE_LTP"]


def load_option_chain(uploaded_file) -> pd.DataFrame | None:
    if uploaded_file is None:
        return None
    if isinstance(uploaded_file, pd.DataFrame):
        df = uploaded_file.copy()
    else:
        try:
            if hasattr(uploaded_file, "seek"):
                uploaded_file.seek(0)
            raw = uploaded_file.read() if hasattr(uploaded_file, "read") else uploaded_file
            if isinstance(raw, bytes):
                raw = raw.decode("utf-8", errors="replace")
            buf = io.StringIO(raw) if isinstance(raw, str) else raw
            df = pd.read_csv(buf)
        except Exception as exc:
            raise ValueError(f"CSV reading error: {exc}")
    df.columns = [str(c).strip().upper() for c in df.columns]
    return df


def _find_col(df, aliases):
    norm = {str(c).strip().upper(): c for c in df.columns}
    for a in aliases:
        key = a.strip().upper()
        if key in norm:
            return norm[key]
    return None


def prepare_option_chain(df, spot_price, strike_step="auto", n_strikes=10):
    if df is None or df.empty:
        return pd.DataFrame()
    strike_col = _find_col(df, _STRIKE_ALIASES)
    if strike_col is None:
        raise ValueError("Strike Price column not found in CSV.")
    df = df.copy()
    df[strike_col] = pd.to_numeric(df[strike_col], errors="coerce")
    df = df.dropna(subset=[strike_col])
    if df.empty:
        return pd.DataFrame()

    strikes = np.sort(df[strike_col].unique())
    if strike_step == "auto":
        diffs = np.diff(strikes)
        diffs = diffs[diffs > 0]
        step = float(np.min(diffs)) if diffs.size else 50.0
    else:
        step = float(strike_step)

    atm = round(float(spot_price) / step) * step
    lo, hi = atm - n_strikes * step, atm + n_strikes * step
    df = df[(df[strike_col] >= lo) & (df[strike_col] <= hi)].copy()
    if df.empty:
        return pd.DataFrame()

    df.rename(columns=_RENAME, inplace=True)
    for col in _NUMERIC_COLS:
        if col not in df.columns:
            df[col] = np.nan
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df.rename(columns={strike_col: "STRIKE"}, inplace=True)
    df = df.dropna(subset=["CE_OI", "PE_OI"], how="all")
    return df[["STRIKE"] + _NUMERIC_COLS].sort_values("STRIKE").reset_index(drop=True)


def _f(x):
    try:
        v = float(x)
        return v if np.isfinite(v) else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def _pcr(pe, ce):
    return _f(pe / ce) if ce and ce > 0 else float("nan")


def calc_max_pain(chain):
    if chain is None or chain.empty:
        return float("nan")
    strikes = chain["STRIKE"].to_numpy(dtype=float)
    ce_oi = chain["CE_OI"].fillna(0).to_numpy(dtype=float)
    pe_oi = chain["PE_OI"].fillna(0).to_numpy(dtype=float)
    if strikes.size == 0:
        return float("nan")
    best_s, best_v = float("nan"), float("inf")
    for s in strikes:
        ce_l = np.sum(ce_oi * np.maximum(0.0, s - strikes))
        pe_l = np.sum(pe_oi * np.maximum(0.0, strikes - s))
        tot = ce_l + pe_l
        if tot < best_v:
            best_v, best_s = tot, s
    return _f(best_s)


def oi_support_resistance(chain):
    if chain is None or chain.empty:
        return {"support": float("nan"), "resistance": float("nan")}
    return {"support": _f(chain.loc[chain["PE_OI"].idxmax(), "STRIKE"]),
            "resistance": _f(chain.loc[chain["CE_OI"].idxmax(), "STRIKE"])}


def _classify_sentiment(pcr_total, pe_chg, ce_chg, max_pain, spot):
    score = 0
    if not np.isnan(pcr_total):
        if pcr_total >= 1.2:    score += 2
        elif pcr_total >= 1.0:  score += 1
        elif pcr_total <= 0.7:  score -= 2
        elif pcr_total <= 0.9:  score -= 1
    if pe_chg > 0 and ce_chg > 0:
        if pe_chg > ce_chg * 1.1:   score += 1
        elif ce_chg > pe_chg * 1.1: score -= 1
    if spot is not None and not np.isnan(max_pain):
        if max_pain > spot * 1.005:   score += 1
        elif max_pain < spot * 0.995: score -= 1
    if score >= 2:  return "bullish"
    if score <= -2: return "bearish"
    return "neutral"


def option_chain_summary(chain, spot=None):
    if chain is None or chain.empty:
        return {"CE Total OI": 0.0, "PE Total OI": 0.0, "PCR": float("nan"),
                "CE Total Volume": 0.0, "PE Total Volume": 0.0,
                "PCR (ATM)": float("nan"), "PCR (ΔOI)": float("nan"),
                "Max Pain": float("nan"), "Support (OI)": float("nan"),
                "Resistance (OI)": float("nan"), "Sentiment": "neutral"}

    ce_oi = float(chain["CE_OI"].fillna(0).sum())
    pe_oi = float(chain["PE_OI"].fillna(0).sum())
    ce_vol = float(chain["CE_VOLUME"].fillna(0).sum())
    pe_vol = float(chain["PE_VOLUME"].fillna(0).sum())
    pcr_total = _pcr(pe_oi, ce_oi)

    pcr_atm = float("nan")
    if spot is not None and not chain.empty:
        idx = (chain["STRIKE"] - float(spot)).abs().idxmin()
        row = chain.loc[idx]
        pcr_atm = _pcr(float(row["PE_OI"] or 0), float(row["CE_OI"] or 0))

    ce_chg = float(chain["CE_CHG_OI"].fillna(0).sum())
    pe_chg = float(chain["PE_CHG_OI"].fillna(0).sum())
    pcr_chg = _pcr(pe_chg, ce_chg) if ce_chg > 0 else float("nan")

    mp = calc_max_pain(chain)
    sr = oi_support_resistance(chain)
    sent = _classify_sentiment(pcr_total, pe_chg, ce_chg, mp, spot)

    return {"CE Total OI": ce_oi, "PE Total OI": pe_oi, "PCR": pcr_total,
            "CE Total Volume": ce_vol, "PE Total Volume": pe_vol,
            "PCR (ATM)": pcr_atm, "PCR (ΔOI)": pcr_chg,
            "Max Pain": mp, "Support (OI)": sr["support"],
            "Resistance (OI)": sr["resistance"], "Sentiment": sent}


def option_chain_check(summary, signal):
    if not summary or np.isnan(summary.get("PCR", float("nan"))):
        return None, "no data"
    sentiment = summary.get("Sentiment", "neutral")
    pcr = summary.get("PCR", float("nan"))

    if signal == "BUY CE":
        ok = sentiment == "bullish" or (not np.isnan(pcr) and pcr >= 1.0)
        return ok, f"PCR {pcr:.2f} {sentiment}"
    if signal == "BUY PE":
        ok = sentiment == "bearish" or (not np.isnan(pcr) and pcr <= 0.9)
        return ok, f"PCR {pcr:.2f} {sentiment}"
    return None, "no signal"
