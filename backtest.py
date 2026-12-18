"""
Walk-forward backtest of the NIFTY signal engine.

Assumptions (conservative):
* Entry  = close of signal bar
* SL/TP  = checked from NEXT bar onwards (no look-ahead)
* If both SL and TP hit in same bar → assume SL first (worst-case)
* Exit   = SL | TP | opposite signal | max_hold_bars | EOD
* PnL    = NIFTY spot points (NOT option premium — see note below)
* 15m    = only candles whose CLOSE time <= current 5m bar are visible
* Renko  = only bricks created at or before current bar are visible
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

from indicators import calculate_renko


# ============================================================
# DATA CLASSES
# ============================================================
@dataclass
class Trade:
    entry_time:  pd.Timestamp
    exit_time:   pd.Timestamp
    direction:   str          # "CE" or "PE"
    entry_price: float
    exit_price:  float
    exit_reason: str          # "TP" | "SL" | "OPPOSITE" | "TIME" | "EOD"
    points:      float
    bars_held:   int
    entry_score: int = 0      # confluence at entry


@dataclass
class _Position:
    entry_time:  pd.Timestamp
    entry_price: float
    direction:   str
    sl:          float
    tp:          float
    entry_bar:   int
    entry_score: int


# ============================================================
# HELPERS
# ============================================================
def _fifteen_asof(fifteen: pd.DataFrame, ts: pd.Timestamp) -> pd.DataFrame:
    """Return 15m candles whose CLOSE time (open + 15m) <= ts."""
    if fifteen.empty:
        return fifteen
    try:
        close_times = fifteen.index + pd.Timedelta("15min")
    except Exception:
        return fifteen
    return fifteen[close_times <= ts]


def _is_eod(ts: pd.Timestamp) -> bool:
    """Last 5m bar of NSE session is 15:25 (covers 15:25-15:30)."""
    return (ts.hour, ts.minute) >= (15, 25)


def _exit_against_bar(pos: _Position, bar: pd.Series) -> tuple[float, str] | None:
    """Detect SL/TP hit within a bar. Conservative: SL wins ties."""
    high, low = float(bar["High"]), float(bar["Low"])

    if pos.direction == "CE":
        hit_tp = high >= pos.tp
        hit_sl = low  <= pos.sl
    else:
        hit_tp = low  <= pos.tp
        hit_sl = high >= pos.sl

    if hit_tp and hit_sl:
        return pos.sl, "SL"          # conservative
    if hit_tp:
        return pos.tp, "TP"
    if hit_sl:
        return pos.sl, "SL"
    return None


# ============================================================
# MAIN BACKTEST
# ============================================================
def backtest_signals(
    five: pd.DataFrame,
    fifteen: pd.DataFrame,
    evaluate_signal_fn: Callable,
    sl_atr_mult: float = 1.5,
    tp_atr_mult: float = 2.5,
    max_hold_bars: int = 12,
    exit_on_opposite: bool = True,
    min_score: int = 6,
    min_warmup_bars: int = 50,
    box_size: float | str = "auto",
    renko_strict: bool = False,
) -> dict:
    """
    Walk-forward backtest.

    Parameters
    ----------
    five, fifteen : DataFrames already passed through calculate_indicators()
    evaluate_signal_fn : the app's signal function
        signature: (five_slice, fifteen_slice, renko_slice, oc_summary=None)
        returns:   (signal, ce_score, pe_score, ce_checks, pe_checks, renko_dir, total)
    sl_atr_mult, tp_atr_mult : SL/TP distance in ATR multiples
    max_hold_bars : force exit after N 5m bars (12 = 1 hour)
    exit_on_opposite : exit if opposite-direction signal fires
    min_score : minimum confluence to open a trade (6/8 realistic, 7/8 strict)
    min_warmup_bars : skip first N bars (indicator warm-up)
    """
    if five.empty or fifteen.empty:
        return {"trades": [], "summary": {}, "equity_curve": pd.DataFrame(),
                "params": locals()}

    renko_full = calculate_renko(five, box_size=box_size, strict=renko_strict)

    trades: list[Trade] = []
    position: _Position | None = None

    for i in range(min_warmup_bars, len(five)):
        ts  = five.index[i]
        bar = five.iloc[i]

        # Skip bars with missing core values
        if pd.isna(bar["EMA50"]) or pd.isna(bar["ATR"]) or pd.isna(bar["RSI"]):
            continue

        # --- Force overnight exit ---
        if position is not None and position.entry_time.date() != ts.date():
            exit_price = float(bar["Open"])
            points = ((exit_price - position.entry_price)
                      if position.direction == "CE"
                      else (position.entry_price - exit_price))
            trades.append(Trade(
                entry_time=position.entry_time, exit_time=ts,
                direction=position.direction,
                entry_price=position.entry_price, exit_price=exit_price,
                exit_reason="GAP", points=float(points),
                bars_held=i - position.entry_bar,
                entry_score=position.entry_score,
            ))
            position = None

        # --- Get as-of 15m slice ---
        fifteen_slice = _fifteen_asof(fifteen, ts)
        if fifteen_slice.empty or pd.isna(fifteen_slice["EMA50"].iloc[-1]):
            continue

        # --- Evaluate signal at this bar (no look-ahead) ---
        five_slice  = five.loc[:ts]
        renko_slice = (renko_full[renko_full["Time"] <= ts]
                       if not renko_full.empty else renko_full)

        try:
            _, ce_s, pe_s, _, _, _, _ = evaluate_signal_fn(
                five_slice, fifteen_slice, renko_slice, oc_summary=None
            )
        except Exception:
            continue

        # Custom threshold for backtest
        if ce_s >= min_score and ce_s > pe_s:
            eff_signal, eff_score = "BUY CE", ce_s
        elif pe_s >= min_score and pe_s > ce_s:
            eff_signal, eff_score = "BUY PE", pe_s
        else:
            eff_signal, eff_score = "WAIT", max(ce_s, pe_s)

        # --- Manage open position ---
        if position is not None:
            hit = _exit_against_bar(position, bar)
            exit_price, exit_reason = (hit if hit else (None, None))

            # Opposite signal exit
            if exit_price is None and exit_on_opposite and eff_signal != "WAIT":
                opposite = (
                    (position.direction == "CE" and eff_signal == "BUY PE") or
                    (position.direction == "PE" and eff_signal == "BUY CE")
                )
                if opposite:
                    exit_price, exit_reason = float(bar["Close"]), "OPPOSITE"

            # Max hold
            if exit_price is None and (i - position.entry_bar) >= max_hold_bars:
                exit_price, exit_reason = float(bar["Close"]), "TIME"

            # EOD
            if exit_price is None and _is_eod(ts):
                exit_price, exit_reason = float(bar["Close"]), "EOD"

            if exit_price is not None:
                points = ((exit_price - position.entry_price)
                          if position.direction == "CE"
                          else (position.entry_price - exit_price))
                trades.append(Trade(
                    entry_time=position.entry_time, exit_time=ts,
                    direction=position.direction,
                    entry_price=position.entry_price, exit_price=exit_price,
                    exit_reason=exit_reason, points=float(points),
                    bars_held=i - position.entry_bar,
                    entry_score=position.entry_score,
                ))
                position = None

        # --- Open new position ---
        if (position is None and eff_signal in ("BUY CE", "BUY PE")
                and not _is_eod(ts)):
            entry = float(bar["Close"])
            atr   = float(bar["ATR"])
            if atr <= 0:
                continue
            if eff_signal == "BUY CE":
                sl, tp, direction = entry - sl_atr_mult * atr, entry + tp_atr_mult * atr, "CE"
            else:
                sl, tp, direction = entry + sl_atr_mult * atr, entry - tp_atr_mult * atr, "PE"

            position = _Position(
                entry_time=ts, entry_price=entry, direction=direction,
                sl=sl, tp=tp, entry_bar=i, entry_score=eff_score,
            )

    # Close any open position at very last bar
    if position is not None:
        last_ts  = five.index[-1]
        last_px  = float(five["Close"].iloc[-1])
        points = ((last_px - position.entry_price) if position.direction == "CE"
                  else (position.entry_price - last_px))
        trades.append(Trade(
            entry_time=position.entry_time, exit_time=last_ts,
            direction=position.direction,
            entry_price=position.entry_price, exit_price=last_px,
            exit_reason="EOD", points=float(points),
            bars_held=len(five) - 1 - position.entry_bar,
            entry_score=position.entry_score,
        ))

    equity  = _build_equity_curve(trades, five.index[min_warmup_bars:])
    summary = _compute_summary(trades)

    return {
        "trades": trades,
        "summary": summary,
        "equity_curve": equity,
        "params": {
            "sl_atr_mult": sl_atr_mult,
            "tp_atr_mult": tp_atr_mult,
            "max_hold_bars": max_hold_bars,
            "min_score": min_score,
            "exit_on_opposite": exit_on_opposite,
            "bars_tested": len(five) - min_warmup_bars,
        },
    }


# ============================================================
# ANALYTICS
# ============================================================
def _build_equity_curve(trades: list[Trade], index: pd.Index) -> pd.DataFrame:
    if len(index) == 0:
        return pd.DataFrame(columns=["equity", "drawdown"])
    curve = pd.Series(0.0, index=index)
    cum = 0.0
    for t in trades:
        cum += t.points
        curve[curve.index >= t.exit_time] = cum

    peak = curve.cummax()
    dd = peak - curve
    return pd.DataFrame({"equity": curve, "drawdown": dd})


def _compute_summary(trades: list[Trade]) -> dict:
    if not trades:
        return {
            "trades": 0, "win_rate": 0.0, "total_points": 0.0,
            "avg_points": 0.0, "max_dd": 0.0, "profit_factor": 0.0,
            "best": 0.0, "worst": 0.0, "avg_bars": 0.0,
            "ce_trades": 0, "pe_trades": 0, "expectancy": 0.0,
            "avg_win": 0.0, "avg_loss": 0.0,
        }

    points = np.array([t.points for t in trades], dtype=float)
    wins   = points[points > 0]
    losses = points[points < 0]

    cum  = np.cumsum(points)
    peak = np.maximum.accumulate(cum)
    dd   = peak - cum

    gross_win  = float(wins.sum())   if wins.size   else 0.0
    gross_loss = float(losses.sum()) if losses.size else 0.0
    pf = abs(gross_win / gross_loss) if gross_loss != 0 else float("inf")

    return {
        "trades":         len(trades),
        "win_rate":       float((points > 0).mean() * 100),
        "total_points":   float(points.sum()),
        "avg_points":     float(points.mean()),
        "expectancy":     float(points.mean()),
        "max_dd":         float(dd.max()) if dd.size else 0.0,
        "profit_factor":  float(pf),
        "best":           float(points.max()),
        "worst":          float(points.min()),
        "avg_win":        float(wins.mean())   if wins.size   else 0.0,
        "avg_loss":       float(losses.mean()) if losses.size else 0.0,
        "avg_bars":       float(np.mean([t.bars_held for t in trades])),
        "ce_trades":      sum(1 for t in trades if t.direction == "CE"),
        "pe_trades":      sum(1 for t in trades if t.direction == "PE"),
    }


def trades_to_dataframe(trades: list[Trade]) -> pd.DataFrame:
    if not trades:
        return pd.DataFrame()
    return pd.DataFrame([{
        "Entry":   t.entry_time.strftime("%d %b %H:%M"),
        "Exit":    t.exit_time.strftime("%d %b %H:%M"),
        "Dir":     t.direction,
        "Entry ₹": round(t.entry_price, 1),
        "Exit ₹":  round(t.exit_price, 1),
        "Reason":  t.exit_reason,
        "Points":  round(t.points, 1),
        "Bars":    t.bars_held,
        "Score":   f"{t.entry_score}/8",
    } for t in trades])
