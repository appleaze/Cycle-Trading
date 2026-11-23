"""
Live Trade, Confluence & Backtest Bridge for Cycles-Trading Streamlit App.

Provides:
1. Live real-time BTCUSDT candle sync via `https://data-api.binance.vision/api/v3/klines`
   (falls back gracefully to yfinance `df` for non-BTC assets or offline mode).
2. Both **Real-Time Causal (Zero Look-Ahead)** and **Hindsight Cycle Backtest** simulators
   for all Top 3 strategy profiles:
     - `both`        : #1 Hold BOTH DCL <-> DCH
     - `shorts_only` : #2 Hold Short DCH -> DCL
     - `none`        : #3 Baseline (Swing TP + 10/20-SMA Trail)
3. Exact Entry, 2x ATR Hard Stop-Loss, Swing Take-Profit, Exit Trigger, Equity Curve,
   Underwater Drawdown, Trade Journal, and Current Live Trade / Confluence Status.
"""

from __future__ import annotations

import json
import subprocess
import time
import urllib.request
from dataclasses import dataclass
from datetime import timedelta
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


BINANCE_LIVE_URL = "https://data-api.binance.vision/api/v3/klines"


def fetch_binance_live_btc_daily(limit: int = 10) -> Tuple[pd.DataFrame, Optional[Dict[str, Any]]]:
    """Fetch latest BTCUSDT daily candles (closed + live forming) from Binance Vision."""
    url = f"{BINANCE_LIVE_URL}?symbol=BTCUSDT&interval=1d&limit={limit}"
    raw = None
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "CyclesTradingApp/1.0"})
        with urllib.request.urlopen(req, timeout=6) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
    except Exception:
        try:
            res = subprocess.run(
                ["curl.exe", "-sL", "--max-time", "6", url],
                capture_output=True,
                text=True,
            )
            if res.returncode == 0 and res.stdout.strip():
                raw = json.loads(res.stdout)
        except Exception:
            return pd.DataFrame(), None

    if not isinstance(raw, list) or not raw:
        return pd.DataFrame(), None

    cols = [
        "open_time", "Open", "High", "Low", "Close", "Volume",
        "close_time", "qvol", "count", "tbvol", "tbqvol", "ignore",
    ]
    bdf = pd.DataFrame(raw, columns=cols)
    for c in ["Open", "High", "Low", "Close", "Volume"]:
        bdf[c] = pd.to_numeric(bdf[c], errors="coerce")
    bdf["open_time"] = pd.to_numeric(bdf["open_time"], errors="coerce").astype(np.int64)
    bdf["close_time"] = pd.to_numeric(bdf["close_time"], errors="coerce").astype(np.int64)
    bdf["Date"] = pd.to_datetime(bdf["open_time"], unit="ms")

    now_ms = int(time.time() * 1000)
    closed = bdf[bdf["close_time"] < now_ms].set_index("Date")[["Open", "High", "Low", "Close", "Volume"]]
    forming_rows = bdf[bdf["close_time"] >= now_ms]
    forming: Optional[Dict[str, Any]] = None
    if not forming_rows.empty:
        r = forming_rows.iloc[-1]
        forming = {
            "date": str(pd.to_datetime(r["open_time"], unit="ms").date()),
            "open": float(r["Open"]),
            "high": float(r["High"]),
            "low": float(r["Low"]),
            "close": float(r["Close"]),
            "volume": float(r["Volume"]),
        }
    return closed, forming


def _normalize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize yfinance or Binance DataFrame to clean single-level OHLCV with tz-naive DatetimeIndex."""
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = [c[0] for c in out.columns]
    rename_map = {}
    for col in out.columns:
        lc = str(col).lower()
        if lc == "open":
            rename_map[col] = "Open"
        elif lc == "high":
            rename_map[col] = "High"
        elif lc == "low":
            rename_map[col] = "Low"
        elif lc == "close":
            rename_map[col] = "Close"
        elif lc == "volume":
            rename_map[col] = "Volume"
    out = out.rename(columns=rename_map)
    keep = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in out.columns]
    out = out[keep].copy()
    for c in keep:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    out.index = pd.to_datetime(out.index)
    if out.index.tz is not None:
        out.index = out.index.tz_convert(None)
    out = out.dropna(subset=["Open", "High", "Low", "Close"]).sort_index()
    out = out[~out.index.duplicated(keep="last")]
    return out


def _add_indicators(
    df: pd.DataFrame,
    anchor_date: pd.Timestamp,
    regime_method: str = "yearly_grid",
    crash_pct: float = 0.20,
) -> pd.DataFrame:
    """Compute strictly causal indicators (SMA10, SMA20, ATR14, DSS Bressert, Regime)."""
    d = df.copy()
    close = d["Close"]
    high = d["High"]
    low = d["Low"]

    d["SMA_10"] = close.rolling(10).mean()
    d["SMA_20"] = close.rolling(20).mean()

    prev_close = close.shift(1)
    tr = pd.concat([high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    d["ATR_14"] = tr.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()

    # DSS Bressert (10, 9, 5)
    low_10 = low.rolling(10).min()
    high_10 = high.rolling(10).max()
    raw_stoch = (100.0 * (close - low_10) / (high_10 - low_10).replace(0.0, np.nan)).fillna(50.0)
    x_pre = raw_stoch.ewm(span=9, adjust=False).mean()
    xp_low = x_pre.rolling(10).min()
    xp_high = x_pre.rolling(10).max()
    raw_pre = (100.0 * (x_pre - xp_low) / (xp_high - xp_low).replace(0.0, np.nan)).fillna(50.0)
    d["DSS"] = raw_pre.ewm(span=9, adjust=False).mean()
    d["DSS_Trigger"] = d["DSS"].ewm(span=5, adjust=False).mean()

    # Macro Regime
    regimes = []
    if regime_method == "crash_drawdown":
        r_peak = close.rolling(500, min_periods=30).max()
        dd = (r_peak - close) / r_peak
        for v in dd:
            regimes.append("BEAR" if (not np.isnan(v) and v >= crash_pct) else "BULL")
    elif regime_method == "fixed_4yr_grid":
        for dt in d.index:
            regimes.append("BULL" if ((dt - anchor_date).days % 1461) < 1096 else "BEAR")
    else:  # yearly_grid
        for dt in d.index:
            regimes.append("BULL" if ((dt - anchor_date).days % 365) < 274 else "BEAR")
    d["Regime"] = regimes
    return d


def _grade_ok(grade: str, filt: str) -> bool:
    if filt == "all":
        return True
    if filt == "strong_only":
        return grade == "Strong"
    if filt == "moderate_plus":
        return grade in ("Strong", "Moderate")
    return True


def _detect_hindsight_cycles(
    df: pd.DataFrame,
    anchor_date: pd.Timestamp,
    is_high: bool,
    min_days: int,
    max_days: int,
    tol_days: int,
    cycle_type: str,
) -> List[Dict[str, Any]]:
    """Offline hindsight cycle detection matching Nautilus CycleFeatureEngine."""
    pts: List[Dict[str, Any]] = []
    cur_ref = anchor_date
    max_dt = df.index[-1]

    while True:
        w_start = cur_ref + timedelta(days=min_days)
        w_end = cur_ref + timedelta(days=max_days)
        s_start = w_start - timedelta(days=tol_days)
        s_end = w_end + timedelta(days=tol_days)
        if s_start > max_dt:
            break
        sub = df.loc[s_start:min(s_end, max_dt)]
        if sub.empty:
            break

        ext_dt = sub["High"].idxmax() if is_high else sub["Low"].idxmin()
        ext_px = float(sub.loc[ext_dt, "High"] if is_high else sub.loc[ext_dt, "Low"])
        in_win = bool(w_start <= ext_dt <= w_end)

        pre = df.loc[s_start:ext_dt]
        prec_swing = float(pre["Low"].min() if is_high else pre["High"].max()) if len(pre) > 0 else ext_px

        post = df.loc[ext_dt:min(ext_dt + timedelta(days=max_days + tol_days), max_dt)]
        not_inv = True
        if len(post) > 1:
            closes = post["Close"].iloc[1:]
            not_inv = not ((closes > ext_px).any() if is_high else (closes < ext_px).any())

        loc = df.index.get_loc(ext_dt)
        loc_start = max(1, loc - 1)
        loc_end = min(len(df) - 1, loc + 3)

        dss_cross = False
        for i in range(loc_start, loc_end + 1):
            dn, dp = df["DSS"].iloc[i], df["DSS"].iloc[i - 1]
            tn, tp = df["DSS_Trigger"].iloc[i], df["DSS_Trigger"].iloc[i - 1]
            if not is_high:
                if dn > tn and dp <= tp and (dn <= 30.0 or dp <= 30.0):
                    dss_cross = True
                    break
            else:
                if dn < tn and dp >= tp and (dn >= 70.0 or dp >= 70.0):
                    dss_cross = True
                    break

        sma_reclaim = False
        entry_dt = None
        entry_px = None
        s_i0 = min(len(df) - 1, loc + 1)
        s_i1 = min(len(df) - 1, loc + 3)
        for i in range(s_i0, s_i1 + 1):
            c = float(df["Close"].iloc[i])
            s10 = float(df["SMA_10"].iloc[i]) if not np.isnan(df["SMA_10"].iloc[i]) else c
            dn, dp = df["DSS"].iloc[i], df["DSS"].iloc[i - 1]
            tn, tp = df["DSS_Trigger"].iloc[i], df["DSS_Trigger"].iloc[i - 1]
            recl = (c < s10) if is_high else (c > s10)
            if recl:
                sma_reclaim = True
            dc = (dn < tn and dp >= tp and dn >= 70.0) if is_high else (dn > tn and dp <= tp and dn <= 30.0)
            if entry_dt is None and (recl or dc):
                entry_dt = df.index[i]
                entry_px = c

        if entry_dt is None and s_i1 < len(df):
            entry_dt = df.index[s_i1]
            entry_px = float(df["Close"].iloc[s_i1])

        score = int(dss_cross) + int(sma_reclaim) + int(in_win) + int(not_inv)
        grade = "Strong" if score >= 3 else ("Moderate" if score == 2 else "Weak")
        atr14 = float(df.loc[ext_dt, "ATR_14"]) if not np.isnan(df.loc[ext_dt, "ATR_14"]) else ext_px * 0.03
        init_sl = (ext_px + 2.0 * atr14) if is_high else (ext_px - 2.0 * atr14)

        pts.append({
            "cycle_type": cycle_type,
            "date": ext_dt,
            "price": ext_px,
            "regime": df.loc[ext_dt, "Regime"],
            "in_window": in_win,
            "not_invalidated": not_inv,
            "dss_cross": dss_cross,
            "sma_reclaim": sma_reclaim,
            "score": score,
            "grade": grade,
            "wcl_confirmed": False,
            "atr_14": atr14,
            "preceding_swing": prec_swing,
            "initial_stop": init_sl,
            "entry_date": entry_dt,
            "entry_price": entry_px,
        })
        cur_ref = ext_dt

    return pts


def run_cycle_backtest_and_live_signal(
    raw_df: pd.DataFrame,
    ticker: str = "BTC-USD",
    anchor_date: str = "2022-11-22",
    dcl_min: int = 56,
    dcl_max: int = 66,
    dcl_tol: int = 10,
    wcl_min_weeks: int = 28,
    wcl_max_weeks: int = 32,
    wcl_tol: int = 21,
    regime_method: str = "yearly_grid",
    hold_mode: str = "none",          # 'none', 'shorts_only', 'both'
    grade_filter: str = "moderate_plus",
    aggressive_short: bool = True,
    leverage: float = 5.0,
    starting_balance: float = 10000.0,
    causal_mode: bool = True,
    sync_live_binance: bool = True,
) -> Dict[str, Any]:
    """
    Run the strategy backtest (Causal or Hindsight) + compute Current Live Trade & Confluence status.
    """
    df = _normalize_ohlcv(raw_df)
    forming_bar: Optional[Dict[str, Any]] = None

    # Sync live Binance candle when viewing Bitcoin
    if sync_live_binance and "BTC" in ticker.upper():
        b_closed, forming_bar = fetch_binance_live_btc_daily(limit=15)
        if not b_closed.empty:
            df = pd.concat([df, b_closed])
            df = df[~df.index.duplicated(keep="last")].sort_index()

    anchor_ts = pd.Timestamp(anchor_date)
    df = _add_indicators(df, anchor_ts, regime_method=regime_method)

    # Always compute hindsight cycle points for chart markers if in hindsight mode,
    # or causal trackers if in causal mode
    dcls = _detect_hindsight_cycles(df, anchor_ts, False, dcl_min, dcl_max, dcl_tol, "DCL")
    wcls = _detect_hindsight_cycles(df, anchor_ts, False, wcl_min_weeks * 7, wcl_max_weeks * 7, wcl_tol, "WCL")
    dchs = _detect_hindsight_cycles(df, anchor_ts, True, dcl_min, dcl_max, dcl_tol, "DCH")
    wchs = _detect_hindsight_cycles(df, anchor_ts, True, wcl_min_weeks * 7, wcl_max_weeks * 7, wcl_tol, "WCH")

    # Correlate WCL / WCH cascades
    for d in dcls:
        if any(abs((d["date"] - w["date"]).days) <= wcl_tol for w in wcls):
            d["wcl_confirmed"] = True
    for d in dchs:
        if any(abs((d["date"] - w["date"]).days) <= wcl_tol for w in wchs):
            d["wcl_confirmed"] = True

    if causal_mode:
        sim = _simulate_causal(
            df=df,
            anchor_ts=anchor_ts,
            dcl_min=dcl_min,
            dcl_max=dcl_max,
            dcl_tol=dcl_tol,
            wcl_min_days=wcl_min_weeks * 7,
            wcl_max_days=wcl_max_weeks * 7,
            wcl_tol=wcl_tol,
            hold_mode=hold_mode,
            grade_filter=grade_filter,
            aggressive_short=aggressive_short,
            leverage=leverage,
            starting_balance=starting_balance,
        )
    else:
        sim = _simulate_hindsight(
            df=df,
            dcls=dcls,
            dchs=dchs,
            hold_mode=hold_mode,
            grade_filter=grade_filter,
            aggressive_short=aggressive_short,
            leverage=leverage,
            starting_balance=starting_balance,
        )

    # Enrich live status with latest forming bar & causal window countdowns
    last_dt = df.index[-1]
    last_row = df.iloc[-1]
    live_px = forming_bar["close"] if forming_bar else float(last_row["Close"])

    # Compute active window countdowns from latest anchors
    dcl_anchor = sim.get("dcl_anchor", dcls[-1]["date"] if dcls else anchor_ts)
    dch_anchor = sim.get("dch_anchor", dchs[-1]["date"] if dchs else anchor_ts)
    wcl_anchor = sim.get("wcl_anchor", wcls[-1]["date"] if wcls else anchor_ts)

    def _win_summary(anc: pd.Timestamp, lo_d: int, hi_d: int, tol: int) -> Dict[str, Any]:
        s0 = anc + timedelta(days=lo_d - tol)
        s1 = anc + timedelta(days=hi_d + tol)
        w0 = anc + timedelta(days=lo_d)
        w1 = anc + timedelta(days=hi_d)
        active = s0 <= last_dt <= s1
        return {
            "anchor": str(anc.date()),
            "window": f"{s0.date()} → {s1.date()}",
            "core": f"{w0.date()} → {w1.date()}",
            "active": active,
            "days_until": max(0, (s0 - last_dt).days),
            "days_left": max(0, (s1 - last_dt).days) if active else 0,
        }

    # Live 4-factor confluence checklist on latest bar
    dss_val = float(last_row["DSS"])
    dss_prev = float(df["DSS"].iloc[-2]) if len(df) > 1 else dss_val
    trig_val = float(last_row["DSS_Trigger"])
    trig_prev = float(df["DSS_Trigger"].iloc[-2]) if len(df) > 1 else trig_val
    sma10_val = float(last_row["SMA_10"]) if not np.isnan(last_row["SMA_10"]) else live_px
    sma20_val = float(last_row["SMA_20"]) if not np.isnan(last_row["SMA_20"]) else live_px
    atr14_val = float(last_row["ATR_14"]) if not np.isnan(last_row["ATR_14"]) else live_px * 0.03

    dcl_win = _win_summary(dcl_anchor, dcl_min, dcl_max, dcl_tol)
    dch_win = _win_summary(dch_anchor, dcl_min, dcl_max, dcl_tol)
    wcl_win = _win_summary(wcl_anchor, wcl_min_weeks * 7, wcl_max_weeks * 7, wcl_tol)

    live_status = {
        "last_closed_date": str(last_dt.date()),
        "last_close": float(last_row["Close"]),
        "live_price": live_px,
        "forming_bar": forming_bar,
        "regime": str(last_row["Regime"]),
        "dss": round(dss_val, 2),
        "dss_trigger": round(trig_val, 2),
        "sma_10": round(sma10_val, 2),
        "sma_20": round(sma20_val, 2),
        "atr_14": round(atr14_val, 2),
        "dcl_window": dcl_win,
        "dch_window": dch_win,
        "wcl_window": wcl_win,
        "active_trade": sim["active_trade"],
        "live_factors_long": {
            "In DCL Window": dcl_win["active"],
            "DSS Oversold Bullish": bool((dss_val > trig_val) and (dss_val <= 35.0 or dss_prev <= 30.0)),
            "Close > 10-SMA": bool(live_px > sma10_val),
            "Macro Bull Regime": str(last_row["Regime"]) == "BULL",
        },
        "live_factors_short": {
            "In DCH Window": dch_win["active"],
            "DSS Overbought Bearish": bool((dss_val < trig_val) and (dss_val >= 65.0 or dss_prev >= 70.0)),
            "Close < 10-SMA": bool(live_px < sma10_val),
            "WCL/Bear Alignment": (str(last_row["Regime"]) == "BEAR") or aggressive_short,
        },
    }

    return {
        "df": df,
        "dcls": dcls,
        "dchs": dchs,
        "wcls": wcls,
        "wchs": wchs,
        "trades_df": sim["trades_df"],
        "equity_df": sim["equity_df"],
        "metrics": sim["metrics"],
        "live_status": live_status,
    }


def _finalize_sim_outputs(
    df: pd.DataFrame,
    trades: List[Dict[str, Any]],
    equity_points: List[Tuple[pd.Timestamp, float]],
    starting_balance: float,
    active_trade: Optional[Dict[str, Any]],
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    trades_df = pd.DataFrame(trades)
    if equity_points:
        eq_df = pd.DataFrame(equity_points, columns=["timestamp", "equity"])
    else:
        eq_df = pd.DataFrame({"timestamp": [df.index[0], df.index[-1]], "equity": [starting_balance, starting_balance]})

    eq_df["peak_equity"] = eq_df["equity"].cummax()
    eq_df["drawdown_pct"] = ((eq_df["peak_equity"] - eq_df["equity"]) / eq_df["peak_equity"].replace(0, np.nan) * 100.0).fillna(0.0)

    final_eq = float(eq_df["equity"].iloc[-1])
    total_ret = (final_eq - starting_balance) / starting_balance * 100.0
    max_dd = float(eq_df["drawdown_pct"].max())

    bnh_ret = (float(df["Close"].iloc[-1]) - float(df["Close"].iloc[0])) / float(df["Close"].iloc[0]) * 100.0

    if not trades_df.empty:
        total_trades = len(trades_df)
        wins = trades_df[trades_df["realized_pnl_usd"] > 0]
        losses = trades_df[trades_df["realized_pnl_usd"] <= 0]
        wr = len(wins) / total_trades * 100.0
        gross_win = wins["realized_pnl_usd"].sum()
        gross_loss = abs(losses["realized_pnl_usd"].sum())
        pf = (gross_win / gross_loss) if gross_loss > 0 else (999.0 if gross_win > 0 else 0.0)
        avg_hold = float(trades_df["holding_days"].mean())
        longs = trades_df[trades_df["side"] == "LONG"]
        shorts = trades_df[trades_df["side"] == "SHORT"]
        long_wr = (longs["realized_pnl_usd"] > 0).mean() * 100.0 if len(longs) else 0.0
        short_wr = (shorts["realized_pnl_usd"] > 0).mean() * 100.0 if len(shorts) else 0.0
    else:
        total_trades = 0
        wr = pf = avg_hold = long_wr = short_wr = 0.0

    res = {
        "trades_df": trades_df,
        "equity_df": eq_df,
        "active_trade": active_trade,
        "metrics": {
            "starting_balance": starting_balance,
            "final_balance": final_eq,
            "total_return_pct": total_ret,
            "btc_bnh_return_pct": bnh_ret,
            "max_drawdown_pct": max_dd,
            "win_rate_pct": wr,
            "profit_factor": pf,
            "total_trades": total_trades,
            "avg_hold_days": avg_hold,
            "long_win_rate": long_wr,
            "short_win_rate": short_wr,
        },
    }
    if extra:
        res.update(extra)
    return res


def _simulate_hindsight(
    df: pd.DataFrame,
    dcls: List[Dict[str, Any]],
    dchs: List[Dict[str, Any]],
    hold_mode: str,
    grade_filter: str,
    aggressive_short: bool,
    leverage: float,
    starting_balance: float,
) -> Dict[str, Any]:
    """Fast hindsight simulation matching NautilusTrader BTCCycleStrategy rules."""
    entry_map: Dict[pd.Timestamp, List[Tuple[Dict[str, Any], str]]] = {}
    cycle_exit_map: Dict[pd.Timestamp, List[str]] = {}

    for d in dcls:
        if d["entry_date"] is not None:
            cycle_exit_map.setdefault(d["entry_date"], []).append("DCL")
            if _grade_ok(d["grade"], grade_filter):
                entry_map.setdefault(d["entry_date"], []).append((d, "LONG"))
    for d in dchs:
        if d["entry_date"] is not None:
            cycle_exit_map.setdefault(d["entry_date"], []).append("DCH")
            if _grade_ok(d["grade"], grade_filter):
                entry_map.setdefault(d["entry_date"], []).append((d, "SHORT"))

    equity = starting_balance
    fee_rate = 0.0004  # 4 bps Binance Futures taker fee
    pos: Optional[Dict[str, Any]] = None
    trades: List[Dict[str, Any]] = []
    eq_pts: List[Tuple[pd.Timestamp, float]] = []

    def _close(dt: pd.Timestamp, exit_px: float, reason: str) -> None:
        nonlocal equity, pos
        if pos is None:
            return
        ep = pos["entry_price"]
        qty = pos["qty"]
        gross = ((exit_px - ep) * qty) if pos["side"] == "LONG" else ((ep - exit_px) * qty)
        fees = (ep * qty + exit_px * qty) * fee_rate
        net = gross - fees
        equity = max(0.0, equity + net)
        ret_pct = ((exit_px - ep) / ep * 100.0) if pos["side"] == "LONG" else ((ep - exit_px) / ep * 100.0)
        trades.append({
            "trade_num": len(trades) + 1,
            "side": pos["side"],
            "cycle_type": pos["cycle_type"],
            "cycle_grade": pos["cycle_grade"],
            "wcl_confirmed": pos["wcl_confirmed"],
            "entry_date": str(pos["entry_dt"].date()),
            "entry_price": round(ep, 2),
            "stop_loss": round(pos["stop_loss"], 2),
            "take_profit": round(pos["take_profit"], 2),
            "risk_reward": round(abs(pos["take_profit"] - ep) / max(1.0, abs(ep - pos["stop_loss"])), 2),
            "exit_date": str(dt.date()),
            "exit_price": round(exit_px, 2),
            "exit_reason": reason,
            "realized_pnl_usd": round(net, 2),
            "return_pct": round(ret_pct, 2),
            "holding_days": max(1, (dt - pos["entry_dt"]).days),
        })
        pos = None

    for dt, row in df.iterrows():
        hi, lo, cl = float(row["High"]), float(row["Low"]), float(row["Close"])
        sma10 = float(row["SMA_10"]) if not np.isnan(row["SMA_10"]) else None
        sma20 = float(row["SMA_20"]) if not np.isnan(row["SMA_20"]) else None

        # 1. Manage open position
        if pos is not None:
            if pos["side"] == "LONG":
                if lo <= pos["stop_loss"]:
                    _close(dt, pos["stop_loss"], "Hard Stop-Loss")
                elif cl < pos["cycle_extreme"]:
                    _close(dt, cl, "Cycle Invalidation")
                elif hold_mode != "both":
                    if hi >= pos["take_profit"]:
                        _close(dt, pos["take_profit"], "Swing Take-Profit")
                    else:
                        if cl > pos["entry_price"]:
                            pos["favorable"] = True
                        if pos["favorable"] and sma20 is not None and cl < sma20:
                            _close(dt, cl, "Trailing MA(20)")
            else:
                if hi >= pos["stop_loss"]:
                    _close(dt, pos["stop_loss"], "Hard Stop-Loss")
                elif cl > pos["cycle_extreme"]:
                    _close(dt, cl, "Cycle Invalidation")
                elif hold_mode not in ("shorts_only", "both"):
                    if lo <= pos["take_profit"]:
                        _close(dt, pos["take_profit"], "Swing Take-Profit")
                    else:
                        if cl < pos["entry_price"]:
                            pos["favorable"] = True
                        trail_ma = sma10 if aggressive_short else sma20
                        if pos["favorable"] and trail_ma is not None and cl > trail_ma:
                            _close(dt, cl, f"Trailing MA({10 if aggressive_short else 20})")

        # 1b. Opposite cycle exit
        if pos is not None and dt in cycle_exit_map:
            exits = cycle_exit_map[dt]
            if pos["side"] == "SHORT" and hold_mode in ("shorts_only", "both") and "DCL" in exits:
                _close(dt, cl, "DCL Cycle Target")
            elif pos["side"] == "LONG" and hold_mode == "both" and "DCH" in exits:
                _close(dt, cl, "DCH Cycle Target")

        # 2. Entries
        if dt in entry_map and equity > 10.0:
            for cp, side in entry_map[dt]:
                if side == "LONG" and cp["regime"] != "BULL":
                    continue
                if side == "SHORT":
                    if not aggressive_short and cp["regime"] != "BEAR":
                        continue
                    if aggressive_short and cp["regime"] == "BULL" and not _grade_ok(cp["grade"], grade_filter):
                        continue
                if side == "LONG" and cl < cp["price"]:
                    continue
                if side == "SHORT" and cl > cp["price"]:
                    continue

                if pos is not None:
                    if pos["side"] == side:
                        if side == "LONG" and cp["initial_stop"] > pos["stop_loss"]:
                            pos["stop_loss"] = cp["initial_stop"]
                        elif side == "SHORT" and cp["initial_stop"] < pos["stop_loss"]:
                            pos["stop_loss"] = cp["initial_stop"]
                        continue
                    else:
                        _close(dt, cl, "Opposite Reversal")

                sl = cp["initial_stop"]
                tp = cp["preceding_swing"]
                if side == "LONG" and tp <= cl:
                    tp = cl + abs(cl - sl) * 2.0
                elif side == "SHORT" and tp >= cl:
                    tp = cl - abs(sl - cl) * 2.0

                qty = (equity * leverage) / cl
                pos = {
                    "side": side,
                    "entry_dt": dt,
                    "entry_date": str(dt.date()),
                    "entry_price": cl,
                    "qty": qty,
                    "stop_loss": sl,
                    "take_profit": tp,
                    "cycle_extreme": cp["price"],
                    "cycle_type": cp["cycle_type"],
                    "cycle_grade": cp["grade"],
                    "wcl_confirmed": cp["wcl_confirmed"],
                    "favorable": False,
                }

        eq_pts.append((dt, equity))

    return _finalize_sim_outputs(df, trades, eq_pts, starting_balance, pos)


def _simulate_causal(
    df: pd.DataFrame,
    anchor_ts: pd.Timestamp,
    dcl_min: int,
    dcl_max: int,
    dcl_tol: int,
    wcl_min_days: int,
    wcl_max_days: int,
    wcl_tol: int,
    hold_mode: str,
    grade_filter: str,
    aggressive_short: bool,
    leverage: float,
    starting_balance: float,
) -> Dict[str, Any]:
    """Fast strictly causal (zero look-ahead) simulation bar-by-bar."""
    def _mk_tr(is_high: bool, lo_d: int, hi_d: int, tol: int, ctype: str) -> Dict[str, Any]:
        return {
            "ctype": ctype, "is_high": is_high, "lo_d": lo_d, "hi_d": hi_d, "tol": tol,
            "anchor": anchor_ts, "cand_dt": None, "cand_px": None, "cand_atr": 0.0,
            "prec_swing": None, "win_hi": None, "win_lo": None, "triggered": False,
        }

    dcl_tr = _mk_tr(False, dcl_min, dcl_max, dcl_tol, "DCL")
    dch_tr = _mk_tr(True, dcl_min, dcl_max, dcl_tol, "DCH")
    wcl_tr = _mk_tr(False, wcl_min_days, wcl_max_days, wcl_tol, "WCL")
    wch_tr = _mk_tr(True, wcl_min_days, wcl_max_days, wcl_tol, "WCH")

    def _upd(tr: Dict[str, Any], dt: pd.Timestamp, hi: float, lo: float, atr: float) -> None:
        while dt > tr["anchor"] + timedelta(days=tr["hi_d"] + tr["tol"]):
            new_anc = tr["cand_dt"] if tr["cand_dt"] is not None else (tr["anchor"] + timedelta(days=tr["hi_d"]))
            tr.update({"anchor": new_anc, "cand_dt": None, "cand_px": None, "cand_atr": 0.0,
                       "prec_swing": None, "win_hi": None, "win_lo": None, "triggered": False})
        s0 = tr["anchor"] + timedelta(days=tr["lo_d"] - tr["tol"])
        s1 = tr["anchor"] + timedelta(days=tr["hi_d"] + tr["tol"])
        if s0 <= dt <= s1:
            tr["win_hi"] = hi if tr["win_hi"] is None else max(tr["win_hi"], hi)
            tr["win_lo"] = lo if tr["win_lo"] is None else min(tr["win_lo"], lo)
            if not tr["is_high"]:
                if tr["cand_px"] is None or lo < tr["cand_px"]:
                    tr.update({"cand_dt": dt, "cand_px": lo, "cand_atr": atr, "prec_swing": tr["win_hi"], "triggered": False})
            else:
                if tr["cand_px"] is None or hi > tr["cand_px"]:
                    tr.update({"cand_dt": dt, "cand_px": hi, "cand_atr": atr, "prec_swing": tr["win_lo"], "triggered": False})

    def _eval_conf(tr: Dict[str, Any], idx: int, dt: pd.Timestamp, w_tr: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if tr["cand_dt"] is None or tr["triggered"]:
            return None
        days_since = (dt - tr["cand_dt"]).days
        if days_since < 1 or days_since > 3:
            return None
        cl = float(df["Close"].iloc[idx])
        s10 = float(df["SMA_10"].iloc[idx]) if not np.isnan(df["SMA_10"].iloc[idx]) else cl
        post = df.loc[tr["cand_dt"]:dt].iloc[1:]
        if len(post) > 0:
            if (not tr["is_high"] and (post["Close"] < tr["cand_px"]).any()) or (tr["is_high"] and (post["Close"] > tr["cand_px"]).any()):
                return None

        c_loc = df.index.get_loc(tr["cand_dt"])
        dss_cross = False
        dss_today = False
        for i in range(max(1, c_loc - 1), idx + 1):
            dn, dp = df["DSS"].iloc[i], df["DSS"].iloc[i - 1]
            tn, tp = df["DSS_Trigger"].iloc[i], df["DSS_Trigger"].iloc[i - 1]
            if (not tr["is_high"] and dn > tn and dp <= tp and (dn <= 30.0 or dp <= 30.0)) or (
                tr["is_high"] and dn < tn and dp >= tp and (dn >= 70.0 or dp >= 70.0)
            ):
                dss_cross = True
                if i == idx:
                    dss_today = True

        sma_recl = (cl < s10) if tr["is_high"] else (cl > s10)
        if not (dss_today or sma_recl):
            return None

        w0 = tr["anchor"] + timedelta(days=tr["lo_d"])
        w1 = tr["anchor"] + timedelta(days=tr["hi_d"])
        in_win = bool(w0 <= tr["cand_dt"] <= w1)
        score = int(dss_cross) + int(sma_recl) + int(in_win) + 1
        grade = "Strong" if score >= 3 else ("Moderate" if score == 2 else "Weak")
        ws0 = w_tr["anchor"] + timedelta(days=w_tr["lo_d"] - w_tr["tol"])
        ws1 = w_tr["anchor"] + timedelta(days=w_tr["hi_d"] + w_tr["tol"])
        wcl_conf = bool(ws0 <= dt <= ws1)
        atr = tr["cand_atr"] if tr["cand_atr"] > 0 else cl * 0.03
        sl = (tr["cand_px"] + 2.0 * atr) if tr["is_high"] else (tr["cand_px"] - 2.0 * atr)
        tp = tr["prec_swing"]
        if not tr["is_high"] and (tp is None or tp <= cl):
            tp = cl + abs(cl - sl) * 2.0
        elif tr["is_high"] and (tp is None or tp >= cl):
            tp = cl - abs(sl - cl) * 2.0
        return {
            "cycle_type": tr["ctype"], "price": tr["cand_px"], "entry_price": cl,
            "stop_loss": sl, "take_profit": tp, "grade": grade, "score": score,
            "wcl_confirmed": wcl_conf, "regime": str(df["Regime"].iloc[idx]),
        }

    equity = starting_balance
    fee_rate = 0.0004
    pos: Optional[Dict[str, Any]] = None
    trades: List[Dict[str, Any]] = []
    eq_pts: List[Tuple[pd.Timestamp, float]] = []

    def _close(dt: pd.Timestamp, exit_px: float, reason: str) -> None:
        nonlocal equity, pos
        if pos is None:
            return
        ep, qty = pos["entry_price"], pos["qty"]
        gross = ((exit_px - ep) * qty) if pos["side"] == "LONG" else ((ep - exit_px) * qty)
        fees = (ep * qty + exit_px * qty) * fee_rate
        net = gross - fees
        equity = max(0.0, equity + net)
        ret_pct = ((exit_px - ep) / ep * 100.0) if pos["side"] == "LONG" else ((ep - exit_px) / ep * 100.0)
        trades.append({
            "trade_num": len(trades) + 1,
            "side": pos["side"],
            "cycle_type": pos["cycle_type"],
            "cycle_grade": pos["cycle_grade"],
            "wcl_confirmed": pos["wcl_confirmed"],
            "entry_date": str(pos["entry_dt"].date()),
            "entry_price": round(ep, 2),
            "stop_loss": round(pos["stop_loss"], 2),
            "take_profit": round(pos["take_profit"], 2),
            "risk_reward": round(abs(pos["take_profit"] - ep) / max(1.0, abs(ep - pos["stop_loss"])), 2),
            "exit_date": str(dt.date()),
            "exit_price": round(exit_px, 2),
            "exit_reason": reason,
            "realized_pnl_usd": round(net, 2),
            "return_pct": round(ret_pct, 2),
            "holding_days": max(1, (dt - pos["entry_dt"]).days),
        })
        pos = None

    for idx, (dt, row) in enumerate(df.iterrows()):
        hi, lo, cl = float(row["High"]), float(row["Low"]), float(row["Close"])
        sma10 = float(row["SMA_10"]) if not np.isnan(row["SMA_10"]) else None
        sma20 = float(row["SMA_20"]) if not np.isnan(row["SMA_20"]) else None
        atr = float(row["ATR_14"]) if not np.isnan(row["ATR_14"]) else cl * 0.03

        if pos is not None:
            if pos["side"] == "LONG":
                if lo <= pos["stop_loss"]:
                    _close(dt, pos["stop_loss"], "Hard Stop-Loss")
                elif cl < pos["cycle_extreme"]:
                    _close(dt, cl, "Cycle Invalidation")
                elif hold_mode != "both":
                    if hi >= pos["take_profit"]:
                        _close(dt, pos["take_profit"], "Swing Take-Profit")
                    else:
                        if cl > pos["entry_price"]:
                            pos["favorable"] = True
                        if pos["favorable"] and sma20 is not None and cl < sma20:
                            _close(dt, cl, "Trailing MA(20)")
            else:
                if hi >= pos["stop_loss"]:
                    _close(dt, pos["stop_loss"], "Hard Stop-Loss")
                elif cl > pos["cycle_extreme"]:
                    _close(dt, cl, "Cycle Invalidation")
                elif hold_mode not in ("shorts_only", "both"):
                    if lo <= pos["take_profit"]:
                        _close(dt, pos["take_profit"], "Swing Take-Profit")
                    else:
                        if cl < pos["entry_price"]:
                            pos["favorable"] = True
                        trail_ma = sma10 if aggressive_short else sma20
                        if pos["favorable"] and trail_ma is not None and cl > trail_ma:
                            _close(dt, cl, f"Trailing MA({10 if aggressive_short else 20})")

        if dt >= anchor_ts and idx >= 25:
            _upd(dcl_tr, dt, hi, lo, atr)
            _upd(dch_tr, dt, hi, lo, atr)
            _upd(wcl_tr, dt, hi, lo, atr)
            _upd(wch_tr, dt, hi, lo, atr)

            dcl_c = _eval_conf(dcl_tr, idx, dt, wcl_tr)
            dch_c = _eval_conf(dch_tr, idx, dt, wch_tr)

            if pos is not None:
                if pos["side"] == "SHORT" and hold_mode in ("shorts_only", "both") and dcl_c is not None:
                    _close(dt, cl, "DCL Cycle Target")
                elif pos["side"] == "LONG" and hold_mode == "both" and dch_c is not None:
                    _close(dt, cl, "DCH Cycle Target")

            if dcl_c is not None and equity > 10.0:
                dcl_tr["triggered"] = True
                if dcl_c["regime"] == "BULL" and _grade_ok(dcl_c["grade"], grade_filter):
                    if pos is not None and pos["side"] == "SHORT":
                        _close(dt, cl, "Reversed on DCL")
                    if pos is None:
                        pos = {
                            "side": "LONG", "entry_dt": dt, "entry_date": str(dt.date()),
                            "entry_price": cl, "qty": (equity * leverage) / cl,
                            "stop_loss": dcl_c["stop_loss"], "take_profit": dcl_c["take_profit"],
                            "cycle_extreme": dcl_c["price"], "cycle_type": "DCL",
                            "cycle_grade": dcl_c["grade"], "wcl_confirmed": dcl_c["wcl_confirmed"],
                            "favorable": False,
                        }

            if dch_c is not None and equity > 10.0:
                dch_tr["triggered"] = True
                s_ok = (dch_c["regime"] == "BEAR" and _grade_ok(dch_c["grade"], grade_filter)) or (
                    aggressive_short and dch_c["regime"] == "BULL" and _grade_ok(dch_c["grade"], grade_filter)
                )
                if s_ok:
                    if pos is not None and pos["side"] == "LONG":
                        _close(dt, cl, "Reversed on DCH")
                    if pos is None:
                        pos = {
                            "side": "SHORT", "entry_dt": dt, "entry_date": str(dt.date()),
                            "entry_price": cl, "qty": (equity * leverage) / cl,
                            "stop_loss": dch_c["stop_loss"], "take_profit": dch_c["take_profit"],
                            "cycle_extreme": dch_c["price"], "cycle_type": "DCH",
                            "cycle_grade": dch_c["grade"], "wcl_confirmed": dch_c["wcl_confirmed"],
                            "favorable": False,
                        }

        eq_pts.append((dt, equity))

    return _finalize_sim_outputs(
        df, trades, eq_pts, starting_balance, pos,
        extra={"dcl_anchor": dcl_tr["anchor"], "dch_anchor": dch_tr["anchor"], "wcl_anchor": wcl_tr["anchor"]},
    )
