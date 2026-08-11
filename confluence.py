import pandas as pd
import numpy as np

TRADEABLE_THRESHOLD = 3
STRONG_THRESHOLD = 3
MODERATE_THRESHOLD = 2

FACTOR_LABELS = {
    'dss_oversold_cross': 'DSS Oversold Bottom Cross (<=30)',
    'close_above_10sma':  '1-3 Closes Above 10 SMA',
    'in_window':          'Low Within Cycle Window',
    'not_invalidated':    'Cycle Not Invalidated',
}

DEFAULT_ATR_MULTIPLIER_MAP = {
    'Strong': 5.0,
    'Moderate': 7.5,
    'Weak': 10.0,
}


def _calculate_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Calculate standard Average True Range (ATR)."""
    if 'High' not in df.columns or 'Low' not in df.columns or 'Close' not in df.columns:
        return pd.Series(0.0, index=df.index)
    high_low = df['High'] - df['Low']
    high_close_prev = (df['High'] - df['Close'].shift(1)).abs()
    low_close_prev = (df['Low'] - df['Close'].shift(1)).abs()
    tr = pd.concat([high_low, high_close_prev, low_close_prev], axis=1).max(axis=1)
    atr = tr.rolling(window=period, min_periods=1).mean()
    return atr


def compute_weekly_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Resample daily OHLCV DataFrame to weekly (ending Friday)."""
    if df.empty:
        return pd.DataFrame()
    agg_dict = {
        'Open': 'first',
        'High': 'max',
        'Low': 'min',
        'Close': 'last',
        'Volume': 'sum',
    }
    agg_dict = {k: v for k, v in agg_dict.items() if k in df.columns}
    df_w = df.resample('W-FRI').agg(agg_dict).dropna(subset=['Close'] if 'Close' in df.columns else None)
    return df_w


def compute_weekly_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Calculate ATR(14) on weekly resampled candles and map back to date index."""
    df_w = compute_weekly_dataframe(df)
    if df_w.empty:
        return pd.Series(0.0, index=df.index)
    atr_w = _calculate_atr(df_w, period=period)
    # Reindex/forward fill to daily dates if queried with daily timestamps
    atr_daily_mapped = atr_w.reindex(df.index, method='ffill').bfill()
    return atr_daily_mapped


def score_dcl_confluence(
    dcl: dict,
    df: pd.DataFrame,
    all_daily_cycles: list,
    avg_gain_bull: float,
    avg_gain_bear: float,
    stop_pct: float = 1.5,
    use_atr_stop: bool = True,
    atr_multiplier_map: dict = None,
    atr_multiplier: float = None,
    is_weekly: bool = False,
) -> dict:
    """
    Score a cycle low based on technical confluence factors and calculate
    low-anchored downside stops using 5-10 * ATR(14) based on confluence grade.
    """
    low_date = dcl['low_date']
    low_price = float(dcl['low_price'])
    factors = {}

    # 1. DSS Bullish Crossover in oversold bottom territory (<=30) within [-1, +3] days/bars around low_date
    if 'DSS_Bullish_Cross' in df.columns and low_date in df.index:
        try:
            date_idx = df.index.get_loc(low_date)
            start_idx = max(0, date_idx - 1)
            end_idx = min(len(df) - 1, date_idx + 3)
            window_cross = df['DSS_Bullish_Cross'].iloc[start_idx:end_idx + 1]
            if window_cross.any():
                if 'DSS' in df.columns:
                    dss_sub = df['DSS'].iloc[start_idx:end_idx + 1]
                    factors['dss_oversold_cross'] = bool((dss_sub <= 30).any())
                else:
                    factors['dss_oversold_cross'] = True
            else:
                factors['dss_oversold_cross'] = False
        except (KeyError, IndexError):
            factors['dss_oversold_cross'] = False
    else:
        factors['dss_oversold_cross'] = False

    # 2. 1 to 3 candle closes above 10 SMA after the low
    if 'Close' in df.columns and low_date in df.index:
        try:
            sma_10 = df['SMA_10'] if 'SMA_10' in df.columns else df['Close'].rolling(10, min_periods=1).mean()
            date_idx = df.index.get_loc(low_date)
            after_start = min(len(df) - 1, date_idx + 1)
            after_end = min(len(df) - 1, date_idx + 3)
            if after_start <= after_end and after_start < len(df):
                closes_above = (df['Close'].iloc[after_start:after_end + 1] > sma_10.iloc[after_start:after_end + 1])
                factors['close_above_10sma'] = bool(closes_above.any())
            else:
                factors['close_above_10sma'] = False
        except (KeyError, IndexError):
            factors['close_above_10sma'] = False
    else:
        factors['close_above_10sma'] = False

    # 3. Cycle timing (low formed within the cycle window)
    factors['in_window'] = (
        pd.Timestamp(dcl['window_start']) <= pd.Timestamp(low_date) <= pd.Timestamp(dcl['window_end'])
    )

    # 4. Invalidation
    factors['not_invalidated'] = not dcl.get('invalidated', False)

    score = sum(1 for v in factors.values() if v)

    if score >= STRONG_THRESHOLD:
        grade = 'Strong'
    elif score >= MODERATE_THRESHOLD:
        grade = 'Moderate'
    else:
        grade = 'Weak'

    regime = dcl.get('regime', 'Bull')
    avg_gain = avg_gain_bull if regime == 'Bull' else avg_gain_bear
    upside_target = low_price * (1.0 + avg_gain / 100.0)

    # Determine ATR value at low date
    atr_col = 'ATR_14_W' if is_weekly else 'ATR_14'
    atr_val = 0.0
    if atr_col in df.columns and low_date in df.index:
        try:
            atr_val = float(df.loc[low_date, atr_col])
        except (KeyError, ValueError):
            atr_val = 0.0
    elif 'High' in df.columns and 'Low' in df.columns and 'Close' in df.columns:
        if is_weekly:
            w_atr_series = compute_weekly_atr(df, 14)
            atr_val = float(w_atr_series.get(low_date, 0.0))
        else:
            atr_series = _calculate_atr(df, 14)
            atr_val = float(atr_series.get(low_date, 0.0))

    # Determine ATR Multiplier according to confluence (5-10 * ATR)
    mult_map = atr_multiplier_map or DEFAULT_ATR_MULTIPLIER_MAP
    if atr_multiplier is not None:
        selected_mult = float(atr_multiplier)
    else:
        selected_mult = float(mult_map.get(grade, 10.0))

    # Calculate low-anchored stop loss
    if use_atr_stop and atr_val > 0 and low_price > 0:
        stop_distance = selected_mult * atr_val
        downside_stop = max(0.0, low_price - stop_distance)
        stop_val_pct = (stop_distance / low_price) * 100.0
    else:
        selected_mult = 0.0
        downside_stop = low_price * (1.0 - stop_pct / 100.0)
        stop_val_pct = stop_pct

    risk_reward = avg_gain / stop_val_pct if stop_val_pct > 0 else 0.0

    return {
        'score': score,
        'max_score': len(factors),
        'factors': factors,
        'grade': grade,
        'tradeable': score >= TRADEABLE_THRESHOLD,
        'low_price': low_price,
        'low_date': low_date,
        'atr_14': atr_val,
        'atr_mult': selected_mult,
        'upside_target': upside_target,
        'downside_stop': downside_stop,
        'risk_reward': risk_reward,
        'potential_gain_pct': avg_gain,
        'potential_loss_pct': stop_val_pct,
    }


def find_next_low_date(cycle: dict, all_cycles: list):
    """Return the low_date of the first cycle whose low_date > this cycle's."""
    ref = pd.Timestamp(cycle['low_date'])
    future = [
        c for c in all_cycles
        if c.get('low_date') is not None and pd.Timestamp(c['low_date']) > ref
    ]
    return min(future, key=lambda c: pd.Timestamp(c['low_date']))['low_date'] if future else None


def calculate_confluence_scores(
    cycles: list,
    df: pd.DataFrame,
    stop_pct: float = 1.5,
    use_atr_stop: bool = True,
    atr_multiplier_map: dict = None,
    atr_multiplier: float = None,
    is_weekly: bool = False,
) -> dict:
    """Helper to compute global avg gains and run confluence scoring for a list of cycles."""
    completed_bull = [
        c['max_gain_pct'] for c in cycles
        if c['low_date'] is not None and c.get('regime') == 'Bull' and not c.get('ongoing', False)
    ]
    completed_bear = [
        c['max_gain_pct'] for c in cycles
        if c['low_date'] is not None and c.get('regime') == 'Bear' and not c.get('ongoing', False)
    ]
    avg_gain_bull = float(np.mean(completed_bull)) if completed_bull else 0.0
    avg_gain_bear = float(np.mean(completed_bear)) if completed_bear else 0.0

    # Precalculate ATR once for the whole DataFrame to avoid N*N operations
    if use_atr_stop and 'High' in df.columns and 'Low' in df.columns and 'Close' in df.columns:
        df = df.copy()
        if is_weekly:
            if 'ATR_14_W' not in df.columns:
                df['ATR_14_W'] = compute_weekly_atr(df, 14)
        else:
            if 'ATR_14' not in df.columns:
                df['ATR_14'] = _calculate_atr(df, 14)

    return {
        c['cycle_num']: score_dcl_confluence(
            c, df, cycles, avg_gain_bull, avg_gain_bear,
            stop_pct=stop_pct,
            use_atr_stop=use_atr_stop,
            atr_multiplier_map=atr_multiplier_map,
            atr_multiplier=atr_multiplier,
            is_weekly=is_weekly,
        )
        for c in cycles if c['low_date'] is not None
    }


def find_latest_active_cycle(cycles: list) -> dict | None:
    """Helper to find the latest active cycle (which has a confirmed low_date)."""
    for cyc in reversed(cycles):
        if cyc['low_date'] is not None:
            return cyc
    return None
