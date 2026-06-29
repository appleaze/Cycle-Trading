import pandas as pd
import numpy as np

TRADEABLE_THRESHOLD = 5
STRONG_THRESHOLD = 5
MODERATE_THRESHOLD = 3

FACTOR_LABELS = {
    'rsi_oversold':     'RSI < 40 (Oversold)',
    'stoch_oversold':   'StochRSI K < 0.25',
    'in_window':        'Low Within Expected Window',
    'bullish_macro':    'Bullish Macro Phase',
    'volume_spike':     'Volume Spike (>1.5x 20d Avg)',
    'right_translated': 'Right-Translated Cycle',
    'not_invalidated':  'Cycle Not Invalidated',
}


def score_dcl_confluence(
    dcl: dict,
    df: pd.DataFrame,
    all_daily_cycles: list,
    avg_gain_bull: float,
    avg_gain_bear: float,
    stop_pct: float = 1.5,
) -> dict:
    low_date = dcl['low_date']
    low_price = float(dcl['low_price'])
    factors = {}

    rsi = _safe_get(df, low_date, 'RSI', 50.0)
    factors['rsi_oversold'] = float(rsi) < 40.0

    stoch_k = _safe_get(df, low_date, 'StochRSI_K', 1.0)
    factors['stoch_oversold'] = float(stoch_k) < 0.25

    factors['in_window'] = (
        pd.Timestamp(dcl['window_start']) <= pd.Timestamp(low_date) <= pd.Timestamp(dcl['window_end'])
    )

    macro = str(_safe_get(df, low_date, 'Macro_Phase', ''))
    factors['bullish_macro'] = 'Bullish' in macro

    if 'Volume' in df.columns and df['Volume'].sum() > 0:
        vol_at_low = float(_safe_get(df, low_date, 'Volume', 0.0))
        vol_avg = float(df['Volume'].rolling(20, min_periods=1).mean().get(low_date, 0.0))
        factors['volume_spike'] = vol_avg > 0 and vol_at_low > 1.5 * vol_avg
    else:
        factors['volume_spike'] = False

    next_low_date = _find_next_dcl_date(dcl, all_daily_cycles)
    peak_date = dcl.get('peak_date')
    if peak_date is not None and next_low_date is not None:
        cycle_len = (pd.Timestamp(next_low_date) - pd.Timestamp(low_date)).days
        peak_offset = (pd.Timestamp(peak_date) - pd.Timestamp(low_date)).days
        factors['right_translated'] = cycle_len > 0 and peak_offset > cycle_len / 2
    else:
        factors['right_translated'] = False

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
    downside_stop = low_price * (1.0 - stop_pct / 100.0)
    risk_reward = avg_gain / stop_pct if stop_pct > 0 else 0.0

    return {
        'score': score,
        'max_score': len(factors),
        'factors': factors,
        'grade': grade,
        'tradeable': score >= TRADEABLE_THRESHOLD,
        'upside_target': upside_target,
        'downside_stop': downside_stop,
        'risk_reward': risk_reward,
        'potential_gain_pct': avg_gain,
        'potential_loss_pct': stop_pct,
    }


def _safe_get(df: pd.DataFrame, date, col: str, default):
    try:
        val = df.loc[date, col]
        return default if pd.isna(val) else val
    except KeyError:
        return default


def _find_next_dcl_date(dcl: dict, all_daily_cycles: list):
    dcl_date = pd.Timestamp(dcl['low_date'])
    future = [
        c for c in all_daily_cycles
        if c.get('low_date') is not None and pd.Timestamp(c['low_date']) > dcl_date
    ]
    return min(future, key=lambda c: pd.Timestamp(c['low_date']))['low_date'] if future else None
