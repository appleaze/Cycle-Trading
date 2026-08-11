import pytest
import pandas as pd
import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from confluence import (
    score_dcl_confluence, TRADEABLE_THRESHOLD, STRONG_THRESHOLD,
    MODERATE_THRESHOLD, FACTOR_LABELS, calculate_confluence_scores,
    find_latest_active_cycle, compute_weekly_dataframe, compute_weekly_atr,
    _calculate_atr, DEFAULT_ATR_MULTIPLIER_MAP,
)


def make_df(
    n=35,
    dss_cross_at_low=True,
    dss_val_at_low=20.0,
    volume_at_low=2000.0,
    base_volume=1000.0,
    macro='Bullish (3.0 Yrs)',
    close_above_sma=True,
):
    """35-row DataFrame; row 29 (2023-01-30) is the DCL date with subsequent bars for SMA confirmation."""
    dates = pd.date_range('2023-01-01', periods=n)
    closes = [100.0] * 30 + ([105.0, 108.0, 110.0, 112.0, 115.0] if close_above_sma else [90.0] * 5)
    dss_crosses = [False] * n
    dss_vals = [50.0] * n
    volumes = [base_volume] * n

    if dss_cross_at_low:
        dss_crosses[29] = True  # at Jan 30
        dss_vals[29] = dss_val_at_low

    volumes[29] = volume_at_low

    df = pd.DataFrame({
        'Open':  [100.0] * n,
        'High':  [120.0] * n,
        'Low':   [95.0] * n,
        'Close': closes,
        'Volume': volumes,
        'DSS': dss_vals,
        'DSS_Bullish_Cross': dss_crosses,
        'Macro_Phase': [macro] * n,
    }, index=dates)
    df['SMA_10'] = df['Close'].rolling(10, min_periods=1).mean()
    return df


def make_dcl(
    low_date='2023-01-30',
    low_price=95.0,
    peak_date=None,
    window_start='2023-01-25',
    window_end='2023-02-05',
    invalidated=False,
    regime='Bull',
):
    return {
        'low_date': pd.Timestamp(low_date),
        'low_price': float(low_price),
        'peak_date': pd.Timestamp(peak_date) if peak_date else None,
        'window_start': pd.Timestamp(window_start),
        'window_end': pd.Timestamp(window_end),
        'invalidated': invalidated,
        'regime': regime,
        'cycle_num': 1,
    }


def make_next_dcl(low_date='2023-03-15'):
    return {
        'low_date': pd.Timestamp(low_date),
        'low_price': 90.0,
        'peak_date': None,
        'window_start': pd.Timestamp('2023-03-10'),
        'window_end': pd.Timestamp('2023-03-20'),
        'invalidated': False,
        'regime': 'Bull',
        'cycle_num': 2,
    }


# --- score tests ---

def test_all_factors_true_gives_max_score():
    df = make_df()
    dcl = make_dcl(peak_date='2023-02-23')
    next_dcl = make_next_dcl('2023-03-15')
    result = score_dcl_confluence(dcl, df, [dcl, next_dcl], 30.0, 10.0)
    assert result['score'] == 4
    assert result['max_score'] == 4
    assert result['grade'] == 'Strong'
    assert result['tradeable'] is True


def test_score_threshold_constants():
    assert TRADEABLE_THRESHOLD == 3
    assert STRONG_THRESHOLD == 3
    assert MODERATE_THRESHOLD == 2


def test_dss_no_crossover_reduces_score():
    df = make_df(dss_cross_at_low=False)
    dcl = make_dcl(peak_date='2023-02-23')
    next_dcl = make_next_dcl('2023-03-15')
    result = score_dcl_confluence(dcl, df, [dcl, next_dcl], 30.0, 10.0)
    assert result['factors']['dss_oversold_cross'] is False
    assert result['score'] == 3


def test_close_below_10sma_reduces_score():
    df = make_df(close_above_sma=False)
    dcl = make_dcl(peak_date='2023-02-23')
    next_dcl = make_next_dcl('2023-03-15')
    result = score_dcl_confluence(dcl, df, [dcl, next_dcl], 30.0, 10.0)
    assert result['factors']['close_above_10sma'] is False
    assert result['score'] == 3


def test_low_outside_window_reduces_score():
    df = make_df()
    dcl = make_dcl(window_start='2023-02-05', window_end='2023-02-15', peak_date='2023-02-23')
    next_dcl = make_next_dcl('2023-03-15')
    result = score_dcl_confluence(dcl, df, [dcl, next_dcl], 30.0, 10.0)
    assert result['factors']['in_window'] is False
    assert result['score'] == 3


def test_invalidated_reduces_score():
    df = make_df()
    dcl = make_dcl(invalidated=True, peak_date='2023-02-23')
    next_dcl = make_next_dcl('2023-03-15')
    result = score_dcl_confluence(dcl, df, [dcl, next_dcl], 30.0, 10.0)
    assert result['factors']['not_invalidated'] is False
    assert result['score'] == 3


def test_weak_grade_when_score_below_2():
    df = make_df(dss_cross_at_low=False, close_above_sma=False)
    dcl = make_dcl(
        window_start='2023-02-05', window_end='2023-02-15',
        invalidated=True, regime='Bear',
    )
    result = score_dcl_confluence(dcl, df, [dcl], 30.0, 10.0)
    assert result['score'] == 0
    assert result['grade'] == 'Weak'
    assert result['tradeable'] is False


def test_moderate_grade_score_2():
    df = make_df(dss_cross_at_low=True, close_above_sma=False)
    dcl = make_dcl(window_start='2023-02-05', window_end='2023-02-15', invalidated=False)
    result = score_dcl_confluence(dcl, df, [dcl], 30.0, 10.0)
    assert result['score'] == 2
    assert result['grade'] == 'Moderate'


# --- risk/reward & stop loss tests ---

def test_upside_target_bull_regime():
    df = make_df()
    dcl = make_dcl(low_price=100.0, regime='Bull')
    result = score_dcl_confluence(dcl, df, [dcl], avg_gain_bull=30.0, avg_gain_bear=10.0)
    assert abs(result['upside_target'] - 130.0) < 0.01
    assert abs(result['potential_gain_pct'] - 30.0) < 0.01


def test_upside_target_bear_regime():
    df = make_df(macro='Bearish (1.0 Yrs)')
    dcl = make_dcl(low_price=100.0, regime='Bear')
    result = score_dcl_confluence(dcl, df, [dcl], avg_gain_bull=30.0, avg_gain_bear=10.0)
    assert abs(result['upside_target'] - 110.0) < 0.01


def test_downside_stop_fixed_when_no_atr():
    df = make_df()
    dcl = make_dcl(low_price=100.0)
    result = score_dcl_confluence(dcl, df, [dcl], 30.0, 10.0, use_atr_stop=False)
    assert abs(result['downside_stop'] - 98.5) < 0.01
    assert abs(result['potential_loss_pct'] - 1.5) < 0.01


def test_atr_5_to_10_multiplier_by_grade():
    n = 35
    dates = pd.date_range('2023-01-01', periods=n)
    # High 102, Low 98 -> TR = 4, ATR = 4
    df = pd.DataFrame({
        'Open': [100.0] * n,
        'High': [102.0] * n,
        'Low': [98.0] * n,
        'Close': [100.0] * n,
        'Volume': [1000] * n,
        'DSS': [20.0] * n,
        'DSS_Bullish_Cross': [True] * n,
        'SMA_10': [99.0] * n,
        'Macro_Phase': ['Bullish'] * n,
    }, index=dates)

    # Strong grade -> 5.0 * ATR = 20 distance -> stop = 100 - 20 = 80
    dcl_strong = make_dcl(low_price=100.0, window_start='2023-01-01', window_end='2023-02-15')
    res_strong = score_dcl_confluence(dcl_strong, df, [dcl_strong], 30.0, 10.0, use_atr_stop=True)
    assert res_strong['grade'] == 'Strong'
    assert res_strong['atr_mult'] == 5.0
    assert abs(res_strong['downside_stop'] - 80.0) < 0.01

    # Weak grade -> 10.0 * ATR = 40 distance -> stop = 100 - 40 = 60
    dcl_weak = make_dcl(low_price=100.0, window_start='2023-05-01', window_end='2023-05-15', invalidated=True)
    df_weak = make_df(dss_cross_at_low=False, close_above_sma=False)
    df_weak['High'] = 102.0
    df_weak['Low'] = 98.0
    res_weak = score_dcl_confluence(dcl_weak, df_weak, [dcl_weak], 30.0, 10.0, use_atr_stop=True)
    assert res_weak['grade'] == 'Weak'
    assert res_weak['atr_mult'] == 10.0
    assert abs(res_weak['downside_stop'] - 60.0) < 0.01


def test_weekly_atr_computation():
    dates = pd.date_range('2023-01-01', periods=100)
    df = pd.DataFrame({
        'Open': [100.0] * 100,
        'High': [110.0] * 100,
        'Low': [90.0] * 100,
        'Close': [105.0] * 100,
        'Volume': [1000] * 100,
    }, index=dates)
    df_w = compute_weekly_dataframe(df)
    assert not df_w.empty
    assert len(df_w) < len(df)
    w_atr = compute_weekly_atr(df, 14)
    assert len(w_atr) == len(df)
    assert (w_atr > 0).all()


def test_find_latest_active_cycle():
    c_empty = {'low_date': None, 'cycle_num': 1}
    c_valid1 = {'low_date': pd.Timestamp('2023-01-10'), 'cycle_num': 2}
    c_valid2 = {'low_date': pd.Timestamp('2023-01-20'), 'cycle_num': 3}
    c_projected = {'low_date': None, 'cycle_num': 4}

    assert find_latest_active_cycle([c_empty]) is None
    assert find_latest_active_cycle([c_valid1, c_projected])['cycle_num'] == 2
    assert find_latest_active_cycle([c_valid1, c_valid2, c_projected])['cycle_num'] == 3


def test_calculate_confluence_scores():
    df = make_df()
    dcl1 = make_dcl(low_date='2023-01-30', peak_date='2023-02-23', invalidated=False)
    dcl1['max_gain_pct'] = 25.0
    dcl1['ongoing'] = False

    dcl2 = make_next_dcl('2023-03-15')
    dcl2['max_gain_pct'] = 10.0
    dcl2['ongoing'] = False

    scores = calculate_confluence_scores([dcl1, dcl2], df, use_atr_stop=False)
    assert len(scores) == 2
    assert scores[1]['score'] == 4
    assert abs(scores[1]['potential_gain_pct'] - 17.5) < 0.01
