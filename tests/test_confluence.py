import pytest
import pandas as pd
import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from confluence import (
    score_dcl_confluence, TRADEABLE_THRESHOLD, STRONG_THRESHOLD,
    MODERATE_THRESHOLD, FACTOR_LABELS,
)


def make_df(
    n=30,
    rsi_at_end=35.0,
    stoch_k_at_end=0.15,
    volume_at_end=2000.0,
    base_volume=1000.0,
    macro='Bullish (3.0 Yrs)',
):
    """30-row DataFrame; the last row is the DCL date."""
    dates = pd.date_range('2023-01-01', periods=n)
    df = pd.DataFrame({
        'Open':  [100.0] * n,
        'High':  [105.0] * n,
        'Low':   [95.0] * n,
        'Close': [102.0] * n,
        'Volume': [base_volume] * (n - 1) + [volume_at_end],
        'RSI': [50.0] * (n - 1) + [rsi_at_end],
        'StochRSI_K': [0.5] * (n - 1) + [stoch_k_at_end],
        'Macro_Phase': [macro] * n,
    }, index=dates)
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
    df = make_df()  # rsi=35, stoch=0.15, volume spike, bullish macro
    # low=2023-01-30, next=2023-03-15 → cycle=44d, peak at day 24 (>22) → right-translated
    dcl = make_dcl(peak_date='2023-02-23')
    next_dcl = make_next_dcl('2023-03-15')
    result = score_dcl_confluence(dcl, df, [dcl, next_dcl], 30.0, 10.0)
    assert result['score'] == 7
    assert result['max_score'] == 7
    assert result['grade'] == 'Strong'
    assert result['tradeable'] is True


def test_score_threshold_constants():
    assert TRADEABLE_THRESHOLD == 5
    assert STRONG_THRESHOLD == 5
    assert MODERATE_THRESHOLD == 3


def test_rsi_not_oversold_reduces_score():
    df = make_df(rsi_at_end=45.0)
    dcl = make_dcl(peak_date='2023-02-23')
    next_dcl = make_next_dcl('2023-03-15')
    result = score_dcl_confluence(dcl, df, [dcl, next_dcl], 30.0, 10.0)
    assert result['factors']['rsi_oversold'] is False
    assert result['score'] == 6


def test_stoch_not_oversold_reduces_score():
    df = make_df(stoch_k_at_end=0.35)
    dcl = make_dcl(peak_date='2023-02-23')
    next_dcl = make_next_dcl('2023-03-15')
    result = score_dcl_confluence(dcl, df, [dcl, next_dcl], 30.0, 10.0)
    assert result['factors']['stoch_oversold'] is False
    assert result['score'] == 6


def test_low_outside_window_reduces_score():
    df = make_df()
    dcl = make_dcl(window_start='2023-02-05', window_end='2023-02-15', peak_date='2023-02-23')
    next_dcl = make_next_dcl('2023-03-15')
    result = score_dcl_confluence(dcl, df, [dcl, next_dcl], 30.0, 10.0)
    assert result['factors']['in_window'] is False
    assert result['score'] == 6


def test_bearish_macro_reduces_score():
    df = make_df(macro='Bearish (1.0 Yrs)')
    dcl = make_dcl(regime='Bear', peak_date='2023-02-23')
    next_dcl = make_next_dcl('2023-03-15')
    result = score_dcl_confluence(dcl, df, [dcl, next_dcl], 30.0, 10.0)
    assert result['factors']['bullish_macro'] is False
    assert result['score'] == 6


def test_no_volume_spike_reduces_score():
    df = make_df(volume_at_end=1000.0, base_volume=1000.0)
    dcl = make_dcl(peak_date='2023-02-23')
    next_dcl = make_next_dcl('2023-03-15')
    result = score_dcl_confluence(dcl, df, [dcl, next_dcl], 30.0, 10.0)
    assert result['factors']['volume_spike'] is False
    assert result['score'] == 6


def test_left_translated_reduces_score():
    df = make_df()
    # low=2023-01-30, next=2023-03-15 → 44d; peak=2023-02-05 → 6d < 22 → left
    dcl = make_dcl(peak_date='2023-02-05')
    next_dcl = make_next_dcl('2023-03-15')
    result = score_dcl_confluence(dcl, df, [dcl, next_dcl], 30.0, 10.0)
    assert result['factors']['right_translated'] is False
    assert result['score'] == 6


def test_no_next_dcl_right_translated_false():
    df = make_df()
    dcl = make_dcl(peak_date='2023-02-20')
    result = score_dcl_confluence(dcl, df, [dcl], 30.0, 10.0)
    assert result['factors']['right_translated'] is False


def test_invalidated_reduces_score():
    df = make_df()
    dcl = make_dcl(invalidated=True, peak_date='2023-02-23')
    next_dcl = make_next_dcl('2023-03-15')
    result = score_dcl_confluence(dcl, df, [dcl, next_dcl], 30.0, 10.0)
    assert result['factors']['not_invalidated'] is False
    assert result['score'] == 6


def test_weak_grade_when_score_below_3():
    df = make_df(rsi_at_end=50.0, stoch_k_at_end=0.6, volume_at_end=500.0,
                 macro='Bearish (1.0 Yrs)')
    dcl = make_dcl(
        window_start='2023-02-05', window_end='2023-02-15',
        invalidated=True, regime='Bear',
    )
    result = score_dcl_confluence(dcl, df, [dcl], 30.0, 10.0)
    assert result['grade'] == 'Weak'
    assert result['tradeable'] is False


def test_moderate_grade_score_3_or_4():
    df = make_df(rsi_at_end=35.0, stoch_k_at_end=0.15,
                 volume_at_end=500.0, macro='Bearish (1.0 Yrs)')
    dcl = make_dcl(invalidated=True, regime='Bear')
    result = score_dcl_confluence(dcl, df, [dcl], 30.0, 10.0)
    # rsi_oversold=T, stoch_oversold=T, in_window=T, bullish_macro=F,
    # volume_spike=F, right_translated=F, not_invalidated=F → score=3
    assert result['score'] == 3
    assert result['grade'] == 'Moderate'


# --- risk/reward tests ---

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


def test_downside_stop_default_1_5_pct():
    df = make_df()
    dcl = make_dcl(low_price=100.0)
    result = score_dcl_confluence(dcl, df, [dcl], 30.0, 10.0)
    assert abs(result['downside_stop'] - 98.5) < 0.01
    assert abs(result['potential_loss_pct'] - 1.5) < 0.01


def test_risk_reward_ratio():
    df = make_df()
    dcl = make_dcl(low_price=100.0, regime='Bull')
    result = score_dcl_confluence(dcl, df, [dcl], avg_gain_bull=30.0, avg_gain_bear=10.0)
    # 30.0 / 1.5 = 20.0
    assert abs(result['risk_reward'] - 20.0) < 0.01


def test_custom_stop_pct():
    df = make_df()
    dcl = make_dcl(low_price=200.0, regime='Bull')
    result = score_dcl_confluence(dcl, df, [dcl], avg_gain_bull=20.0, avg_gain_bear=5.0, stop_pct=2.0)
    assert abs(result['downside_stop'] - 196.0) < 0.01
    assert abs(result['risk_reward'] - 10.0) < 0.01


def test_factor_labels_covers_all_factor_keys():
    df = make_df()
    dcl = make_dcl()
    result = score_dcl_confluence(dcl, df, [dcl], 30.0, 10.0)
    assert set(result['factors'].keys()) == set(FACTOR_LABELS.keys())


def test_zero_volume_ticker_no_spike():
    df = make_df(volume_at_end=0.0, base_volume=0.0)
    dcl = make_dcl()
    result = score_dcl_confluence(dcl, df, [dcl], 30.0, 10.0)
    assert result['factors']['volume_spike'] is False


def test_nan_rsi_treated_as_not_oversold():
    df = make_df()
    df.loc[df.index[-1], 'RSI'] = float('nan')
    dcl = make_dcl()
    result = score_dcl_confluence(dcl, df, [dcl], 30.0, 10.0)
    assert result['factors']['rsi_oversold'] is False
