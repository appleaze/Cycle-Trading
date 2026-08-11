import pytest
import pandas as pd
import numpy as np
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from risk_geometry import (
    compute_mae,
    compute_mfe,
    compute_failure_depth,
    compute_bear_mae,
    compute_all_risk_geometry,
    simulate_cycle_holding_path,
    simulate_holding_distribution,
    summarize_by_factor,
    summarize_by_score_tier,
    summarize_by_regime,
    project_downside,
)
from confluence import FACTOR_LABELS


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_df(start='2023-01-01', n=120, base_price=100.0, dips=None,
             rallies=None, macro='Bullish (3.0 Yrs)'):
    """Build a simple DataFrame with optional intra-range dips / rallies."""
    dates = pd.date_range(start, periods=n)
    df = pd.DataFrame({
        'Open':  [base_price] * n,
        'High':  [base_price + 5] * n,
        'Low':   [base_price - 5] * n,
        'Close': [base_price + 2] * n,
        'Volume': [1000.0] * n,
        'Macro_Phase': [macro] * n,
        'ATR_14': [4.0] * n,
    }, index=dates)
    if dips:
        for offset, price in dips:
            df.iloc[offset, df.columns.get_loc('Low')] = price
    if rallies:
        for offset, price in rallies:
            df.iloc[offset, df.columns.get_loc('High')] = price
    return df


def _cycle(cycle_num=1, low_date='2023-01-15', low_price=95.0,
           peak_date='2023-02-15', peak_price=110.0,
           invalidated=False, invalidation_date=None,
           regime='Bull', ongoing=False,
           max_gain_pct=15.0, post_peak_drawdown_pct=5.0,
           window_start='2023-01-10', window_end='2023-01-20'):
    return {
        'cycle_num': cycle_num,
        'low_date': pd.Timestamp(low_date),
        'low_price': float(low_price),
        'peak_date': pd.Timestamp(peak_date) if peak_date else None,
        'peak_price': float(peak_price) if peak_price else None,
        'invalidated': invalidated,
        'invalidation_date': pd.Timestamp(invalidation_date) if invalidation_date else None,
        'regime': regime,
        'ongoing': ongoing,
        'max_gain_pct': max_gain_pct,
        'post_peak_drawdown_pct': post_peak_drawdown_pct,
        'window_start': pd.Timestamp(window_start),
        'window_end': pd.Timestamp(window_end),
    }


def _fake_confluence(cycle_num, grade='Strong', score=4, factors=None,
                     potential_gain_pct=20.0, atr_14=4.0, atr_mult=5.0):
    if factors is None:
        factors = {k: True for k in FACTOR_LABELS}
    return {
        'score': score,
        'max_score': len(FACTOR_LABELS),
        'factors': factors,
        'grade': grade,
        'tradeable': score >= 3,
        'low_price': 95.0,
        'atr_14': atr_14,
        'atr_mult': atr_mult,
        'upside_target': 115.0,
        'downside_stop': 75.0,
        'risk_reward': 2.0,
        'potential_gain_pct': potential_gain_pct,
        'potential_loss_pct': 20.0,
    }


# ===========================================================================
# compute_mae & compute_mfe
# ===========================================================================

class TestComputeMAE:
    def test_no_dip_returns_zero(self):
        df = _make_df(base_price=100.0)
        c1 = _cycle(cycle_num=1, low_date='2023-01-15', low_price=95.0)
        c2 = _cycle(cycle_num=2, low_date='2023-03-15', low_price=94.0)
        mae_pct, mae_atr = compute_mae(c1, df, [c1, c2])
        assert mae_pct == 0.0
        assert mae_atr == 0.0

    def test_dip_below_low(self):
        df = _make_df(base_price=100.0, dips=[(20, 90.25)])  # day 20 = Jan 21
        c1 = _cycle(cycle_num=1, low_date='2023-01-15', low_price=95.0)
        c2 = _cycle(cycle_num=2, low_date='2023-03-15', low_price=94.0)
        mae_pct, mae_atr = compute_mae(c1, df, [c1, c2], atr_val=4.0)
        expected_pct = (95.0 - 90.25) / 95.0 * 100
        expected_atr = (95.0 - 90.25) / 4.0
        assert abs(mae_pct - expected_pct) < 0.01
        assert abs(mae_atr - expected_atr) < 0.01

    def test_none_low_date_returns_zero(self):
        df = _make_df()
        c = {'low_date': None, 'low_price': None, 'cycle_num': 1}
        mae_pct, mae_atr = compute_mae(c, df, [c])
        assert mae_pct == 0.0
        assert mae_atr == 0.0


class TestComputeMFE:
    def test_rally_above_low(self):
        df = _make_df(base_price=100.0, rallies=[(20, 115.0)])
        c1 = _cycle(cycle_num=1, low_date='2023-01-15', low_price=95.0)
        c2 = _cycle(cycle_num=2, low_date='2023-03-15', low_price=94.0)
        mfe_pct, mfe_atr = compute_mfe(c1, df, [c1, c2], atr_val=4.0)
        expected_pct = (115.0 - 95.0) / 95.0 * 100
        expected_atr = (115.0 - 95.0) / 4.0
        assert abs(mfe_pct - expected_pct) < 0.01
        assert abs(mfe_atr - expected_atr) < 0.01


# ===========================================================================
# simulate_cycle_holding_path & simulate_holding_distribution
# ===========================================================================

class TestHoldingSimulation:
    def test_single_cycle_holding_path(self):
        df = _make_df(n=50, base_price=100.0)
        c = _cycle(cycle_num=1, low_date='2023-01-15', low_price=95.0)
        path = simulate_cycle_holding_path(c, df, atr_val=4.0, stop_atr_mult=5.0)
        assert not path.empty
        assert 'holding_bar' in path.columns
        assert 'cum_mfe_atr' in path.columns
        assert 'cum_mae_atr' in path.columns
        assert 'low_intact' in path.columns
        assert 'stop_intact' in path.columns
        assert path.iloc[0]['holding_bar'] == 0

    def test_stop_breach_detection(self):
        # Dip to 70 at day 25 -> low is 95, ATR=4, stop=95 - 20 = 75 -> stop breached!
        df = _make_df(n=50, base_price=100.0, dips=[(25, 70.0)])
        c = _cycle(cycle_num=1, low_date='2023-01-15', low_price=95.0)
        path = simulate_cycle_holding_path(c, df, atr_val=4.0, stop_atr_mult=5.0)
        assert (path['stop_intact'] == False).any()

    def test_holding_distribution(self):
        df = _make_df(n=60, base_price=100.0)
        c1 = _cycle(cycle_num=1, low_date='2023-01-05', low_price=95.0)
        c2 = _cycle(cycle_num=2, low_date='2023-01-25', low_price=96.0)
        conf = {1: _fake_confluence(1), 2: _fake_confluence(2)}
        dist = simulate_holding_distribution([c1, c2], df, confluence_dict=conf)
        assert not dist.empty
        assert 'median_mfe_atr' in dist.columns
        assert 'median_mae_atr' in dist.columns
        assert 'low_intact_rate_pct' in dist.columns
        assert 'stop_intact_rate_pct' in dist.columns


# ===========================================================================
# Batch runner & Summaries
# ===========================================================================

class TestSummariesAndProjection:
    def test_compute_all_risk_geometry(self):
        df = _make_df()
        c = _cycle()
        geo = compute_all_risk_geometry([c], df)
        assert len(geo) == 1
        assert 'mae_atr' in geo[0]
        assert 'mfe_atr' in geo[0]

    def test_summarize_by_factor(self):
        c = _cycle(cycle_num=1, invalidated=False)
        geo = compute_all_risk_geometry([c], _make_df())
        conf = {1: _fake_confluence(1)}
        df_result = summarize_by_factor(geo, conf)
        assert len(df_result) == len(FACTOR_LABELS)
        assert 'Met MAE (ATR)' in df_result.columns

    def test_project_downside(self):
        df = _make_df()
        c1 = _cycle(cycle_num=1, low_date='2023-01-05')
        c2 = _cycle(cycle_num=2, low_date='2023-01-20')
        c3 = _cycle(cycle_num=3, low_date='2023-02-05')
        cur = _cycle(cycle_num=4, low_date='2023-02-20', ongoing=True)

        geo = compute_all_risk_geometry([c1, c2, c3, cur], df)
        conf = {
            1: _fake_confluence(1),
            2: _fake_confluence(2),
            3: _fake_confluence(3),
            4: _fake_confluence(4),
        }
        proj = project_downside(cur, geo, conf)
        assert proj is not None
        assert proj['n_similar'] == 3
        assert 'confluence_stop_price' in proj
        assert 'median_mae_atr' in proj
