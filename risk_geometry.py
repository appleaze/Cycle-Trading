import pandas as pd
import numpy as np
from confluence import (
    FACTOR_LABELS,
    DEFAULT_ATR_MULTIPLIER_MAP,
    _calculate_atr,
    compute_weekly_atr,
    compute_weekly_dataframe,
    find_next_low_date,
)


# ---------------------------------------------------------------------------
# Core per-cycle computations
# ---------------------------------------------------------------------------

def _get_atr_for_cycle(cycle: dict, df: pd.DataFrame, is_weekly: bool = False) -> float:
    """Extract or calculate ATR(14) at the cycle's low_date."""
    if cycle.get('low_date') is None:
        return 0.0
    low_date = pd.Timestamp(cycle['low_date'])
    atr_col = 'ATR_14_W' if is_weekly else 'ATR_14'
    if atr_col in df.columns and low_date in df.index:
        try:
            val = float(df.loc[low_date, atr_col])
            if not np.isnan(val) and val > 0:
                return val
        except (KeyError, ValueError):
            pass

    if 'High' in df.columns and 'Low' in df.columns and 'Close' in df.columns:
        if is_weekly:
            w_atr = compute_weekly_atr(df, 14)
            return float(w_atr.get(low_date, 0.0))
        else:
            d_atr = _calculate_atr(df, 14)
            return float(d_atr.get(low_date, 0.0))
    return 0.0


def compute_mae(cycle: dict, df: pd.DataFrame, all_cycles: list, atr_val: float = None) -> tuple[float, float]:
    """
    Max Adverse Excursion — returns (mae_pct, mae_atr):
    - mae_pct: % below cycle low that price traded before the next cycle low.
    - mae_atr: distance below cycle low measured in multiples of ATR(14).
    """
    if cycle.get('low_date') is None or cycle.get('low_price') is None:
        return 0.0, 0.0

    low_date = pd.Timestamp(cycle['low_date'])
    low_price = float(cycle['low_price'])

    next_low_date = find_next_low_date(cycle, all_cycles)
    end = pd.Timestamp(next_low_date) if next_low_date is not None else df.index[-1]

    mask = (df.index >= low_date) & (df.index <= end)
    subset = df.loc[mask, 'Low']
    if subset.empty:
        return 0.0, 0.0

    min_low = float(subset.min())
    adverse_dist = max(0.0, low_price - min_low)
    mae_pct = (adverse_dist / low_price * 100.0) if low_price > 0 else 0.0

    if atr_val is None or atr_val <= 0:
        atr_val = _get_atr_for_cycle(cycle, df)
    mae_atr = (adverse_dist / atr_val) if atr_val > 0 else 0.0

    return mae_pct, mae_atr


def compute_mfe(cycle: dict, df: pd.DataFrame, all_cycles: list, atr_val: float = None) -> tuple[float, float]:
    """
    Max Favorable Excursion — returns (mfe_pct, mfe_atr):
    - mfe_pct: % above cycle low that price rallied before next cycle low.
    - mfe_atr: gain above cycle low measured in multiples of ATR(14).
    """
    if cycle.get('low_date') is None or cycle.get('low_price') is None:
        return 0.0, 0.0

    low_date = pd.Timestamp(cycle['low_date'])
    low_price = float(cycle['low_price'])

    next_low_date = find_next_low_date(cycle, all_cycles)
    end = pd.Timestamp(next_low_date) if next_low_date is not None else df.index[-1]

    mask = (df.index >= low_date) & (df.index <= end)
    subset = df.loc[mask, 'High']
    if subset.empty:
        return 0.0, 0.0

    max_high = float(subset.max())
    favorable_dist = max(0.0, max_high - low_price)
    mfe_pct = (favorable_dist / low_price * 100.0) if low_price > 0 else 0.0

    if atr_val is None or atr_val <= 0:
        atr_val = _get_atr_for_cycle(cycle, df)
    mfe_atr = (favorable_dist / atr_val) if atr_val > 0 else 0.0

    return mfe_pct, mfe_atr


def compute_failure_depth(cycle: dict, df: pd.DataFrame, all_cycles: list, atr_val: float = None) -> tuple[float, float]:
    """
    How far below the cycle low price continued after invalidation.
    Returns (failure_depth_pct, failure_depth_atr).
    """
    if not cycle.get('invalidated', False):
        return 0.0, 0.0
    if cycle.get('invalidation_date') is None or cycle.get('low_price') is None:
        return 0.0, 0.0

    inv_date = pd.Timestamp(cycle['invalidation_date'])
    low_price = float(cycle['low_price'])

    next_low_date = find_next_low_date(cycle, all_cycles)
    end_by_next = pd.Timestamp(next_low_date) if next_low_date is not None else None
    end_by_days = inv_date + pd.Timedelta(days=90)

    candidates = [end_by_days]
    if end_by_next is not None:
        candidates.append(end_by_next)
    end = min(candidates)

    if end > df.index[-1]:
        end = df.index[-1]

    mask = (df.index >= inv_date) & (df.index <= end)
    subset = df.loc[mask, 'Low']
    if subset.empty:
        return 0.0, 0.0

    absolute_bottom = float(subset.min())
    fail_dist = max(0.0, low_price - absolute_bottom)
    fail_pct = (fail_dist / low_price * 100.0) if low_price > 0 else 0.0

    if atr_val is None or atr_val <= 0:
        atr_val = _get_atr_for_cycle(cycle, df)
    fail_atr = (fail_dist / atr_val) if atr_val > 0 else 0.0

    return fail_pct, fail_atr


def compute_bear_mae(cycle: dict, df: pd.DataFrame, all_cycles: list) -> float:
    """Bear-regime short-side risk: % above the cycle HIGH that price rallied."""
    if cycle.get('regime') != 'Bear':
        return 0.0
    if cycle.get('peak_date') is None or cycle.get('peak_price') is None:
        return 0.0

    peak_date = pd.Timestamp(cycle['peak_date'])
    cycle_high = float(cycle['peak_price'])

    next_low_date = find_next_low_date(cycle, all_cycles)
    end = pd.Timestamp(next_low_date) if next_low_date is not None else df.index[-1]

    mask = (df.index >= peak_date) & (df.index <= end)
    subset = df.loc[mask, 'High']
    if subset.empty:
        return 0.0

    max_high = float(subset.max())
    return max(0.0, (max_high - cycle_high) / cycle_high * 100.0)


# ---------------------------------------------------------------------------
# Day-by-Day & Week-by-Week Holding Simulation
# ---------------------------------------------------------------------------

def simulate_cycle_holding_path(
    cycle: dict,
    df: pd.DataFrame,
    all_cycles: list = None,
    atr_val: float = None,
    stop_atr_mult: float = 5.0,
    is_weekly: bool = False,
    max_holding_bars: int = 100,
) -> pd.DataFrame:
    """
    Simulates holding a position bar-by-bar (day-by-day or week-by-week) from
    the cycle low date. Calculates upside (MFE), downside (MAE), close PnL,
    low integrity, and stop loss breach status for every bar held.
    """
    if cycle.get('low_date') is None or cycle.get('low_price') is None:
        return pd.DataFrame()

    low_date = pd.Timestamp(cycle['low_date'])
    low_price = float(cycle['low_price'])

    # Determine end boundary for holding simulation
    if all_cycles:
        next_low_date = find_next_low_date(cycle, all_cycles)
        end_date = pd.Timestamp(next_low_date) if next_low_date is not None else df.index[-1]
    else:
        end_date = df.index[-1]

    # Resample to weekly if is_weekly and df is daily
    data_df = df
    if is_weekly and len(df) > 0:
        # Check if df is already weekly or daily
        if (df.index[1] - df.index[0]).days < 4 if len(df) > 1 else True:
            data_df = compute_weekly_dataframe(df)

    if atr_val is None or atr_val <= 0:
        atr_val = _get_atr_for_cycle(cycle, df, is_weekly=is_weekly)

    # Slice data from low_date
    mask = (data_df.index >= low_date) & (data_df.index <= end_date)
    sub_df = data_df.loc[mask]
    if sub_df.empty:
        return pd.DataFrame()

    sub_df = sub_df.iloc[:max_holding_bars]

    stop_price = max(0.0, low_price - (stop_atr_mult * atr_val)) if atr_val > 0 else (low_price * 0.95)

    rows = []
    cum_high = -np.inf
    cum_low = np.inf
    low_breached_flag = False
    stop_breached_flag = False

    for idx, (dt, row) in enumerate(sub_df.iterrows()):
        bar_high = float(row.get('High', row.get('Close', low_price)))
        bar_low = float(row.get('Low', row.get('Close', low_price)))
        bar_close = float(row.get('Close', low_price))

        cum_high = max(cum_high, bar_high)
        cum_low = min(cum_low, bar_low)

        # Upside (MFE) vs Low
        mfe_gain_abs = max(0.0, cum_high - low_price)
        mfe_gain_pct = (mfe_gain_abs / low_price * 100.0) if low_price > 0 else 0.0
        mfe_gain_atr = (mfe_gain_abs / atr_val) if atr_val > 0 else 0.0

        # Downside (MAE) below Low
        mae_dip_abs = max(0.0, low_price - cum_low)
        mae_dip_pct = (mae_dip_abs / low_price * 100.0) if low_price > 0 else 0.0
        mae_dip_atr = (mae_dip_abs / atr_val) if atr_val > 0 else 0.0

        # Current Bar Close PnL vs Low
        close_pnl_pct = ((bar_close - low_price) / low_price * 100.0) if low_price > 0 else 0.0
        close_pnl_atr = ((bar_close - low_price) / atr_val) if atr_val > 0 else 0.0

        # Breach flags
        if bar_low < low_price:
            low_breached_flag = True
        if bar_low < stop_price:
            stop_breached_flag = True

        rows.append({
            'holding_bar': idx,
            'date': dt,
            'cycle_num': cycle.get('cycle_num'),
            'regime': cycle.get('regime', 'Unknown'),
            'high': bar_high,
            'low': bar_low,
            'close': bar_close,
            'cum_high': cum_high,
            'cum_low': cum_low,
            'cum_mfe_pct': mfe_gain_pct,
            'cum_mfe_atr': mfe_gain_atr,
            'cum_mae_pct': mae_dip_pct,
            'cum_mae_atr': mae_dip_atr,
            'close_pnl_pct': close_pnl_pct,
            'close_pnl_atr': close_pnl_atr,
            'low_intact': not low_breached_flag,
            'stop_intact': not stop_breached_flag,
            'stop_price': stop_price,
            'stop_atr_mult': stop_atr_mult,
            'atr_14': atr_val,
        })

    return pd.DataFrame(rows)


def simulate_holding_distribution(
    cycles: list,
    df: pd.DataFrame,
    confluence_dict: dict = None,
    atr_multiplier_map: dict = None,
    default_stop_atr_mult: float = 5.0,
    is_weekly: bool = False,
    max_holding_bars: int = 70,
    regime_filter: str = None,
    grade_filter: str = None,
) -> pd.DataFrame:
    """
    Aggregates holding paths across all eligible completed cycles to produce
    the expected Day-by-Day (or Week-by-Week) Upside & Downside distribution
    and Stop Survival curve.
    """
    mult_map = atr_multiplier_map or DEFAULT_ATR_MULTIPLIER_MAP
    all_paths = []

    for c in cycles:
        if c.get('low_date') is None:
            continue
        cnum = c.get('cycle_num')
        conf = confluence_dict.get(cnum) if confluence_dict else None
        grade = conf.get('grade', 'Weak') if conf else 'Weak'
        regime = c.get('regime', 'Bull')

        if regime_filter and regime != regime_filter:
            continue
        if grade_filter and grade != grade_filter:
            continue

        stop_mult = mult_map.get(grade, default_stop_atr_mult)
        path_df = simulate_cycle_holding_path(
            c, df, all_cycles=cycles,
            stop_atr_mult=stop_mult,
            is_weekly=is_weekly,
            max_holding_bars=max_holding_bars,
        )
        if not path_df.empty:
            path_df['grade'] = grade
            all_paths.append(path_df)

    if not all_paths:
        return pd.DataFrame()

    combined = pd.concat(all_paths, ignore_index=True)

    dist_rows = []
    for bar_idx, group in combined.groupby('holding_bar'):
        n_active = len(group)
        if n_active == 0:
            continue

        # Upside (MFE) distribution
        mfes_atr = group['cum_mfe_atr'].values
        mfes_pct = group['cum_mfe_pct'].values

        med_mfe_atr = float(np.median(mfes_atr))
        p75_mfe_atr = float(np.percentile(mfes_atr, 75))
        p90_mfe_atr = float(np.percentile(mfes_atr, 90))
        p25_mfe_atr = float(np.percentile(mfes_atr, 25))

        med_mfe_pct = float(np.median(mfes_pct))
        avg_mfe_pct = float(np.mean(mfes_pct))

        # Downside (MAE) distribution
        maes_atr = group['cum_mae_atr'].values
        maes_pct = group['cum_mae_pct'].values

        med_mae_atr = float(np.median(maes_atr))
        p75_mae_atr = float(np.percentile(maes_atr, 75))
        p90_mae_atr = float(np.percentile(maes_atr, 90))

        med_mae_pct = float(np.median(maes_pct))
        avg_mae_pct = float(np.mean(maes_pct))

        # Close PnL
        pnls_atr = group['close_pnl_atr'].values
        pnls_pct = group['close_pnl_pct'].values
        med_pnl_atr = float(np.median(pnls_atr))
        med_pnl_pct = float(np.median(pnls_pct))

        # Integrity & Survival rates
        low_intact_rate = float(group['low_intact'].mean() * 100.0)
        stop_intact_rate = float(group['stop_intact'].mean() * 100.0)

        # Risk-Reward relative to standard stop
        effective_stop = default_stop_atr_mult
        rr_ratio = (med_mfe_atr / effective_stop) if effective_stop > 0 else 0.0

        dist_rows.append({
            'holding_bar': int(bar_idx),
            'n_cycles': n_active,
            'median_mfe_atr': med_mfe_atr,
            'p25_mfe_atr': p25_mfe_atr,
            'p75_mfe_atr': p75_mfe_atr,
            'p90_mfe_atr': p90_mfe_atr,
            'median_mfe_pct': med_mfe_pct,
            'avg_mfe_pct': avg_mfe_pct,
            'median_mae_atr': med_mae_atr,
            'p75_mae_atr': p75_mae_atr,
            'p90_mae_atr': p90_mae_atr,
            'median_mae_pct': med_mae_pct,
            'avg_mae_pct': avg_mae_pct,
            'median_pnl_atr': med_pnl_atr,
            'median_pnl_pct': med_pnl_pct,
            'low_intact_rate_pct': low_intact_rate,
            'stop_intact_rate_pct': stop_intact_rate,
            'median_rr': rr_ratio,
        })

    return pd.DataFrame(dist_rows)


# ---------------------------------------------------------------------------
# Batch runner & Aggregations
# ---------------------------------------------------------------------------

def compute_all_risk_geometry(cycles: list, df: pd.DataFrame, is_weekly: bool = False) -> list:
    """Compute MAE, MFE, failure depth, and bear MAE for every cycle."""
    results = []
    for c in cycles:
        if c.get('low_date') is None:
            continue
        atr_val = _get_atr_for_cycle(c, df, is_weekly=is_weekly)
        mae_pct, mae_atr = compute_mae(c, df, cycles, atr_val=atr_val)
        mfe_pct, mfe_atr = compute_mfe(c, df, cycles, atr_val=atr_val)
        fail_pct, fail_atr = compute_failure_depth(c, df, cycles, atr_val=atr_val)
        bear_mae_pct = compute_bear_mae(c, df, cycles)

        results.append({
            'cycle_num': c['cycle_num'],
            'low_date': c['low_date'],
            'low_price': c['low_price'],
            'regime': c.get('regime', 'Unknown'),
            'atr_14': atr_val,
            'mae_pct': mae_pct,
            'mae_atr': mae_atr,
            'mfe_pct': mfe_pct,
            'mfe_atr': mfe_atr,
            'failure_depth_pct': fail_pct,
            'failure_depth_atr': fail_atr,
            'bear_mae_pct': bear_mae_pct,
            'invalidated': c.get('invalidated', False),
            'ongoing': c.get('ongoing', False),
        })
    return results


def summarize_by_factor(geo_list: list, confluence_dict: dict) -> pd.DataFrame:
    """For each confluence factor, report MAE (in % and ATR), Win Rate, and Gain."""
    rows = []
    for factor_key, factor_label in FACTOR_LABELS.items():
        met, not_met = [], []
        for g in geo_list:
            cnum = g['cycle_num']
            conf = confluence_dict.get(cnum)
            if conf is None:
                continue
            if conf['factors'].get(factor_key, False):
                met.append(g)
            else:
                not_met.append(g)

        def _stats(group):
            n = len(group)
            if n == 0:
                return n, 0.0, 0.0, 0.0, 0.0
            avg_mae = float(np.mean([g['mae_pct'] for g in group]))
            avg_mae_atr = float(np.mean([g['mae_atr'] for g in group]))
            wins = sum(1 for g in group if not g['invalidated'])
            win_rate = wins / n * 100
            gains = [
                confluence_dict[g['cycle_num']]['potential_gain_pct']
                for g in group if g['cycle_num'] in confluence_dict
            ]
            avg_gain = float(np.mean(gains)) if gains else 0.0
            return n, avg_mae, avg_mae_atr, win_rate, avg_gain

        mn, mm, m_atr, mw, mg = _stats(met)
        nn, nm, n_atr, nw, ng = _stats(not_met)

        rows.append({
            'Factor': factor_label,
            'Met n': mn,
            'Met MAE%': f'{mm:.1f}%',
            'Met MAE (ATR)': f'{m_atr:.2f}x',
            'Met Win%': f'{mw:.0f}%',
            'Met AvgGain%': f'{mg:.1f}%',
            'NotMet n': nn,
            'NotMet MAE%': f'{nm:.1f}%',
            'NotMet MAE (ATR)': f'{n_atr:.2f}x',
            'NotMet Win%': f'{nw:.0f}%',
            'NotMet AvgGain%': f'{ng:.1f}%',
        })

    return pd.DataFrame(rows)


def summarize_by_score_tier(geo_list: list, confluence_dict: dict) -> pd.DataFrame:
    """Group by grade (Strong / Moderate / Weak) and compute stats."""
    buckets = {'Strong': [], 'Moderate': [], 'Weak': []}

    for g in geo_list:
        conf = confluence_dict.get(g['cycle_num'])
        if conf is None:
            continue
        grade = conf.get('grade', 'Weak')
        if grade in buckets:
            buckets[grade].append(g)

    rows = []
    for grade in ['Strong', 'Moderate', 'Weak']:
        group = buckets[grade]
        n = len(group)
        if n == 0:
            rows.append({
                'Grade': grade, 'n': 0, 'Avg MAE%': '0.0%',
                'Avg MAE (ATR)': '0.00x', 'P90 MAE (ATR)': '0.00x',
                'Win Rate': '0%', 'Avg Gain%': '0.0%', 'Avg Fail Depth%': '0.0%',
            })
            continue

        maes = [g['mae_pct'] for g in group]
        maes_atr = [g['mae_atr'] for g in group]
        avg_mae = float(np.mean(maes))
        avg_mae_atr = float(np.mean(maes_atr))
        p90_mae_atr = float(np.percentile(maes_atr, 90))
        wins = sum(1 for g in group if not g['invalidated'])
        win_rate = wins / n * 100

        gains = [
            confluence_dict[g['cycle_num']]['potential_gain_pct']
            for g in group if g['cycle_num'] in confluence_dict
        ]
        avg_gain = float(np.mean(gains)) if gains else 0.0

        fail_depths = [g['failure_depth_pct'] for g in group if g['invalidated']]
        avg_fail = float(np.mean(fail_depths)) if fail_depths else 0.0

        rows.append({
            'Grade': grade,
            'n': n,
            'Avg MAE%': f'{avg_mae:.1f}%',
            'Avg MAE (ATR)': f'{avg_mae_atr:.2f}x',
            'P90 MAE (ATR)': f'{p90_mae_atr:.2f}x',
            'Win Rate': f'{win_rate:.0f}%',
            'Avg Gain%': f'{avg_gain:.1f}%',
            'Avg Fail Depth%': f'{avg_fail:.1f}%',
        })

    return pd.DataFrame(rows)


def summarize_by_regime(geo_list: list, cycles: list) -> pd.DataFrame:
    """Group by regime (Bull / Bear) and compute stats."""
    cycle_lookup = {c['cycle_num']: c for c in cycles if c.get('low_date') is not None}

    buckets = {'Bull': [], 'Bear': []}
    for g in geo_list:
        regime = g.get('regime', 'Unknown')
        if regime in buckets:
            buckets[regime].append(g)

    rows = []
    for regime in ['Bull', 'Bear']:
        group = buckets[regime]
        n = len(group)
        if n == 0:
            rows.append({
                'Regime': regime, 'n': 0,
                'Long Avg Gain%': '0.0%', 'Short Avg Gain%': '0.0%',
                'Avg MAE%': '0.0%', 'Avg MAE (ATR)': '0.00x',
                'P90 MAE (ATR)': '0.00x', 'Fail Depth%': '0.0%', 'Bear MAE%': '0.0%',
            })
            continue

        maes = [g['mae_pct'] for g in group]
        maes_atr = [g['mae_atr'] for g in group]
        avg_mae = float(np.mean(maes))
        avg_mae_atr = float(np.mean(maes_atr))
        p90_mae_atr = float(np.percentile(maes_atr, 90))

        long_gains = [
            cycle_lookup[g['cycle_num']]['max_gain_pct']
            for g in group if g['cycle_num'] in cycle_lookup
        ]
        short_gains = [
            cycle_lookup[g['cycle_num']]['post_peak_drawdown_pct']
            for g in group if g['cycle_num'] in cycle_lookup
        ]
        avg_long = float(np.mean(long_gains)) if long_gains else 0.0
        avg_short = float(np.mean(short_gains)) if short_gains else 0.0

        fail_depths = [g['failure_depth_pct'] for g in group if g['invalidated']]
        avg_fail = float(np.mean(fail_depths)) if fail_depths else 0.0

        bear_maes = [g['bear_mae_pct'] for g in group if g['bear_mae_pct'] > 0]
        avg_bear_mae = float(np.mean(bear_maes)) if bear_maes else 0.0

        rows.append({
            'Regime': regime,
            'n': n,
            'Long Avg Gain%': f'{avg_long:.1f}%',
            'Short Avg Gain%': f'{avg_short:.1f}%',
            'Avg MAE%': f'{avg_mae:.1f}%',
            'Avg MAE (ATR)': f'{avg_mae_atr:.2f}x',
            'P90 MAE (ATR)': f'{p90_mae_atr:.2f}x',
            'Fail Depth%': f'{avg_fail:.1f}%',
            'Bear MAE%': f'{avg_bear_mae:.1f}%',
        })

    return pd.DataFrame(rows)


def project_downside(
    current_cycle: dict,
    geo_list: list,
    confluence_dict: dict,
    is_weekly: bool = False,
) -> dict | None:
    """Find historical cycles matching regime/grade and project downside with ATR stops."""
    if current_cycle is None or current_cycle.get('low_date') is None:
        return None

    cnum = current_cycle['cycle_num']
    conf = confluence_dict.get(cnum)
    if conf is None:
        return None

    regime = current_cycle.get('regime', 'Unknown')
    grade = conf['grade']

    similar = [
        g for g in geo_list
        if g['regime'] == regime
        and g['cycle_num'] in confluence_dict
        and confluence_dict[g['cycle_num']]['grade'] == grade
        and g['cycle_num'] != cnum
        and not g['ongoing']
    ]

    n_similar = len(similar)
    if n_similar < 3:
        return None

    maes = [g['mae_pct'] for g in similar]
    maes_atr = [g['mae_atr'] for g in similar]
    median_mae = float(np.median(maes))
    p90_mae = float(np.percentile(maes, 90))
    median_mae_atr = float(np.median(maes_atr))
    p90_mae_atr = float(np.percentile(maes_atr, 90))

    failed = [g for g in similar if g['invalidated']]
    n_failed = len(failed)
    median_fail = float(np.median([g['failure_depth_pct'] for g in failed])) if failed else 0.0

    low_price = float(current_cycle['low_price'])
    atr_val = conf.get('atr_14', 0.0)

    # Confluence 5-10 ATR Stop
    conf_stop_mult = conf.get('atr_mult', DEFAULT_ATR_MULTIPLIER_MAP.get(grade, 10.0))
    conf_stop_price = max(0.0, low_price - (conf_stop_mult * atr_val)) if atr_val > 0 else (low_price * (1 - 0.05))

    return {
        'n_similar': n_similar,
        'median_mae_pct': median_mae,
        'p90_mae_pct': p90_mae,
        'median_mae_atr': median_mae_atr,
        'p90_mae_atr': p90_mae_atr,
        'median_fail_depth_pct': median_fail,
        'n_failed': n_failed,
        'soft_stop_price': low_price * (1 - median_mae / 100.0),
        'hard_stop_price': low_price * (1 - p90_mae / 100.0),
        'confluence_stop_price': conf_stop_price,
        'confluence_stop_mult': conf_stop_mult,
        'atr_14': atr_val,
    }
