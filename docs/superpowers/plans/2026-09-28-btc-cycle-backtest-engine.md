# BTC Cycle Backtest Engine Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a deterministic, testable backtest engine that simulates the existing BTC-USD DCL/WCL cycle-low strategy (as already computed by `cycle_engine.py` and `confluence.py`) and reports trade-by-trade P&L plus portfolio performance metrics — long-only, Bull-regime pyramid entries in Phase 1.

**Architecture:** New pure-Python module `backtester.py` (no Streamlit dependency, matching the `risk_geometry.py` convention) sits on top of the existing analysis pipeline. It consumes the `daily_cycles`/`weekly_cycles` lists produced by `cycle_engine.get_calculated_data()` and the confluence dicts produced by `confluence.calculate_confluence_scores()`, converts them into causal entry signals, walks the price series bar-by-bar to fill/exit fixed-fractional pyramid positions against the existing ATR-anchored stop (`downside_stop`) and average-gain target (`upside_target`), and aggregates the resulting trade log into standard performance metrics. A thin Streamlit page (`pages/3_Backtest.py`) exposes it in the existing multipage app.

**Tech Stack:** Python, pandas, numpy (already in `requirements.txt` — no new dependencies). pytest for tests, following the synthetic-DataFrame fixture convention already used in `tests/test_confluence.py` / `tests/test_risk_geometry.py`.

**Spec:** Extracted from the existing codebase — `cycle_engine.py` (cycle detection, regime), `confluence.py` (`score_dcl_confluence`, grading, ATR stop), `risk_geometry.py` (MAE/MFE conventions this plan reuses for consistency), and `docs/superpowers/specs/2026-06-30-risk-geometry-performance-design.md` (bull/bear trading model description). No prior backtest spec exists; this plan is the spec.

## Global Constraints

- No new dependencies — use only `pandas`, `numpy`, `dataclasses` (stdlib), already-installed `pytest`.
- Follow the existing flat-module pattern (`confluence.py`, `risk_geometry.py`) — do not introduce a `src/` layout.
- `backtester.py` must contain **no Streamlit imports** — it must be importable and fully testable outside any Streamlit runtime, exactly like `risk_geometry.py`.
- Tests use synthetic in-memory DataFrames (`pd.date_range` + hand-built OHLCV/indicator columns), never live `yfinance` network calls — matches `tests/test_confluence.py::make_df`.
- **Phase 1 scope is long-only, Bull-regime DCL trades.** The Bear-regime short/bounce-high leg described in the design spec has no concrete detection rule anywhere in the codebase (peak/high detection is currently retrospective-only) and is explicitly **out of scope** for this plan — flagged as a follow-up plan, not invented here.
- Entry timing is intentionally causal where the codebase allows it: a signal fires on the close of a confirmation bar (close above 10-SMA, or a DSS oversold bullish cross) and fills at the **next bar's close** (not the signal bar), never on `low_date` itself. The exact classification of which historical bar is "the" cycle low is still retrospective (a property of `cycle_engine.get_cycle_points`, out of scope to change here) — this is a known, documented limitation, not a silent bug.
- Same-bar conflict rule: if both the stop price and the target price are touched within the same bar, the **stop always wins** (conservative assumption, stated once here, not re-derived per task).

## Review Focus

- Empty signal set (e.g. `min_grade="Strong"` filters out every cycle in the window) — `simulate_portfolio` and `compute_performance_metrics` must return well-formed empty results, not raise.
- Same-bar stop-and-target breach — must resolve to the stop-loss exit, not the target, per the Global Constraints rule.
- Zero or negative risk distance (`entry_price - stop_price <= 0` from a bad confluence stop) — R-multiple math must not divide by zero or produce `inf`/`NaN` silently.
- Position still open at the end of the available price data — equity curve must mark it to market through the last bar without crashing, and it must not appear in the closed-trade log.
- Duplicate/repeat signal for a cycle that already has an open position (e.g. a bug upstream emits two signals for the same `cycle_num`) — the second signal must be ignored, not opened as a second concurrent position.

---

## File Structure

- Create: `backtester.py` — the engine (config, signal generation, portfolio simulation, metrics, orchestrator). Pure functions, no Streamlit.
- Create: `tests/test_backtester.py` — unit + integration tests, synthetic fixtures only.
- Create: `pages/3_Backtest.py` — Streamlit UI page wiring the engine into the existing multipage app (Task 6, additive only — no changes to `app.py`, `cycle_engine.py`, `confluence.py`, or `risk_geometry.py`).

---

### Task 1: Backtest config, grade ranking, causal confirmation date

**Files:**
- Create: `backtester.py`
- Test: `tests/test_backtester.py`

**Interfaces:**
- Produces: `BacktestConfig` dataclass (fields: `initial_capital: float`, `tranche_pct: float`, `max_tranches: int`, `min_grade: str`, `fee_pct: float`, `slippage_pct: float`, `use_wcl_filter: bool`, `compounding: bool`); `GRADE_RANK: dict[str, int]`; `find_confirmation_date(cycle: dict, df: pd.DataFrame, lookahead_bars: int = 3) -> pd.Timestamp | None`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_backtester.py
import pytest
import pandas as pd
import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from backtester import BacktestConfig, GRADE_RANK, find_confirmation_date


def make_price_df(n=40, sma_reclaim_offset=1, dss_cross_offset=None, low_idx=10):
    """
    n-row daily df. Row `low_idx` is the cycle low. Close reclaims SMA_10
    `sma_reclaim_offset` bars after the low (None disables the reclaim).
    Optionally sets a DSS oversold bullish cross `dss_cross_offset` bars
    after the low.
    """
    dates = pd.date_range('2023-01-01', periods=n)
    closes = [100.0] * n
    for i in range(low_idx + 1, n):
        closes[i] = 100.0 + (i - low_idx)  # steadily rising after the low
    closes[low_idx] = 90.0
    df = pd.DataFrame({
        'Open': closes,
        'High': [c + 2 for c in closes],
        'Low': [c - 2 for c in closes],
        'Close': closes,
        'Volume': [1000.0] * n,
        'DSS': [50.0] * n,
        'DSS_Bullish_Cross': [False] * n,
    }, index=dates)
    df['SMA_10'] = df['Close'].rolling(10, min_periods=1).mean()
    if sma_reclaim_offset is None:
        # force close to stay below SMA_10 for the whole lookahead window
        df.loc[df.index[low_idx:low_idx + 5], 'Close'] = 50.0
        df.loc[df.index[low_idx:low_idx + 5], 'Open'] = 50.0
    if dss_cross_offset is not None:
        df.iloc[low_idx + dss_cross_offset, df.columns.get_loc('DSS_Bullish_Cross')] = True
        df.iloc[low_idx + dss_cross_offset, df.columns.get_loc('DSS')] = 20.0
    return df


def make_cycle(low_date, low_price=90.0, cycle_num=1, regime='Bull'):
    return {'low_date': pd.Timestamp(low_date), 'low_price': low_price,
            'cycle_num': cycle_num, 'regime': regime}


def test_backtest_config_defaults():
    cfg = BacktestConfig()
    assert cfg.initial_capital == 100_000.0
    assert cfg.tranche_pct == 0.20
    assert cfg.max_tranches == 3
    assert cfg.min_grade == "Strong"
    assert cfg.use_wcl_filter is True
    assert cfg.compounding is False


def test_grade_rank_order():
    assert GRADE_RANK["Weak"] < GRADE_RANK["Moderate"] < GRADE_RANK["Strong"]


def test_find_confirmation_date_sma_reclaim():
    df = make_price_df(low_idx=10, sma_reclaim_offset=1)
    cycle = make_cycle(df.index[10])
    result = find_confirmation_date(cycle, df)
    assert result == df.index[11]


def test_find_confirmation_date_dss_cross():
    df = make_price_df(low_idx=10, sma_reclaim_offset=None, dss_cross_offset=2)
    cycle = make_cycle(df.index[10])
    result = find_confirmation_date(cycle, df)
    assert result == df.index[12]


def test_find_confirmation_date_none_found():
    df = make_price_df(low_idx=10, sma_reclaim_offset=None)
    cycle = make_cycle(df.index[10])
    result = find_confirmation_date(cycle, df)
    assert result is None


def test_find_confirmation_date_missing_low_date():
    df = make_price_df()
    cycle = {'low_date': None, 'low_price': 90.0, 'cycle_num': 1, 'regime': 'Bull'}
    assert find_confirmation_date(cycle, df) is None
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_backtester.py -v`
Expected: `ModuleNotFoundError: No module named 'backtester'` (or `ImportError`)

- [ ] **Step 3: Write the implementation**

```python
# backtester.py
"""BTC-USD DCL/WCL cycle-low backtest engine.

Phase 1: long-only, Bull-regime pyramid entries against the existing
confluence-graded ATR stop. Bear-regime short/hedge is out of scope
(see Global Constraints in docs/superpowers/plans/2026-09-28-btc-cycle-backtest-engine.md).
"""

from dataclasses import dataclass
import pandas as pd
import numpy as np

GRADE_RANK = {"Weak": 0, "Moderate": 1, "Strong": 2}


@dataclass
class BacktestConfig:
    initial_capital: float = 100_000.0
    tranche_pct: float = 0.20
    max_tranches: int = 3
    min_grade: str = "Strong"
    fee_pct: float = 0.0006
    slippage_pct: float = 0.0005
    use_wcl_filter: bool = True
    compounding: bool = False


def find_confirmation_date(cycle: dict, df: pd.DataFrame, lookahead_bars: int = 3):
    """
    First date within [low_date, low_date + lookahead_bars] where a causal
    confirmation fires: close above the 10-SMA, or a DSS oversold (<=30)
    bullish cross. Uses only same-bar-or-earlier data at each step (no
    look-ahead beyond the bar being evaluated). Returns None if no
    confirmation occurs in the window, or if required columns/dates are
    missing.
    """
    low_date = cycle.get('low_date')
    if low_date is None or low_date not in df.index:
        return None
    if 'SMA_10' not in df.columns or 'Close' not in df.columns:
        return None

    idx = df.index.get_loc(low_date)
    end_idx = min(len(df) - 1, idx + lookahead_bars)

    for i in range(idx, end_idx + 1):
        row = df.iloc[i]
        close_above_sma = bool(row['Close'] > row['SMA_10'])
        dss_val = row['DSS'] if 'DSS' in df.columns else 100.0
        dss_cross = bool(row.get('DSS_Bullish_Cross', False)) and bool(dss_val <= 30)
        if close_above_sma or dss_cross:
            return df.index[i]
    return None
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_backtester.py -v`
Expected: PASS (6 tests)

- [ ] **Step 5: Commit**

```bash
git add backtester.py tests/test_backtester.py
git commit -m "feat: add backtest config and causal confirmation-date detection"
```

---

### Task 2: Long signal generation with WCL regime filter

**Files:**
- Modify: `backtester.py`
- Test: `tests/test_backtester.py`

**Interfaces:**
- Consumes: `BacktestConfig`, `GRADE_RANK`, `find_confirmation_date` from Task 1.
- Produces: `_active_cycle_at(cycles: list, date: pd.Timestamp) -> dict | None`; `generate_long_signals(cycles: list, confluence: dict, df: pd.DataFrame, config: BacktestConfig, wcl_cycles: list = None, wcl_confluence: dict = None) -> list[dict]`. Each signal dict has keys: `cycle_num`, `low_date`, `low_price`, `confirm_date`, `entry_date`, `stop_price`, `target_price`, `tranche_pct`, `max_tranches`.

- [ ] **Step 1: Write the failing tests**

```python
# append to tests/test_backtester.py
from backtester import generate_long_signals, _active_cycle_at


def make_confluence(grade='Strong', downside_stop=85.0, upside_target=120.0):
    return {'grade': grade, 'downside_stop': downside_stop, 'upside_target': upside_target}


def test_active_cycle_at_picks_latest_before_date():
    cycles = [make_cycle('2023-01-01', cycle_num=1), make_cycle('2023-03-01', cycle_num=2)]
    result = _active_cycle_at(cycles, pd.Timestamp('2023-02-01'))
    assert result['cycle_num'] == 1


def test_active_cycle_at_no_candidates_returns_none():
    cycles = [make_cycle('2023-05-01', cycle_num=1)]
    assert _active_cycle_at(cycles, pd.Timestamp('2023-01-01')) is None


def test_generate_long_signals_basic():
    df = make_price_df(low_idx=10, sma_reclaim_offset=1)
    cycle = make_cycle(df.index[10], low_price=88.0, cycle_num=1)
    confluence = {1: make_confluence(grade='Strong')}
    cfg = BacktestConfig(min_grade='Strong')

    signals = generate_long_signals([cycle], confluence, df, cfg, wcl_cycles=None, wcl_confluence=None)

    assert len(signals) == 1
    sig = signals[0]
    assert sig['cycle_num'] == 1
    assert sig['confirm_date'] == df.index[11]
    assert sig['entry_date'] == df.index[12]
    assert sig['stop_price'] == 85.0
    assert sig['target_price'] == 120.0
    assert sig['tranche_pct'] == 0.20
    assert sig['max_tranches'] == 3


def test_generate_long_signals_skips_bear_regime():
    df = make_price_df(low_idx=10, sma_reclaim_offset=1)
    cycle = make_cycle(df.index[10], cycle_num=1, regime='Bear')
    confluence = {1: make_confluence(grade='Strong')}
    signals = generate_long_signals([cycle], confluence, df, BacktestConfig())
    assert signals == []


def test_generate_long_signals_skips_below_min_grade():
    df = make_price_df(low_idx=10, sma_reclaim_offset=1)
    cycle = make_cycle(df.index[10], cycle_num=1)
    confluence = {1: make_confluence(grade='Moderate')}
    signals = generate_long_signals([cycle], confluence, df, BacktestConfig(min_grade='Strong'))
    assert signals == []


def test_generate_long_signals_skips_no_confirmation():
    df = make_price_df(low_idx=10, sma_reclaim_offset=None)
    cycle = make_cycle(df.index[10], cycle_num=1)
    confluence = {1: make_confluence(grade='Strong')}
    signals = generate_long_signals([cycle], confluence, df, BacktestConfig())
    assert signals == []


def test_generate_long_signals_wcl_filter_blocks_bear_wcl():
    df = make_price_df(low_idx=10, sma_reclaim_offset=1)
    cycle = make_cycle(df.index[10], cycle_num=1)
    confluence = {1: make_confluence(grade='Strong')}
    wcl_cycle = make_cycle(df.index[0], cycle_num=1, regime='Bear')
    cfg = BacktestConfig(use_wcl_filter=True)
    signals = generate_long_signals(
        [cycle], confluence, df, cfg,
        wcl_cycles=[wcl_cycle], wcl_confluence={1: make_confluence()},
    )
    assert signals == []
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_backtester.py -v`
Expected: FAIL with `ImportError: cannot import name 'generate_long_signals'`

- [ ] **Step 3: Write the implementation**

```python
# append to backtester.py

def _active_cycle_at(cycles: list, date: pd.Timestamp):
    """Return the cycle whose low_date is the latest one on or before `date`."""
    date = pd.Timestamp(date)
    candidates = [
        c for c in cycles
        if c.get('low_date') is not None and pd.Timestamp(c['low_date']) <= date
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda c: pd.Timestamp(c['low_date']))


def generate_long_signals(
    cycles: list,
    confluence: dict,
    df: pd.DataFrame,
    config: BacktestConfig,
    wcl_cycles: list = None,
    wcl_confluence: dict = None,
) -> list:
    """
    Build long entry signals for Bull-regime cycles meeting the minimum
    confluence grade. Entry fills at the bar AFTER the confirmation bar
    (see find_confirmation_date) — never on low_date itself.
    """
    min_rank = GRADE_RANK[config.min_grade]
    signals = []

    for cycle in cycles:
        if cycle.get('low_date') is None or cycle.get('regime') != 'Bull':
            continue

        conf = confluence.get(cycle['cycle_num'])
        if conf is None or GRADE_RANK.get(conf['grade'], 0) < min_rank:
            continue

        if config.use_wcl_filter and wcl_cycles is not None and wcl_confluence is not None:
            active_wcl = _active_cycle_at(wcl_cycles, cycle['low_date'])
            if active_wcl is None or active_wcl.get('regime') != 'Bull':
                continue

        confirm_date = find_confirmation_date(cycle, df)
        if confirm_date is None:
            continue

        confirm_idx = df.index.get_loc(confirm_date)
        if confirm_idx + 1 >= len(df):
            continue
        entry_date = df.index[confirm_idx + 1]

        signals.append({
            'cycle_num': cycle['cycle_num'],
            'low_date': cycle['low_date'],
            'low_price': float(cycle['low_price']),
            'confirm_date': confirm_date,
            'entry_date': entry_date,
            'stop_price': float(conf['downside_stop']),
            'target_price': float(conf['upside_target']),
            'tranche_pct': config.tranche_pct,
            'max_tranches': config.max_tranches,
        })

    return signals
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_backtester.py -v`
Expected: PASS (13 tests total)

- [ ] **Step 5: Commit**

```bash
git add backtester.py tests/test_backtester.py
git commit -m "feat: add long signal generation with WCL regime filter"
```

---

### Task 3: Bar-by-bar portfolio simulation (entries, tranches, exits)

**Files:**
- Modify: `backtester.py`
- Test: `tests/test_backtester.py`

**Interfaces:**
- Consumes: signal dicts from `generate_long_signals` (Task 2), `BacktestConfig` (Task 1).
- Produces: `_mark_to_market(open_positions: dict, row: pd.Series) -> float`; `simulate_portfolio(df: pd.DataFrame, signals: list, config: BacktestConfig) -> tuple[pd.DataFrame, pd.DataFrame]` returning `(trades_df, equity_df)`. `trades_df` columns: `cycle_num, n_tranches, entry_date, avg_entry_price, exit_date, exit_price, exit_reason, qty, pnl, r_multiple`. `equity_df` is indexed by date with columns `cash, position_value, equity`.

- [ ] **Step 1: Write the failing tests**

```python
# append to tests/test_backtester.py
from backtester import simulate_portfolio


def make_flat_df(n=20, price=100.0):
    dates = pd.date_range('2023-01-01', periods=n)
    return pd.DataFrame({
        'Open': [price] * n, 'High': [price] * n,
        'Low': [price] * n, 'Close': [price] * n,
    }, index=dates)


def test_simulate_portfolio_no_signals_returns_empty_frames():
    df = make_flat_df()
    trades_df, equity_df = simulate_portfolio(df, [], BacktestConfig())
    assert trades_df.empty
    assert len(equity_df) == len(df)
    assert (equity_df['equity'] == BacktestConfig().initial_capital).all()


def test_simulate_portfolio_target_exit():
    dates = pd.date_range('2023-01-01', periods=10)
    df = pd.DataFrame({
        'Open':  [100, 100, 100, 100, 100, 100, 100, 100, 100, 100],
        'High':  [100, 100, 100, 100, 100, 150, 100, 100, 100, 100],
        'Low':   [100, 100, 100, 100, 100, 100, 100, 100, 100, 100],
        'Close': [100, 100, 100, 100, 100, 100, 100, 100, 100, 100],
    }, index=dates)
    signal = {
        'cycle_num': 1, 'low_date': dates[0], 'low_price': 100.0,
        'confirm_date': dates[0], 'entry_date': dates[2],
        'stop_price': 90.0, 'target_price': 140.0,
        'tranche_pct': 1.0, 'max_tranches': 1,
    }
    cfg = BacktestConfig(initial_capital=10_000.0, fee_pct=0.0, slippage_pct=0.0)
    trades_df, equity_df = simulate_portfolio(df, [signal], cfg)

    assert len(trades_df) == 1
    row = trades_df.iloc[0]
    assert row['exit_reason'] == 'target'
    assert row['exit_date'] == dates[5]
    assert row['pnl'] > 0


def test_simulate_portfolio_stop_exit():
    dates = pd.date_range('2023-01-01', periods=10)
    df = pd.DataFrame({
        'Open':  [100] * 10, 'High': [100] * 10,
        'Low':   [100, 100, 100, 100, 100, 80, 100, 100, 100, 100],
        'Close': [100] * 10,
    }, index=dates)
    signal = {
        'cycle_num': 1, 'low_date': dates[0], 'low_price': 100.0,
        'confirm_date': dates[0], 'entry_date': dates[2],
        'stop_price': 90.0, 'target_price': 140.0,
        'tranche_pct': 1.0, 'max_tranches': 1,
    }
    cfg = BacktestConfig(initial_capital=10_000.0, fee_pct=0.0, slippage_pct=0.0)
    trades_df, equity_df = simulate_portfolio(df, [signal], cfg)

    assert len(trades_df) == 1
    row = trades_df.iloc[0]
    assert row['exit_reason'] == 'stop'
    assert row['exit_date'] == dates[5]
    assert row['pnl'] < 0


def test_simulate_portfolio_same_bar_stop_and_target_prefers_stop():
    dates = pd.date_range('2023-01-01', periods=6)
    df = pd.DataFrame({
        'Open':  [100] * 6, 'High': [100, 100, 100, 150, 100, 100],
        'Low':   [100, 100, 100, 80, 100, 100],
        'Close': [100] * 6,
    }, index=dates)
    signal = {
        'cycle_num': 1, 'low_date': dates[0], 'low_price': 100.0,
        'confirm_date': dates[0], 'entry_date': dates[1],
        'stop_price': 90.0, 'target_price': 140.0,
        'tranche_pct': 1.0, 'max_tranches': 1,
    }
    cfg = BacktestConfig(initial_capital=10_000.0, fee_pct=0.0, slippage_pct=0.0)
    trades_df, _ = simulate_portfolio(df, [signal], cfg)
    assert trades_df.iloc[0]['exit_reason'] == 'stop'


def test_simulate_portfolio_invalidation_exit():
    dates = pd.date_range('2023-01-01', periods=8)
    df = pd.DataFrame({
        'Open':  [100] * 8, 'High': [100] * 8,
        'Low':   [100] * 8,
        'Close': [100, 100, 100, 100, 95, 100, 100, 100],
    }, index=dates)
    signal = {
        'cycle_num': 1, 'low_date': dates[0], 'low_price': 100.0,
        'confirm_date': dates[0], 'entry_date': dates[2],
        'stop_price': 50.0, 'target_price': 200.0,
        'tranche_pct': 1.0, 'max_tranches': 1,
    }
    cfg = BacktestConfig(initial_capital=10_000.0, fee_pct=0.0, slippage_pct=0.0)
    trades_df, _ = simulate_portfolio(df, [signal], cfg)
    assert trades_df.iloc[0]['exit_reason'] == 'invalidated'
    assert trades_df.iloc[0]['exit_date'] == dates[4]


def test_simulate_portfolio_zero_risk_distance_no_crash():
    dates = pd.date_range('2023-01-01', periods=6)
    df = pd.DataFrame({
        'Open': [100] * 6, 'High': [100, 100, 100, 150, 100, 100],
        'Low': [100] * 6, 'Close': [100] * 6,
    }, index=dates)
    signal = {
        'cycle_num': 1, 'low_date': dates[0], 'low_price': 100.0,
        'confirm_date': dates[0], 'entry_date': dates[1],
        'stop_price': 100.0,  # equals entry price -> zero risk distance
        'target_price': 140.0, 'tranche_pct': 1.0, 'max_tranches': 1,
    }
    trades_df, _ = simulate_portfolio(df, [signal], BacktestConfig(fee_pct=0.0, slippage_pct=0.0))
    assert trades_df.iloc[0]['r_multiple'] == 0.0


def test_simulate_portfolio_duplicate_signal_same_cycle_ignored():
    dates = pd.date_range('2023-01-01', periods=6)
    df = make_flat_df(n=6)
    sig1 = {
        'cycle_num': 1, 'low_date': dates[0], 'low_price': 100.0,
        'confirm_date': dates[0], 'entry_date': dates[1],
        'stop_price': 90.0, 'target_price': 200.0, 'tranche_pct': 0.5, 'max_tranches': 1,
    }
    sig2 = dict(sig1)  # same cycle_num, same entry_date
    trades_df, equity_df = simulate_portfolio(df, [sig1, sig2], BacktestConfig(fee_pct=0.0, slippage_pct=0.0))
    # only one tranche's worth of capital should ever be deployed
    deployed = BacktestConfig().initial_capital - equity_df['cash'].min()
    assert deployed <= BacktestConfig().initial_capital * 0.5 + 1e-6


def test_simulate_portfolio_open_position_at_data_end_marks_to_market():
    dates = pd.date_range('2023-01-01', periods=5)
    df = make_flat_df(n=5)
    signal = {
        'cycle_num': 1, 'low_date': dates[0], 'low_price': 100.0,
        'confirm_date': dates[0], 'entry_date': dates[1],
        'stop_price': 50.0, 'target_price': 500.0, 'tranche_pct': 0.5, 'max_tranches': 1,
    }
    trades_df, equity_df = simulate_portfolio(df, [signal], BacktestConfig())
    assert trades_df.empty  # never exited
    assert equity_df['position_value'].iloc[-1] > 0
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_backtester.py -v`
Expected: FAIL with `ImportError: cannot import name 'simulate_portfolio'`

- [ ] **Step 3: Write the implementation**

```python
# append to backtester.py

def _mark_to_market(open_positions: dict, row: pd.Series) -> float:
    total = 0.0
    for pos in open_positions.values():
        qty = sum(t['qty'] for t in pos['tranches'])
        total += qty * row['Close']
    return total


def simulate_portfolio(df: pd.DataFrame, signals: list, config: BacktestConfig):
    """
    Fixed-fractional, long-only bar-by-bar simulation.

    Same-bar conflict rule: if a bar's Low breaches the stop AND its High
    breaches the target, the stop exit wins (checked first, unconditionally).
    Returns (trades_df, equity_df).
    """
    signals_by_entry = sorted(signals, key=lambda s: s['entry_date'])
    open_positions = {}
    trades = []
    cash = config.initial_capital
    equity_rows = []

    sig_ptr = 0
    n_signals = len(signals_by_entry)

    for date in df.index:
        row = df.loc[date]

        for cycle_num in list(open_positions.keys()):
            pos = open_positions[cycle_num]
            exit_price = None
            exit_reason = None

            if row['Low'] <= pos['stop_price']:
                exit_price = pos['stop_price'] * (1 - config.slippage_pct)
                exit_reason = 'stop'
            elif row['Close'] < pos['low_price']:
                exit_price = row['Close'] * (1 - config.slippage_pct)
                exit_reason = 'invalidated'
            elif row['High'] >= pos['target_price']:
                exit_price = pos['target_price'] * (1 - config.slippage_pct)
                exit_reason = 'target'

            if exit_price is not None:
                total_qty = sum(t['qty'] for t in pos['tranches'])
                proceeds = total_qty * exit_price * (1 - config.fee_pct)
                cash += proceeds
                cost_basis = sum(t['qty'] * t['entry_price'] for t in pos['tranches'])
                pnl = proceeds - cost_basis
                risk_per_unit = pos['tranches'][0]['entry_price'] - pos['stop_price']
                r_multiple = (pnl / total_qty) / risk_per_unit if risk_per_unit > 0 else 0.0
                trades.append({
                    'cycle_num': cycle_num,
                    'n_tranches': len(pos['tranches']),
                    'entry_date': pos['tranches'][0]['entry_date'],
                    'avg_entry_price': cost_basis / total_qty,
                    'exit_date': date,
                    'exit_price': exit_price,
                    'exit_reason': exit_reason,
                    'qty': total_qty,
                    'pnl': pnl,
                    'r_multiple': r_multiple,
                })
                del open_positions[cycle_num]
                continue

            if (pos['next_tranche_idx'] < pos['max_tranches']
                    and date >= pos['next_tranche_due']
                    and row['Close'] > pos['low_price']):
                capital_base = (cash + _mark_to_market(open_positions, row)) if config.compounding else config.initial_capital
                alloc = capital_base * pos['tranche_pct']
                fill_price = row['Close'] * (1 + config.slippage_pct)
                qty = (alloc * (1 - config.fee_pct)) / fill_price
                cash -= alloc
                pos['tranches'].append({'entry_date': date, 'entry_price': fill_price, 'qty': qty})
                pos['next_tranche_idx'] += 1
                pos['next_tranche_due'] = date + pd.Timedelta(days=5)

        while sig_ptr < n_signals and signals_by_entry[sig_ptr]['entry_date'] == date:
            sig = signals_by_entry[sig_ptr]
            sig_ptr += 1
            if sig['cycle_num'] in open_positions:
                continue
            capital_base = (cash + _mark_to_market(open_positions, row)) if config.compounding else config.initial_capital
            alloc = capital_base * sig['tranche_pct']
            fill_price = row['Close'] * (1 + config.slippage_pct)
            qty = (alloc * (1 - config.fee_pct)) / fill_price
            cash -= alloc
            open_positions[sig['cycle_num']] = {
                'tranches': [{'entry_date': date, 'entry_price': fill_price, 'qty': qty}],
                'stop_price': sig['stop_price'],
                'target_price': sig['target_price'],
                'low_price': sig['low_price'],
                'tranche_pct': sig['tranche_pct'],
                'next_tranche_idx': 1,
                'max_tranches': sig['max_tranches'],
                'next_tranche_due': date + pd.Timedelta(days=5),
            }

        position_value = _mark_to_market(open_positions, row)
        equity_rows.append({'date': date, 'cash': cash, 'position_value': position_value, 'equity': cash + position_value})

    trades_df = pd.DataFrame(trades)
    equity_df = pd.DataFrame(equity_rows).set_index('date')
    return trades_df, equity_df
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_backtester.py -v`
Expected: PASS (22 tests total)

- [ ] **Step 5: Commit**

```bash
git add backtester.py tests/test_backtester.py
git commit -m "feat: add bar-by-bar portfolio simulation with tranche pyramiding"
```

---

### Task 4: Performance metrics

**Files:**
- Modify: `backtester.py`
- Test: `tests/test_backtester.py`

**Interfaces:**
- Consumes: `trades_df`, `equity_df` from `simulate_portfolio` (Task 3).
- Produces: `compute_performance_metrics(trades_df: pd.DataFrame, equity_df: pd.DataFrame) -> dict` with keys `total_return_pct, cagr_pct, max_drawdown_pct, sharpe_ratio, num_trades, win_rate_pct, avg_r_multiple, profit_factor`.

- [ ] **Step 1: Write the failing tests**

```python
# append to tests/test_backtester.py
from backtester import compute_performance_metrics


def test_compute_performance_metrics_empty_equity_returns_empty_dict():
    assert compute_performance_metrics(pd.DataFrame(), pd.DataFrame()) == {}


def test_compute_performance_metrics_no_trades():
    dates = pd.date_range('2023-01-01', periods=10)
    equity_df = pd.DataFrame({'cash': [10000.0] * 10, 'position_value': [0.0] * 10,
                               'equity': [10000.0] * 10}, index=dates)
    metrics = compute_performance_metrics(pd.DataFrame(), equity_df)
    assert metrics['num_trades'] == 0
    assert metrics['win_rate_pct'] == 0.0
    assert metrics['total_return_pct'] == 0.0


def test_compute_performance_metrics_wins_and_losses():
    dates = pd.date_range('2023-01-01', periods=365 * 2)
    equity = [10000.0 * (1.0002 ** i) for i in range(len(dates))]
    equity_df = pd.DataFrame({'cash': equity, 'position_value': [0.0] * len(dates),
                               'equity': equity}, index=dates)
    trades_df = pd.DataFrame([
        {'pnl': 500.0, 'r_multiple': 2.0},
        {'pnl': -200.0, 'r_multiple': -1.0},
        {'pnl': 300.0, 'r_multiple': 1.5},
    ])
    metrics = compute_performance_metrics(trades_df, equity_df)
    assert metrics['num_trades'] == 3
    assert round(metrics['win_rate_pct'], 2) == round(2 / 3 * 100, 2)
    assert metrics['profit_factor'] == pytest.approx(800.0 / 200.0)
    assert metrics['avg_r_multiple'] == pytest.approx((2.0 - 1.0 + 1.5) / 3)
    assert metrics['total_return_pct'] > 0
    assert metrics['cagr_pct'] > 0
    assert metrics['max_drawdown_pct'] <= 0.0


def test_compute_performance_metrics_all_losses_finite_profit_factor():
    dates = pd.date_range('2023-01-01', periods=5)
    equity_df = pd.DataFrame({'cash': [9000.0] * 5, 'position_value': [0.0] * 5,
                               'equity': [9000.0] * 5}, index=dates)
    trades_df = pd.DataFrame([{'pnl': -100.0, 'r_multiple': -1.0}])
    metrics = compute_performance_metrics(trades_df, equity_df)
    assert metrics['profit_factor'] == 0.0
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_backtester.py -v`
Expected: FAIL with `ImportError: cannot import name 'compute_performance_metrics'`

- [ ] **Step 3: Write the implementation**

```python
# append to backtester.py

def compute_performance_metrics(trades_df: pd.DataFrame, equity_df: pd.DataFrame) -> dict:
    if equity_df.empty:
        return {}

    initial = equity_df['equity'].iloc[0]
    final = equity_df['equity'].iloc[-1]
    total_return_pct = (final / initial - 1) * 100.0 if initial > 0 else 0.0

    n_days = (equity_df.index[-1] - equity_df.index[0]).days
    n_years = n_days / 365.25 if n_days > 0 else 0.0
    cagr_pct = ((final / initial) ** (1.0 / n_years) - 1.0) * 100.0 if n_years > 0 and initial > 0 else 0.0

    running_max = equity_df['equity'].cummax()
    drawdown = (equity_df['equity'] - running_max) / running_max.replace(0, np.nan)
    max_drawdown_pct = float(drawdown.min() * 100.0) if not drawdown.empty else 0.0

    daily_returns = equity_df['equity'].pct_change().dropna()
    sharpe_ratio = (
        float(daily_returns.mean() / daily_returns.std() * np.sqrt(365))
        if len(daily_returns) > 1 and daily_returns.std() > 0 else 0.0
    )

    if trades_df.empty:
        return {
            'total_return_pct': total_return_pct,
            'cagr_pct': cagr_pct,
            'max_drawdown_pct': max_drawdown_pct,
            'sharpe_ratio': sharpe_ratio,
            'num_trades': 0,
            'win_rate_pct': 0.0,
            'avg_r_multiple': 0.0,
            'profit_factor': 0.0,
        }

    wins = trades_df[trades_df['pnl'] > 0]
    losses = trades_df[trades_df['pnl'] <= 0]
    win_rate_pct = float(len(wins) / len(trades_df) * 100.0)
    avg_r_multiple = float(trades_df['r_multiple'].mean())
    gross_win = float(wins['pnl'].sum())
    gross_loss = float(abs(losses['pnl'].sum()))
    profit_factor = (gross_win / gross_loss) if gross_loss > 0 else 0.0

    return {
        'total_return_pct': total_return_pct,
        'cagr_pct': cagr_pct,
        'max_drawdown_pct': max_drawdown_pct,
        'sharpe_ratio': sharpe_ratio,
        'num_trades': int(len(trades_df)),
        'win_rate_pct': win_rate_pct,
        'avg_r_multiple': avg_r_multiple,
        'profit_factor': profit_factor,
    }
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_backtester.py -v`
Expected: PASS (26 tests total)

- [ ] **Step 5: Commit**

```bash
git add backtester.py tests/test_backtester.py
git commit -m "feat: add backtest performance metrics (CAGR, drawdown, Sharpe, R-multiple)"
```

---

### Task 5: End-to-end orchestrator

**Files:**
- Modify: `backtester.py`
- Test: `tests/test_backtester.py`

**Interfaces:**
- Consumes: `cycle_engine.get_calculated_data(params) -> dict | None` (existing, unmodified), `confluence.calculate_confluence_scores(cycles, df, ...) -> dict` (existing, unmodified), plus `BacktestConfig`, `generate_long_signals`, `simulate_portfolio`, `compute_performance_metrics` from Tasks 1–4.
- Produces: `run_backtest(params: dict) -> dict | None` with keys `df, signals, trades, equity, metrics`. `params` is the same dict shape as `cycle_engine.render_settings_panel()` returns, plus an optional `backtest_config: BacktestConfig` key.

- [ ] **Step 1: Write the failing tests**

```python
# append to tests/test_backtester.py
import backtester as bt_module
from backtester import run_backtest


def make_full_calc_fixture():
    """40-day df with one clean Bull DCL cycle plus the columns
    confluence.calculate_confluence_scores needs (SMA_10, DSS, DSS_Bullish_Cross,
    Macro_Phase, High/Low/Close for ATR)."""
    n = 40
    dates = pd.date_range('2023-01-01', periods=n)
    closes = [100.0] * 10 + [90.0] + [100.0 + i for i in range(n - 11)]
    df = pd.DataFrame({
        'Open': closes, 'High': [c + 3 for c in closes], 'Low': [c - 3 for c in closes],
        'Close': closes, 'Volume': [1000.0] * n,
        'DSS': [50.0] * n, 'DSS_Bullish_Cross': [False] * n,
        'Macro_Phase': ['Bullish (3.0 Yrs)'] * n,
    }, index=dates)
    df.loc[dates[10], 'Low'] = 85.0
    df['SMA_10'] = df['Close'].rolling(10, min_periods=1).mean()

    daily_cycle = {
        'cycle_num': 1, 'low_date': dates[10], 'low_price': 85.0,
        'window_start': dates[5], 'window_end': dates[15],
        'invalidated': False, 'invalidation_date': None,
        'regime': 'Bull', 'ongoing': False,
    }
    weekly_cycle = {
        'cycle_num': 1, 'low_date': dates[0], 'low_price': 95.0,
        'window_start': dates[0], 'window_end': dates[5],
        'invalidated': False, 'invalidation_date': None,
        'regime': 'Bull', 'ongoing': False,
    }
    return {
        'df': df,
        'daily_cycles': [daily_cycle],
        'weekly_cycles': [weekly_cycle],
        'major_cycles': [],
    }


def test_run_backtest_end_to_end(monkeypatch):
    fixture = make_full_calc_fixture()
    import cycle_engine
    monkeypatch.setattr(cycle_engine, 'get_calculated_data', lambda params: fixture)

    params = {'ticker': 'BTC-USD', 'backtest_config': BacktestConfig(min_grade='Weak', use_wcl_filter=False)}
    result = run_backtest(params)

    assert result is not None
    assert 'metrics' in result
    assert isinstance(result['trades'], pd.DataFrame)
    assert isinstance(result['equity'], pd.DataFrame)
    assert len(result['equity']) == len(fixture['df'])


def test_run_backtest_returns_none_when_no_data(monkeypatch):
    import cycle_engine
    monkeypatch.setattr(cycle_engine, 'get_calculated_data', lambda params: None)
    assert run_backtest({'ticker': 'BTC-USD'}) is None
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_backtester.py -v`
Expected: FAIL with `ImportError: cannot import name 'run_backtest'`

- [ ] **Step 3: Write the implementation**

```python
# append to backtester.py

def run_backtest(params: dict):
    """
    End-to-end: load data + cycles via cycle_engine, score confluence via
    confluence.calculate_confluence_scores, generate Bull-regime long
    signals, simulate the portfolio, and score performance.

    `params` matches cycle_engine.render_settings_panel()'s return shape,
    plus an optional `backtest_config: BacktestConfig` key.
    """
    from cycle_engine import get_calculated_data
    from confluence import calculate_confluence_scores

    calc = get_calculated_data(params)
    if calc is None:
        return None

    df = calc['df']
    daily_cycles = calc['daily_cycles']
    weekly_cycles = calc['weekly_cycles']

    config = params.get('backtest_config') or BacktestConfig()

    dcl_confluence = calculate_confluence_scores(daily_cycles, df, use_atr_stop=True)
    wcl_confluence = calculate_confluence_scores(weekly_cycles, df, use_atr_stop=True, is_weekly=True)

    signals = generate_long_signals(
        daily_cycles, dcl_confluence, df, config,
        wcl_cycles=weekly_cycles, wcl_confluence=wcl_confluence,
    )
    trades_df, equity_df = simulate_portfolio(df, signals, config)
    metrics = compute_performance_metrics(trades_df, equity_df)

    return {
        'df': df,
        'signals': signals,
        'trades': trades_df,
        'equity': equity_df,
        'metrics': metrics,
    }
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_backtester.py -v`
Expected: PASS (28 tests total)

- [ ] **Step 5: Run the full test suite to confirm no regressions**

Run: `pytest tests/ -v`
Expected: PASS (all existing `test_confluence.py` / `test_risk_geometry.py` tests plus the new 28 unchanged and green)

- [ ] **Step 6: Commit**

```bash
git add backtester.py tests/test_backtester.py
git commit -m "feat: add end-to-end run_backtest orchestrator"
```

---

### Task 6: Streamlit backtest results page

**Files:**
- Create: `pages/3_Backtest.py`

**Interfaces:**
- Consumes: `backtester.run_backtest(params) -> dict | None`, `backtester.BacktestConfig`, `cycle_engine.render_settings_panel()`, `cycle_engine.apply_global_theme()` (all existing/Task 5, unmodified).

- [ ] **Step 1: Write the page**

```python
# pages/3_Backtest.py
import streamlit as st
import plotly.graph_objects as go
from cycle_engine import render_settings_panel, apply_global_theme
from backtester import BacktestConfig, run_backtest

st.set_page_config(page_title="Cycle Backtest", layout="wide")
palette = apply_global_theme()

st.title("BTC Cycle Strategy Backtest (Long-Only, Bull Regime)")
st.caption(
    "Phase 1: DCL/WCL confluence-graded pyramid longs against the ATR-anchored "
    "stop. Bear-regime short/hedge is out of scope for this backtest."
)

params = render_settings_panel(is_collapsed=True)

with st.expander("Backtest Settings", expanded=True):
    col1, col2, col3 = st.columns(3)
    with col1:
        initial_capital = st.number_input("Initial Capital ($)", value=100_000.0, step=10_000.0)
        min_grade = st.selectbox("Minimum Confluence Grade", ["Strong", "Moderate", "Weak"], index=0)
    with col2:
        tranche_pct = st.slider("Tranche Size (% of capital)", 0.05, 0.50, 0.20, step=0.05)
        max_tranches = st.slider("Max Tranches per Cycle", 1, 5, 3)
    with col3:
        use_wcl_filter = st.checkbox("Require Bull WCL Alignment", value=True)
        compounding = st.checkbox("Compound Position Sizing", value=False)

params["backtest_config"] = BacktestConfig(
    initial_capital=initial_capital,
    tranche_pct=tranche_pct,
    max_tranches=max_tranches,
    min_grade=min_grade,
    use_wcl_filter=use_wcl_filter,
    compounding=compounding,
)

result = run_backtest(params)

if result is None:
    st.error(f"No data found for {params.get('ticker')}")
    st.stop()

metrics = result["metrics"]
if not metrics or metrics.get("num_trades", 0) == 0:
    st.warning("No trades were generated with the current settings. Try lowering the minimum confluence grade.")
    st.stop()

m1, m2, m3, m4 = st.columns(4)
m1.metric("Total Return", f"{metrics['total_return_pct']:.1f}%")
m2.metric("CAGR", f"{metrics['cagr_pct']:.1f}%")
m3.metric("Max Drawdown", f"{metrics['max_drawdown_pct']:.1f}%")
m4.metric("Sharpe Ratio", f"{metrics['sharpe_ratio']:.2f}")

m5, m6, m7, m8 = st.columns(4)
m5.metric("Trades", f"{metrics['num_trades']}")
m6.metric("Win Rate", f"{metrics['win_rate_pct']:.1f}%")
m7.metric("Avg R-Multiple", f"{metrics['avg_r_multiple']:.2f}R")
m8.metric("Profit Factor", f"{metrics['profit_factor']:.2f}")

equity_df = result["equity"]
fig = go.Figure()
fig.add_trace(go.Scatter(x=equity_df.index, y=equity_df["equity"], mode="lines", name="Equity"))
fig.update_layout(title="Equity Curve", height=400)
st.plotly_chart(fig, use_container_width=True)

st.subheader("Trade Log")
st.dataframe(result["trades"], use_container_width=True)
```

- [ ] **Step 2: Manual smoke test**

Run: `streamlit run app.py` (or `streamlit run "pages/3_Backtest.py"` directly), open the "Backtest" page in the sidebar, confirm it loads BTC-USD data, shows metrics, an equity curve, and a trade log without exceptions. Toggle "Minimum Confluence Grade" to "Weak" and confirm the trade count increases.

- [ ] **Step 3: Commit**

```bash
git add "pages/3_Backtest.py"
git commit -m "feat: add Streamlit backtest results page"
```

---

## Self-Review

**Spec coverage:**
- DCL/WCL cycle detection reuse (`cycle_engine.get_calculated_data`) → Task 5.
- Confluence grading + ATR stop/target reuse (`confluence.calculate_confluence_scores`) → Tasks 2, 5.
- Bull-regime pyramid long entries with tranche adds while the low holds → Tasks 2, 3.
- WCL-regime alignment filter (per `use_wcl_filter`, from the design spec's cycle-stacking idea) → Task 2.
- Stop/target/invalidation exits → Task 3.
- Performance reporting (win rate, R-multiple, drawdown, CAGR, Sharpe) → Task 4.
- UI exposure consistent with existing multipage app → Task 6.
- Bear-regime short/hedge → explicitly scoped out in Global Constraints (no detection rule exists in the codebase to backtest against).

**Placeholder scan:** No TBDs; every function signature, column name, and config field is spelled out in Task 1–5 code blocks.

**Type consistency:** `BacktestConfig` fields (`tranche_pct`, `max_tranches`, `min_grade`, `use_wcl_filter`, `compounding`, `fee_pct`, `slippage_pct`, `initial_capital`) are used identically across Tasks 2, 3, 5, and 6. Signal dict keys (`cycle_num`, `low_date`, `low_price`, `confirm_date`, `entry_date`, `stop_price`, `target_price`, `tranche_pct`, `max_tranches`) match between `generate_long_signals` (Task 2) and `simulate_portfolio` (Task 3). `trades_df`/`equity_df` column names match between `simulate_portfolio` (Task 3) and `compute_performance_metrics` (Task 4).

**Review Focus coverage:** empty signals (Task 3 `test_simulate_portfolio_no_signals_returns_empty_frames`, Task 4 `test_compute_performance_metrics_no_trades`), same-bar stop/target conflict (Task 3 `test_simulate_portfolio_same_bar_stop_and_target_prefers_stop`), zero risk distance (Task 3 `test_simulate_portfolio_zero_risk_distance_no_crash`), open position at data end (Task 3 `test_simulate_portfolio_open_position_at_data_end_marks_to_market`), duplicate signal for an already-open cycle (Task 3 `test_simulate_portfolio_duplicate_signal_same_cycle_ignored`).
