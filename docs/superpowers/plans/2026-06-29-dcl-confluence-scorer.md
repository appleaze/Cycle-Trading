# DCL Confluence Scorer Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** For every Daily Cycle Low, compute a 7-factor confluence score that grades the low (Strong / Moderate / Weak), flags it as tradeable or not, and shows potential upside target, downside stop, and R:R ratio.

**Architecture:** Pure scoring logic lives in `confluence.py` (importable, testable, no Streamlit). `app.py` imports it, scores all historical DCLs after the existing cycle analysis, and renders a current-DCL card plus a historical confluence table beneath the cycle logs.

**Tech Stack:** Python 3.10+, pandas, numpy, streamlit, pytest

## Global Constraints

- No new pip dependencies — use only: streamlit, yfinance, plotly, pandas, numpy
- All monetary display uses `$` prefix with 2 decimal places
- Streamlit `unsafe_allow_html=True` already used in the codebase — OK to continue
- TradingView dark palette constants already defined in `app.py`: `TV_BG`, `TV_GREEN`, `TV_RED`, etc. — use them
- Never mutate the `daily_cycles` list in place; read-only access only
- `df` passed to `score_dcl_confluence` has columns: `Open`, `High`, `Low`, `Close`, `Volume` (may be 0 for some tickers), `RSI`, `StochRSI_K`, `Macro_Phase`

---

## File Map

| File | Action | Responsibility |
|------|--------|----------------|
| `confluence.py` | **Create** | Pure scoring engine — 7 factors, grade, tradeable flag, R:R |
| `tests/__init__.py` | **Create** | Empty — makes `tests/` a package |
| `tests/test_confluence.py` | **Create** | Pytest suite for `confluence.py` |
| `app.py` | **Modify** | Import scorer, compute scores after cycle analysis, render UI section |

---

## The 7 Confluence Factors

| # | Key | Condition | Rationale |
|---|-----|-----------|-----------|
| 1 | `rsi_oversold` | RSI at DCL date < 40 | Momentum exhaustion at low |
| 2 | `stoch_oversold` | StochRSI_K at DCL date < 0.25 | Stochastic confirms oversold |
| 3 | `in_window` | DCL date within `window_start`..`window_end` | Timing confluence |
| 4 | `bullish_macro` | `Macro_Phase` contains "Bullish" at DCL date | Favorable regime |
| 5 | `volume_spike` | Volume at DCL > 1.5× 20-day rolling avg | Capitulation flush |
| 6 | `right_translated` | Peak offset > 50% of cycle length to next DCL | Bull cycle structure |
| 7 | `not_invalidated` | `dcl['invalidated']` is False | Structural integrity |

**Grade:** Strong = score ≥ 5, Moderate = score 3–4, Weak = score 0–2  
**Tradeable:** score ≥ 5

**Upside target:** `low_price × (1 + avg_historical_gain_for_regime / 100)`  
**Downside stop:** `low_price × (1 - 1.5 / 100)` (fixed 1.5% below DCL)  
**R:R ratio:** `potential_gain_pct / 1.5`

---

### Task 1: Confluence Engine

**Files:**
- Create: `G:\Dean\Cycles-Trading\confluence.py`
- Create: `G:\Dean\Cycles-Trading\tests\__init__.py`
- Create: `G:\Dean\Cycles-Trading\tests\test_confluence.py`

**Interfaces:**
- Consumes: nothing (standalone module)
- Produces:
  - `score_dcl_confluence(dcl: dict, df: pd.DataFrame, all_daily_cycles: list, avg_gain_bull: float, avg_gain_bear: float, stop_pct: float = 1.5) -> dict`
  - Return dict keys: `score` (int), `max_score` (int 7), `factors` (dict[str, bool]), `grade` (str), `tradeable` (bool), `upside_target` (float), `downside_stop` (float), `risk_reward` (float), `potential_gain_pct` (float), `potential_loss_pct` (float)
  - `TRADEABLE_THRESHOLD = 5`
  - `STRONG_THRESHOLD = 5`
  - `MODERATE_THRESHOLD = 3`
  - `FACTOR_LABELS: dict[str, str]`

---

- [ ] **Step 1: Write the failing tests**

Create `G:\Dean\Cycles-Trading\tests\__init__.py` — empty file.

Create `G:\Dean\Cycles-Trading\tests\test_confluence.py`:

```python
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
    """Minimal next-DCL dict — only low_date needed for translation calc."""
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
    dcl = make_dcl(peak_date='2023-02-20')   # peak 21d into ~44d cycle → right-translated
    next_dcl = make_next_dcl('2023-03-15')   # cycle = 44d, peak at day 21 → >22 → True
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
    df = make_df(rsi_at_end=45.0)  # RSI >= 40 → False
    dcl = make_dcl(peak_date='2023-02-20')
    next_dcl = make_next_dcl('2023-03-15')
    result = score_dcl_confluence(dcl, df, [dcl, next_dcl], 30.0, 10.0)
    assert result['factors']['rsi_oversold'] is False
    assert result['score'] == 6


def test_stoch_not_oversold_reduces_score():
    df = make_df(stoch_k_at_end=0.35)  # >= 0.25 → False
    dcl = make_dcl(peak_date='2023-02-20')
    next_dcl = make_next_dcl('2023-03-15')
    result = score_dcl_confluence(dcl, df, [dcl, next_dcl], 30.0, 10.0)
    assert result['factors']['stoch_oversold'] is False
    assert result['score'] == 6


def test_low_outside_window_reduces_score():
    df = make_df()
    # low_date=2023-01-30, window 2023-02-05..2023-02-15 → outside
    dcl = make_dcl(window_start='2023-02-05', window_end='2023-02-15', peak_date='2023-02-20')
    next_dcl = make_next_dcl('2023-03-15')
    result = score_dcl_confluence(dcl, df, [dcl, next_dcl], 30.0, 10.0)
    assert result['factors']['in_window'] is False
    assert result['score'] == 6


def test_bearish_macro_reduces_score():
    df = make_df(macro='Bearish (1.0 Yrs)')
    dcl = make_dcl(regime='Bear', peak_date='2023-02-20')
    next_dcl = make_next_dcl('2023-03-15')
    result = score_dcl_confluence(dcl, df, [dcl, next_dcl], 30.0, 10.0)
    assert result['factors']['bullish_macro'] is False
    assert result['score'] == 6


def test_no_volume_spike_reduces_score():
    # volume_at_end == base_volume → ratio=1.0, not > 1.5x avg
    df = make_df(volume_at_end=1000.0, base_volume=1000.0)
    dcl = make_dcl(peak_date='2023-02-20')
    next_dcl = make_next_dcl('2023-03-15')
    result = score_dcl_confluence(dcl, df, [dcl, next_dcl], 30.0, 10.0)
    assert result['factors']['volume_spike'] is False
    assert result['score'] == 6


def test_left_translated_reduces_score():
    # low_date=2023-01-30, next=2023-03-15 → 44d cycle
    # peak 2023-02-05 → 6d from low → 6 < 22 → left-translated
    df = make_df()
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
    dcl = make_dcl(invalidated=True, peak_date='2023-02-20')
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
```

- [ ] **Step 2: Run tests — verify they all fail with ImportError**

```
cd G:\Dean\Cycles-Trading
python -m pytest tests/test_confluence.py -v 2>&1 | head -20
```

Expected: `ModuleNotFoundError: No module named 'confluence'`

- [ ] **Step 3: Write `confluence.py`**

Create `G:\Dean\Cycles-Trading\confluence.py`:

```python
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
    'volume_spike':     'Volume Spike (>1.5× 20d Avg)',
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
```

- [ ] **Step 4: Run tests — verify all pass**

```
cd G:\Dean\Cycles-Trading
python -m pytest tests/test_confluence.py -v
```

Expected: all 20 tests `PASSED`

- [ ] **Step 5: Commit**

```bash
cd G:\Dean\Cycles-Trading
git init  # only if not already a git repo
git add confluence.py tests/__init__.py tests/test_confluence.py
git commit -m "feat: add DCL confluence scoring engine with R:R calculator"
```

---

### Task 2: UI Integration

**Files:**
- Modify: `G:\Dean\Cycles-Trading\app.py:581-605` (after `run_all_cycle_analysis` call)
- Modify: `G:\Dean\Cycles-Trading\app.py:1204-1246` (after detailed cycle logs tabs)

**Interfaces:**
- Consumes:
  - `score_dcl_confluence(dcl, df, all_daily_cycles, avg_gain_bull, avg_gain_bear) -> dict` from Task 1
  - `FACTOR_LABELS: dict[str, str]` from Task 1
  - `daily_cycles: list[dict]` — already computed by `run_all_cycle_analysis`
  - `latest_active_dcl: dict | None` — already computed
  - `df: pd.DataFrame` — already loaded
  - `TV_BG`, `TV_GREEN`, `TV_RED`, `TV_ORANGE`, `TV_TEXT` — already defined in `app.py`
- Produces: rendered Streamlit UI section below cycle logs

---

- [ ] **Step 1: Add import at top of `app.py`**

Open `G:\Dean\Cycles-Trading\app.py`. Find line 1 (`import streamlit as st`). Add after the existing imports block (after line 7 `from plotly.subplots import make_subplots`):

```python
from confluence import score_dcl_confluence, FACTOR_LABELS
```

- [ ] **Step 2: Compute confluence scores after cycle analysis**

Find this block in `app.py` (around line 601–605):

```python
is_dynamic = "Dynamic" in projection_type
daily_cycles, weekly_cycles, major_cycles = run_all_cycle_analysis(
    df, reference_date, min_days, max_days, min_weeks, max_weeks,
    is_dynamic, macro_division, hard_crash_pct_val, macro_years
)
```

Directly after that block, add:

```python
# Compute global avg gains by regime (exclude ongoing cycle — no final data yet)
completed_bull_gains = [
    c['max_gain_pct'] for c in daily_cycles
    if c['low_date'] is not None and c.get('regime') == 'Bull' and not c.get('ongoing', False)
]
completed_bear_gains = [
    c['max_gain_pct'] for c in daily_cycles
    if c['low_date'] is not None and c.get('regime') == 'Bear' and not c.get('ongoing', False)
]
global_avg_gain_bull = float(np.mean(completed_bull_gains)) if completed_bull_gains else 0.0
global_avg_gain_bear = float(np.mean(completed_bear_gains)) if completed_bear_gains else 0.0

dcl_confluence = {
    c['cycle_num']: score_dcl_confluence(
        c, df, daily_cycles, global_avg_gain_bull, global_avg_gain_bear
    )
    for c in daily_cycles if c['low_date'] is not None
}
```

- [ ] **Step 3: Render confluence UI section**

Find this line near the bottom of `app.py` (around line 1248):

```python
st.markdown("""
### How the Strategy Engine Works:
```

Insert the following block **immediately before** that line:

```python
# --- DCL Confluence Analysis ---
GRADE_COLORS = {'Strong': '#26a69a', 'Moderate': '#ff9800', 'Weak': '#ef5350'}

st.subheader("DCL Confluence Analysis")

if latest_active_dcl is not None:
    conf = dcl_confluence.get(latest_active_dcl['cycle_num'])
    if conf:
        grade_color = GRADE_COLORS[conf['grade']]
        tradeable_label = "TRADEABLE" if conf['tradeable'] else "NOT TRADEABLE"
        st.markdown(
            f"""
            <div style="background-color:{TV_BG}; border:1px solid {grade_color};
                        border-left:5px solid {grade_color}; padding:16px;
                        border-radius:6px; margin-bottom:12px;">
                <h4 style="color:{grade_color}; margin:0 0 8px 0;">
                    Current DCL (Cycle #{latest_active_dcl['cycle_num']}) —
                    {conf['grade']} ({conf['score']}/{conf['max_score']}) — {tradeable_label}
                </h4>
                <p style="color:#d1d4dc; margin:4px 0;">
                    <b>Upside Target:</b> ${conf['upside_target']:,.2f}
                    (+{conf['potential_gain_pct']:.1f}%) &nbsp;|&nbsp;
                    <b>Downside Stop:</b> ${conf['downside_stop']:,.2f}
                    (-{conf['potential_loss_pct']:.1f}%) &nbsp;|&nbsp;
                    <b>R:R Ratio:</b> {conf['risk_reward']:.1f}:1
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        factor_cols = st.columns(4)
        for i, (key, label) in enumerate(FACTOR_LABELS.items()):
            met = conf['factors'][key]
            color = '#26a69a' if met else '#ef5350'
            icon = '✓' if met else '✗'
            with factor_cols[i % 4]:
                st.markdown(
                    f'<span style="color:{color}; font-size:13px;"><b>{icon} {label}</b></span>',
                    unsafe_allow_html=True,
                )
else:
    st.info("No active DCL detected — confluence analysis unavailable.")

st.write("")

# Historical DCL Confluence Table
conf_rows = []
for c in sorted(
    [c for c in daily_cycles if c['low_date'] is not None],
    key=lambda x: x['low_date'],
):
    conf = dcl_confluence.get(c['cycle_num'])
    if conf is None:
        continue
    conf_rows.append({
        'Cycle #': f"DCL {c['cycle_num']}",
        'Low Date': c['low_date'].strftime('%Y-%m-%d'),
        'Regime': c.get('regime', ''),
        'Score': f"{conf['score']}/{conf['max_score']}",
        'Grade': conf['grade'],
        'Tradeable': 'Yes' if conf['tradeable'] else 'No',
        'Upside Target': f"${conf['upside_target']:,.2f}",
        'Downside Stop': f"${conf['downside_stop']:,.2f}",
        'R:R': f"{conf['risk_reward']:.1f}:1",
        'RSI<40': '✓' if conf['factors']['rsi_oversold'] else '✗',
        'StochK<.25': '✓' if conf['factors']['stoch_oversold'] else '✗',
        'In Window': '✓' if conf['factors']['in_window'] else '✗',
        'Bull Macro': '✓' if conf['factors']['bullish_macro'] else '✗',
        'Vol Spike': '✓' if conf['factors']['volume_spike'] else '✗',
        'Right Trans': '✓' if conf['factors']['right_translated'] else '✗',
        'Not Inval': '✓' if conf['factors']['not_invalidated'] else '✗',
    })

if conf_rows:
    st.dataframe(pd.DataFrame(conf_rows), width='stretch')
else:
    st.warning("No historical DCLs to display.")

```

- [ ] **Step 4: Smoke-test the app**

```
cd G:\Dean\Cycles-Trading
streamlit run app.py
```

Open browser. With BTC preset:
1. Page loads without error
2. "DCL Confluence Analysis" section visible below the cycle log tabs
3. Current DCL card shows: grade badge, upside target, downside stop, R:R ratio
4. 7 factor checkmarks visible (green ✓ or red ✗)
5. Historical table populated with all past DCLs

- [ ] **Step 5: Commit**

```bash
cd G:\Dean\Cycles-Trading
git add app.py
git commit -m "feat: render DCL confluence scores and R:R analysis in UI"
```

---

## Self-Review

### 1. Spec Coverage
| Requirement | Task |
|------------|------|
| Confluence indicator for DCL | Task 1 — 7-factor scorer |
| Determine if low is "strong" | Task 1 — grade (Strong/Moderate/Weak) |
| "Tradeable low" signal | Task 1 — `tradeable` bool (score ≥ 5) |
| Potential downside | Task 1 — `downside_stop`, `potential_loss_pct` |
| Potential upside | Task 1 — `upside_target`, `potential_gain_pct` |
| R:R ratio | Task 1 — `risk_reward` |
| Display current DCL analysis | Task 2 — colored card |
| Historical per-DCL table | Task 2 — confluence table |

All requirements covered. ✓

### 2. Placeholder Scan
No TBDs, no "handle edge cases", no "similar to Task N". ✓

### 3. Type Consistency
- `score_dcl_confluence` signature identical in test imports and Task 2 usage ✓
- `FACTOR_LABELS` keys match `factors` dict keys returned by engine ✓
- `dcl_confluence[cycle_num]` keyed on `int` cycle_num throughout ✓
