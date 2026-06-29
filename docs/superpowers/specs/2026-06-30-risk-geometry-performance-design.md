# Risk Geometry & Performance Analysis Design

**Date:** 2026-06-30  
**Status:** Approved

---

## Goal

For every historical DCL and WCL, compute the actual risk geometry that occurred: how far price moved against the entry before recovering (MAE), how far it fell when the cycle failed (failure depth), and how the short-side entry looked in bear regimes. Aggregate these into stats tables grouped by indicator factor, confluence score tier, and regime. For the current active cycle, show a text projection of expected downside based on matching historical setups.

This is a **data-first** phase. Signal generation is out of scope.

---

## Context

**Trading model:**
- Cycle analysis (DCL/WCL) identifies WHEN — not WHERE — a low is likely
- Entries are iceberg/pyramid style: ~20% of portfolio initial, add margin if low holds
- Additional margin deployed only when low/high confirmed held
- Leveraged futures → downside risk from cycle failure is the primary concern

**Bull regime:** Pyramid long at DCL/WCL lows. Risk = cycle invalidates → further downside.  
**Bear regime:** Pyramid short at bounce highs after DCL/WCL exhausts sellers. Also hedge longs at DCL/WCL timing. Risk = cycle reversal → short squeezed.  
**Aggressive right-translated DCL in bull:** Strong long structure but still protect downside — know MAE range to size stop.

---

## Existing Codebase

- `app.py` — Streamlit app, ~1330 lines, single file
- `confluence.py` — `score_dcl_confluence()` for DCL cycles: 7 factors, grade, R:R
- DCL confluence UI already rendered below cycle log tabs
- WCL cycles exist in `weekly_cycles` list (same dict structure as `daily_cycles`) but have no confluence scoring yet
- Each cycle dict has: `low_date`, `low_price`, `peak_date`, `peak_price`, `max_gain_pct`, `post_peak_drawdown_pct`, `invalidated`, `invalidation_date`, `regime`, `cycle_num`, `ongoing`
- `df` has columns: `Open`, `High`, `Low`, `Close`, `Volume`, `RSI`, `StochRSI_K`, `Macro_Phase`

---

## New File: `risk_geometry.py`

Pure functions. No Streamlit. Fully testable.

### Core Computations

**`compute_mae(cycle, df, all_cycles) -> float`**  
Max Adverse Excursion — % below cycle low that price traded before the next cycle low.  
- Find `next_low_date` from `all_cycles` (first cycle with `low_date > cycle['low_date']`)
- Search `df['Low']` between `cycle['low_date']` and `next_low_date` (or `df.index[-1]` if no next)
- MAE = `max(0, (cycle['low_price'] - min_low_in_range) / cycle['low_price'] * 100)`
- For ongoing/future cycles: MAE computed to current date

**`compute_failure_depth(cycle, df, all_cycles) -> float`**  
Only meaningful for invalidated cycles. How far below the cycle low did price continue.  
- If `cycle['invalidated']` is False → return `0.0`
- Start from `cycle['invalidation_date']`, find lowest `df['Low']` between invalidation and next structural low (next cycle low, or 90 days, whichever comes first)
- Failure depth = `(cycle['low_price'] - absolute_bottom) / cycle['low_price'] * 100`

**`compute_bear_mae(cycle, df, all_cycles) -> float`**  
Bear-regime short-side risk. How far above the cycle HIGH did price rally before falling.  
- Only computed when `cycle['regime'] == 'Bear'` and `cycle['peak_date'] is not None`
- Find `cycle_high` = `cycle['peak_price']`
- Search `df['High']` from `cycle['peak_date']` to next cycle low date
- Bear MAE = `max(0, (max_high_in_range - cycle_high) / cycle_high * 100)`
- If Bull regime or no peak: return `0.0`

**`compute_all_risk_geometry(cycles, df) -> list[dict]`**  
Runs all three computations for every cycle in `cycles`. Returns list of dicts:
```python
{
    'cycle_num': int,
    'low_date': Timestamp,
    'low_price': float,
    'regime': str,           # 'Bull' or 'Bear'
    'mae_pct': float,        # % below low price moved before recovering
    'failure_depth_pct': float,  # % below low price fell after invalidation (0 if held)
    'bear_mae_pct': float,   # % above peak price rallied in bear (0 if bull or no peak)
    'invalidated': bool,
    'ongoing': bool,
}
```

### Aggregation Functions

**`summarize_by_factor(geo_list, confluence_dict) -> pd.DataFrame`**  
For each of the 7 factors: split cycles into `factor=True` vs `factor=False` groups.  
Columns: `Factor | Met n | Met MAE% | Met WinRate | Met AvgGain% | NotMet n | NotMet MAE% | NotMet WinRate | NotMet AvgGain%`  
Win = cycle not invalidated.  
`AvgGain%` = from `confluence_dict[cycle_num]['potential_gain_pct']` (historical avg for regime).

**`summarize_by_score_tier(geo_list, confluence_dict) -> pd.DataFrame`**  
Group by grade: Strong / Moderate / Weak.  
Columns: `Grade | n | Avg MAE% | P90 MAE% | Win Rate | Avg Gain% | Avg Fail Depth%`

**`summarize_by_regime(geo_list, dcl_cycles) -> pd.DataFrame`**  
Group by regime (Bull / Bear).  
Columns: `Regime | n | Long Avg Gain% | Short Avg Gain% | Avg MAE% | P90 MAE% | Avg Fail Depth% | Bear MAE%`  
Long Avg Gain = `max_gain_pct` from cycle dict. Short Avg Gain = `post_peak_drawdown_pct` from cycle dict.

### Projection Function

**`project_downside(current_cycle, geo_list, confluence_dict) -> dict`**  
Find historical cycles matching `current_cycle`'s regime and grade tier.  
Returns:
```python
{
    'n_similar': int,
    'median_mae_pct': float,
    'p90_mae_pct': float,
    'median_fail_depth_pct': float,  # among failed similar cycles
    'n_failed': int,
    'soft_stop_price': float,   # low_price * (1 - median_mae_pct/100)
    'hard_stop_price': float,   # low_price * (1 - p90_mae_pct/100)
}
```
If `n_similar < 3`: returns `None` (not enough data to project).

---

## WCL Confluence Scoring

Reuse `score_dcl_confluence(cycle, df, weekly_cycles, avg_gain_bull, avg_gain_bear)` directly — function is cycle-type agnostic.  
Compute `wcl_avg_gain_bull` and `wcl_avg_gain_bear` from completed WCL cycles (same pattern as DCL).

---

## UI Additions (all below chart, after existing DCL Confluence section)

### Section 1: WCL Confluence Analysis
Mirror of existing DCL Confluence section. Current WCL card + historical WCL confluence table. Identical layout, different data.

### Section 2: Risk Geometry — Historical Stats (DCL)
Three `st.dataframe` tables inside a `st.expander("DCL Risk Geometry Stats", expanded=True)`:

**Table A — By Indicator Factor**
```
Factor             | Met n | Met MAE% | Met Win% | NotMet n | NotMet MAE% | NotMet Win%
RSI < 40           |  34   |  1.8%    |  79%     |  18      |  3.9%       |  51%
StochRSI K < 0.25  | ...
...
```

**Table B — By Score Tier**
```
Grade    | n  | Avg MAE% | P90 MAE% | Win Rate | Avg Gain% | Avg Fail Depth%
Strong   | 20 | 1.1%     | 2.8%     | 82%      | 28%       | 18%
Moderate | 15 | 2.3%     | 4.1%     | 64%      | 19%       | 24%
Weak     | 10 | 4.2%     | 7.3%     | 43%      | 9%        | 33%
```

**Table C — By Regime**
```
Regime | n  | Long Avg Gain% | Short Avg Gain% | Avg MAE% | P90 MAE% | Fail Depth%
Bull   | 30 | 25%            | 12%             | 1.5%     | 3.2%     | 17%
Bear   | 18 | 8%             | 18%             | 3.4%     | 6.1%     | 29%
```

### Section 3: Risk Geometry — Historical Stats (WCL)
Same three tables, WCL data. Inside `st.expander("WCL Risk Geometry Stats", expanded=False)`.

### Section 4: Live DCL Risk Projection
Text card (dark panel, colored border matching grade).  
Shows for current active DCL:
```
Current DCL Risk Projection (Bull / Strong — 12 similar past DCLs)
Median MAE:      1.8%   →  Soft stop: $94,221
90th Pct MAE:    3.2%   →  Hard stop: $93,087
Avg Fail Depth:  17%    →  If cycle fails: ~$79,850
Failed cycles:   2 of 12 (17%)
```
If fewer than 3 similar cycles: show "Insufficient historical data (n={n})".

### Section 5: Live WCL Risk Projection
Same card format for current active WCL.

---

## Spec Self-Review

**Placeholder scan:** No TBDs. All columns named explicitly. All function signatures defined.

**Internal consistency:**
- `compute_all_risk_geometry` returns `bear_mae_pct` — used in `summarize_by_regime` Table C column `Bear MAE%`. ✓
- WCL confluence uses same `score_dcl_confluence` function — no new function needed. ✓
- `project_downside` returns `None` when `n_similar < 3` — UI must handle this case. ✓
- `ongoing` cycles included in MAE computation (to current date) — noted in function spec. ✓

**Scope:** Single implementation plan. No decomposition needed.

**Ambiguity resolved:**
- "Win" = cycle not invalidated (not price-target based)
- "Similar cycles" for projection = same regime + same grade tier (Strong/Moderate/Weak)
- Bear MAE only computed for bear-regime cycles with a confirmed peak — 0.0 otherwise
- `n_similar < 3` threshold for projection — explicit, not vague
