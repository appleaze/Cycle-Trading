import ssl
try:
    import certifi as _certifi
    _orig_ssl_ctx = ssl.create_default_context
    def _safe_ssl_ctx(purpose=ssl.Purpose.SERVER_AUTH, *, cafile=None, capath=None, cadata=None):
        if cafile is None and capath is None and cadata is None:
            cafile = _certifi.where()
        return _orig_ssl_ctx(purpose=purpose, cafile=cafile, capath=capath, cadata=cadata)
    ssl.create_default_context = _safe_ssl_ctx
except Exception:
    pass

import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import timedelta

# Define Presets
presets = {
    "Bitcoin (BTC-USD)": {
        "ticker": "BTC-USD",
        "anchor": pd.to_datetime("2022-11-22"),
        "dcl_min": 56,
        "dcl_max": 66,
        "wcl_min": 28,
        "wcl_max": 32,
        "macro_years": 4.0,
        "hard_crash_pct": 50
    },
    "S&P 500 (^GSPC)": {
        "ticker": "^GSPC",
        "anchor": pd.to_datetime("2022-10-12"),
        "dcl_min": 45,
        "dcl_max": 65,
        "wcl_min": 15,
        "wcl_max": 26,
        "macro_years": 4.0,
        "hard_crash_pct": 20
    },
    "Gold (GC=F)": {
        "ticker": "GC=F",
        "anchor": pd.to_datetime("2022-11-03"),
        "dcl_min": 35,
        "dcl_max": 55,
        "wcl_min": 16,
        "wcl_max": 28,
        "macro_years": 8.0,
        "hard_crash_pct": 15
    },
    "IHSG / JCI (^JKSE)": {
        "ticker": "^JKSE",
        "anchor": pd.to_datetime("2020-03-24"),
        "dcl_min": 36,
        "dcl_max": 44,
        "wcl_min": 22,
        "wcl_max": 26,
        "macro_years": 4.0,
        "hard_crash_pct": 20
    },
    "Custom Asset": {
        "ticker": "BTC-USD",
        "anchor": pd.to_datetime("2022-11-22"),
        "dcl_min": 56,
        "dcl_max": 66,
        "wcl_min": 28,
        "wcl_max": 32,
        "macro_years": 4.0,
        "hard_crash_pct": 20
    }
}

# --- Indicators ---
def calc_dss_bressert(df, pds=10, ema_len=9, trigger_len=5):
    low_min = df['Low'].rolling(window=pds).min()
    high_max = df['High'].rolling(window=pds).max()
    denom = high_max - low_min
    raw_stoch = 100.0 * (df['Close'] - low_min) / denom.replace(0, np.nan)
    raw_stoch = raw_stoch.fillna(0)
    
    x_pre_calc = raw_stoch.ewm(span=ema_len, adjust=False).mean()
    
    pre_min = x_pre_calc.rolling(window=pds).min()
    pre_max = x_pre_calc.rolling(window=pds).max()
    denom_pre = pre_max - pre_min
    raw_stoch_pre = 100.0 * (x_pre_calc - pre_min) / denom_pre.replace(0, np.nan)
    raw_stoch_pre = raw_stoch_pre.fillna(0)
    
    x_dss = raw_stoch_pre.ewm(span=ema_len, adjust=False).mean()
    x_trigger = x_dss.ewm(span=trigger_len, adjust=False).mean()
    
    return x_dss, x_trigger

@st.cache_data
def load_data(t, start):
    if not t or not isinstance(t, str) or t.strip() == "":
        return pd.DataFrame()
    df = yf.download(t, start=start)
    if df.index.tz is not None:
         df.index = df.index.tz_convert(None)
    return df

@st.cache_data
def prepare_dataframe(df, macro_division, hard_crash_pct, reference_date, macro_years):
    # Calculate Indicators
    dss, trigger = calc_dss_bressert(df)
    df['DSS'] = dss
    df['DSS_Trigger'] = trigger
    df['DSS_Bullish_Cross'] = (df['DSS'] > df['DSS_Trigger']) & (df['DSS'].shift(1) <= df['DSS_Trigger'].shift(1))
    df['DSS_Bearish_Cross'] = (df['DSS'] < df['DSS_Trigger']) & (df['DSS'].shift(1) >= df['DSS_Trigger'].shift(1))
    df['SMA_10'] = df['Close'].rolling(window=10, min_periods=1).mean()

    # Split macro phase dynamically using selected method
    if macro_division == "Historical Bear Markets (Hard Lows)":
        rolling_peak = df['Close'].rolling(window=500, min_periods=1).max()
        drawdown = (df['Close'] - rolling_peak) / rolling_peak
        macro_phases = []
        for dd in drawdown:
            if dd <= - (hard_crash_pct / 100.0):
                macro_phases.append("Bearish (Crash)")
            else:
                macro_phases.append("Bullish (Expansion)")
        df['Macro_Phase'] = pd.Series(macro_phases, index=df.index)
    elif macro_division == "Yearly Cycle (1-Year Grid)":
        macro_anchor = pd.to_datetime(reference_date)
        macro_phases = []
        for d in df.index:
            years_since = (d - macro_anchor).days / 365.25
            cycle_year = years_since % 1.0
            if cycle_year < 0.75:
                macro_phases.append("Bullish (9 Mos)")
            else:
                macro_phases.append("Bearish (3 Mos)")
        df['Macro_Phase'] = pd.Series(macro_phases, index=df.index)
    else:
        macro_anchor = pd.to_datetime(reference_date)
        bull_duration = macro_years * 0.75
        bear_duration = macro_years * 0.25
        macro_phases = []
        for d in df.index:
            years_since = (d - macro_anchor).days / 365.25
            cycle_year = years_since % macro_years
            if cycle_year < bull_duration:
                macro_phases.append(f"Bullish ({bull_duration:.1f} Yrs)")
            else:
                macro_phases.append(f"Bearish ({bear_duration:.1f} Yrs)")
        df['Macro_Phase'] = pd.Series(macro_phases, index=df.index)
    return df

# --- Cycle Calculation Functions ---
def get_cycle_points(df, start_ref_date, min_period, max_period, is_weekly=False, tolerance=10, is_dynamic=True):
    start_ref_date = pd.to_datetime(start_ref_date)
    last_date = df.index[-1]
    first_date = df.index[0]
    mult = 7 if is_weekly else 1
    
    cycles = []
    
    # --- FORWARD PROJECTION ---
    current_ref = start_ref_date
    cycle_num = 1
    static_multiplier = 0
    
    while True:
        static_multiplier += 1
        if is_dynamic:
            window_start = current_ref + timedelta(days=mult * min_period)
            window_end = current_ref + timedelta(days=mult * max_period)
        else:
            window_start = start_ref_date + timedelta(days=mult * min_period * static_multiplier)
            window_end = start_ref_date + timedelta(days=mult * max_period * static_multiplier)
                
        if window_start > last_date:
            # Project the next expected cycle in the future and break
            cycles.append({
                "cycle_num": cycle_num,
                "window_start": window_start,
                "window_end": window_end,
                "search_start": window_start - timedelta(days=tolerance),
                "search_end": window_end + timedelta(days=tolerance),
                "low_date": None,
                "low_price": None,
                "direction": "forward"
            })
            break
            
        search_start = window_start - timedelta(days=tolerance)
        search_end = window_end + timedelta(days=tolerance)
        search_start = max(search_start, current_ref + timedelta(days=5))
        
        mask = (df.index >= search_start) & (df.index <= search_end)
        search_df = df[mask]
        
        actual_low_date = None
        low_price = None
        
        if not search_df.empty:
            actual_low_date = search_df['Low'].idxmin()
            low_price = search_df.loc[actual_low_date, 'Low']
            
            if is_dynamic:
                current_ref = actual_low_date
        else:
            if is_dynamic:
                current_ref = window_start + (window_end - window_start) / 2
                
        cycles.append({
            "cycle_num": cycle_num,
            "window_start": window_start,
            "window_end": window_end,
            "search_start": search_start,
            "search_end": search_end,
            "low_date": actual_low_date,
            "low_price": float(low_price) if low_price is not None else None,
            "direction": "forward"
        })
        cycle_num += 1
    
    # --- BACKWARD PROJECTION ---
    current_ref = start_ref_date
    cycle_num = -1
    static_multiplier = 0
    
    while True:
        static_multiplier += 1
        if is_dynamic:
            window_end = current_ref - timedelta(days=mult * min_period)
            window_start = current_ref - timedelta(days=mult * max_period)
        else:
            window_end = start_ref_date - timedelta(days=mult * min_period * static_multiplier)
            window_start = start_ref_date - timedelta(days=mult * max_period * static_multiplier)
                
        if window_end < first_date:
            break
            
        search_start = window_start - timedelta(days=tolerance)
        search_end = window_end + timedelta(days=tolerance)
        search_end = min(search_end, current_ref - timedelta(days=5))
        
        mask = (df.index >= search_start) & (df.index <= search_end)
        search_df = df[mask]
        
        actual_low_date = None
        low_price = None
        
        if not search_df.empty:
            actual_low_date = search_df['Low'].idxmin()
            low_price = search_df.loc[actual_low_date, 'Low']
            
            if is_dynamic:
                current_ref = actual_low_date
        else:
            if is_dynamic:
                current_ref = window_start + (window_end - window_start) / 2
                
        cycles.insert(0, {
            "cycle_num": cycle_num,
            "window_start": window_start,
            "window_end": window_end,
            "search_start": search_start,
            "search_end": search_end,
            "low_date": actual_low_date,
            "low_price": float(low_price) if low_price is not None else None,
            "direction": "backward"
        })
        cycle_num -= 1
        
    return cycles

def check_cycle_invalidations(df, cycles):
    for i, cyc in enumerate(cycles):
        if cyc['low_date'] is None:
            cyc['invalidated'] = False
            cyc['invalidation_date'] = None
            continue
            
        low_date = cyc['low_date']
        low_price = cyc['low_price']
        
        if i < len(cycles) - 1:
            next_cyc = cycles[i+1]
            end_check = next_cyc['low_date'] if next_cyc['low_date'] is not None else next_cyc['window_start']
        else:
            end_check = df.index[-1]
            
        mask = (df.index > low_date) & (df.index <= end_check)
        check_df = df[mask]
        
        invalidated = False
        invalidation_date = None
        
        for d in check_df.index:
            if check_df.loc[d, 'Close'] < low_price:
                invalidated = True
                invalidation_date = d
                break
                
        cyc['invalidated'] = invalidated
        cyc['invalidation_date'] = invalidation_date

def detect_hcls(df, cycles):
    for i, cyc in enumerate(cycles):
        if cyc['low_date'] is None:
            cyc['hcl_date'] = None
            cyc['hcl_price'] = None
            continue
            
        start_check = cyc['low_date']
        if i < len(cycles) - 1:
            next_cyc = cycles[i+1]
            end_check = next_cyc['low_date'] if next_cyc['low_date'] is not None else next_cyc['window_start']
        else:
            end_check = df.index[-1]
            
        cycle_len = (end_check - start_check).days
        if cycle_len < 15:
            cyc['hcl_date'] = None
            cyc['hcl_price'] = None
            continue
            
        midpoint = start_check + timedelta(days=cycle_len // 2)
        hcl_start = midpoint - timedelta(days=5)
        hcl_end = midpoint + timedelta(days=5)
        
        hcl_start = max(hcl_start, start_check + timedelta(days=2))
        hcl_end = min(hcl_end, end_check - timedelta(days=2))
        
        mask = (df.index >= hcl_start) & (df.index <= hcl_end)
        hcl_df = df[mask]
        
        if not hcl_df.empty:
            hcl_low_date = hcl_df['Low'].idxmin()
            hcl_low_price = hcl_df.loc[hcl_low_date, 'Low']
            cyc['hcl_date'] = hcl_low_date
            cyc['hcl_price'] = float(hcl_low_price)
            cyc['hcl_window_start'] = hcl_start
            cyc['hcl_window_end'] = hcl_end
        else:
            cyc['hcl_date'] = None
            cyc['hcl_price'] = None

def calculate_cycle_performance(df, cycles):
    last_valid_idx = -1
    for idx, c in enumerate(cycles):
        if c['low_date'] is not None:
            last_valid_idx = idx

    for i, cyc in enumerate(cycles):
        cyc['ongoing'] = (i == last_valid_idx)
        if cyc['low_date'] is None:
            cyc['max_gain_pct'] = 0.0
            cyc['days_to_peak'] = 0
            cyc['post_peak_drawdown_pct'] = 0.0
            cyc['regime'] = "Unknown"
            cyc['peak_date'] = None
            cyc['peak_price'] = None
            continue
            
        low_date = cyc['low_date']
        low_price = cyc['low_price']
        
        # Set regime
        regime_val = df.loc[low_date, 'Macro_Phase']
        cyc['regime'] = "Bull" if "Bullish" in regime_val else "Bear"
        
        if i < len(cycles) - 1:
            next_cyc = cycles[i+1]
            end_check = next_cyc['low_date'] if next_cyc['low_date'] is not None else next_cyc['window_start']
        else:
            end_check = df.index[-1]
            
        if cyc.get('invalidated', False) and cyc.get('invalidation_date') is not None:
            end_check = min(end_check, cyc['invalidation_date'])
            
        mask = (df.index >= low_date) & (df.index <= end_check)
        check_df = df[mask]
        
        if not check_df.empty:
            peak_idx = check_df['High'].idxmax()
            peak_price = float(check_df.loc[peak_idx, 'High'])
            max_gain_pct = ((peak_price - low_price) / low_price) * 100
            days_to_peak = (peak_idx - low_date).days
            
            # Drawdown from peak to subsequent low
            post_peak_df = check_df.loc[peak_idx:]
            if not post_peak_df.empty:
                lowest_post_peak = float(post_peak_df['Low'].min())
                post_peak_drawdown_pct = ((peak_price - lowest_post_peak) / peak_price) * 100
            else:
                post_peak_drawdown_pct = 0.0
                
            cyc['peak_date'] = peak_idx
            cyc['peak_price'] = peak_price
            cyc['max_gain_pct'] = max_gain_pct
            cyc['days_to_peak'] = days_to_peak
            cyc['post_peak_drawdown_pct'] = post_peak_drawdown_pct
        else:
            cyc['peak_date'] = None
            cyc['peak_price'] = None
            cyc['max_gain_pct'] = 0.0
            cyc['days_to_peak'] = 0
            cyc['post_peak_drawdown_pct'] = 0.0

def get_major_cycles(df, reference_date, major_cycle_days):
    ref = pd.to_datetime(reference_date)
    first_date = df.index[0]
    last_date = df.index[-1]
    
    major_cycles = []
    
    # Forward project in major_cycle_days increments
    curr = ref
    while curr < last_date:
        next_cycle = curr + timedelta(days=major_cycle_days)
        major_cycles.append({
            "start": curr,
            "end": next_cycle,
            "name": f"{curr.year}-{next_cycle.year}"
        })
        curr = next_cycle
        
    # Backward project
    curr = ref
    while curr > first_date:
        prev_cycle = curr - timedelta(days=major_cycle_days)
        major_cycles.insert(0, {
            "start": prev_cycle,
            "end": curr,
            "name": f"{prev_cycle.year}-{curr.year}"
        })
        curr = prev_cycle
        
    # Number major cycles sequentially chronologically
    for idx, mc in enumerate(major_cycles):
        mc['name'] = f"Cycle {idx + 1} ({mc['name']})"
        
    return major_cycles

def get_bear_market_cycles(df, threshold_pct):
    rolling_peak = df['Close'].rolling(window=500, min_periods=1).max()
    drawdown = (df['Close'] - rolling_peak) / rolling_peak
    
    is_bear = drawdown <= - (threshold_pct / 100.0)
    
    bear_groups = (is_bear != is_bear.shift()).cumsum()
    bear_groups = bear_groups[is_bear]
    
    bottoms = []
    for group_id, group_df in df.groupby(bear_groups):
        low_idx = group_df['Low'].idxmin()
        bottoms.append(low_idx)
        
    merged_bottoms = []
    for b in sorted(bottoms):
        if not merged_bottoms:
            merged_bottoms.append(b)
        else:
            last = merged_bottoms[-1]
            if (b - last).days < 500:
                if df.loc[b, 'Low'] < df.loc[last, 'Low']:
                    merged_bottoms[-1] = b
            else:
                merged_bottoms.append(b)
                
    major_cycles = []
    first_date = df.index[0]
    last_date = df.index[-1]
    
    curr_start = first_date
    for idx, bottom in enumerate(merged_bottoms):
        major_cycles.append({
            "start": curr_start,
            "end": bottom,
            "name": f"Regime {idx + 1} ({curr_start.year}-{bottom.year})"
        })
        curr_start = bottom
        
    major_cycles.append({
        "start": curr_start,
        "end": last_date + timedelta(days=1),
        "name": f"Regime {len(merged_bottoms) + 1} ({curr_start.year}-Present)"
    })
    
    return major_cycles

# --- Run Analysis Calculations (cached) ---
@st.cache_data
def run_all_cycle_analysis(df, reference_date, min_days, max_days, min_weeks, max_weeks,
                           is_dynamic, macro_division, hard_crash_pct_val, macro_years):
    daily_cycles = get_cycle_points(df, reference_date, min_days, max_days,
                                    is_weekly=False, tolerance=10, is_dynamic=is_dynamic)
    weekly_cycles = get_cycle_points(df, reference_date, min_weeks, max_weeks,
                                     is_weekly=True, tolerance=21, is_dynamic=is_dynamic)
    check_cycle_invalidations(df, daily_cycles)
    check_cycle_invalidations(df, weekly_cycles)
    detect_hcls(df, daily_cycles)
    calculate_cycle_performance(df, daily_cycles)
    calculate_cycle_performance(df, weekly_cycles)
    if macro_division == "Historical Bear Markets (Hard Lows)":
        major_cycles = get_bear_market_cycles(df, hard_crash_pct_val)
    else:
        major_cycle_days = int(macro_years * 365.25)
        major_cycles = get_major_cycles(df, reference_date, major_cycle_days)
    return daily_cycles, weekly_cycles, major_cycles


def render_settings_panel(is_collapsed: bool = False) -> dict:
    """Renders the settings panel and stores parameters in st.session_state."""
    # 1. Initialize preset selector states
    if "prev_asset" not in st.session_state:
        st.session_state["prev_asset"] = "Bitcoin (BTC-USD)"

    default_preset = presets[st.session_state["prev_asset"]]

    # Initialize all settings state keys to prevent reset during page transitions
    if "ticker_input" not in st.session_state:
        st.session_state["ticker_input"] = default_preset["ticker"]
    if "anchor_input" not in st.session_state:
        st.session_state["anchor_input"] = default_preset["anchor"]
    if "dcl_min_input" not in st.session_state:
        st.session_state["dcl_min_input"] = default_preset["dcl_min"]
    if "dcl_max_input" not in st.session_state:
        st.session_state["dcl_max_input"] = default_preset["dcl_max"]
    if "wcl_min_input" not in st.session_state:
        st.session_state["wcl_min_input"] = default_preset["wcl_min"]
    if "wcl_max_input" not in st.session_state:
        st.session_state["wcl_max_input"] = default_preset["wcl_max"]
    if "macro_years_input" not in st.session_state:
        st.session_state["macro_years_input"] = default_preset["macro_years"]
    if "hard_crash_input" not in st.session_state:
        st.session_state["hard_crash_input"] = default_preset["hard_crash_pct"]
    if "macro_division" not in st.session_state:
        st.session_state["macro_division"] = "Fixed Interval Grid"
    if "stop_strategy" not in st.session_state:
        st.session_state["stop_strategy"] = "Fixed 1.5%"
    if "show_daily" not in st.session_state:
        st.session_state["show_daily"] = True
    if "show_hcl" not in st.session_state:
        st.session_state["show_hcl"] = True
    if "show_invalidations" not in st.session_state:
        st.session_state["show_invalidations"] = True
    if "show_annotations" not in st.session_state:
        st.session_state["show_annotations"] = True
    if "show_weekly" not in st.session_state:
        st.session_state["show_weekly"] = True
    if "show_macro" not in st.session_state:
        st.session_state["show_macro"] = True
    if "show_past_windows" not in st.session_state:
        st.session_state["show_past_windows"] = True
    if "show_volume" not in st.session_state:
        st.session_state["show_volume"] = True
    if "projection_type" not in st.session_state:
        st.session_state["projection_type"] = "Dynamic (Finds new low in window to project next)"

    with st.expander("⚙️ Adjust Cycle Parameters", expanded=not is_collapsed):
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown("### Core Settings")
            preset_keys = list(presets.keys())
            preset_index = preset_keys.index(st.session_state["prev_asset"]) if st.session_state["prev_asset"] in preset_keys else 0
            asset_choice = st.selectbox("Asset Preset", preset_keys, index=preset_index)
            
            # Switch session values if asset preset choice changes
            if asset_choice != st.session_state["prev_asset"]:
                st.session_state["prev_asset"] = asset_choice
                preset = presets[asset_choice]
                st.session_state["ticker_input"] = preset["ticker"]
                st.session_state["anchor_input"] = preset["anchor"]
                st.session_state["dcl_min_input"] = preset["dcl_min"]
                st.session_state["dcl_max_input"] = preset["dcl_max"]
                st.session_state["wcl_min_input"] = preset["wcl_min"]
                st.session_state["wcl_max_input"] = preset["wcl_max"]
                st.session_state["macro_years_input"] = preset["macro_years"]
                st.session_state["hard_crash_input"] = preset["hard_crash_pct"]
                st.rerun()

            ticker = st.text_input("Ticker", value=st.session_state["ticker_input"], key="ticker_input")
            start_date = st.date_input("Data Start Date", value=pd.to_datetime("2010-01-01"))
            if st.button("🔄 Refresh Data", help="Clear cached data and re-fetch latest prices from Yahoo Finance"):
                st.cache_data.clear()
                st.rerun()
            reference_date = st.date_input("Initial Reference Low Date (Macro Anchor)", value=st.session_state["anchor_input"], key="anchor_input")
            macro_years = st.number_input("Major Cycle Duration (Years)", value=st.session_state["macro_years_input"], step=0.5, key="macro_years_input")
            
            division_options = ["Fixed Interval Grid", "Yearly Cycle (1-Year Grid)", "Historical Bear Markets (Hard Lows)"]
            division_index = division_options.index(st.session_state["macro_division"]) if st.session_state["macro_division"] in division_options else 0
            macro_division = st.radio(
                "Macro Cycle Division Method",
                division_options,
                index=division_index,
                key="macro_division"
            )
            if macro_division == "Yearly Cycle (1-Year Grid)":
                macro_years = 1.0
            
            hard_crash_pct = st.session_state.get("hard_crash_input", 20)
            if macro_division == "Historical Bear Markets (Hard Lows)":
                hard_crash_pct = st.slider("Hard Crash Drawdown Threshold (%)", 10, 80, key="hard_crash_input")
            
            use_atr_stop = True
            atr_stop_mult = st.slider(
                "ATR Stop Multiplier (1.0x to 10.0x ATR)",
                min_value=1.0,
                max_value=10.0,
                value=float(st.session_state.get("atr_stop_mult", 5.0)),
                step=0.5,
                key="atr_stop_mult"
            )
        
        with col2:
            st.markdown("### Daily Cycle Lows (DCL)")
            min_days = st.number_input("Daily Cycle Min Days", value=st.session_state["dcl_min_input"], step=1, key="dcl_min_input")
            max_days = st.number_input("Daily Cycle Max Days", value=st.session_state["dcl_max_input"], step=1, key="dcl_max_input")

        with col3:
            st.markdown("### Weekly Cycle Lows (WCL)")
            min_weeks = st.number_input("Weekly Cycle Min Weeks", value=st.session_state["wcl_min_input"], step=1, key="wcl_min_input")
            max_weeks = st.number_input("Weekly Cycle Max Weeks", value=st.session_state["wcl_max_input"], step=1, key="wcl_max_input")
            
            proj_options = ["Dynamic (Finds new low in window to project next)", "Static (Fixed multiples from start date)"]
            proj_index = proj_options.index(st.session_state["projection_type"]) if st.session_state["projection_type"] in proj_options else 0
            projection_type = st.radio(
                "Projection Method",
                proj_options,
                index=proj_index,
                key="projection_type"
            )
            is_dynamic = "Dynamic" in projection_type

    return {
        "asset_choice": asset_choice,
        "ticker": ticker,
        "start_date": start_date,
        "reference_date": reference_date,
        "macro_years": macro_years,
        "macro_division": macro_division,
        "hard_crash_pct": hard_crash_pct,
        "use_atr_stop": use_atr_stop,
        "atr_stop_mult": atr_stop_mult,
        "min_days": min_days,
        "max_days": max_days,
        "min_weeks": min_weeks,
        "max_weeks": max_weeks,
        "projection_type": projection_type,
        "is_dynamic": is_dynamic
    }


def get_calculated_data(params: dict):
    """Loads the data and runs the full cycle calculations."""
    if not params or not params.get("ticker"):
        return None
    df = load_data(params["ticker"], params.get("start_date", pd.to_datetime("2010-01-01")))
    if df.empty:
        return None
        
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
        
    df = prepare_dataframe(
        df, 
        params.get("macro_division", "Fixed Interval Grid"), 
        params.get("hard_crash_pct", 20), 
        params.get("reference_date", pd.to_datetime("2022-11-21")), 
        params.get("macro_years", 4.0)
    )
    
    daily_cycles, weekly_cycles, major_cycles = run_all_cycle_analysis(
        df, 
        params.get("reference_date", pd.to_datetime("2022-11-21")), 
        params.get("min_days", 45), 
        params.get("max_days", 75), 
        params.get("min_weeks", 18), 
        params.get("max_weeks", 34),
        params.get("is_dynamic", True), 
        params.get("macro_division", "Fixed Interval Grid"), 
        params.get("hard_crash_pct", 20), 
        params.get("macro_years", 4.0)
    )
    
    return {
        "df": df,
        "daily_cycles": daily_cycles,
        "weekly_cycles": weekly_cycles,
        "major_cycles": major_cycles
    }


def apply_global_theme(theme: str = None) -> dict:
    """Applies a comprehensive TradingView-style dark or light theme across the entire Streamlit UI."""
    if theme is None:
        theme = st.session_state.get("chart_theme", "Light")
    else:
        st.session_state["chart_theme"] = theme

    is_light = (theme == "Light")
    
    if is_light:
        palette = {
            "is_light": True,
            "TV_BG": "#ffffff",
            "TV_APP_BG": "#f8f9fa",
            "TV_PANEL": "#ffffff",
            "TV_SIDEBAR": "#f0f3f8",
            "TV_GRID": "#e0e3eb",
            "TV_BORDER": "#d0d4dc",
            "TV_TEXT": "#131722",
            "TV_SUBTEXT": "#50535e",
            "TV_GREEN": "#089981",
            "TV_RED": "#f23645",
            "TV_BLUE": "#2962ff",
            "TV_ORANGE": "#ff6d00",
            "TV_PURPLE": "#9c27b0",
            "SPIKE_COLOR": "rgba(0,0,0,0.25)",
            "bull_color": "rgba(8, 153, 129, 0.07)",
            "bear_color": "rgba(242, 54, 69, 0.07)",
            "table_header": "#f0f3f8",
            "card_bg": "#ffffff",
            "input_bg": "#ffffff",
        }
    else:
        palette = {
            "is_light": False,
            "TV_BG": "#131722",
            "TV_APP_BG": "#131722",
            "TV_PANEL": "#1e222d",
            "TV_SIDEBAR": "#1e222d",
            "TV_GRID": "#2a2e39",
            "TV_BORDER": "#2a2e39",
            "TV_TEXT": "#d1d4dc",
            "TV_SUBTEXT": "#787b86",
            "TV_GREEN": "#26a69a",
            "TV_RED": "#ef5350",
            "TV_BLUE": "#2962ff",
            "TV_ORANGE": "#ff6d00",
            "TV_PURPLE": "#9c27b0",
            "SPIKE_COLOR": "rgba(255,255,255,0.25)",
            "bull_color": "rgba(38, 166, 154, 0.08)",
            "bear_color": "rgba(239, 83, 80, 0.08)",
            "table_header": "#1e222d",
            "card_bg": "#1e222d",
            "input_bg": "#1e222d",
        }

    css = f"""
    <style>
        /* Base app background */
        .stApp {{
            background-color: {palette['TV_APP_BG']} !important;
            color: {palette['TV_TEXT']} !important;
        }}
        
        /* Main block container */
        .main .block-container {{
            background-color: {palette['TV_APP_BG']} !important;
            color: {palette['TV_TEXT']} !important;
        }}
        
        /* Sidebar styling */
        section[data-testid="stSidebar"] {{
            background-color: {palette['TV_SIDEBAR']} !important;
            border-right: 1px solid {palette['TV_BORDER']} !important;
        }}
        section[data-testid="stSidebar"] * {{
            color: {palette['TV_TEXT']} !important;
        }}
        
        /* Top header */
        header[data-testid="stHeader"] {{
            background-color: {palette['TV_APP_BG']} !important;
        }}
        
        /* Headings & Text */
        h1, h2, h3, h4, h5, h6 {{
            color: {palette['TV_TEXT']} !important;
            font-family: Inter, -apple-system, BlinkMacSystemFont, sans-serif !important;
        }}
        p, span, label, div {{
            color: {palette['TV_TEXT']};
        }}
        
        /* Expanders */
        [data-testid="stExpander"] {{
            background-color: {palette['TV_PANEL']} !important;
            border: 1px solid {palette['TV_BORDER']} !important;
            border-radius: 6px !important;
        }}
        [data-testid="stExpander"] summary {{
            color: {palette['TV_TEXT']} !important;
        }}
        
        /* Input elements, Selectboxes, Number Inputs */
        div[data-baseweb="select"] > div,
        div[data-baseweb="input"] > div,
        div[data-baseweb="base-input"] > input,
        input, select {{
            background-color: {palette['input_bg']} !important;
            border-color: {palette['TV_BORDER']} !important;
            color: {palette['TV_TEXT']} !important;
        }}
        div[data-baseweb="popover"],
        div[data-baseweb="menu"],
        ul[role="listbox"] {{
            background-color: {palette['TV_PANEL']} !important;
            border: 1px solid {palette['TV_BORDER']} !important;
            color: {palette['TV_TEXT']} !important;
        }}
        li[role="option"] {{
            background-color: {palette['TV_PANEL']} !important;
            color: {palette['TV_TEXT']} !important;
        }}
        li[role="option"]:hover {{
            background-color: {palette['TV_GRID']} !important;
        }}
        
        /* Dataframes & Tables */
        [data-testid="stDataFrame"] {{
            border: 1px solid {palette['TV_BORDER']} !important;
            border-radius: 6px !important;
        }}
        
        /* Popover buttons & containers */
        [data-testid="stPopover"] > button {{
            background-color: {palette['TV_PANEL']} !important;
            border: 1px solid {palette['TV_BORDER']} !important;
            color: {palette['TV_TEXT']} !important;
        }}
        [data-testid="stPopoverBody"] {{
            background-color: {palette['TV_PANEL']} !important;
            border: 1px solid {palette['TV_BORDER']} !important;
            color: {palette['TV_TEXT']} !important;
        }}
        
        /* Metrics */
        [data-testid="stMetric"] {{
            background-color: {palette['TV_PANEL']} !important;
            border: 1px solid {palette['TV_BORDER']} !important;
            padding: 10px 14px !important;
            border-radius: 6px !important;
        }}
        [data-testid="stMetricLabel"] {{
            color: {palette['TV_SUBTEXT']} !important;
        }}
        [data-testid="stMetricValue"] {{
            color: {palette['TV_TEXT']} !important;
        }}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)
    return palette
