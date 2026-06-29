import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import timedelta
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from confluence import score_dcl_confluence, FACTOR_LABELS

st.set_page_config(page_title="Cycle Trading Visualizer & Analytics", layout="wide")

# --- Cycle Analytics ---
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

# Initialize preset selector states
if "prev_asset" not in st.session_state:
    st.session_state["prev_asset"] = "Bitcoin (BTC-USD)"

# --- In-Page Parameter Setup ---
with st.expander("⚙️ Adjust Settings & Cycle Parameters", expanded=True):
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("### Core Settings")
        asset_choice = st.selectbox("Asset Preset", list(presets.keys()), index=0)
        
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

        # Maintain initial session states if not created yet
        preset = presets[asset_choice]
        if "ticker_input" not in st.session_state:
            st.session_state["ticker_input"] = preset["ticker"]
        if "anchor_input" not in st.session_state:
            st.session_state["anchor_input"] = preset["anchor"]
        if "dcl_min_input" not in st.session_state:
            st.session_state["dcl_min_input"] = preset["dcl_min"]
        if "dcl_max_input" not in st.session_state:
            st.session_state["dcl_max_input"] = preset["dcl_max"]
        if "wcl_min_input" not in st.session_state:
            st.session_state["wcl_min_input"] = preset["wcl_min"]
        if "wcl_max_input" not in st.session_state:
            st.session_state["wcl_max_input"] = preset["wcl_max"]
        if "macro_years_input" not in st.session_state:
            st.session_state["macro_years_input"] = preset["macro_years"]
        if "hard_crash_input" not in st.session_state:
            st.session_state["hard_crash_input"] = preset["hard_crash_pct"]

        ticker = st.text_input("Ticker", key="ticker_input")
        start_date = st.date_input("Data Start Date", value=pd.to_datetime("2010-01-01"))
        if st.button("🔄 Refresh Data", help="Clear cached data and re-fetch latest prices from Yahoo Finance"):
            st.cache_data.clear()
            st.rerun()
        reference_date = st.date_input("Initial Reference Low Date (Macro Anchor)", key="anchor_input")
        macro_years = st.number_input("Major Cycle Duration (Years)", step=0.5, key="macro_years_input")
        macro_division = st.radio(
            "Macro Cycle Division Method",
            ["Fixed Interval Grid", "Yearly Cycle (1-Year Grid)", "Historical Bear Markets (Hard Lows)"]
        )
        if macro_division == "Yearly Cycle (1-Year Grid)":
            macro_years = 1.0
        if macro_division == "Historical Bear Markets (Hard Lows)":
            hard_crash_pct = st.slider("Hard Crash Drawdown Threshold (%)", 10, 80, key="hard_crash_input")
    
    with col2:
        st.markdown("### Daily Cycle Lows (DCL)")
        min_days = st.number_input("Daily Cycle Min Days", step=1, key="dcl_min_input")
        max_days = st.number_input("Daily Cycle Max Days", step=1, key="dcl_max_input")
        show_daily = st.checkbox("Show DCL Windows & Markers", value=True)
        show_hcl = st.checkbox("Show Half Cycle Lows (HCL)", value=True)
        show_invalidations = st.checkbox("Show Invalidation Lines", value=True)
        show_annotations = st.checkbox("Show Current Cycle Labels", value=True)

    with col3:
        st.markdown("### Weekly Cycle Lows (WCL)")
        min_weeks = st.number_input("Weekly Cycle Min Weeks", step=1, key="wcl_min_input")
        max_weeks = st.number_input("Weekly Cycle Max Weeks", step=1, key="wcl_max_input")
        show_weekly = st.checkbox("Show WCL Windows & Markers", value=True)
        show_macro = st.checkbox("Show Macro Phase Shading", value=True)
        show_volume = st.checkbox("Show Volume Panel", value=True)
        projection_type = st.radio(
            "Projection Method",
            ["Dynamic (Finds new low in window to project next)", "Static (Fixed multiples from start date)"]
        )

asset_name = asset_choice.split(" (")[0]
st.title(f"{asset_name} Cycle Trading Visualizer & Analytics")

# --- Indicators ---
def calc_rsi(series, period=14):
    delta = series.diff()
    up, down = delta.copy(), delta.copy()
    up[up < 0] = 0
    down[down > 0] = 0
    roll_up = up.ewm(span=period, adjust=False).mean()
    roll_down = down.abs().ewm(span=period, adjust=False).mean()
    rs = roll_up / roll_down
    return 100.0 - (100.0 / (1.0 + rs))

def calc_stoch_rsi(rsi, period=14):
    min_rsi = rsi.rolling(window=period).min()
    max_rsi = rsi.rolling(window=period).max()
    stoch_rsi = (rsi - min_rsi) / (max_rsi - min_rsi)
    return stoch_rsi

@st.cache_data
def load_data(t, start):
    df = yf.download(t, start=start)
    if df.index.tz is not None:
         df.index = df.index.tz_convert(None)
    return df

df = load_data(ticker, start_date)

if df.empty:
    st.error(f"No data found for {ticker}")
    st.stop()

if isinstance(df.columns, pd.MultiIndex):
    df.columns = df.columns.get_level_values(0)

@st.cache_data
def prepare_dataframe(df, macro_division, hard_crash_pct, reference_date, macro_years):
    # Calculate Indicators
    df['RSI'] = calc_rsi(df['Close'], 14)
    df['StochRSI'] = calc_stoch_rsi(df['RSI'], 14)
    df['StochRSI_K'] = df['StochRSI'].rolling(3).mean()
    df['StochRSI_D'] = df['StochRSI_K'].rolling(3).mean()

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

# Initialize hard_crash_pct in case the settings panel wasn't opened
hard_crash_pct_val = st.session_state.get('hard_crash_pct', 20.0)
df = prepare_dataframe(df, macro_division, hard_crash_pct_val, reference_date, macro_years)

# --- Cycle Calculation Functions ---
def get_cycle_points(df, start_ref_date, min_period, max_period, is_weekly=False, tolerance=10, is_dynamic=True):
    start_ref_date = pd.to_datetime(start_ref_date)
    last_date = df.index[-1]
    first_date = df.index[0]
    
    cycles = []
    
    # --- FORWARD PROJECTION ---
    current_ref = start_ref_date
    cycle_num = 1
    static_multiplier = 0
    
    while True:
        static_multiplier += 1
        if is_dynamic:
            if is_weekly:
                window_start = current_ref + timedelta(weeks=min_period)
                window_end = current_ref + timedelta(weeks=max_period)
            else:
                window_start = current_ref + timedelta(days=min_period)
                window_end = current_ref + timedelta(days=max_period)
        else:
            if is_weekly:
                window_start = start_ref_date + timedelta(weeks=min_period * static_multiplier)
                window_end = start_ref_date + timedelta(weeks=max_period * static_multiplier)
            else:
                window_start = start_ref_date + timedelta(days=min_period * static_multiplier)
                window_end = start_ref_date + timedelta(days=max_period * static_multiplier)
                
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
            if is_weekly:
                window_end = current_ref - timedelta(weeks=min_period)
                window_start = current_ref - timedelta(weeks=max_period)
            else:
                window_end = current_ref - timedelta(days=min_period)
                window_start = current_ref - timedelta(days=max_period)
        else:
            if is_weekly:
                window_end = start_ref_date - timedelta(weeks=min_period * static_multiplier)
                window_start = start_ref_date - timedelta(weeks=max_period * static_multiplier)
            else:
                window_end = start_ref_date - timedelta(days=min_period * static_multiplier)
                window_start = start_ref_date - timedelta(days=max_period * static_multiplier)
                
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

is_dynamic = "Dynamic" in projection_type
daily_cycles, weekly_cycles, major_cycles = run_all_cycle_analysis(
    df, reference_date, min_days, max_days, min_weeks, max_weeks,
    is_dynamic, macro_division, hard_crash_pct_val, macro_years
)

# Compute global avg DCL gains by regime (exclude ongoing — no final data yet)
_completed_bull = [
    c['max_gain_pct'] for c in daily_cycles
    if c['low_date'] is not None and c.get('regime') == 'Bull' and not c.get('ongoing', False)
]
_completed_bear = [
    c['max_gain_pct'] for c in daily_cycles
    if c['low_date'] is not None and c.get('regime') == 'Bear' and not c.get('ongoing', False)
]
global_avg_gain_bull = float(np.mean(_completed_bull)) if _completed_bull else 0.0
global_avg_gain_bear = float(np.mean(_completed_bear)) if _completed_bear else 0.0

dcl_confluence = {
    c['cycle_num']: score_dcl_confluence(
        c, df, daily_cycles, global_avg_gain_bull, global_avg_gain_bear
    )
    for c in daily_cycles if c['low_date'] is not None
}

# Find latest active cycle lows and next expected windows
latest_active_dcl = None
next_expected_dcl = None
for cyc in reversed(daily_cycles):
    if cyc['low_date'] is not None:
        if latest_active_dcl is None:
            latest_active_dcl = cyc
    else:
        next_expected_dcl = cyc

latest_active_wcl = None
next_expected_wcl = None
for cyc in reversed(weekly_cycles):
    if cyc['low_date'] is not None:
        if latest_active_wcl is None:
            latest_active_wcl = cyc
    else:
        next_expected_wcl = cyc

if "zoom_cycle_select" not in st.session_state:
    st.session_state["zoom_cycle_select"] = "Show All Data"
if "zoom_timeframe_select" not in st.session_state:
    st.session_state["zoom_timeframe_select"] = "Show All Data"
if "candle_timeframe_select" not in st.session_state:
    st.session_state["candle_timeframe_select"] = "Daily"
if "yaxis_scale" not in st.session_state:
    st.session_state["yaxis_scale"] = "linear"
if "yaxis_autorange" not in st.session_state:
    st.session_state["yaxis_autorange"] = True
if "log_scale" not in st.session_state:
    st.session_state["log_scale"] = False

def on_cycle_change():
    st.session_state["zoom_timeframe_select"] = "Show All Data"

def on_timeframe_change():
    st.session_state["zoom_cycle_select"] = "Show All Data"

col_zoom1, col_zoom2, col_zoom3, col_zoom4 = st.columns([3, 3, 2, 1])
with col_zoom1:
    zoom_cycle = st.selectbox(
        "🔍 Focus by Cycle/Regime",
        ["Show All Data"] + [mc['name'] for mc in major_cycles],
        key="zoom_cycle_select",
        on_change=on_cycle_change
    )
with col_zoom2:
    zoom_timeframe = st.selectbox(
        "📅 Focus by Timeframe Preset",
        ["Show All Data", "1 Week", "2 Weeks", "3 Weeks", "4 Weeks", "2 Months", "3 Months", "YTD", "1 Year", "3 Years", "5 Years"],
        key="zoom_timeframe_select",
        on_change=on_timeframe_change
    )
with col_zoom3:
    st.selectbox(
        "📊 Candle Interval",
        ["Daily", "Weekly", "Monthly"],
        key="candle_timeframe_select"
    )
with col_zoom4:
    st.toggle("Log Scale", key="log_scale")

zoom_range = None
if zoom_cycle != "Show All Data":
    for mc in major_cycles:
        if mc['name'] == zoom_cycle:
            zoom_start = pd.to_datetime(mc['start']) - timedelta(days=30)
            zoom_end = pd.to_datetime(mc['end']) + timedelta(days=30)
            zoom_range = [zoom_start, zoom_end]
            break
elif zoom_timeframe != "Show All Data":
    max_date = df.index[-1]
    if zoom_timeframe == "1 Week":
        zoom_start = max_date - timedelta(weeks=1)
    elif zoom_timeframe == "2 Weeks":
        zoom_start = max_date - timedelta(weeks=2)
    elif zoom_timeframe == "3 Weeks":
        zoom_start = max_date - timedelta(weeks=3)
    elif zoom_timeframe == "4 Weeks":
        zoom_start = max_date - timedelta(weeks=4)
    elif zoom_timeframe == "2 Months":
        zoom_start = max_date - pd.DateOffset(months=2)
    elif zoom_timeframe == "3 Months":
        zoom_start = max_date - pd.DateOffset(months=3)
    elif zoom_timeframe == "YTD":
        zoom_start = pd.to_datetime(f"{max_date.year}-01-01")
    elif zoom_timeframe == "1 Year":
        zoom_start = max_date - pd.DateOffset(years=1)
    elif zoom_timeframe == "3 Years":
        zoom_start = max_date - pd.DateOffset(years=3)
    elif zoom_timeframe == "5 Years":
        zoom_start = max_date - pd.DateOffset(years=5)
    else:
        zoom_start = df.index[0]
        
    # Add visual end padding
    if "Week" in zoom_timeframe:
        zoom_end = max_date + timedelta(days=2)
    elif "Month" in zoom_timeframe:
        zoom_end = max_date + timedelta(days=7)
    else:
        zoom_end = max_date + timedelta(days=15)
        
    zoom_range = [zoom_start, zoom_end]

# Calculate current day of the daily cycle and current week of the weekly cycle
latest_market_date = df.index[-1]

dcl_days_elapsed = None
if latest_active_dcl is not None:
    dcl_days_elapsed = (latest_market_date - latest_active_dcl['low_date']).days

wcl_weeks_elapsed = None
if latest_active_wcl is not None:
    wcl_weeks_elapsed = (latest_market_date - latest_active_wcl['low_date']).days / 7.0

# Retrieve candle timeframe from session state if it exists, default to "Daily"
candle_timeframe = st.session_state.get("candle_timeframe_select", "Daily")

# Resample price series for the chart rendering if needed
df_chart = df.copy()
if candle_timeframe == "Weekly":
    resample_dict = {
        'Open': 'first',
        'High': 'max',
        'Low': 'min',
        'Close': 'last',
        'Volume': 'sum',
        'Macro_Phase': 'last'
    }
    resample_dict = {k: v for k, v in resample_dict.items() if k in df.columns}
    df_chart = df.resample('W').agg(resample_dict).dropna()
elif candle_timeframe == "Monthly":
    resample_dict = {
        'Open': 'first',
        'High': 'max',
        'Low': 'min',
        'Close': 'last',
        'Volume': 'sum',
        'Macro_Phase': 'last'
    }
    resample_dict = {k: v for k, v in resample_dict.items() if k in df.columns}
    try:
        df_chart = df.resample('ME').agg(resample_dict).dropna()
    except ValueError:
        df_chart = df.resample('M').agg(resample_dict).dropna()

# --- TradingView colour palette ---
TV_BG        = '#131722'
TV_PANEL     = '#1e222d'
TV_GRID      = '#2a2e39'
TV_TEXT      = '#d1d4dc'
TV_SUBTEXT   = '#787b86'
TV_GREEN     = '#26a69a'
TV_RED       = '#ef5350'
TV_BLUE      = '#2962ff'
TV_ORANGE    = '#ff6d00'
TV_PURPLE    = '#9c27b0'

# --- Plotly Figure Creation (with optional volume sub-panel) ---
has_volume = show_volume and 'Volume' in df_chart.columns and df_chart['Volume'].sum() > 0
if has_volume:
    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.02,
        row_heights=[0.78, 0.22]
    )
else:
    fig = make_subplots(rows=1, cols=1)

# Base Candlestick Trace (always row 1)
fig.add_trace(go.Candlestick(
    x=df_chart.index,
    open=df_chart['Open'],
    high=df_chart['High'],
    low=df_chart['Low'],
    close=df_chart['Close'],
    name='Price',
    increasing_line_color=TV_GREEN, increasing_fillcolor=TV_GREEN,
    decreasing_line_color=TV_RED,   decreasing_fillcolor=TV_RED,
    whiskerwidth=0
), row=1, col=1)

# Volume sub-panel (row 2)
if has_volume:
    vol_colors = [
        TV_GREEN if c >= o else TV_RED
        for c, o in zip(df_chart['Close'], df_chart['Open'])
    ]
    fig.add_trace(go.Bar(
        x=df_chart.index,
        y=df_chart['Volume'],
        name='Volume',
        marker_color=vol_colors,
        marker_opacity=0.6,
        showlegend=False
    ), row=2, col=1)

# Shading for Macro Phases (Bull/Bear) — slightly more visible on dark bg
bull_color = "rgba(38, 166, 154, 0.08)"
bear_color = "rgba(239, 83, 80, 0.08)"

last_phase = df.iloc[0]['Macro_Phase']
phase_start = df.index[0]

if show_macro:
    for i in range(1, len(df)):
        current_phase = df.iloc[i]['Macro_Phase']
        if current_phase != last_phase or i == len(df) - 1:
            phase_end = df.index[i]
            overlaps = True
            if zoom_range is not None:
                overlaps = not (phase_end < zoom_range[0] or phase_start > zoom_range[1])
            if overlaps:
                color = bull_color if "Bullish" in last_phase else bear_color
                fig.add_vrect(
                    x0=phase_start, x1=phase_end,
                    fillcolor=color, opacity=1,
                    layer='below', line_width=0
                )
            last_phase = current_phase
            phase_start = df.index[i]

# Gather markers for plotting chronologically
dcl_x, dcl_y, dcl_text = [], [], []
hcl_x, hcl_y, hcl_text = [], [], []
wcl_x, wcl_y, wcl_text = [], [], []

# Plot Daily Cycles (DCL & Future DCL Window)
if show_daily:
    for cyc in daily_cycles:
        is_future = cyc['low_date'] is None
        color = "rgba(41, 98, 255, 0.12)" if is_future else "rgba(41, 98, 255, 0.20)"
        
        # Shaded window band
        if is_future:
            fig.add_vrect(
                x0=cyc['window_start'], x1=cyc['window_end'],
                fillcolor=color, opacity=1,
                layer='below', line_width=0,
                annotation_text=f"Next DCL Window<br>({cyc['window_start'].strftime('%m/%d')} - {cyc['window_end'].strftime('%m/%d')})",
                annotation_position="top left",
                annotation_font=dict(size=10, color='#1565C0')
            )
        else:
            fig.add_vrect(
                x0=cyc['window_start'], x1=cyc['window_end'],
                fillcolor=color, opacity=1,
                layer='below', line_width=0
            )
        
        if not is_future:
            dcl_x.append(cyc['low_date'])
            dcl_y.append(cyc['low_price'])
            dcl_text.append(f"DCL {cyc['cycle_num']}")

            # Draw Invalidation Line
            if show_invalidations and cyc['invalidated']:
                fig.add_shape(
                    type='line',
                    x0=cyc['low_date'], x1=df.index[-1],
                    y0=cyc['low_price'], y1=cyc['low_price'],
                    line=dict(color='rgba(239, 83, 80, 0.7)', width=1, dash='dash')
                )
        
        # Show HCL (Half Cycle Low) if toggled
        if show_hcl and cyc.get('hcl_date') is not None:
            fig.add_vrect(
                x0=cyc['hcl_window_start'], x1=cyc['hcl_window_end'],
                fillcolor="rgba(221, 160, 221, 0.08)", opacity=1,
                layer='below', line_width=0
            )
            hcl_x.append(cyc['hcl_date'])
            hcl_y.append(cyc['hcl_price'])
            hcl_text.append(f"HCL {cyc['cycle_num']}")

# Plot Weekly Cycles (WCL & Future WCL Window)
if show_weekly:
    for cyc in weekly_cycles:
        is_future = cyc['low_date'] is None
        color = "rgba(255, 109, 0, 0.12)" if is_future else "rgba(255, 109, 0, 0.22)"
        
        # Shaded window band
        if is_future:
            fig.add_vrect(
                x0=cyc['window_start'], x1=cyc['window_end'],
                fillcolor=color, opacity=1,
                layer='below', line_width=0,
                annotation_text=f"Next WCL Window<br>({cyc['window_start'].strftime('%m/%d')} - {cyc['window_end'].strftime('%m/%d')})",
                annotation_position="top left",
                annotation_font=dict(size=10, color='#E65100')
            )
        else:
            fig.add_vrect(
                x0=cyc['window_start'], x1=cyc['window_end'],
                fillcolor=color, opacity=1,
                layer='below', line_width=0
            )
        
        if not is_future:
            wcl_x.append(cyc['low_date'])
            wcl_y.append(cyc['low_price'])
            wcl_text.append(f"WCL {cyc['cycle_num']}")
            
            # Draw Invalidation Line
            if cyc['invalidated']:
                fig.add_shape(
                    type='line',
                    x0=cyc['low_date'], x1=df.index[-1],
                    y0=cyc['low_price'], y1=cyc['low_price'],
                    line=dict(color='rgba(255, 165, 0, 0.7)', width=1, dash='dash')
                )

# Add Scatter Traces for DCL, WCL, HCL labels/shapes
if dcl_x:
    fig.add_trace(go.Scatter(
        x=dcl_x, y=[y * 0.97 for y in dcl_y],
        mode='markers+text',
        marker=dict(symbol='triangle-up', size=11, color=TV_BLUE, line=dict(color='#ffffff', width=0.5)),
        text=dcl_text, textposition='bottom center',
        textfont=dict(color=TV_BLUE, size=9),
        name='DCL Lows'
    ), row=1, col=1)

if hcl_x:
    fig.add_trace(go.Scatter(
        x=hcl_x, y=[y * 0.98 for y in hcl_y],
        mode='markers+text',
        marker=dict(symbol='circle', size=7, color=TV_PURPLE, line=dict(color='#ffffff', width=0.5)),
        text=hcl_text, textposition='bottom center',
        textfont=dict(color=TV_PURPLE, size=9),
        name='HCL Retests'
    ), row=1, col=1)

if wcl_x:
    fig.add_trace(go.Scatter(
        x=wcl_x, y=[y * 0.95 for y in wcl_y],
        mode='markers+text',
        marker=dict(symbol='triangle-up', size=13, color=TV_ORANGE, line=dict(color='#ffffff', width=0.5)),
        text=wcl_text, textposition='bottom center',
        textfont=dict(color=TV_ORANGE, size=9),
        name='WCL Lows'
    ), row=1, col=1)

# Annotate latest active cycle lows on the chart
if show_annotations and latest_active_dcl is not None:
    fig.add_vline(
        x=latest_active_dcl['low_date'],
        line_width=1,
        line_dash="dot",
        line_color=TV_BLUE
    )
    fig.add_annotation(
        x=latest_active_dcl['low_date'],
        y=latest_active_dcl['low_price'],
        text=f"Current DCL<br>Day {dcl_days_elapsed}",
        showarrow=True,
        arrowhead=2,
        arrowcolor=TV_BLUE,
        arrowsize=1,
        arrowwidth=1.5,
        ax=0,
        ay=-40,
        font=dict(size=10, color="#ffffff"),
        bgcolor=TV_BLUE,
        bordercolor=TV_BLUE,
        borderwidth=1,
        borderpad=4,
        align="center"
    )

if show_annotations and latest_active_wcl is not None:
    fig.add_vline(
        x=latest_active_wcl['low_date'],
        line_width=1,
        line_dash="dot",
        line_color=TV_ORANGE
    )
    fig.add_annotation(
        x=latest_active_wcl['low_date'],
        y=latest_active_wcl['low_price'],
        text=f"Current WCL<br>Week {wcl_weeks_elapsed:.1f}",
        showarrow=True,
        arrowhead=2,
        arrowcolor=TV_ORANGE,
        arrowsize=1,
        arrowwidth=1.5,
        ax=0,
        ay=-60,
        font=dict(size=10, color="#ffffff"),
        bgcolor=TV_ORANGE,
        bordercolor=TV_ORANGE,
        borderwidth=1,
        borderpad=4,
        align="center"
    )

# --- Live Cycle Status Panel ---
st.markdown("### 📊 Live Cycle Status")

stat_col1, stat_col2 = st.columns(2)

with stat_col1:
    st.markdown(
        """
        <div style="background-color: #f8f9fa; border-left: 5px solid #1565C0; padding: 15px; border-radius: 5px;">
            <h4 style="margin: 0 0 10px 0; color: #1565C0;">Daily Cycle Low (DCL) Status</h4>
        """,
        unsafe_allow_html=True
    )
    if latest_active_dcl is not None:
        st.markdown(f"**Current Low**: {latest_active_dcl['low_date'].strftime('%Y-%m-%d')} (${latest_active_dcl['low_price']:.2f}) [Cycle #{latest_active_dcl['cycle_num']}]")
        st.markdown(f"**Progress**: Day **{dcl_days_elapsed}** of the current daily cycle")
    else:
        st.markdown("**Current Low**: Not detected yet")
        st.markdown("**Progress**: N/A")
    if next_expected_dcl is not None:
        st.markdown(f"**Next Expected Window**: {next_expected_dcl['window_start'].strftime('%Y-%m-%d')} to {next_expected_dcl['window_end'].strftime('%Y-%m-%d')}")
    else:
        st.markdown("**Next Expected Window**: N/A")
    st.markdown("</div>", unsafe_allow_html=True)

with stat_col2:
    st.markdown(
        """
        <div style="background-color: #f8f9fa; border-left: 5px solid #E65100; padding: 15px; border-radius: 5px;">
            <h4 style="margin: 0 0 10px 0; color: #E65100;">Weekly Cycle Low (WCL) Status</h4>
        """,
        unsafe_allow_html=True
    )
    if latest_active_wcl is not None:
        st.markdown(f"**Current Low**: {latest_active_wcl['low_date'].strftime('%Y-%m-%d')} (${latest_active_wcl['low_price']:.2f}) [Cycle #{latest_active_wcl['cycle_num']}]")
        st.markdown(f"**Progress**: Week **{wcl_weeks_elapsed:.1f}** of the current weekly cycle")
    else:
        st.markdown("**Current Low**: Not detected yet")
        st.markdown("**Progress**: N/A")
    if next_expected_wcl is not None:
        st.markdown(f"**Next Expected Window**: {next_expected_wcl['window_start'].strftime('%Y-%m-%d')} to {next_expected_wcl['window_end'].strftime('%Y-%m-%d')}")
    else:
        st.markdown("**Next Expected Window**: N/A")
    st.markdown("</div>", unsafe_allow_html=True)

st.write("") # Spacing

# --- TradingView Dark Layout ---
log_scale = st.session_state.get('log_scale', False)
yaxis_type = 'log' if log_scale else 'linear'

xaxis_config = dict(
    rangeslider=dict(visible=False),
    gridcolor=TV_GRID,
    gridwidth=1,
    zeroline=False,
    tickfont=dict(color=TV_SUBTEXT, size=10),
    linecolor=TV_GRID,
    spikemode='across',
    spikethickness=1,
    spikedash='solid',
    spikecolor='rgba(255,255,255,0.25)',
    showspikes=True,
)
if zoom_range is not None:
    xaxis_config['range'] = zoom_range

yaxis_config = dict(
    side='right',
    gridcolor=TV_GRID,
    gridwidth=1,
    zeroline=False,
    tickformat='$,.2f',
    tickfont=dict(color=TV_SUBTEXT, size=10),
    linecolor=TV_GRID,
    type=yaxis_type,
    spikemode='across',
    spikethickness=1,
    spikedash='solid',
    spikecolor='rgba(255,255,255,0.25)',
    showspikes=True,
)

fig.update_layout(
    template=None,
    plot_bgcolor=TV_BG,
    paper_bgcolor=TV_BG,
    margin=dict(l=0, r=60, t=30, b=0),
    xaxis=xaxis_config,
    yaxis=yaxis_config,
    dragmode='pan',
    hovermode='x unified',
    height=720,
    font=dict(color=TV_TEXT, family='Inter, Trebuchet MS, sans-serif'),
    legend=dict(
        orientation='h',
        yanchor='bottom',
        y=1.01,
        xanchor='right',
        x=1,
        font=dict(color=TV_TEXT, size=10),
        bgcolor='rgba(0,0,0,0)'
    )
)

# Style volume sub-panel x-axis (xaxis2 is shared, dates show on bottom panel)
if has_volume:
    fig.update_layout(
        xaxis2=dict(
            rangeslider=dict(visible=False),
            gridcolor=TV_GRID,
            gridwidth=1,
            tickfont=dict(color=TV_SUBTEXT, size=9),
            linecolor=TV_GRID,
            showticklabels=True,
        ),
        yaxis2=dict(
            side='right',
            gridcolor=TV_GRID,
            gridwidth=1,
            zeroline=False,
            tickfont=dict(color=TV_SUBTEXT, size=9),
            linecolor=TV_GRID,
            showticklabels=True,
        )
    )

st.plotly_chart(fig, width='stretch', config={
    'scrollZoom': True,
    'doubleClick': 'reset+autosize',
    'modeBarButtonsToRemove': ['zoom2d', 'select2d', 'lasso2d'],
    'modeBarButtonsToAdd': ['drawline', 'drawopenpath', 'eraseshape'],
    'displaylogo': False
})

# --- Major Cycle Summary Metrics ---
sub_title = "Historical Regime Analysis (Bear Markets)" if macro_division == "Historical Bear Markets (Hard Lows)" else f"{int(macro_years)}-Year Major Cycle Analysis"
st.subheader(sub_title)

desc_text = "Grouped statistics for daily and weekly cycles inside each major market crash regime:" if macro_division == "Historical Bear Markets (Hard Lows)" else f"Grouped statistics for daily and weekly cycles inside each major {int(macro_years)}-year cycle period:"
st.markdown(desc_text)

def calculate_major_cycle_stats(major_cycles, daily_cycles, weekly_cycles):
    stats = []
    for mc in major_cycles:
        # Daily Cycles inside this major cycle
        dc_in_mc = [c for c in daily_cycles if c['low_date'] is not None and mc['start'] <= c['low_date'] < mc['end']]
        total_dc = len(dc_in_mc)
        ongoing_dc = sum(1 for c in dc_in_mc if c.get('ongoing', False))
        invalidated_dc = sum(1 for c in dc_in_mc if c.get('invalidated', False))
        
        # Split daily cycles by Bull / Bear regime
        bull_dc = [c for c in dc_in_mc if c.get('regime') == "Bull"]
        bear_dc = [c for c in dc_in_mc if c.get('regime') == "Bear"]
        
        avg_dc_gain_bull = np.mean([c['max_gain_pct'] for c in bull_dc]) if bull_dc else 0.0
        avg_dc_gain_bear = np.mean([c['max_gain_pct'] for c in bear_dc]) if bear_dc else 0.0
        
        avg_dc_mdd_bull = np.mean([c['post_peak_drawdown_pct'] for c in bull_dc]) if bull_dc else 0.0
        avg_dc_mdd_bear = np.mean([c['post_peak_drawdown_pct'] for c in bear_dc]) if bear_dc else 0.0
        
        # Weekly Cycles inside this major cycle
        wc_in_mc = [c for c in weekly_cycles if c['low_date'] is not None and mc['start'] <= c['low_date'] < mc['end']]
        total_wc = len(wc_in_mc)
        ongoing_wc = sum(1 for c in wc_in_mc if c.get('ongoing', False))
        invalidated_wc = sum(1 for c in wc_in_mc if c.get('invalidated', False))
        
        # Split weekly cycles by Bull / Bear regime
        bull_wc = [c for c in wc_in_mc if c.get('regime') == "Bull"]
        bear_wc = [c for c in wc_in_mc if c.get('regime') == "Bear"]
        
        avg_wc_gain_bull = np.mean([c['max_gain_pct'] for c in bull_wc]) if bull_wc else 0.0
        avg_wc_gain_bear = np.mean([c['max_gain_pct'] for c in bear_wc]) if bear_wc else 0.0
        
        avg_wc_mdd_bull = np.mean([c['post_peak_drawdown_pct'] for c in bull_wc]) if bull_wc else 0.0
        avg_wc_mdd_bear = np.mean([c['post_peak_drawdown_pct'] for c in bear_wc]) if bear_wc else 0.0
        
        stats.append({
            "Major Cycle": mc['name'],
            "Total Daily Cycles": total_dc,
            "Ongoing Daily": ongoing_dc,
            "Invalidated Daily": invalidated_dc,
            "Avg Bull DCL Gain": f"{avg_dc_gain_bull:.1f}%",
            "Avg Bear DCL Gain": f"{avg_dc_gain_bear:.1f}%",
            "Avg Bull DCL MDD": f"{avg_dc_mdd_bull:.1f}%",
            "Avg Bear DCL MDD": f"{avg_dc_mdd_bear:.1f}%",
            "Total Weekly Cycles": total_wc,
            "Ongoing Weekly": ongoing_wc,
            "Invalidated Weekly": invalidated_wc,
            "Avg Bull WCL Gain": f"{avg_wc_gain_bull:.1f}%",
            "Avg Bear WCL Gain": f"{avg_wc_gain_bear:.1f}%",
            "Avg Bull WCL MDD": f"{avg_wc_mdd_bull:.1f}%",
            "Avg Bear WCL MDD": f"{avg_wc_mdd_bear:.1f}%",
        })
    return pd.DataFrame(stats)

stats_df = calculate_major_cycle_stats(major_cycles, daily_cycles, weekly_cycles)
st.dataframe(stats_df, width='stretch')

# --- Detailed Individual Cycle Logs ---
st.subheader("Detailed Individual Cycle Logs")

def make_detailed_log_df(cycles, label_prefix="DCL"):
    rows = []
    active_cycles = [c for c in cycles if c['low_date'] is not None]
    active_cycles.sort(key=lambda x: x['low_date'])
    
    for c in active_cycles:
        major_cycle_name = "Unknown"
        for mc in major_cycles:
            if mc['start'] <= c['low_date'] < mc['end']:
                major_cycle_name = mc['name']
                break
        
        rows.append({
            "Cycle #": f"{label_prefix} {c['cycle_num']}",
            "Major Cycle": major_cycle_name,
            "Regime": c.get('regime', 'Unknown'),
            "Low Date": c['low_date'].strftime("%Y-%m-%d"),
            "Low Price": f"${c['low_price']:.2f}",
            "Peak Date": c['peak_date'].strftime("%Y-%m-%d") if c.get('peak_date') is not None else "N/A",
            "Peak Price": f"${c['peak_price']:.2f}" if c.get('peak_price') is not None else "N/A",
            "Max Gain": f"{c.get('max_gain_pct', 0.0):.1f}%",
            "Days to Peak": c.get('days_to_peak', 0),
            "Post-Peak Drawdown": f"{c.get('post_peak_drawdown_pct', 0.0):.1f}%",
            "Invalidated": "Yes" if c.get('invalidated', False) else "No",
            "Ongoing": "Yes" if c.get('ongoing', False) else "No",
            "Invalidation Date": c['invalidation_date'].strftime("%Y-%m-%d") if c.get('invalidation_date') is not None else "N/A"
        })
    return pd.DataFrame(rows)

tab1, tab2 = st.tabs(["Daily Cycles (DCL) Log", "Weekly Cycles (WCL) Log"])

with tab1:
    st.markdown("Detailed stats for every Daily Cycle (measured low-to-low):")
    daily_log_df = make_detailed_log_df(daily_cycles, "DCL")
    st.dataframe(daily_log_df, width='stretch')

with tab2:
    st.markdown("Detailed stats for every Weekly Cycle (measured low-to-low):")
    weekly_log_df = make_detailed_log_df(weekly_cycles, "WCL")
    st.dataframe(weekly_log_df, width='stretch')

# --- DCL Confluence Analysis ---
_GRADE_COLORS = {'Strong': '#26a69a', 'Moderate': '#ff9800', 'Weak': '#ef5350'}

st.subheader("DCL Confluence Analysis")

if latest_active_dcl is not None:
    _conf = dcl_confluence.get(latest_active_dcl['cycle_num'])
    if _conf:
        _grade_color = _GRADE_COLORS[_conf['grade']]
        _tradeable_label = "TRADEABLE" if _conf['tradeable'] else "NOT TRADEABLE"
        st.markdown(
            f"""
            <div style="background-color:{TV_BG}; border:1px solid {_grade_color};
                        border-left:5px solid {_grade_color}; padding:16px;
                        border-radius:6px; margin-bottom:12px;">
                <h4 style="color:{_grade_color}; margin:0 0 8px 0;">
                    Current DCL (Cycle #{latest_active_dcl['cycle_num']}) —
                    {_conf['grade']} ({_conf['score']}/{_conf['max_score']}) — {_tradeable_label}
                </h4>
                <p style="color:#d1d4dc; margin:4px 0;">
                    <b>Upside Target:</b> ${_conf['upside_target']:,.2f}
                    (+{_conf['potential_gain_pct']:.1f}%) &nbsp;|&nbsp;
                    <b>Downside Stop:</b> ${_conf['downside_stop']:,.2f}
                    (-{_conf['potential_loss_pct']:.1f}%) &nbsp;|&nbsp;
                    <b>R:R Ratio:</b> {_conf['risk_reward']:.1f}:1
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        _factor_cols = st.columns(4)
        for _i, (_key, _label) in enumerate(FACTOR_LABELS.items()):
            _met = _conf['factors'][_key]
            _color = '#26a69a' if _met else '#ef5350'
            _icon = '✓' if _met else '✗'
            with _factor_cols[_i % 4]:
                st.markdown(
                    f'<span style="color:{_color}; font-size:13px;"><b>{_icon} {_label}</b></span>',
                    unsafe_allow_html=True,
                )
else:
    st.info("No active DCL detected — confluence analysis unavailable.")

st.write("")

_conf_rows = []
for _c in sorted(
    [c for c in daily_cycles if c['low_date'] is not None],
    key=lambda x: x['low_date'],
):
    _conf = dcl_confluence.get(_c['cycle_num'])
    if _conf is None:
        continue
    _conf_rows.append({
        'Cycle #': f"DCL {_c['cycle_num']}",
        'Low Date': _c['low_date'].strftime('%Y-%m-%d'),
        'Regime': _c.get('regime', ''),
        'Score': f"{_conf['score']}/{_conf['max_score']}",
        'Grade': _conf['grade'],
        'Tradeable': 'Yes' if _conf['tradeable'] else 'No',
        'Upside Target': f"${_conf['upside_target']:,.2f}",
        'Downside Stop': f"${_conf['downside_stop']:,.2f}",
        'R:R': f"{_conf['risk_reward']:.1f}:1",
        'RSI<40': '✓' if _conf['factors']['rsi_oversold'] else '✗',
        'StochK<.25': '✓' if _conf['factors']['stoch_oversold'] else '✗',
        'In Window': '✓' if _conf['factors']['in_window'] else '✗',
        'Bull Macro': '✓' if _conf['factors']['bullish_macro'] else '✗',
        'Vol Spike': '✓' if _conf['factors']['volume_spike'] else '✗',
        'Right Trans': '✓' if _conf['factors']['right_translated'] else '✗',
        'Not Inval': '✓' if _conf['factors']['not_invalidated'] else '✗',
    })

if _conf_rows:
    st.dataframe(pd.DataFrame(_conf_rows), width='stretch')
else:
    st.warning("No historical DCLs to display.")

st.markdown("""
### How the Strategy Engine Works:
* **Macro Phase Background:** Background is shaded green during the 3-Year Bullish Phase and red during the 1-Year Bearish Phase (static 4-year cycle division).
* **Cycle Invalidation (Red/Orange Dashed Line & X Markers):** 
  * A **Daily Cycle Low (DCL)** is invalidated if a daily candle **closes** below the DCL wick low (red dashed line).
  * A **Weekly Cycle Low (WCL)** is invalidated if a daily candle **closes** below the WCL wick low (orange dashed line).
* **Half Cycle Low (HCL):** Highlights the midpoint retest period of the daily cycle (~28 days) with a light vertical band and plots the HCL retest low with a plum circle-dot marker.
* **Cycle Peak Performance Metrics:** Tracks the actual **Max Gain %** (percentage price rally from the cycle bottom to its peak before invalidation/end of cycle) and **Days to Peak** (calendar days it took to reach that peak) and **Post-Peak Drawdown %** (percentage drop from peak to post-peak low).
""")
