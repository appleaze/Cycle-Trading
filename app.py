import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import timedelta
import plotly.graph_objects as go

st.set_page_config(page_title="Cycle Trading Visualizer & Analytics", layout="wide")

# --- Sidebar Page Navigation ---
page = "📈 Cycle Analytics"
if page == "📈 Cycle Analytics":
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
            show_daily = st.checkbox("Show Daily Cycles", value=True)
            show_hcl = st.checkbox("Show Half Cycle Lows (HCL)", value=True)
            
        with col3:
            st.markdown("### Weekly Cycle Lows (WCL)")
            min_weeks = st.number_input("Weekly Cycle Min Weeks", step=1, key="wcl_min_input")
            max_weeks = st.number_input("Weekly Cycle Max Weeks", step=1, key="wcl_max_input")
            show_weekly = st.checkbox("Show Weekly Cycles", value=True)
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

    # --- Run Analysis Calculations ---
    is_dynamic = "Dynamic" in projection_type

    # Tolerances: 10 days for daily, 21 days (3 weeks) for weekly
    daily_cycles = get_cycle_points(df, reference_date, min_days, max_days, is_weekly=False, tolerance=10, is_dynamic=is_dynamic)
    weekly_cycles = get_cycle_points(df, reference_date, min_weeks, max_weeks, is_weekly=True, tolerance=21, is_dynamic=is_dynamic)

    check_cycle_invalidations(df, daily_cycles)
    check_cycle_invalidations(df, weekly_cycles)

    detect_hcls(df, daily_cycles)

    calculate_cycle_performance(df, daily_cycles)
    calculate_cycle_performance(df, weekly_cycles)

    if macro_division == "Historical Bear Markets (Hard Lows)":
        major_cycles = get_bear_market_cycles(df, hard_crash_pct)
    else:
        major_cycle_days = int(macro_years * 365.25)
        major_cycles = get_major_cycles(df, reference_date, major_cycle_days)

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

    # Calculate current day of the daily cycle and current week of the weekly cycle
    latest_market_date = df.index[-1]
    
    dcl_days_elapsed = None
    if latest_active_dcl is not None:
        dcl_days_elapsed = (latest_market_date - latest_active_dcl['low_date']).days

    wcl_weeks_elapsed = None
    if latest_active_wcl is not None:
        wcl_weeks_elapsed = (latest_market_date - latest_active_wcl['low_date']).days / 7.0

    # --- Plotly Figure Creation ---
    fig = go.Figure()

    # Base Candlestick Trace
    fig.add_trace(go.Candlestick(
        x=df.index,
        open=df['Open'],
        high=df['High'],
        low=df['Low'],
        close=df['Close'],
        name='Price',
        increasing_line_color='#26a69a', increasing_fillcolor='#26a69a',
        decreasing_line_color='#ef5350', decreasing_fillcolor='#ef5350'
    ))

    # Shading for Macro Phases (Bull/Bear)
    bull_color = "rgba(38, 166, 154, 0.05)"
    bear_color = "rgba(239, 83, 80, 0.05)"
    
    last_phase = df.iloc[0]['Macro_Phase']
    phase_start = df.index[0]
    
    for i in range(1, len(df)):
        current_phase = df.iloc[i]['Macro_Phase']
        if current_phase != last_phase or i == len(df) - 1:
            phase_end = df.index[i]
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
            color = "rgba(135, 206, 250, 0.08)" if is_future else "rgba(135, 206, 250, 0.18)"
            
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
                if cyc['invalidated']:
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
            color = "rgba(255, 165, 0, 0.08)" if is_future else "rgba(255, 165, 0, 0.18)"
            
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
            marker=dict(symbol='triangle-up', size=11, color='#1565C0'),
            text=dcl_text, textposition='bottom center',
            textfont=dict(color='#1565C0', size=9),
            name='DCL Lows'
        ))

    if hcl_x:
        fig.add_trace(go.Scatter(
            x=hcl_x, y=[y * 0.98 for y in hcl_y],
            mode='markers+text',
            marker=dict(symbol='circle', size=7, color='#8E24AA'),
            text=hcl_text, textposition='bottom center',
            textfont=dict(color='#8E24AA', size=9),
            name='HCL Retests'
        ))

    if wcl_x:
        fig.add_trace(go.Scatter(
            x=wcl_x, y=[y * 0.95 for y in wcl_y],
            mode='markers+text',
            marker=dict(symbol='triangle-up', size=13, color='#E65100'),
            text=wcl_text, textposition='bottom center',
            textfont=dict(color='#E65100', size=9),
            name='WCL Lows'
        ))

    # Annotate latest active cycle lows on the chart
    if latest_active_dcl is not None:
        fig.add_vline(
            x=latest_active_dcl['low_date'],
            line_width=1.5,
            line_dash="dot",
            line_color="#1565C0"
        )
        fig.add_annotation(
            x=latest_active_dcl['low_date'],
            y=latest_active_dcl['low_price'],
            text=f"Current DCL<br>Day {dcl_days_elapsed}",
            showarrow=True,
            arrowhead=2,
            arrowcolor="#1565C0",
            arrowsize=1,
            arrowwidth=1.5,
            ax=0,
            ay=-40,
            font=dict(size=10, color="#ffffff"),
            bgcolor="#1565C0",
            bordercolor="#1565C0",
            borderwidth=1,
            borderpad=4,
            align="center"
        )
        
    if latest_active_wcl is not None:
        fig.add_vline(
            x=latest_active_wcl['low_date'],
            line_width=1.5,
            line_dash="dot",
            line_color="#E65100"
        )
        fig.add_annotation(
            x=latest_active_wcl['low_date'],
            y=latest_active_wcl['low_price'],
            text=f"Current WCL<br>Week {wcl_weeks_elapsed:.1f}",
            showarrow=True,
            arrowhead=2,
            arrowcolor="#E65100",
            arrowsize=1,
            arrowwidth=1.5,
            ax=0,
            ay=-60, # Offset slightly higher to avoid overlap if DCL/WCL occur on same day
            font=dict(size=10, color="#ffffff"),
            bgcolor="#E65100",
            bordercolor="#E65100",
            borderwidth=1,
            borderpad=4,
            align="center"
        )

    # --- Live Cycle Status Panel ---
    st.markdown("### 📊 Live Cycle Status Dashboard")
    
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

    # Chart Zoom Focus Control
    zoom_choice = st.selectbox("🔍 Focus Chart View (Zoom to Cycle/Regime)", ["Show All Data"] + [mc['name'] for mc in major_cycles])
    
    zoom_range = None
    if zoom_choice != "Show All Data":
        for mc in major_cycles:
            if mc['name'] == zoom_choice:
                zoom_start = pd.to_datetime(mc['start']) - timedelta(days=30)
                zoom_end = pd.to_datetime(mc['end']) + timedelta(days=30)
                zoom_range = [zoom_start, zoom_end]
                break

    # Layout styling mimicking TradingView
    xaxis_config = dict(
        rangeslider=dict(visible=False),
        gridcolor='#e0e0e0',
        zeroline=False,
        spikemode='across',
        spikethickness=1,
        spikedash='dash',
        spikecolor='rgba(0,0,0,0.3)'
    )
    if zoom_range is not None:
        xaxis_config['range'] = zoom_range

    fig.update_layout(
        template='plotly_white',
        plot_bgcolor='white',
        paper_bgcolor='white',
        margin=dict(l=10, r=40, t=10, b=10),
        xaxis=xaxis_config,
        yaxis=dict(
            side='right',
            gridcolor='#e0e0e0',
            zeroline=False,
            tickformat='$,.2f',
            spikemode='across',
            spikethickness=1,
            spikedash='dash',
            spikecolor='rgba(0,0,0,0.3)'
        ),
        dragmode='pan',
        hovermode='x unified',
        height=650,
        legend=dict(
            orientation='h',
            yanchor='bottom',
            y=1.02,
            xanchor='right',
            x=1
        )
    )

    st.plotly_chart(fig, use_container_width=True, config={
        'scrollZoom': True,
        'doubleClick': 'reset+autosize',
        'modeBarButtonsToRemove': ['zoom2d', 'select2d', 'lasso2d'],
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
    st.dataframe(stats_df, use_container_width=True)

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
        st.dataframe(daily_log_df, use_container_width=True)

    with tab2:
        st.markdown("Detailed stats for every Weekly Cycle (measured low-to-low):")
        weekly_log_df = make_detailed_log_df(weekly_cycles, "WCL")
        st.dataframe(weekly_log_df, use_container_width=True)

    st.markdown("""
    ### How the Strategy Engine Works:
    * **Macro Phase Background:** Background is shaded green during the 3-Year Bullish Phase and red during the 1-Year Bearish Phase (static 4-year cycle division).
    * **Cycle Invalidation (Red/Orange Dashed Line & X Markers):** 
      * A **Daily Cycle Low (DCL)** is invalidated if a daily candle **closes** below the DCL wick low (red dashed line).
      * A **Weekly Cycle Low (WCL)** is invalidated if a daily candle **closes** below the WCL wick low (orange dashed line).
    * **Half Cycle Low (HCL):** Highlights the midpoint retest period of the daily cycle (~28 days) with a light vertical band and plots the HCL retest low with a plum circle-dot marker.
    * **Cycle Peak Performance Metrics:** Tracks the actual **Max Gain %** (percentage price rally from the cycle bottom to its peak before invalidation/end of cycle) and **Days to Peak** (calendar days it took to reach that peak) and **Post-Peak Drawdown %** (percentage drop from peak to post-peak low).
    """)
