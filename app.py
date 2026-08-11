import streamlit as st
import pandas as pd
import numpy as np
from datetime import timedelta
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from cycle_engine import render_settings_panel, get_calculated_data, apply_global_theme
from confluence import find_latest_active_cycle, calculate_confluence_scores

st.set_page_config(page_title="Cycle Trading Visualizer & Analytics", layout="wide")

# Apply full UI dark/light theme
palette = apply_global_theme()
TV_BG        = palette['TV_BG']
TV_PANEL     = palette['TV_PANEL']
TV_GRID      = palette['TV_GRID']
TV_BORDER    = palette['TV_BORDER']
TV_TEXT      = palette['TV_TEXT']
TV_SUBTEXT   = palette['TV_SUBTEXT']
TV_GREEN     = palette['TV_GREEN']
TV_RED       = palette['TV_RED']
TV_BLUE      = palette['TV_BLUE']
TV_ORANGE    = palette['TV_ORANGE']
TV_PURPLE    = palette['TV_PURPLE']
SPIKE_COLOR  = palette['SPIKE_COLOR']
bull_color   = palette['bull_color']
bear_color   = palette['bear_color']
is_light     = palette['is_light']

# Render settings panel (collapsed by default to give full screen to TradingView chart)
params = render_settings_panel(is_collapsed=True)

# Get calculations
calc_results = get_calculated_data(params)

if calc_results is None:
    st.error(f"No data found for {params['ticker']}")
    st.stop()

# Unpack calculation results
df = calc_results["df"]
daily_cycles = calc_results["daily_cycles"]
weekly_cycles = calc_results["weekly_cycles"]
major_cycles = calc_results["major_cycles"]

# Unpack parameters for rendering
ticker = params["ticker"]
macro_years = params["macro_years"]
macro_division = params["macro_division"]
use_atr_stop = params["use_atr_stop"]

# Confluence calculations for active / historical cycles
dcl_confluence = calculate_confluence_scores(daily_cycles, df, use_atr_stop=use_atr_stop)
wcl_confluence = calculate_confluence_scores(weekly_cycles, df, use_atr_stop=use_atr_stop)

latest_market_date = df.index[-1]
next_expected_dcl = daily_cycles[-1] if daily_cycles and daily_cycles[-1]['low_date'] is None else None
next_expected_wcl = weekly_cycles[-1] if weekly_cycles and weekly_cycles[-1]['low_date'] is None else None

latest_active_dcl = find_latest_active_cycle(daily_cycles)
latest_active_wcl = find_latest_active_cycle(weekly_cycles)

dcl_days_elapsed = (latest_market_date - latest_active_dcl['low_date']).days if latest_active_dcl else None
wcl_weeks_elapsed = (latest_market_date - latest_active_wcl['low_date']).days / 7.0 if latest_active_wcl else None

# Session state defaults
if "zoom_cycle_select" not in st.session_state:
    st.session_state["zoom_cycle_select"] = "Show All Data"
if "zoom_timeframe_select" not in st.session_state:
    st.session_state["zoom_timeframe_select"] = "1 Year"
if "candle_timeframe_select" not in st.session_state:
    st.session_state["candle_timeframe_select"] = "Daily"
if "log_scale" not in st.session_state:
    st.session_state["log_scale"] = False
if "chart_theme" not in st.session_state:
    st.session_state["chart_theme"] = "Light"
if "show_sma_10" not in st.session_state:
    st.session_state["show_sma_10"] = True
if "show_dss" not in st.session_state:
    st.session_state["show_dss"] = True
if "show_invalidations_tf" not in st.session_state:
    st.session_state["show_invalidations_tf"] = False
if "show_past_windows_tf" not in st.session_state:
    st.session_state["show_past_windows_tf"] = False
if "show_macro_tf" not in st.session_state:
    st.session_state["show_macro_tf"] = False

# --- TradingView Ticker Header Bar ---
last_bar = df.iloc[-1]
prev_bar = df.iloc[-2] if len(df) > 1 else last_bar
price_change = last_bar['Close'] - prev_bar['Close']
price_change_pct = (price_change / prev_bar['Close']) * 100.0 if prev_bar['Close'] > 0 else 0.0
change_color = TV_GREEN if price_change >= 0 else TV_RED
change_sign = "+" if price_change >= 0 else ""
candle_timeframe = st.session_state.get("candle_timeframe_select", "Daily")

st.markdown(
    f"""
    <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap;
                background-color:{TV_PANEL}; border:1px solid {TV_BORDER}; border-radius:8px;
                padding:12px 18px; margin-bottom:10px;">
        <div style="display:flex; align-items:center; gap:12px; flex-wrap:wrap;">
            <span style="font-size:22px; font-weight:800; color:{TV_TEXT};">{ticker}</span>
            <span style="font-size:12px; font-weight:600; color:{TV_SUBTEXT}; background:{TV_GRID}; padding:2px 8px; border-radius:4px;">
                {candle_timeframe.upper()}
            </span>
            <span style="font-size:24px; font-weight:800; color:{TV_TEXT};">${last_bar['Close']:,.2f}</span>
            <span style="font-size:14px; font-weight:700; color:{change_color}; background:{'rgba(8,153,129,0.12)' if price_change>=0 else 'rgba(242,54,69,0.12)'}; padding:3px 10px; border-radius:4px;">
                {change_sign}${price_change:,.2f} ({change_sign}{price_change_pct:.2f}%)
            </span>
        </div>
        <div style="display:flex; gap:14px; font-size:12px; color:{TV_SUBTEXT}; flex-wrap:wrap;">
            <span><b>O</b>: ${last_bar['Open']:,.2f}</span>
            <span><b>H</b>: ${last_bar['High']:,.2f}</span>
            <span><b>L</b>: ${last_bar['Low']:,.2f}</span>
            <span><b>C</b>: ${last_bar['Close']:,.2f}</span>
            <span><b>Vol</b>: {last_bar.get('Volume', 0):,.0f}</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- TradingView Top Command Toolbar ---
col_tf, col_rng, col_ind, col_log, col_thm = st.columns([2, 2.5, 3, 1, 1.5])

with col_tf:
    st.selectbox(
        "⏱️ Timeframe",
        ["Daily", "Weekly", "Monthly"],
        key="candle_timeframe_select",
        label_visibility="collapsed"
    )

with col_rng:
    zoom_timeframe = st.selectbox(
        "📅 Zoom Range",
        ["1 Year", "1 Week", "2 Weeks", "1 Month", "3 Months", "YTD", "3 Years", "5 Years", "Show All Data"],
        key="zoom_timeframe_select",
        label_visibility="collapsed"
    )

with col_ind:
    with st.popover("📊 Indicators & Overlays"):
        st.markdown("**Oscillators & Moving Averages**")
        show_sma_10 = st.checkbox("10 SMA (Simple Moving Average)", value=st.session_state.get("show_sma_10", True), key="show_sma_10")
        show_dss = st.checkbox("DSS Bressert Oscillator Subplot", value=st.session_state.get("show_dss", True), key="show_dss")
        show_volume = st.checkbox("Volume Histogram Subplot", value=st.session_state.get("show_volume_sub", True), key="show_volume_sub")
        st.divider()
        st.markdown("**Cycle Windows & Markers**")
        show_daily = st.checkbox("Daily Cycles (DCL)", value=st.session_state.get("show_daily_tf", True), key="show_daily_tf")
        show_weekly = st.checkbox("Weekly Cycles (WCL)", value=st.session_state.get("show_weekly_tf", True), key="show_weekly_tf")
        show_hcl = st.checkbox("Half Cycle Lows (HCL)", value=st.session_state.get("show_hcl_tf", True), key="show_hcl_tf")
        show_invalidations = st.checkbox("Invalidation Lines", value=st.session_state.get("show_invalidations_tf", False), key="show_invalidations_tf")
        show_annotations = st.checkbox("Current Low Labels", value=st.session_state.get("show_annotations_tf", True), key="show_annotations_tf")
        show_past_windows = st.checkbox("Historical Window Shading", value=st.session_state.get("show_past_windows_tf", False), key="show_past_windows_tf")
        show_macro = st.checkbox("Macro Phase Shading (Bull/Bear)", value=st.session_state.get("show_macro_tf", False), key="show_macro_tf")

with col_log:
    st.toggle("LOG", key="log_scale", help="Toggle Logarithmic / Linear Price Scale")

with col_thm:
    dark_mode_active = st.toggle("🌙 Dark", value=(st.session_state.get("chart_theme", "Light") == "Dark"), key="dark_mode_toggle")
    selected_theme = "Dark" if dark_mode_active else "Light"
    if selected_theme != st.session_state.get("chart_theme", "Light"):
        st.session_state["chart_theme"] = selected_theme
        st.rerun()

# Compute Zoom Range
zoom_range = None
if zoom_timeframe != "Show All Data":
    max_date = df.index[-1]
    if zoom_timeframe == "1 Week":
        zoom_start = max_date - timedelta(weeks=1)
    elif zoom_timeframe == "2 Weeks":
        zoom_start = max_date - timedelta(weeks=2)
    elif zoom_timeframe == "1 Month":
        zoom_start = max_date - pd.DateOffset(months=1)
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
        
    zoom_end = max_date + timedelta(days=10)
    zoom_range = [zoom_start, zoom_end]

# Resample price series for the chart rendering if needed
df_chart = df.copy()
if candle_timeframe == "Weekly":
    resample_dict = {
        'Open': 'first',
        'High': 'max',
        'Low': 'min',
        'Close': 'last',
        'Volume': 'sum',
        'Macro_Phase': 'last',
        'SMA_10': 'last',
        'DSS': 'last',
        'DSS_Trigger': 'last',
        'DSS_Bullish_Cross': 'any',
        'DSS_Bearish_Cross': 'any',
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
        'Macro_Phase': 'last',
        'SMA_10': 'last',
        'DSS': 'last',
        'DSS_Trigger': 'last',
        'DSS_Bullish_Cross': 'any',
        'DSS_Bearish_Cross': 'any',
    }
    resample_dict = {k: v for k, v in resample_dict.items() if k in df.columns}
    try:
        df_chart = df.resample('ME').agg(resample_dict).dropna()
    except ValueError:
        df_chart = df.resample('M').agg(resample_dict).dropna()

# Dynamic History Buffer: Pre-loads generous historical padding for smooth panning without overloading Plotly
if zoom_timeframe in ["1 Week", "2 Weeks", "1 Month"]:
    history_buffer_days = 120
elif zoom_timeframe in ["3 Months", "YTD"]:
    history_buffer_days = 240
elif zoom_timeframe == "1 Year":
    history_buffer_days = 365 # 1 Year visible + 1 Year pan buffer = 2 Years total (~500 bars)
elif zoom_timeframe == "3 Years":
    history_buffer_days = 365
elif zoom_timeframe == "5 Years":
    history_buffer_days = 180
else:
    history_buffer_days = 0

if zoom_range is not None and history_buffer_days > 0:
    history_start = zoom_range[0] - pd.Timedelta(days=history_buffer_days)
    df_chart_render = df_chart.loc[df_chart.index >= history_start]
else:
    df_chart_render = df_chart

buffer_min_date = df_chart_render.index[0] if not df_chart_render.empty else df.index[0]

# --- Plotly Figure Creation with Multi-Panel Subplots ---
has_volume = show_volume and 'Volume' in df_chart_render.columns and df_chart_render['Volume'].sum() > 0
has_dss = show_dss and 'DSS' in df_chart_render.columns and 'DSS_Trigger' in df_chart_render.columns

if has_dss and has_volume:
    subplot_rows = 3
    row_heights = [0.65, 0.20, 0.15]
    dss_row = 2
    vol_row = 3
elif has_dss and not has_volume:
    subplot_rows = 2
    row_heights = [0.75, 0.25]
    dss_row = 2
    vol_row = None
elif not has_dss and has_volume:
    subplot_rows = 2
    row_heights = [0.78, 0.22]
    dss_row = None
    vol_row = 2
else:
    subplot_rows = 1
    row_heights = [1.0]
    dss_row = None
    vol_row = None

fig = make_subplots(
    rows=subplot_rows,
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.03,
    row_heights=row_heights
)

# 1. Base Candlestick Trace (Row 1)
fig.add_trace(go.Candlestick(
    x=df_chart_render.index,
    open=df_chart_render['Open'],
    high=df_chart_render['High'],
    low=df_chart_render['Low'],
    close=df_chart_render['Close'],
    name='Price',
    increasing_line_color=TV_GREEN, increasing_fillcolor=TV_GREEN,
    decreasing_line_color=TV_RED,   decreasing_fillcolor=TV_RED,
    whiskerwidth=0.2
), row=1, col=1)

# 2. 10 SMA Overlay Trace (Row 1)
if show_sma_10 and 'SMA_10' in df_chart_render.columns:
    fig.add_trace(go.Scatter(
        x=df_chart_render.index,
        y=df_chart_render['SMA_10'],
        mode='lines',
        name='10 SMA',
        line=dict(color='#ff9800', width=1.5),
        hoverinfo='x+y+name'
    ), row=1, col=1)

# 3. DSS Bressert Oscillator Sub-Panel (Row 2)
if has_dss and dss_row is not None:
    # Full horizontal span across visible history and buffer
    dss_x_span = [df_chart.index[0], df_chart.index[-1] + pd.Timedelta(days=90)]

    # 80 Overbought level (Solid green line per Pine Script)
    fig.add_trace(go.Scatter(
        x=dss_x_span,
        y=[80, 80],
        mode='lines',
        name='80 Overbought',
        line=dict(color=TV_GREEN, width=1.5, dash='solid'),
        hoverinfo='name',
        showlegend=False
    ), row=dss_row, col=1)

    # 20 Oversold level (Solid red line per Pine Script)
    fig.add_trace(go.Scatter(
        x=dss_x_span,
        y=[20, 20],
        mode='lines',
        name='20 Oversold',
        line=dict(color=TV_RED, width=1.5, dash='solid'),
        hoverinfo='name',
        showlegend=False
    ), row=dss_row, col=1)

    # 50 Midline (Subtle dotted reference line)
    fig.add_trace(go.Scatter(
        x=dss_x_span,
        y=[50, 50],
        mode='lines',
        name='50 Midline',
        line=dict(color=TV_GRID, width=1.0, dash='dot'),
        hoverinfo='name',
        showlegend=False
    ), row=dss_row, col=1)

    # xDSS (Solid Blue line per Pine Script)
    fig.add_trace(go.Scatter(
        x=df_chart_render.index,
        y=df_chart_render['DSS'],
        mode='lines',
        name='DSS',
        line=dict(color='#2962ff', width=1.8),
    ), row=dss_row, col=1)

    # xTrigger (Solid Red line per Pine Script)
    fig.add_trace(go.Scatter(
        x=df_chart_render.index,
        y=df_chart_render['DSS_Trigger'],
        mode='lines',
        name='Trigger',
        line=dict(color=TV_RED, width=1.4),
    ), row=dss_row, col=1)

    # Marker for bullish oversold bottom crosses (<=30)
    dss_cross_bars = df_chart_render[df_chart_render.get('DSS_Bullish_Cross', False) & (df_chart_render['DSS'] <= 30)]
    if not dss_cross_bars.empty:
        fig.add_trace(go.Scatter(
            x=dss_cross_bars.index,
            y=dss_cross_bars['DSS'],
            mode='markers',
            marker=dict(symbol='circle', size=6, color=TV_GREEN, line=dict(color='#ffffff', width=1)),
            name='DSS Bottom Cross',
        ), row=dss_row, col=1)

    # Marker for bearish overbought top crosses (>=70)
    dss_top_cross_bars = df_chart_render[df_chart_render.get('DSS_Bearish_Cross', False) & (df_chart_render['DSS'] >= 70)]
    if not dss_top_cross_bars.empty:
        fig.add_trace(go.Scatter(
            x=dss_top_cross_bars.index,
            y=dss_top_cross_bars['DSS'],
            mode='markers',
            marker=dict(symbol='circle', size=6, color=TV_RED, line=dict(color='#ffffff', width=1)),
            name='DSS Top Cross',
        ), row=dss_row, col=1)

# 4. Volume Histogram Sub-Panel
if has_volume and vol_row is not None:
    vol_colors = [
        TV_GREEN if c >= o else TV_RED
        for c, o in zip(df_chart_render['Close'], df_chart_render['Open'])
    ]
    fig.add_trace(go.Bar(
        x=df_chart_render.index,
        y=df_chart_render['Volume'],
        name='Volume',
        marker_color=vol_colors,
        marker_opacity=0.6,
        showlegend=False
    ), row=vol_row, col=1)

# 5. Shading for Macro Phases (Bull/Bear)
if show_macro:
    last_phase = df.iloc[0]['Macro_Phase']
    phase_start = df.index[0]
    for i in range(1, len(df)):
        current_phase = df.iloc[i]['Macro_Phase']
        if current_phase != last_phase or i == len(df) - 1:
            phase_end = df.index[i]
            if phase_end >= buffer_min_date:
                color = bull_color if "Bullish" in last_phase else bear_color
                fig.add_vrect(
                    x0=max(phase_start, buffer_min_date), x1=phase_end,
                    fillcolor=color, opacity=1,
                    layer='below', line_width=0
                )
            last_phase = current_phase
            phase_start = df.index[i]

# 6. Cycle Markers & Windows (DCL, WCL, HCL)
dcl_x, dcl_y, dcl_text = [], [], []
hcl_x, hcl_y, hcl_text = [], [], []
wcl_x, wcl_y, wcl_text = [], [], []

if show_daily:
    for cyc in daily_cycles:
        is_future = cyc['low_date'] is None
        color = "rgba(41, 98, 255, 0.12)" if is_future else "rgba(41, 98, 255, 0.20)"
        
        # Skip historical cycles that fall before our history buffer
        if not is_future and pd.Timestamp(cyc['window_end']) < buffer_min_date:
            continue
        
        if is_future:
            fig.add_vrect(
                x0=cyc['window_start'], x1=cyc['window_end'],
                fillcolor=color, opacity=1,
                layer='below', line_width=0,
                annotation_text=f"Next DCL Window",
                annotation_position="top left",
                annotation_font=dict(size=10, color='#1565C0')
            )
        elif show_past_windows:
            fig.add_vrect(
                x0=cyc['window_start'], x1=cyc['window_end'],
                fillcolor=color, opacity=1,
                layer='below', line_width=0
            )
        
        if not is_future:
            dcl_x.append(cyc['low_date'])
            dcl_y.append(cyc['low_price'])
            dcl_text.append(f"DCL {cyc['cycle_num']}")

            if show_invalidations and cyc['invalidated']:
                fig.add_shape(
                    type='line',
                    x0=cyc['low_date'], x1=df.index[-1],
                    y0=cyc['low_price'], y1=cyc['low_price'],
                    line=dict(color='rgba(239, 83, 80, 0.7)', width=1, dash='dash')
                )
        
        if show_hcl and cyc.get('hcl_date') is not None:
            if cyc['hcl_window_end'] >= buffer_min_date:
                if show_past_windows:
                    fig.add_vrect(
                        x0=cyc['hcl_window_start'], x1=cyc['hcl_window_end'],
                        fillcolor="rgba(221, 160, 221, 0.08)", opacity=1,
                        layer='below', line_width=0
                    )
                hcl_x.append(cyc['hcl_date'])
                hcl_y.append(cyc['hcl_price'])
                hcl_text.append(f"HCL {cyc['cycle_num']}")

if show_weekly:
    for cyc in weekly_cycles:
        is_future = cyc['low_date'] is None
        color = "rgba(255, 109, 0, 0.12)" if is_future else "rgba(255, 109, 0, 0.22)"
        
        # Skip historical cycles that fall before our history buffer
        if not is_future and pd.Timestamp(cyc['window_end']) < buffer_min_date:
            continue
        
        if is_future:
            fig.add_vrect(
                x0=cyc['window_start'], x1=cyc['window_end'],
                fillcolor=color, opacity=1,
                layer='below', line_width=0,
                annotation_text=f"Next WCL Window",
                annotation_position="top left",
                annotation_font=dict(size=10, color='#E65100')
            )
        elif show_past_windows:
            fig.add_vrect(
                x0=cyc['window_start'], x1=cyc['window_end'],
                fillcolor=color, opacity=1,
                layer='below', line_width=0
            )
        
            wcl_x.append(cyc['low_date'])
            wcl_y.append(cyc['low_price'])
            wcl_text.append(f"WCL {cyc['cycle_num']}")
            
            if cyc['invalidated']:
                fig.add_shape(
                    type='line',
                    x0=cyc['low_date'], x1=df.index[-1],
                    y0=cyc['low_price'], y1=cyc['low_price'],
                    line=dict(color='rgba(255, 165, 0, 0.7)', width=1, dash='dash')
                )

# 7. Scatter Points for DCL, WCL, HCL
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

# Annotations for active cycle day / week
if show_annotations and latest_active_dcl is not None:
    fig.add_vline(x=latest_active_dcl['low_date'], line_width=1, line_dash="dot", line_color=TV_BLUE)
    fig.add_annotation(
        x=latest_active_dcl['low_date'], y=latest_active_dcl['low_price'],
        text=f"Current DCL<br>Day {dcl_days_elapsed}",
        showarrow=True, arrowhead=2, arrowcolor=TV_BLUE, arrowsize=1, arrowwidth=1.5,
        ax=0, ay=-40, font=dict(size=10, color="#ffffff"),
        bgcolor=TV_BLUE, bordercolor=TV_BLUE, borderwidth=1, borderpad=4, align="center"
    )

if show_annotations and latest_active_wcl is not None:
    fig.add_vline(x=latest_active_wcl['low_date'], line_width=1, line_dash="dot", line_color=TV_ORANGE)
    fig.add_annotation(
        x=latest_active_wcl['low_date'], y=latest_active_wcl['low_price'],
        text=f"Current WCL<br>Week {wcl_weeks_elapsed:.1f}",
        showarrow=True, arrowhead=2, arrowcolor=TV_ORANGE, arrowsize=1, arrowwidth=1.5,
        ax=0, ay=-60, font=dict(size=10, color="#ffffff"),
        bgcolor=TV_ORANGE, bordercolor=TV_ORANGE, borderwidth=1, borderpad=4, align="center"
    )

# --- TradingView Layout & Axes Configuration ---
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
    spikecolor=SPIKE_COLOR,
    showspikes=True,
)
if zoom_range is not None:
    xaxis_config['range'] = zoom_range

fig.update_layout(
    template=None,
    uirevision=f"{ticker}_{candle_timeframe}_{zoom_timeframe}",
    plot_bgcolor=TV_BG,
    paper_bgcolor=TV_BG,
    margin=dict(l=0, r=60, t=10, b=0),
    xaxis=xaxis_config,
    dragmode='pan',
    hovermode='x unified',
    height=740,
    font=dict(color=TV_TEXT, family='Inter, -apple-system, BlinkMacSystemFont, sans-serif'),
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

# Update Main Price Y-Axis
fig.update_yaxes(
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
    spikecolor=SPIKE_COLOR,
    showspikes=True,
    row=1, col=1
)

# Style DSS Subplot Y-Axis
if has_dss and dss_row is not None:
    fig.update_yaxes(
        range=[-5, 105],
        tickvals=[20, 50, 80],
        side='right',
        gridcolor=TV_GRID,
        gridwidth=1,
        zeroline=False,
        tickfont=dict(color=TV_SUBTEXT, size=9),
        linecolor=TV_GRID,
        showticklabels=True,
        row=dss_row, col=1
    )

# Style Volume Subplot Y-Axis
if has_volume and vol_row is not None:
    fig.update_yaxes(
        side='right',
        gridcolor=TV_GRID,
        gridwidth=1,
        zeroline=False,
        tickfont=dict(color=TV_SUBTEXT, size=9),
        linecolor=TV_GRID,
        showticklabels=True,
        row=vol_row, col=1
    )

st.plotly_chart(fig, width='stretch', config={
    'scrollZoom': True,
    'doubleClick': 'reset+autosize',
    'modeBarButtonsToRemove': ['zoom2d', 'select2d', 'lasso2d'],
    'modeBarButtonsToAdd': ['drawline', 'drawopenpath', 'eraseshape'],
    'displaylogo': False
})

# --- Live Cycle Status Panel ---
st.markdown("### 📊 Live Cycle Status")

stat_col1, stat_col2 = st.columns(2)

with stat_col1:
    st.markdown(
        f"""
        <div style="background-color: {TV_PANEL}; border: 1px solid {TV_BORDER}; border-left: 5px solid #1565C0; padding: 15px; border-radius: 6px;">
            <h4 style="margin: 0 0 10px 0; color: #2962ff;">Daily Cycle Low (DCL) Status</h4>
        """,
        unsafe_allow_html=True
    )
    if latest_active_dcl is not None:
        st.markdown(f"**Current Low**: {latest_active_dcl['low_date'].strftime('%Y-%m-%d')} (${latest_active_dcl['low_price']:.2f}) [Cycle #{latest_active_dcl['cycle_num']}]")
        st.markdown(f"**Progress**: Day **{dcl_days_elapsed}** of current daily cycle")
        _conf = dcl_confluence.get(latest_active_dcl['cycle_num'])
        if _conf:
            _grade_icon = "🟢" if _conf['grade'] == "Strong" else ("🟡" if _conf['grade'] == "Moderate" else "🔴")
            st.markdown(f"**Low Probability**: {_grade_icon} **{_conf['grade']}** ({_conf['score']}/{_conf['max_score']} triggers)")
            _dss_txt = "✓ DSS Bottom Cross" if _conf['factors']['dss_oversold_cross'] else "✗ No DSS Cross"
            _sma_txt = "✓ 10 SMA Reversal" if _conf['factors']['close_above_10sma'] else "✗ Below 10 SMA"
            _win_txt = "✓ In Cycle Window" if _conf['factors']['in_window'] else "✗ Outside Window"
            st.markdown(f"<span style='font-size:12px; color:{TV_SUBTEXT};'><b>Triggers</b>: {_dss_txt} &nbsp;|&nbsp; {_sma_txt} &nbsp;|&nbsp; {_win_txt}</span>", unsafe_allow_html=True)
    else:
        st.markdown("**Current Low**: Not detected yet")
        st.markdown("**Progress**: N/A")
    if next_expected_dcl is not None:
        is_inside = next_expected_dcl['window_start'] <= latest_market_date <= next_expected_dcl['window_end']
        status_tag = " <span style='color:#089981; font-weight:bold;'>[🎯 WINDOW ACTIVE]</span>" if is_inside else ""
        st.markdown(f"**Next Window**: {next_expected_dcl['window_start'].strftime('%Y-%m-%d')} to {next_expected_dcl['window_end'].strftime('%Y-%m-%d')}{status_tag}", unsafe_allow_html=True)
    else:
        st.markdown("**Next Window**: N/A")
    st.markdown("</div>", unsafe_allow_html=True)

with stat_col2:
    st.markdown(
        f"""
        <div style="background-color: {TV_PANEL}; border: 1px solid {TV_BORDER}; border-left: 5px solid #ff6d00; padding: 15px; border-radius: 6px;">
            <h4 style="margin: 0 0 10px 0; color: #ff6d00;">Weekly Cycle Low (WCL) Status</h4>
        """,
        unsafe_allow_html=True
    )
    if latest_active_wcl is not None:
        st.markdown(f"**Current Low**: {latest_active_wcl['low_date'].strftime('%Y-%m-%d')} (${latest_active_wcl['low_price']:.2f}) [Cycle #{latest_active_wcl['cycle_num']}]")
        st.markdown(f"**Progress**: Week **{wcl_weeks_elapsed:.1f}** of current weekly cycle")
        _wconf = wcl_confluence.get(latest_active_wcl['cycle_num'])
        if _wconf:
            _wgrade_icon = "🟢" if _wconf['grade'] == "Strong" else ("🟡" if _wconf['grade'] == "Moderate" else "🔴")
            st.markdown(f"**Low Probability**: {_wgrade_icon} **{_wconf['grade']}** ({_wconf['score']}/{_wconf['max_score']} triggers)")
            _wdss_txt = "✓ DSS Bottom Cross" if _wconf['factors']['dss_oversold_cross'] else "✗ No DSS Cross"
            _wsma_txt = "✓ 10 SMA Reversal" if _wconf['factors']['close_above_10sma'] else "✗ Below 10 SMA"
            _wwin_txt = "✓ In Cycle Window" if _wconf['factors']['in_window'] else "✗ Outside Window"
            st.markdown(f"<span style='font-size:12px; color:{TV_SUBTEXT};'><b>Triggers</b>: {_wdss_txt} &nbsp;|&nbsp; {_wsma_txt} &nbsp;|&nbsp; {_wwin_txt}</span>", unsafe_allow_html=True)
    else:
        st.markdown("**Current Low**: Not detected yet")
        st.markdown("**Progress**: N/A")
    if next_expected_wcl is not None:
        is_winside = next_expected_wcl['window_start'] <= latest_market_date <= next_expected_wcl['window_end']
        wstatus_tag = " <span style='color:#ff6d00; font-weight:bold;'>[🎯 WINDOW ACTIVE]</span>" if is_winside else ""
        st.markdown(f"**Next Window**: {next_expected_wcl['window_start'].strftime('%Y-%m-%d')} to {next_expected_wcl['window_end'].strftime('%Y-%m-%d')}{wstatus_tag}", unsafe_allow_html=True)
    else:
        st.markdown("**Next Window**: N/A")
    st.markdown("</div>", unsafe_allow_html=True)

st.write("") # Spacing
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

st.markdown("""
### How the Strategy Engine Works:
* **Macro Phase Background:** Background is shaded green during the Bullish Phase and red during the Bearish Phase.
* **Cycle Invalidation (Red/Orange Dashed Line & X Markers):** 
  * A **Daily Cycle Low (DCL)** is invalidated if a daily candle **closes** below the DCL wick low (red dashed line).
  * A **Weekly Cycle Low (WCL)** is invalidated if a daily candle **closes** below the WCL wick low (orange dashed line).
* **Half Cycle Low (HCL):** Highlights the midpoint retest period of the daily cycle (~28 days) with a light vertical band and plots the HCL retest low with a plum circle-dot marker.
* **Cycle Peak Performance Metrics:** Tracks the actual **Max Gain %** (percentage price rally from the cycle bottom to its peak before invalidation/end of cycle) and **Days to Peak** (calendar days it took to reach that peak) and **Post-Peak Drawdown %** (percentage drop from peak to post-peak low).
""")
