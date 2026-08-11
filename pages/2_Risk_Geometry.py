import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from cycle_engine import render_settings_panel, get_calculated_data, apply_global_theme
from confluence import (
    FACTOR_LABELS,
    DEFAULT_ATR_MULTIPLIER_MAP,
    calculate_confluence_scores,
    find_latest_active_cycle,
)
from risk_geometry import (
    compute_all_risk_geometry,
    simulate_cycle_holding_path,
    simulate_holding_distribution,
    summarize_by_factor,
    summarize_by_score_tier,
    summarize_by_regime,
    project_downside,
)

st.set_page_config(page_title="Cycle Trading Risk Geometry & Holding Simulation", layout="wide")

# Apply full UI dark/light theme
palette = apply_global_theme()
TV_BG        = palette['TV_PANEL']
TV_APP_BG    = palette['TV_APP_BG']
TV_TEXT      = palette['TV_TEXT']
TV_SUBTEXT   = palette['TV_SUBTEXT']
TV_BORDER    = palette['TV_BORDER']
TV_GRID      = palette['TV_GRID']
TV_GREEN     = palette['TV_GREEN']
TV_RED       = palette['TV_RED']
TV_BLUE      = palette['TV_BLUE']
TV_ORANGE    = palette['TV_ORANGE']

# Render settings panel (collapsed by default)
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

use_atr_stop = params["use_atr_stop"]
asset_choice = params["asset_choice"]
base_param_stop_mult = params.get("atr_stop_mult", 5.0)
asset_name = asset_choice.split(" (")[0]

title_col, toggle_col = st.columns([5, 1])
with title_col:
    st.title(f"{asset_name} Risk Geometry & Holding Simulation")
with toggle_col:
    st.write("")
    dark_mode_active = st.toggle("🌙 Dark", value=(st.session_state.get("chart_theme", "Light") == "Dark"), key="dark_toggle_p2")
    new_theme = "Dark" if dark_mode_active else "Light"
    if new_theme != st.session_state.get("chart_theme", "Light"):
        st.session_state["chart_theme"] = new_theme
        st.rerun()

# --- Timeframe Selector Tabs ---
timeframe_choice = st.radio(
    "Select Cycle Timeframe for Holding Simulation & Risk Geometry:",
    ["Daily Cycle Lows (DCL) — Daily ATR(14)", "Weekly Cycle Lows (WCL) — Weekly ATR(14)"],
    horizontal=True,
)
is_weekly = "Weekly" in timeframe_choice
active_cycles = weekly_cycles if is_weekly else daily_cycles
tf_label = "Week" if is_weekly else "Day"
tf_short = "WCL" if is_weekly else "DCL"
default_max_bars = 35 if is_weekly else 70

# --- ATR Multiplier Selection (1.0x to 10.0x ATR) ---
with st.expander("⚙️ Adjust ATR Stop Loss Multiplier (1.0x – 10.0x ATR)", expanded=True):
    col_opt1, col_opt2 = st.columns([2, 3])
    with col_opt1:
        stop_rule_mode = st.radio(
            "Stop Multiplier Calibration",
            ["Custom Slider (1.0x to 10.0x ATR)", "Confluence Auto Grade (Strong=5x, Mod=7.5x, Weak=10x)", "Fine-tune by Grade"],
            index=0,
            key="p2_stop_rule_mode"
        )
    with col_opt2:
        if stop_rule_mode == "Custom Slider (1.0x to 10.0x ATR)":
            slider_atr_mult = st.slider(
                "Stop Buffer below Low (in ATR Multiples)",
                min_value=1.0,
                max_value=10.0,
                value=float(base_param_stop_mult),
                step=0.5,
                key="p2_slider_atr_mult",
                help="Stop loss price = Low - (Multiplier * ATR)"
            )
            sim_mult_map = {'Strong': slider_atr_mult, 'Moderate': slider_atr_mult, 'Weak': slider_atr_mult}
            display_stop_mult = slider_atr_mult
        elif stop_rule_mode == "Fine-tune by Grade":
            col_g1, col_g2, col_g3 = st.columns(3)
            with col_g1:
                g_str = st.slider("Strong (1-10x)", 1.0, 10.0, 5.0, 0.5, key="p2_g_str")
            with col_g2:
                g_mod = st.slider("Moderate (1-10x)", 1.0, 10.0, 7.5, 0.5, key="p2_g_mod")
            with col_g3:
                g_weak = st.slider("Weak (1-10x)", 1.0, 10.0, 10.0, 0.5, key="p2_g_weak")
            sim_mult_map = {'Strong': g_str, 'Moderate': g_mod, 'Weak': g_weak}
            display_stop_mult = g_str
        else:
            sim_mult_map = DEFAULT_ATR_MULTIPLIER_MAP
            display_stop_mult = 5.0

# Calculate confluence & risk geometry
confluence_scores = calculate_confluence_scores(
    active_cycles, df, use_atr_stop=use_atr_stop, atr_multiplier_map=sim_mult_map, is_weekly=is_weekly
)
geo_list = compute_all_risk_geometry(active_cycles, df, is_weekly=is_weekly)
latest_active_cycle = find_latest_active_cycle(active_cycles)

_GRADE_COLORS = {'Strong': TV_GREEN, 'Moderate': TV_ORANGE, 'Weak': TV_RED}

st.write("")

# --- Live Active Cycle Status Header ---
if latest_active_cycle is not None:
    _cur_conf = confluence_scores.get(latest_active_cycle['cycle_num'])
    if _cur_conf:
        _grade = _cur_conf['grade']
        _color = _GRADE_COLORS.get(_grade, TV_GREEN)
        _low_p = latest_active_cycle['low_price']
        _low_d = latest_active_cycle['low_date']
        _atr_v = _cur_conf.get('atr_14', 0.0)
        _mult = _cur_conf.get('atr_mult', display_stop_mult)
        _stop_p = _cur_conf.get('downside_stop', 0.0)

        # Active path so far
        _active_path = simulate_cycle_holding_path(
            latest_active_cycle, df, all_cycles=active_cycles,
            atr_val=_atr_v, stop_atr_mult=_mult, is_weekly=is_weekly,
        )
        _bars_held = len(_active_path) - 1 if not _active_path.empty else 0
        _cur_mfe_atr = _active_path.iloc[-1]['cum_mfe_atr'] if not _active_path.empty else 0.0
        _cur_mfe_pct = _active_path.iloc[-1]['cum_mfe_pct'] if not _active_path.empty else 0.0
        _cur_mae_atr = _active_path.iloc[-1]['cum_mae_atr'] if not _active_path.empty else 0.0
        _cur_mae_pct = _active_path.iloc[-1]['cum_mae_pct'] if not _active_path.empty else 0.0
        _cur_close_pnl = _active_path.iloc[-1]['close_pnl_pct'] if not _active_path.empty else 0.0

        st.markdown(
            f"""
            <div style="background-color:{TV_BG}; border:1px solid {_color}; border-left:6px solid {_color};
                        padding:16px; border-radius:8px; margin-bottom:16px;">
                <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap;">
                    <h3 style="color:{_color}; margin:0;">
                        Active {tf_short} #{latest_active_cycle['cycle_num']} — {_grade} Grade ({latest_active_cycle.get('regime','Bull')} Regime)
                    </h3>
                    <span style="color:{TV_TEXT}; font-weight:bold; font-size:14px;">
                        Held for {_bars_held} {tf_label}s (since {_low_d.strftime('%Y-%m-%d')})
                    </span>
                </div>
                <hr style="border-color:{TV_BORDER}; margin:10px 0;"/>
                <div style="display:grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap:10px; color:{TV_TEXT}; font-size:13px;">
                    <div><b>Low Anchor:</b> ${_low_p:,.2f}</div>
                    <div><b>ATR(14):</b> ${_atr_v:,.2f}</div>
                    <div><b>Stop Buffer:</b> {_mult:.1f}x ATR (${_stop_p:,.2f})</div>
                    <div><b>Current Gain (MFE):</b> +{_cur_mfe_atr:.2f} ATR (+{_cur_mfe_pct:.1f}%)</div>
                    <div><b>Max Dip (MAE):</b> -{_cur_mae_atr:.2f} ATR (-{_cur_mae_pct:.1f}%)</div>
                    <div><b>Latest Close PnL:</b> {'+' if _cur_close_pnl>=0 else ''}{_cur_close_pnl:.1f}%</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

# --- Simulation Filters ---
st.subheader("Holding Trajectory Simulation Engine")
col_f1, col_f2, col_f3 = st.columns(3)
with col_f1:
    regime_filter = st.selectbox("Regime Filter", ["All Regimes", "Bull", "Bear"], index=0)
    reg_val = None if regime_filter == "All Regimes" else regime_filter
with col_f2:
    grade_filter = st.selectbox("Confluence Grade Filter", ["All Grades", "Strong", "Moderate", "Weak"], index=0)
    grade_val = None if grade_filter == "All Grades" else grade_filter
with col_f3:
    max_bars = st.slider(f"Max Holding {tf_label}s", min_value=10, max_value=120, value=default_max_bars, step=5)

# Run Holding Simulation
sim_df = simulate_holding_distribution(
    active_cycles,
    df,
    confluence_dict=confluence_scores,
    atr_multiplier_map=sim_mult_map,
    default_stop_atr_mult=display_stop_mult,
    is_weekly=is_weekly,
    max_holding_bars=max_bars,
    regime_filter=reg_val,
    grade_filter=grade_val,
)

if not sim_df.empty:
    # --- Interactive Plotly Trajectory Chart ---
    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.65, 0.35],
        subplot_titles=[
            f"Simulated Upside & Downside Trajectory Cone (in ATR Multiples from Low)",
            f"Low & {display_stop_mult:.1f}x ATR Stop Survival Probability (%)",
        ]
    )

    bars = sim_df['holding_bar'].values

    # 1. Shaded 90th percentile Upside Cone
    fig.add_trace(
        go.Scatter(
            x=bars, y=sim_df['p90_mfe_atr'],
            mode='lines', line=dict(color='rgba(38, 166, 154, 0.2)', width=1),
            name='90th Pct Upside (+ATR)',
            showlegend=True,
        ),
        row=1, col=1,
    )
    # 2. Shaded 75th percentile Upside Cone
    fig.add_trace(
        go.Scatter(
            x=bars, y=sim_df['p75_mfe_atr'],
            mode='lines', line=dict(color='rgba(38, 166, 154, 0.4)', width=1),
            fill='tonexty', fillcolor='rgba(38, 166, 154, 0.12)',
            name='75th Pct Upside (+ATR)',
            showlegend=True,
        ),
        row=1, col=1,
    )
    # 3. Median Upside Line
    fig.add_trace(
        go.Scatter(
            x=bars, y=sim_df['median_mfe_atr'],
            mode='lines+markers', line=dict(color=TV_GREEN, width=3),
            name='Median Upside (+ATR)',
            marker=dict(size=4),
        ),
        row=1, col=1,
    )

    # 4. Cycle Low Zero Baseline
    fig.add_trace(
        go.Scatter(
            x=bars, y=[0.0] * len(bars),
            mode='lines', line=dict(color=TV_SUBTEXT, width=1.5, dash='dash'),
            name='Cycle Low (0 ATR Baseline)',
        ),
        row=1, col=1,
    )

    # 5. Downside Adverse Excursion (MAE) Median
    fig.add_trace(
        go.Scatter(
            x=bars, y=-sim_df['median_mae_atr'],
            mode='lines', line=dict(color=TV_ORANGE, width=2),
            name='Median Downside (-ATR below Low)',
        ),
        row=1, col=1,
    )

    # 6. Downside 90th percentile MAE
    fig.add_trace(
        go.Scatter(
            x=bars, y=-sim_df['p90_mae_atr'],
            mode='lines', line=dict(color=TV_RED, width=2, dash='dot'),
            fill='tonexty', fillcolor='rgba(239, 83, 80, 0.12)',
            name='90th Pct Downside (-ATR below Low)',
        ),
        row=1, col=1,
    )

    # 7. Selected Stop Loss baseline
    fig.add_trace(
        go.Scatter(
            x=bars, y=[-display_stop_mult] * len(bars),
            mode='lines', line=dict(color=TV_RED, width=2, dash='dashdot'),
            name=f'Stop Loss (-{display_stop_mult:.1f} ATR)',
        ),
        row=1, col=1,
    )

    # 8. Overlay Active Cycle Live Trajectory if available
    if latest_active_cycle is not None and not _active_path.empty:
        _act_bars = _active_path['holding_bar'].values
        _act_mfe = _active_path['cum_mfe_atr'].values
        _act_mae = -_active_path['cum_mae_atr'].values

        fig.add_trace(
            go.Scatter(
                x=_act_bars, y=_act_mfe,
                mode='lines+markers', line=dict(color=TV_BLUE, width=3.5),
                marker=dict(size=6, symbol='diamond'),
                name=f'Active {tf_short} #{latest_active_cycle["cycle_num"]} Upside',
            ),
            row=1, col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=_act_bars, y=_act_mae,
                mode='lines+markers', line=dict(color='#00bcd4', width=2.5),
                marker=dict(size=5),
                name=f'Active {tf_short} #{latest_active_cycle["cycle_num"]} Dip',
            ),
            row=1, col=1,
        )

    # Subplot 2: Survival Rates
    fig.add_trace(
        go.Scatter(
            x=bars, y=sim_df['stop_intact_rate_pct'],
            mode='lines+markers', line=dict(color=TV_GREEN, width=2.5),
            name=f'{display_stop_mult:.1f}x ATR Stop Intact Rate (%)',
            marker=dict(size=4),
        ),
        row=2, col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=bars, y=sim_df['low_intact_rate_pct'],
            mode='lines', line=dict(color=TV_BLUE, width=2, dash='dot'),
            name='Low Unbroken Rate (%)',
        ),
        row=2, col=1,
    )

    # Optimal holding window detection
    optimal_idx = int(sim_df['median_mfe_atr'].idxmax())
    optimal_bar = sim_df.loc[optimal_idx, 'holding_bar']
    optimal_mfe = sim_df.loc[optimal_idx, 'median_mfe_atr']

    fig.add_vline(
        x=optimal_bar, line_width=1.5, line_dash="dash", line_color=TV_GREEN,
        annotation_text=f"Peak Gain: {tf_label} {optimal_bar} (+{optimal_mfe:.1f} ATR)",
        annotation_position="top right",
        row=1, col=1,
    )

    fig.update_layout(
        height=700,
        margin=dict(l=40, r=40, t=50, b=30),
        plot_bgcolor=TV_BG,
        paper_bgcolor=TV_APP_BG,
        font=dict(color=TV_TEXT, family='Inter, -apple-system, sans-serif'),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hovermode="x unified",
    )
    fig.update_xaxes(showgrid=True, gridcolor=TV_GRID, zeroline=False, title=f"Holding Duration ({tf_label}s Held)")
    fig.update_yaxes(showgrid=True, gridcolor=TV_GRID, zeroline=False, row=1, col=1, title="Excursion (ATR Multiples)")
    fig.update_yaxes(showgrid=True, gridcolor=TV_GRID, zeroline=False, row=2, col=1, title="Survival %", range=[0, 105])

    st.plotly_chart(fig, use_container_width=True)

    # --- Day-by-Day Simulation Matrix Table ---
    st.markdown(f"#### Day-by-Day / Week-by-Week Holding Simulation Matrix")
    matrix_rows = []
    for _, r in sim_df.iterrows():
        b_idx = int(r['holding_bar'])
        matrix_rows.append({
            f'{tf_label} #': b_idx,
            'Cycles Active': int(r['n_cycles']),
            'Median Upside (ATR)': f"+{r['median_mfe_atr']:.2f}x",
            'Median Upside (%)': f"+{r['median_mfe_pct']:.1f}%",
            '90th Pct Upside (ATR)': f"+{r['p90_mfe_atr']:.2f}x",
            'Median Drawdown (ATR)': f"-{r['median_mae_atr']:.2f}x",
            'Median Drawdown (%)': f"-{r['median_mae_pct']:.1f}%",
            '90th Pct Dip (ATR)': f"-{r['p90_mae_atr']:.2f}x",
            'Low Intact %': f"{r['low_intact_rate_pct']:.0f}%",
            f'{display_stop_mult:.1f}x Stop Intact %': f"{r['stop_intact_rate_pct']:.0f}%",
            'Expected R:R': f"{r['median_rr']:.2f}:1",
        })

    st.dataframe(pd.DataFrame(matrix_rows), width='stretch', height=300)

else:
    st.warning("No historical cycles match the selected simulation filters.")

st.write("")

# --- Individual Cycle Inspector ---
st.subheader("Individual Cycle Path Inspector")
with st.expander("🔍 Inspect Individual Cycle Trajectory", expanded=False):
    valid_cycles_list = [c for c in active_cycles if c.get('low_date') is not None]
    if valid_cycles_list:
        cycle_options = [
            f"{tf_short} #{c['cycle_num']} ({c['low_date'].strftime('%Y-%m-%d')}) — {c.get('regime','')} {'[ONGOING]' if c.get('ongoing') else ''}"
            for c in valid_cycles_list
        ]
        selected_cycle_idx = st.selectbox("Select Cycle to Inspect", range(len(valid_cycles_list)), format_func=lambda i: cycle_options[i])
        selected_cyc = valid_cycles_list[selected_cycle_idx]
        sel_conf = confluence_scores.get(selected_cyc['cycle_num'])
        sel_stop_mult = sel_conf.get('atr_mult', display_stop_mult) if sel_conf else display_stop_mult

        single_path = simulate_cycle_holding_path(
            selected_cyc, df, all_cycles=active_cycles,
            stop_atr_mult=sel_stop_mult, is_weekly=is_weekly, max_holding_bars=max_bars
        )

        if not single_path.empty:
            c_col1, c_col2, c_col3, c_col4 = st.columns(4)
            with c_col1:
                st.metric("Cycle Low Anchor", f"${selected_cyc['low_price']:,.2f}")
            with c_col2:
                st.metric("Max Upside (MFE)", f"+{single_path['cum_mfe_atr'].max():.2f} ATR", f"+{single_path['cum_mfe_pct'].max():.1f}%")
            with c_col3:
                st.metric("Max Dip below Low (MAE)", f"-{single_path['cum_mae_atr'].max():.2f} ATR", f"-{single_path['cum_mae_pct'].max():.1f}%")
            with c_col4:
                st.metric(f"{sel_stop_mult:.1f}x ATR Stop Hit?", "No (Intact)" if single_path['stop_intact'].all() else "Yes (Stopped Out)")

            # Single cycle table
            single_display = single_path[['holding_bar', 'date', 'high', 'low', 'close', 'cum_mfe_atr', 'cum_mfe_pct', 'cum_mae_atr', 'cum_mae_pct', 'low_intact', 'stop_intact']].copy()
            single_display['date'] = single_display['date'].dt.strftime('%Y-%m-%d')
            single_display.columns = [f'{tf_label} #', 'Date', 'High', 'Low', 'Close', 'Max Upside (ATR)', 'Max Upside (%)', 'Max Dip (ATR)', 'Max Dip (%)', 'Low Intact', f'{sel_stop_mult:.1f}x Stop Intact']
            st.dataframe(single_display, width='stretch', height=250)

st.write("")

# === Risk Geometry — Historical Aggregations ===
st.subheader(f"Historical {tf_short} Risk Geometry Statistics")
with st.expander(f"Historical Aggregated Statistics ({tf_short})", expanded=True):
    st.markdown("**Table A — By Technical Confluence Factor**")
    _factor_df = summarize_by_factor(geo_list, confluence_scores)
    st.dataframe(_factor_df, width='stretch')

    st.markdown("**Table B — By Confluence Score Tier**")
    _tier_df = summarize_by_score_tier(geo_list, confluence_scores)
    st.dataframe(_tier_df, width='stretch')

    st.markdown("**Table C — By Market Regime**")
    _regime_df = summarize_by_regime(geo_list, active_cycles)
    st.dataframe(_regime_df, width='stretch')

# === Live Risk Projection Card ===
st.subheader(f"Live {tf_short} Risk Projection")
if latest_active_cycle is not None:
    _proj = project_downside(latest_active_cycle, geo_list, confluence_scores, is_weekly=is_weekly)
    _conf_cur = confluence_scores.get(latest_active_cycle['cycle_num'])
    if _proj is not None and _conf_cur is not None:
        _pg = _GRADE_COLORS.get(_conf_cur['grade'], TV_GREEN)
        _regime_label = latest_active_cycle.get('regime', '?')
        _fail_price = latest_active_cycle['low_price'] * (1 - _proj['median_fail_depth_pct'] / 100.0)
        _conf_stop_p = _proj['confluence_stop_price']
        _conf_stop_m = _proj['confluence_stop_mult']

        st.markdown(
            f"""
            <div style="background-color:{TV_BG}; border:1px solid {_pg};
                        border-left:6px solid {_pg}; padding:18px;
                        border-radius:8px; margin-bottom:14px; font-family:monospace;">
                <h4 style="color:{_pg}; margin:0 0 10px 0;">
                    Current {tf_short} Risk Projection ({_regime_label} / {_conf_cur['grade']}
                    — {_proj['n_similar']} similar historical cycles)
                </h4>
                <p style="color:{TV_TEXT}; margin:4px 0;">
                    <b>Confluence Stop ({_conf_stop_m:.1f}x ATR):</b> &nbsp; ${_conf_stop_p:,.2f}
                </p>
                <p style="color:{TV_TEXT}; margin:4px 0;">
                    <b>Median Historical MAE:</b> &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
                    {_proj['median_mae_atr']:.2f}x ATR ({_proj['median_mae_pct']:.1f}%) &nbsp; → &nbsp; Soft Stop: ${_proj['soft_stop_price']:,.2f}
                </p>
                <p style="color:{TV_TEXT}; margin:4px 0;">
                    <b>90th Percentile MAE:</b> &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
                    {_proj['p90_mae_atr']:.2f}x ATR ({_proj['p90_mae_pct']:.1f}%) &nbsp; → &nbsp; Hard Stop: ${_proj['hard_stop_price']:,.2f}
                </p>
                <p style="color:{TV_TEXT}; margin:4px 0;">
                    <b>Median Failure Depth:</b> &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
                    {_proj['median_fail_depth_pct']:.0f}% below low &nbsp; → &nbsp; If cycle fails: ~${_fail_price:,.2f}
                </p>
                <p style="color:{TV_TEXT}; margin:4px 0;">
                    <b>Historical Invalidation Rate:</b> &nbsp;
                    {_proj['n_failed']} of {_proj['n_similar']} ({_proj['n_failed']/_proj['n_similar']*100:.0f}%)
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        _n_label = 0
        if _conf_cur is not None:
            _r = latest_active_cycle.get('regime', '?')
            _g = _conf_cur['grade']
            _n_label = sum(
                1 for g in geo_list
                if g['regime'] == _r
                and g['cycle_num'] in confluence_scores
                and confluence_scores[g['cycle_num']]['grade'] == _g
                and g['cycle_num'] != latest_active_cycle['cycle_num']
                and not g['ongoing']
            )
        st.info(f"Insufficient historical data (n={_n_label}) — need at least 3 similar cycles to project.")
else:
    st.info(f"No active {tf_short} detected.")
