import streamlit as st
import pandas as pd
import numpy as np
from cycle_engine import render_settings_panel, get_calculated_data, apply_global_theme
from confluence import (
    FACTOR_LABELS,
    DEFAULT_ATR_MULTIPLIER_MAP,
    calculate_confluence_scores,
    find_latest_active_cycle,
)

st.set_page_config(page_title="Cycle Trading Confluence & Signals", layout="wide")

# Apply full UI dark/light theme
palette = apply_global_theme()
TV_BG        = palette['TV_PANEL']
TV_TEXT      = palette['TV_TEXT']
TV_SUBTEXT   = palette['TV_SUBTEXT']
TV_BORDER    = palette['TV_BORDER']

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

# Unpack parameters for rendering
use_atr_stop = params["use_atr_stop"]
asset_choice = params["asset_choice"]
base_stop_mult = params.get("atr_stop_mult", 5.0)

asset_name = asset_choice.split(" (")[0]
title_col, toggle_col = st.columns([5, 1])
with title_col:
    st.title(f"{asset_name} Confluence & Signals")
with toggle_col:
    st.write("")
    dark_mode_active = st.toggle("🌙 Dark", value=(st.session_state.get("chart_theme", "Light") == "Dark"), key="dark_toggle_p1")
    new_theme = "Dark" if dark_mode_active else "Light"
    if new_theme != st.session_state.get("chart_theme", "Light"):
        st.session_state["chart_theme"] = new_theme
        st.rerun()

# --- ATR Stop Multiplier Adjustments (1.0x to 10.0x) ---
with st.expander("🛠️ Customize ATR Stop Multipliers (1.0x – 10.0x ATR)", expanded=False):
    col_adj1, col_adj2 = st.columns([2, 3])
    with col_adj1:
        mult_mode = st.radio(
            "Stop Multiplier Mode",
            ["Confluence-Calibrated (Strong/Moderate/Weak)", "Unified Multiplier (Single Slider 1-10x)"],
            index=0,
            key="p1_mult_mode"
        )
    with col_adj2:
        if mult_mode == "Unified Multiplier (Single Slider 1-10x)":
            unified_mult = st.slider("ATR Multiplier for All Signals", min_value=1.0, max_value=10.0, value=float(base_stop_mult), step=0.5, key="p1_unified_mult")
            active_mult_map = {'Strong': unified_mult, 'Moderate': unified_mult, 'Weak': unified_mult}
        else:
            col_s, col_m, col_w = st.columns(3)
            with col_s:
                m_strong = st.slider("Strong Grade (1-10x)", 1.0, 10.0, 5.0, 0.5, key="p1_m_strong")
            with col_m:
                m_mod = st.slider("Moderate Grade (1-10x)", 1.0, 10.0, 7.5, 0.5, key="p1_m_mod")
            with col_w:
                m_weak = st.slider("Weak Grade (1-10x)", 1.0, 10.0, 10.0, 0.5, key="p1_m_weak")
            active_mult_map = {'Strong': m_strong, 'Moderate': m_mod, 'Weak': m_weak}

# Calculate confluence scores with adjusted ATR stops
dcl_confluence = calculate_confluence_scores(
    daily_cycles, df, use_atr_stop=use_atr_stop, atr_multiplier_map=active_mult_map, is_weekly=False
)
wcl_confluence = calculate_confluence_scores(
    weekly_cycles, df, use_atr_stop=use_atr_stop, atr_multiplier_map=active_mult_map, is_weekly=True
)

latest_active_dcl = find_latest_active_cycle(daily_cycles)
latest_active_wcl = find_latest_active_cycle(weekly_cycles)

# Styles
_GRADE_COLORS = {'Strong': palette['TV_GREEN'], 'Moderate': '#ff9800', 'Weak': palette['TV_RED']}

_SHORT_LABELS = {
    'dss_oversold_cross': 'DSS Bottom Cross',
    'close_above_10sma':  '10 SMA Close',
    'in_window':          'In Window',
    'not_invalidated':    'Not Inval',
}

# --- Tabs for Daily (DCL) vs Weekly (WCL) ---
tab_dcl, tab_wcl = st.tabs(["📅 Daily Cycle Lows (DCL)", "📆 Weekly Cycle Lows (WCL)"])

with tab_dcl:
    st.subheader("Daily Cycle Low (DCL) Confluence & ATR Risk Setup")
    if latest_active_dcl is not None:
        _conf = dcl_confluence.get(latest_active_dcl['cycle_num'])
        if _conf:
            _grade_color = _GRADE_COLORS[_conf['grade']]
            _tradeable_label = "TRADEABLE SIGNAL" if _conf['tradeable'] else "WATCH / NOT TRADEABLE"
            _low_p = latest_active_dcl['low_price']
            _atr_v = _conf.get('atr_14', 0.0)
            _mult = _conf.get('atr_mult', 5.0)

            st.markdown(
                f"""
                <div style="background-color:{TV_BG}; border:1px solid {_grade_color};
                            border-left:6px solid {_grade_color}; padding:18px;
                            border-radius:8px; margin-bottom:16px;">
                    <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap;">
                        <h3 style="color:{_grade_color}; margin:0;">
                            Current DCL (Cycle #{latest_active_dcl['cycle_num']}) — {_conf['grade']} Grade ({_conf['score']}/{_conf['max_score']})
                        </h3>
                        <span style="background-color:{_grade_color}22; color:{_grade_color}; font-weight:bold; padding:4px 12px; border-radius:4px; font-size:13px;">
                            {_tradeable_label}
                        </span>
                    </div>
                    <hr style="border-color:{TV_BORDER}; margin:12px 0;"/>
                    <div style="display:grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap:12px; color:{TV_TEXT};">
                        <div><b>Cycle Low Anchor:</b> ${_low_p:,.2f}</div>
                        <div><b>Daily ATR(14):</b> ${_atr_v:,.2f}</div>
                        <div><b>Stop Buffer:</b> {_mult:.1f}x ATR below Low</div>
                        <div><b>Downside Stop:</b> ${_conf['downside_stop']:,.2f} (-{_conf['potential_loss_pct']:.1f}%)</div>
                        <div><b>Upside Target:</b> ${_conf['upside_target']:,.2f} (+{_conf['potential_gain_pct']:.1f}%)</div>
                        <div><b>Risk:Reward:</b> {_conf['risk_reward']:.2f}:1</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            _factor_cols = st.columns(4)
            for _i, (_key, _label) in enumerate(FACTOR_LABELS.items()):
                _met = _conf['factors'][_key]
                _color = palette['TV_GREEN'] if _met else palette['TV_RED']
                _icon = '✓' if _met else '✗'
                with _factor_cols[_i % 4]:
                    st.markdown(
                        f'<span style="color:{_color}; font-size:13px;"><b>{_icon} {_label}</b></span>',
                        unsafe_allow_html=True,
                    )
    else:
        st.info("No active DCL detected.")

    st.write("")
    st.markdown("#### Historical DCL Confluence & Low-Anchored Risk Table")
    _conf_rows = []
    for _c in sorted(
        [c for c in daily_cycles if c['low_date'] is not None],
        key=lambda x: x['low_date'],
    ):
        _conf = dcl_confluence.get(_c['cycle_num'])
        if _conf is None:
            continue
        _row = {
            'Cycle #': f"DCL {_c['cycle_num']}",
            'Low Date': _c['low_date'].strftime('%Y-%m-%d'),
            'Low Price': f"${_c['low_price']:,.2f}",
            'Regime': _c.get('regime', ''),
            'Score': f"{_conf['score']}/{_conf['max_score']}",
            'Grade': _conf['grade'],
            'Tradeable': "Yes" if _conf['tradeable'] else "No",
            'Daily ATR(14)': f"${_conf['atr_14']:,.2f}",
            'Stop Mult': f"{_conf['atr_mult']:.1f}x",
            'Stop Price': f"${_conf['downside_stop']:,.2f}",
            'Target Price': f"${_conf['upside_target']:,.2f}",
            'R:R': f"{_conf['risk_reward']:.1f}:1",
        }
        for _k, _short in _SHORT_LABELS.items():
            _row[_short] = "✓" if _conf['factors'][_k] else "✗"
        _conf_rows.append(_row)

    if _conf_rows:
        st.dataframe(pd.DataFrame(_conf_rows), width='stretch')
    else:
        st.warning("No historical DCLs to display.")

with tab_wcl:
    st.subheader("Weekly Cycle Low (WCL) Confluence & ATR Risk Setup")
    if latest_active_wcl is not None:
        _wconf = wcl_confluence.get(latest_active_wcl['cycle_num'])
        if _wconf:
            _wgrade_color = _GRADE_COLORS[_wconf['grade']]
            _wtradeable_label = "TRADEABLE SIGNAL" if _wconf['tradeable'] else "WATCH / NOT TRADEABLE"
            _wlow_p = latest_active_wcl['low_price']
            _watr_v = _wconf.get('atr_14', 0.0)
            _wmult = _wconf.get('atr_mult', 5.0)

            st.markdown(
                f"""
                <div style="background-color:{TV_BG}; border:1px solid {_wgrade_color};
                            border-left:6px solid {_wgrade_color}; padding:18px;
                            border-radius:8px; margin-bottom:16px;">
                    <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap;">
                        <h3 style="color:{_wgrade_color}; margin:0;">
                            Current WCL (Cycle #{latest_active_wcl['cycle_num']}) — {_wconf['grade']} Grade ({_wconf['score']}/{_wconf['max_score']})
                        </h3>
                        <span style="background-color:{_wgrade_color}22; color:{_wgrade_color}; font-weight:bold; padding:4px 12px; border-radius:4px; font-size:13px;">
                            {_wtradeable_label}
                        </span>
                    </div>
                    <hr style="border-color:{TV_BORDER}; margin:12px 0;"/>
                    <div style="display:grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap:12px; color:{TV_TEXT};">
                        <div><b>Cycle Low Anchor:</b> ${_wlow_p:,.2f}</div>
                        <div><b>Weekly ATR(14):</b> ${_watr_v:,.2f}</div>
                        <div><b>Stop Buffer:</b> {_wmult:.1f}x ATR below Low</div>
                        <div><b>Downside Stop:</b> ${_wconf['downside_stop']:,.2f} (-{_wconf['potential_loss_pct']:.1f}%)</div>
                        <div><b>Upside Target:</b> ${_wconf['upside_target']:,.2f} (+{_wconf['potential_gain_pct']:.1f}%)</div>
                        <div><b>Risk:Reward:</b> {_wconf['risk_reward']:.2f}:1</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            _wfactor_cols = st.columns(4)
            for _i, (_key, _label) in enumerate(FACTOR_LABELS.items()):
                _met = _wconf['factors'][_key]
                _color = palette['TV_GREEN'] if _met else palette['TV_RED']
                _icon = '✓' if _met else '✗'
                with _wfactor_cols[_i % 4]:
                    st.markdown(
                        f'<span style="color:{_color}; font-size:13px;"><b>{_icon} {_label}</b></span>',
                        unsafe_allow_html=True,
                    )
    else:
        st.info("No active WCL detected.")

    st.write("")
    st.markdown("#### Historical WCL Confluence & Low-Anchored Risk Table")
    _wconf_rows = []
    for _c in sorted(
        [c for c in weekly_cycles if c['low_date'] is not None],
        key=lambda x: x['low_date'],
    ):
        _wc = wcl_confluence.get(_c['cycle_num'])
        if _wc is None:
            continue
        _wrow = {
            'Cycle #': f"WCL {_c['cycle_num']}",
            'Low Date': _c['low_date'].strftime('%Y-%m-%d'),
            'Low Price': f"${_c['low_price']:,.2f}",
            'Regime': _c.get('regime', ''),
            'Score': f"{_wc['score']}/{_wc['max_score']}",
            'Grade': _wc['grade'],
            'Tradeable': 'Yes' if _wc['tradeable'] else 'No',
            'Weekly ATR(14)': f"${_wc['atr_14']:,.2f}",
            'Stop Mult': f"{_wc['atr_mult']:.1f}x",
            'Stop Price': f"${_wc['downside_stop']:,.2f}",
            'Target Price': f"${_wc['upside_target']:,.2f}",
            'R:R': f"{_wc['risk_reward']:.1f}:1",
        }
        for _k, _lbl in _SHORT_LABELS.items():
            _wrow[_lbl] = '✓' if _wc['factors'].get(_k, False) else '✗'
        _wconf_rows.append(_wrow)

    if _wconf_rows:
        st.dataframe(pd.DataFrame(_wconf_rows), width='stretch')
    else:
        st.warning("No historical WCLs to display.")
