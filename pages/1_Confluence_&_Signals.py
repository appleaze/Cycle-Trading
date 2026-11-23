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
from live_backtest_bridge import run_cycle_backtest_and_live_signal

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

# --- Tabs: Live Trade & Backtest Signals + Daily (DCL) + Weekly (WCL) ---
tab_live, tab_dcl, tab_wcl = st.tabs([
    "⚡ Live Trade & Backtest Signals",
    "📅 Daily Cycle Lows (DCL)",
    "📆 Weekly Cycle Lows (WCL)",
])

with tab_live:
    st.subheader(f"{asset_name} — Live Trade Status, Confluence & Interactive SL/TP Backtest")

    # Controls Strip
    ctrl1, ctrl2, ctrl3, ctrl4, ctrl5, ctrl6 = st.columns([2.2, 1.8, 1.2, 1.3, 1.1, 1.0])
    with ctrl1:
        profile_choice = st.selectbox(
            "Strategy Profile",
            [
                "#3 Baseline (Swing TP + MA Trail)",
                "#2 Hold Short (DCH → DCL)",
                "#1 Hold BOTH (DCL ↔ DCH)",
            ],
            index=0,
            key="lt_profile",
        )
    with ctrl2:
        engine_mode = st.selectbox(
            "Signal Mode",
            [
                "Real-Time Causal (Zero Look-Ahead)",
                "Hindsight Cycle Backtest",
            ],
            index=0,
            key="lt_mode",
        )
    with ctrl3:
        sim_leverage = st.slider("Leverage", 1.0, 5.0, 1.0 if "Causal" in engine_mode else 5.0, 0.5, key="lt_lev")
    with ctrl4:
        grade_choice = st.selectbox("Grade Filter", ["moderate_plus", "strong_only", "all"], index=0, key="lt_grade")
    with ctrl5:
        agg_short = st.checkbox("Aggressive Shorts", value=True, key="lt_agg_short")
    with ctrl6:
        st.write("")
        if st.button("🔄 Refresh", key="lt_refresh", use_container_width=True):
            st.cache_data.clear()
            st.rerun()

    hold_map = {
        "#3 Baseline (Swing TP + MA Trail)": "none",
        "#2 Hold Short (DCH → DCL)": "shorts_only",
        "#1 Hold BOTH (DCL ↔ DCH)": "both",
    }
    selected_hold = hold_map[profile_choice]
    is_causal = "Causal" in engine_mode

    anchor_str = str(pd.to_datetime(params.get("reference_date", "2022-11-22")).date())
    bt_res = run_cycle_backtest_and_live_signal(
        raw_df=df,
        ticker=params.get("ticker", "BTC-USD"),
        anchor_date=anchor_str,
        dcl_min=int(params.get("dcl_min", 56)),
        dcl_max=int(params.get("dcl_max", 66)),
        wcl_min_weeks=int(params.get("wcl_min", 28)),
        wcl_max_weeks=int(params.get("wcl_max", 32)),
        hold_mode=selected_hold,
        grade_filter=grade_choice,
        aggressive_short=agg_short,
        leverage=float(sim_leverage),
        starting_balance=10000.0,
        causal_mode=is_causal,
        sync_live_binance=True,
    )

    ls = bt_res["live_status"]
    bt_m = bt_res["metrics"]
    bt_df = bt_res["df"]
    trades_df = bt_res["trades_df"]
    eq_df = bt_res["equity_df"]
    active_tr = ls["active_trade"]
    forming = ls["forming_bar"]

    # --- 1. CURRENT LIVE TRADE & SIGNAL BANNER ---
    if active_tr is not None:
        side = active_tr["side"]
        ep = active_tr["entry_price"]
        sl_p = active_tr["stop_loss"]
        tp_p = active_tr["take_profit"]
        lpx = ls["live_price"]
        unrl = ((lpx - ep) / ep * 100.0) if side == "LONG" else ((ep - lpx) / ep * 100.0)
        unrl_lev = unrl * sim_leverage
        banner_col = palette["TV_GREEN"] if side == "LONG" else palette["TV_RED"]
        status_badge = f"ACTIVE {side} ({active_tr['cycle_type']} {active_tr['cycle_grade']})"
        live_detail_html = (
            f"<div><b>Entry:</b> {active_tr['entry_date']} @ ${ep:,.2f}</div>"
            f"<div><b>Live Price:</b> ${lpx:,.2f}</div>"
            f"<div><b>Unrealized PnL:</b> <span style='color:{palette['TV_GREEN'] if unrl>=0 else palette['TV_RED']}; font-weight:bold;'>{unrl:+.2f}% (1x) / {unrl_lev:+.2f}% ({sim_leverage:.1f}x)</span></div>"
            f"<div><b>Hard Stop-Loss:</b> ${sl_p:,.2f}</div>"
            f"<div><b>Swing Take-Profit:</b> ${tp_p:,.2f}</div>"
            f"<div><b>Trailing MA:</b> 10-SMA ${ls['sma_10']:,.2f} / 20-SMA ${ls['sma_20']:,.2f}</div>"
        )
    else:
        banner_col = "#ff9800"
        status_badge = "FLAT — WATCHING ACTIVE CYCLE WINDOWS"
        forming_txt = (
            f"${forming['close']:,.2f} (H: ${forming['high']:,.2f} / L: ${forming['low']:,.2f})"
            if forming else f"${ls['live_price']:,.2f}"
        )
        live_detail_html = (
            f"<div><b>Live Price:</b> {forming_txt}</div>"
            f"<div><b>Last Closed Bar:</b> {ls['last_closed_date']} (${ls['last_close']:,.2f})</div>"
            f"<div><b>Macro Regime:</b> {ls['regime']}</div>"
            f"<div><b>DSS Bressert:</b> {ls['dss']:.1f} (Trig {ls['dss_trigger']:.1f})</div>"
            f"<div><b>10-SMA / 20-SMA:</b> ${ls['sma_10']:,.2f} / ${ls['sma_20']:,.2f}</div>"
            f"<div><b>Daily ATR(14):</b> ${ls['atr_14']:,.2f}</div>"
        )

    st.markdown(
        f"""
        <div style="background-color:{TV_BG}; border:1px solid {banner_col};
                    border-left:6px solid {banner_col}; padding:16px;
                    border-radius:8px; margin-bottom:14px;">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap;">
                <h3 style="color:{banner_col}; margin:0;">Live Trade & Signal Status — {profile_choice}</h3>
                <span style="background-color:{banner_col}22; color:{banner_col}; font-weight:bold; padding:4px 12px; border-radius:4px; font-size:13px;">
                    {status_badge}
                </span>
            </div>
            <hr style="border-color:{TV_BORDER}; margin:10px 0;"/>
            <div style="display:grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap:10px; color:{TV_TEXT}; font-size:14px;">
                {live_detail_html}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Active Cycle Window Countdowns + Live Confluence Checklist
    wc1, wc2, wc3 = st.columns(3)
    with wc1:
        dw = ls["dcl_window"]
        st.info(
            f"**DCL (Long) Window**: `{dw['window']}`\n\n"
            + (f"🟢 **ACTIVE NOW ({dw['days_left']}d left)**" if dw["active"] else f"⏳ Opens in **{dw['days_until']} days**")
        )
        for fk, fv in ls["live_factors_long"].items():
            c_hex = palette["TV_GREEN"] if fv else palette["TV_RED"]
            st.markdown(f"<span style='color:{c_hex}; font-size:13px;'><b>{'✓' if fv else '✗'} {fk}</b></span>", unsafe_allow_html=True)

    with wc2:
        hw = ls["dch_window"]
        st.warning(
            f"**DCH (Short) Window**: `{hw['window']}`\n\n"
            + (f"🔴 **ACTIVE NOW ({hw['days_left']}d left)**" if hw["active"] else f"⏳ Opens in **{hw['days_until']} days**")
        )
        for fk, fv in ls["live_factors_short"].items():
            c_hex = palette["TV_GREEN"] if fv else palette["TV_RED"]
            st.markdown(f"<span style='color:{c_hex}; font-size:13px;'><b>{'✓' if fv else '✗'} {fk}</b></span>", unsafe_allow_html=True)

    with wc3:
        ww = ls["wcl_window"]
        st.success(
            f"**WCL (Macro) Window**: `{ww['window']}`\n\n"
            + (f"⭐ **ACTIVE MACRO WINDOW ({ww['days_left']}d left)**" if ww["active"] else f"⏳ Opens in **{ww['days_until']} days**")
        )
        st.caption(
            "Causal mode enforces zero look-ahead bias (bar-by-bar real-time rules). "
            "Switch to Hindsight mode to compare offline research swings."
        )

    # --- 2. BACKTEST KPI METRICS ROW ---
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Net Return", f"{bt_m['total_return_pct']:+,.1f}%", f"B&H: {bt_m['btc_bnh_return_pct']:+.1f}%")
    k2.metric("Win Rate", f"{bt_m['win_rate_pct']:.1f}%", f"L:{bt_m['long_win_rate']:.0f}% / S:{bt_m['short_win_rate']:.0f}%")
    k3.metric("Max Drawdown", f"-{bt_m['max_drawdown_pct']:.1f}%")
    k4.metric("Profit Factor", f"{bt_m['profit_factor']:.2f}")
    k5.metric("Total Trades", f"{bt_m['total_trades']}")
    k6.metric("Avg Hold", f"{bt_m['avg_hold_days']:.1f}d")

    # --- 3. INTERACTIVE 3-PANEL PLOTLY CHART (PRICE + SL/TP + EQUITY + DD) ---
    is_dark = st.session_state.get("chart_theme", "Light") == "Dark"
    plotly_tpl = "plotly_dark" if is_dark else "plotly_white"
    fig = make_subplots(
        rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.05,
        row_heights=[0.58, 0.25, 0.17],
        subplot_titles=(
            f"{asset_name} — Candlesticks, Cycle Points (DCL/DCH/WCL/WCH) & SL/TP Executions",
            "Account Equity ($10,000 Base) vs Buy & Hold",
            "Underwater Drawdown (%)",
        ),
    )

    # Candlesticks
    plot_df = bt_df.copy()
    if forming:
        f_dt = pd.Timestamp(forming["date"])
        if f_dt not in plot_df.index:
            plot_df.loc[f_dt, ["Open", "High", "Low", "Close"]] = [
                forming["open"], forming["high"], forming["low"], forming["close"]
            ]

    fig.add_trace(
        go.Candlestick(
            x=plot_df.index, open=plot_df["Open"], high=plot_df["High"],
            low=plot_df["Low"], close=plot_df["Close"],
            name="1D Candles", increasing_line_color="#00e676", decreasing_line_color="#ff5252",
        ),
        row=1, col=1,
    )
    fig.add_trace(go.Scatter(x=bt_df.index, y=bt_df["SMA_10"], name="10-SMA", line=dict(color="#40c4ff", width=1.1)), row=1, col=1)
    fig.add_trace(go.Scatter(x=bt_df.index, y=bt_df["SMA_20"], name="20-SMA", line=dict(color="#ffd740", width=1.1, dash="dot")), row=1, col=1)

    # DCL / DCH / WCL / WCH markers
    if bt_res["dcls"]:
        fig.add_trace(go.Scatter(
            x=[d["date"] for d in bt_res["dcls"]], y=[d["price"] for d in bt_res["dcls"]],
            mode="markers", name="DCL", marker=dict(symbol="triangle-up", color="#00e676", size=9),
        ), row=1, col=1)
    if bt_res["dchs"]:
        fig.add_trace(go.Scatter(
            x=[d["date"] for d in bt_res["dchs"]], y=[d["price"] for d in bt_res["dchs"]],
            mode="markers", name="DCH", marker=dict(symbol="triangle-down", color="#ff5252", size=9),
        ), row=1, col=1)
    if bt_res["wcls"]:
        fig.add_trace(go.Scatter(
            x=[w["date"] for w in bt_res["wcls"]], y=[w["price"] for w in bt_res["wcls"]],
            mode="markers", name="WCL ★", marker=dict(symbol="star", color="#ffd700", size=14),
        ), row=1, col=1)
    if bt_res["wchs"]:
        fig.add_trace(go.Scatter(
            x=[w["date"] for w in bt_res["wchs"]], y=[w["price"] for w in bt_res["wchs"]],
            mode="markers", name="WCH ★", marker=dict(symbol="star", color="#ff9100", size=14),
        ), row=1, col=1)

    # Plot trades with SL & TP zones
    if not trades_df.empty:
        long_en = trades_df[trades_df["side"] == "LONG"]
        short_en = trades_df[trades_df["side"] == "SHORT"]
        if not long_en.empty:
            fig.add_trace(go.Scatter(
                x=pd.to_datetime(long_en["entry_date"]), y=long_en["entry_price"],
                mode="markers", name="Long Entry",
                marker=dict(symbol="triangle-up", color="#00e5ff", size=12, line=dict(color="white", width=1)),
                text=[f"#{r.trade_num} LONG ({r.cycle_grade})<br>SL: ${r.stop_loss:,.0f} | TP: ${r.take_profit:,.0f}" for r in long_en.itertuples()],
                hoverinfo="text+x+y",
            ), row=1, col=1)
        if not short_en.empty:
            fig.add_trace(go.Scatter(
                x=pd.to_datetime(short_en["entry_date"]), y=short_en["entry_price"],
                mode="markers", name="Short Entry",
                marker=dict(symbol="triangle-down", color="#ff4081", size=12, line=dict(color="white", width=1)),
                text=[f"#{r.trade_num} SHORT ({r.cycle_grade})<br>SL: ${r.stop_loss:,.0f} | TP: ${r.take_profit:,.0f}" for r in short_en.itertuples()],
                hoverinfo="text+x+y",
            ), row=1, col=1)

        # Exit markers grouped by outcome
        win_ex = trades_df[trades_df["realized_pnl_usd"] > 0]
        loss_ex = trades_df[trades_df["realized_pnl_usd"] <= 0]
        if not win_ex.empty:
            fig.add_trace(go.Scatter(
                x=pd.to_datetime(win_ex["exit_date"]), y=win_ex["exit_price"],
                mode="markers", name="Win Exit",
                marker=dict(symbol="circle", color="#00e676", size=10, line=dict(color="white", width=1)),
                text=[f"#{r.trade_num} {r.exit_reason}<br>PnL: +${r.realized_pnl_usd:,.0f} ({r.return_pct:+.1f}%)" for r in win_ex.itertuples()],
                hoverinfo="text+x+y",
            ), row=1, col=1)
        if not loss_ex.empty:
            fig.add_trace(go.Scatter(
                x=pd.to_datetime(loss_ex["exit_date"]), y=loss_ex["exit_price"],
                mode="markers", name="Loss / SL Exit",
                marker=dict(symbol="x", color="#ff1744", size=11, line=dict(color="white", width=1)),
                text=[f"#{r.trade_num} {r.exit_reason}<br>PnL: -${abs(r.realized_pnl_usd):,.0f} ({r.return_pct:+.1f}%)" for r in loss_ex.itertuples()],
                hoverinfo="text+x+y",
            ), row=1, col=1)

        # SL & TP horizontal boxes for each trade
        for r in trades_df.itertuples():
            x0 = pd.to_datetime(r.entry_date)
            x1 = max(pd.to_datetime(r.exit_date), x0 + pd.Timedelta(days=5))
            fig.add_shape(type="rect", x0=x0, x1=x1, y0=min(r.entry_price, r.stop_loss), y1=max(r.entry_price, r.stop_loss),
                          fillcolor="rgba(255,23,68,0.12)", line=dict(color="rgba(255,23,68,0.55)", width=1, dash="dot"), row=1, col=1)
            tp_y = r.take_profit if selected_hold == "none" else r.exit_price
            if r.realized_pnl_usd > 0 or selected_hold == "none":
                fig.add_shape(type="rect", x0=x0, x1=x1, y0=min(r.entry_price, tp_y), y1=max(r.entry_price, tp_y),
                              fillcolor="rgba(0,230,118,0.10)", line=dict(color="rgba(0,230,118,0.55)", width=1, dash="dot"), row=1, col=1)

    # Highlight current active live trade SL & TP lines across right edge
    if active_tr is not None:
        ax0 = pd.to_datetime(active_tr["entry_date"])
        ax1 = plot_df.index[-1] + pd.Timedelta(days=10)
        fig.add_shape(type="line", x0=ax0, x1=ax1, y0=active_tr["stop_loss"], y1=active_tr["stop_loss"],
                      line=dict(color="#ff1744", width=2, dash="dash"), row=1, col=1)
        fig.add_shape(type="line", x0=ax0, x1=ax1, y0=active_tr["take_profit"], y1=active_tr["take_profit"],
                      line=dict(color="#00e676", width=2, dash="dash"), row=1, col=1)

    # Panel 2: Equity Curve vs Buy & Hold
    bnh_curve = 10000.0 * (bt_df["Close"] / bt_df["Close"].iloc[0])
    fig.add_trace(go.Scatter(x=eq_df["timestamp"], y=eq_df["equity"], name="Strategy Equity", line=dict(color="#00e676", width=2.2)), row=2, col=1)
    fig.add_trace(go.Scatter(x=bt_df.index, y=bnh_curve, name="Buy & Hold", line=dict(color="#ff9800", width=1.5, dash="dash")), row=2, col=1)
    if bt_m["total_return_pct"] > 5000:
        fig.update_yaxes(type="log", row=2, col=1)

    # Panel 3: Underwater Drawdown
    fig.add_trace(go.Scatter(
        x=eq_df["timestamp"], y=-eq_df["drawdown_pct"], name="Drawdown %",
        fill="tozeroy", line=dict(color="#ff3366", width=1.2), fillcolor="rgba(255,51,102,0.35)",
    ), row=3, col=1)

    fig.update_layout(
        template=plotly_tpl, height=920, xaxis_rangeslider_visible=False,
        margin=dict(l=40, r=20, t=40, b=30),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )
    st.plotly_chart(fig, use_container_width=True)

    # --- 4. TRADE-BY-TRADE JOURNAL TABLE ---
    st.markdown("#### Complete Trade-by-Trade Journal (Entry, Stop Loss, Take Profit & Exit Trigger)")
    if not trades_df.empty:
        st.dataframe(trades_df, use_container_width=True)
        csv_bytes = trades_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download Trade Journal CSV",
            data=csv_bytes,
            file_name=f"{asset_name.lower()}_cycle_trades_{selected_hold}.csv",
            mime="text/csv",
        )
    else:
        st.info("No completed trades for the selected filter/date range.")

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
