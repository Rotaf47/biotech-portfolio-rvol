from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Iterable
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

ET = ZoneInfo("America/New_York")

# ---------------------------------------------------------------------------
# Page Setup & Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Reopen RVOL Confirmation Scanner",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 1.75rem;
            padding-bottom: 2rem;
        }
        div[data-testid="stMetric"] {
            background-color: rgba(148, 163, 184, 0.08);
            border: 1px solid rgba(148, 163, 184, 0.22);
            padding: 0.9rem 1.1rem;
            border-radius: 0.75rem;
        }
        .stButton > button[kind="primary"] {
            border-radius: 0.6rem;
            font-weight: 600;
            height: 2.85rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Strategy Configuration & Core Functions
# ---------------------------------------------------------------------------
@dataclass
class StrategyConfig:
    lookback_days: int = 63              # ~3 months of trading sessions
    friday_min_rvol: float = 1.0         # Friday volume > baseline average
    open_spike_rvol: float = 2.0         # Standard reopen volume alert threshold (2x)
    strict_spike_rvol: float = 2.5       # Stricter threshold for high-beta / spike-prone tickers
    high_beta_tickers: set[str] | None = None
    open_window_minutes: int = 30        # Opening window after 09:30 ET to evaluate surge
    require_catalyst_flag: bool = False


def parse_ticker_input(raw_text: str) -> list[str]:
    """Parses comma-, space-, or newline-separated tickers into an ordered unique list."""
    tokens = raw_text.replace(",", " ").replace("\n", " ").replace(";", " ").split()
    seen: set[str] = set()
    cleaned: list[str] = []
    for tok in tokens:
        sym = tok.strip().upper()
        if sym and sym not in seen:
            seen.add(sym)
            cleaned.append(sym)
    return cleaned


def normalize_portfolio(
    tickers: Iterable[str] | dict[str, bool],
    catalyst_confirmed_map: dict[str, bool] | None = None,
) -> dict[str, bool]:
    catalyst_confirmed_map = catalyst_confirmed_map or {}
    if isinstance(tickers, dict):
        return {str(t).upper().strip(): bool(v) for t, v in tickers.items()}
    return {
        str(t).upper().strip(): bool(catalyst_confirmed_map.get(str(t).upper().strip(), True))
        for t in tickers
    }


def get_most_recent_friday(reference_dt: datetime | None = None) -> datetime.date:
    now_et = (reference_dt or datetime.now(ET)).astimezone(ET)
    offset = (now_et.weekday() - 4) % 7
    if now_et.weekday() == 4 and now_et.hour < 16:
        offset = 7
    return (now_et - timedelta(days=offset)).date()


@st.cache_data(ttl=300, show_spinner=False)
def compute_friday_preclose_rvol(ticker: str, friday_date, lookback_days: int) -> dict:
    daily = yf.download(
        ticker,
        period="6mo",
        interval="1d",
        auto_adjust=False,
        progress=False,
    )
    if daily.empty or len(daily) < 20:
        raise ValueError(f"Insufficient daily data for {ticker}")

    if isinstance(daily.columns, pd.MultiIndex):
        daily.columns = daily.columns.get_level_values(0)

    daily.index = pd.to_datetime(daily.index).tz_localize(
        ET, ambiguous="infer", nonexistent="shift_forward"
    )
    daily_dates = daily.index.date

    eligible = [d for d in daily_dates if d <= friday_date]
    if not eligible:
        raise ValueError(f"No trading session on or before {friday_date} for {ticker}")

    target_date = max(eligible)
    target_pos = list(daily_dates).index(target_date)

    prior_vols = daily["Volume"].iloc[max(0, target_pos - lookback_days) : target_pos]
    avg_vol_3m = float(prior_vols.mean())
    fri_vol = float(daily["Volume"].iloc[target_pos])
    fri_close = float(daily["Close"].iloc[target_pos])
    fri_open = float(daily["Open"].iloc[target_pos])
    fri_rvol = fri_vol / avg_vol_3m if avg_vol_3m > 0 else np.nan

    return {
        "friday_date": target_date,
        "fri_open": fri_open,
        "fri_close": fri_close,
        "fri_vol": fri_vol,
        "avg_vol_3m": avg_vol_3m,
        "fri_rvol": fri_rvol,
    }


@st.cache_data(ttl=120, show_spinner=False)
def fetch_intraday_5m(ticker: str) -> pd.DataFrame:
    intra = yf.download(
        ticker,
        period="1mo",
        interval="5m",
        auto_adjust=False,
        progress=False,
    )
    if intra.empty:
        return intra
    if isinstance(intra.columns, pd.MultiIndex):
        intra.columns = intra.columns.get_level_values(0)
    if intra.index.tz is None:
        intra.index = pd.to_datetime(intra.index).tz_localize("UTC").tz_convert(ET)
    else:
        intra.index = intra.index.tz_convert(ET)
    return intra


def compute_monday_open_rvol_and_confirmation(
    ticker: str,
    monday_date,
    fri_close: float,
    cfg: StrategyConfig,
    catalyst_confirmed: bool = True,
) -> dict:
    intra = fetch_intraday_5m(ticker)
    if intra.empty:
        return {
            "monday_has_data": False,
            "mon_open_rvol": np.nan,
            "mon_open_price": np.nan,
            "mon_last_price": np.nan,
            "gap_pct": np.nan,
            "holds_above_fri_close": False,
            "spike_detected": False,
            "entry_confirmed": False,
            "reason": "No Monday intraday data yet (market closed or pre-open)",
        }

    start_time = datetime.strptime("09:30", "%H:%M").time()
    end_dt = datetime.combine(datetime.today(), start_time) + timedelta(minutes=cfg.open_window_minutes)
    end_time = end_dt.time()

    in_open_window = intra[
        (intra.index.time >= start_time) & (intra.index.time < end_time)
    ].copy()

    if in_open_window.empty:
        return {
            "monday_has_data": False,
            "mon_open_rvol": np.nan,
            "mon_open_price": np.nan,
            "mon_last_price": np.nan,
            "gap_pct": np.nan,
            "holds_above_fri_close": False,
            "spike_detected": False,
            "entry_confirmed": False,
            "reason": "Opening window bars not yet available",
        }

    in_open_window["session_date"] = in_open_window.index.date
    window_vols_by_day = in_open_window.groupby("session_date")["Volume"].sum()

    if monday_date not in window_vols_by_day.index:
        return {
            "monday_has_data": False,
            "mon_open_rvol": np.nan,
            "mon_open_price": np.nan,
            "mon_last_price": np.nan,
            "gap_pct": np.nan,
            "holds_above_fri_close": False,
            "spike_detected": False,
            "entry_confirmed": False,
            "reason": f"No bars found for Monday ({monday_date}) yet",
        }

    prior_window_vols = window_vols_by_day[window_vols_by_day.index < monday_date]
    baseline_window_vol = float(prior_window_vols.mean()) if not prior_window_vols.empty else np.nan
    mon_window_vol = float(window_vols_by_day.loc[monday_date])
    mon_open_rvol = (
        mon_window_vol / baseline_window_vol
        if baseline_window_vol and baseline_window_vol > 0
        else np.nan
    )

    mon_bars = intra[intra.index.date == monday_date]
    mon_open_price = float(mon_bars["Open"].iloc[0])
    mon_last_price = float(mon_bars["Close"].iloc[-1])
    gap_pct = ((mon_open_price - fri_close) / fri_close) * 100.0 if fri_close else np.nan

    high_beta_set = {t.upper().strip() for t in (cfg.high_beta_tickers or set())}
    is_high_beta = ticker.upper().strip() in high_beta_set
    required_rvol = cfg.strict_spike_rvol if is_high_beta else cfg.open_spike_rvol

    spike_detected = bool(pd.notna(mon_open_rvol) and mon_open_rvol >= required_rvol)
    holds_above_fri_close = (mon_last_price > fri_close) and (mon_last_price >= mon_open_price * 0.995)
    catalyst_ok = True if not cfg.require_catalyst_flag else catalyst_confirmed
    entry_confirmed = bool(spike_detected and holds_above_fri_close and catalyst_ok)

    reasons = []
    if not spike_detected:
        reasons.append(f"Open RVOL < {required_rvol:.1f}x")
    if not holds_above_fri_close:
        reasons.append("Price faded / did not hold above Friday close")
    if not catalyst_ok:
        reasons.append("Catalyst flag not marked confirmed")

    return {
        "monday_has_data": True,
        "required_rvol": required_rvol,
        "mon_open_rvol": mon_open_rvol,
        "mon_open_price": mon_open_price,
        "mon_last_price": mon_last_price,
        "gap_pct": gap_pct,
        "holds_above_fri_close": holds_above_fri_close,
        "spike_detected": spike_detected,
        "entry_confirmed": entry_confirmed,
        "reason": "CONFIRMED" if entry_confirmed else "; ".join(reasons),
    }


def evaluate_portfolio(
    tickers: Iterable[str] | dict[str, bool],
    cfg: StrategyConfig | None = None,
    catalyst_confirmed_map: dict[str, bool] | None = None,
) -> tuple[pd.DataFrame, datetime.date, datetime.date]:
    cfg = cfg or StrategyConfig()
    portfolio = normalize_portfolio(tickers, catalyst_confirmed_map)
    friday_date = get_most_recent_friday()
    monday_date = friday_date + timedelta(days=3)
    high_beta_set = {t.upper().strip() for t in (cfg.high_beta_tickers or set())}

    rows = []
    for ticker, catalyst_ok in portfolio.items():
        default_thresh = cfg.strict_spike_rvol if ticker in high_beta_set else cfg.open_spike_rvol
        try:
            fri = compute_friday_preclose_rvol(ticker, friday_date, cfg.lookback_days)
            fri_active = fri["fri_rvol"] > cfg.friday_min_rvol

            mon = compute_monday_open_rvol_and_confirmation(
                ticker=ticker,
                monday_date=monday_date,
                fri_close=fri["fri_close"],
                cfg=cfg,
                catalyst_confirmed=catalyst_ok,
            )

            rvol_delta = (
                mon["mon_open_rvol"] - fri["fri_rvol"]
                if pd.notna(mon["mon_open_rvol"]) and pd.notna(fri["fri_rvol"])
                else np.nan
            )
            req_thresh = mon.get("required_rvol", default_thresh)

            rows.append({
                "Ticker": ticker,
                "Fri_Close": round(fri["fri_close"], 2),
                "Fri_RVOL": round(fri["fri_rvol"], 2) if pd.notna(fri["fri_rvol"]) else np.nan,
                "Fri_Active": fri_active,
                "Req_RVOL": f"{req_thresh:.1f}x",
                "Mon_Open_RVOL": round(mon["mon_open_rvol"], 2) if pd.notna(mon["mon_open_rvol"]) else np.nan,
                "RVOL_Delta": round(rvol_delta, 2) if pd.notna(rvol_delta) else np.nan,
                "Gap_%": round(mon["gap_pct"], 2) if pd.notna(mon["gap_pct"]) else np.nan,
                "Spike": mon["spike_detected"],
                "Entry_Confirmed": mon["entry_confirmed"],
                "Status / Notes": mon["reason"],
            })
        except Exception as exc:
            rows.append({
                "Ticker": ticker,
                "Fri_Close": np.nan,
                "Fri_RVOL": np.nan,
                "Fri_Active": False,
                "Req_RVOL": f"{default_thresh:.1f}x",
                "Mon_Open_RVOL": np.nan,
                "RVOL_Delta": np.nan,
                "Gap_%": np.nan,
                "Spike": False,
                "Entry_Confirmed": False,
                "Status / Notes": f"Error: {exc}",
            })

    return pd.DataFrame(rows), friday_date, monday_date


def build_plotly_chart(df: pd.DataFrame, cfg: StrategyConfig) -> go.Figure:
    fig = go.Figure()

    # 1. Friday Pre-Close RVOL
    fig.add_trace(
        go.Bar(
            name="Friday Pre-Close RVOL",
            x=df["Ticker"],
            y=df["Fri_RVOL"].fillna(0),
            text=[f"{v:.2f}x" if pd.notna(v) else "N/A" for v in df["Fri_RVOL"]],
            textposition="outside",
            marker_color="#64748b",
        )
    )

    # 2. Monday Open RVOL (colored dynamically by confirmation status)
    confirmed_mask = df["Entry_Confirmed"].fillna(False)
    mon_colors = ["#16a34a" if ok else "#2563eb" for ok in confirmed_mask]
    fig.add_trace(
        go.Bar(
            name="Monday Open (Unconfirmed)",
            x=df["Ticker"],
            y=df["Mon_Open_RVOL"].fillna(0),
            text=[
                f"{v:.2f}x ✓" if (pd.notna(v) and ok) else (f"{v:.2f}x" if pd.notna(v) else "Pending")
                for v, ok in zip(df["Mon_Open_RVOL"], confirmed_mask)
            ],
            textposition="outside",
            marker_color=mon_colors,
        )
    )

    # 3. Legend-only entry so the green Confirmed state appears in the bottom key
    fig.add_trace(
        go.Bar(
            name="Monday Open (Confirmed Entry)",
            x=[None],
            y=[None],
            marker_color="#16a34a",
            showlegend=True,
        )
    )

    # Threshold reference lines
    fig.add_hline(
        y=cfg.friday_min_rvol,
        line_dash="dot",
        line_color="#94a3b8",
        annotation_text=f"Friday Min ({cfg.friday_min_rvol:.1f}x)",
        annotation_position="top left",
    )
    fig.add_hline(
        y=cfg.open_spike_rvol,
        line_dash="dash",
        line_color="#d97706",
        annotation_text=f"Standard Spike ({cfg.open_spike_rvol:.1f}x)",
        annotation_position="top left",
    )
    fig.add_hline(
        y=cfg.strict_spike_rvol,
        line_dash="dashdot",
        line_color="#dc2626",
        annotation_text=f"Strict Spike ({cfg.strict_spike_rvol:.1f}x)",
        annotation_position="top left",
    )

    max_y = max(
        float(df["Fri_RVOL"].fillna(0).max()) if not df.empty else 0.0,
        float(df["Mon_Open_RVOL"].fillna(0).max()) if not df.empty else 0.0,
        cfg.strict_spike_rvol + 0.5,
    )

    fig.update_layout(
        barmode="group",
        title=dict(
            text=f"Friday vs. Monday Open RVOL ({cfg.open_window_minutes}-Min)",
            x=0.0,
            xanchor="left",
            font=dict(size=16),
        ),
        yaxis_title="Relative Volume (RVOL)",
        xaxis_title="Ticker",
        yaxis=dict(range=[0, max_y * 1.18]),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.22,
            xanchor="center",
            x=0.5,
        ),
        margin=dict(l=15, r=15, t=55, b=95),
        height=490,
    )
    return fig


# ---------------------------------------------------------------------------
# Sidebar Controls (Strategy Parameters)
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Strategy Parameters")
    lookback_days = st.slider(
        "Baseline Lookback (Trading Days)",
        min_value=20,
        max_value=120,
        value=63,
        step=1,
        help="~63 trading sessions equals 3 months.",
    )
    open_window_minutes = st.select_slider(
        "Monday Open Window (Minutes)",
        options=[15, 30, 45, 60],
        value=30,
    )
    friday_min_rvol = st.number_input(
        "Friday Pre-Close Min RVOL",
        min_value=0.5,
        max_value=5.0,
        value=1.0,
        step=0.1,
    )
    open_spike_rvol = st.number_input(
        "Standard Reopen Spike Threshold (x)",
        min_value=1.0,
        max_value=10.0,
        value=2.0,
        step=0.1,
    )
    strict_spike_rvol = st.number_input(
        "Strict Reopen Spike Threshold (x)",
        min_value=1.0,
        max_value=10.0,
        value=2.5,
        step=0.1,
    )
    high_beta_raw = st.text_input(
        "Strict-Threshold Tickers (comma-separated)",
        value="",
        placeholder="e.g. NVDA",
        help="Tickers listed here use the Strict Reopen Spike Threshold instead of the Standard threshold.",
    )
    st.divider()
    if st.button("Clear Cached Market Data", use_container_width=True):
        st.cache_data.clear()
        st.session_state.pop("scan_result", None)
        st.toast("Market data cache cleared.")


# ---------------------------------------------------------------------------
# Main Header & Portfolio Input Bar
# ---------------------------------------------------------------------------
st.title("📈 Reopen RVOL & Entry Confirmation")
st.caption(
    "Compare Friday pre-close RVOL against Monday market-open RVOL to detect volume spikes and directional entry confirmation."
)

if "tickers_text" not in st.session_state:
    st.session_state["tickers_text"] = ""

with st.container(border=True):
    col_input, col_btn = st.columns([5, 1], vertical_alignment="bottom")
    with col_input:
        tickers_input = st.text_input(
            "Portfolio Tickers (comma, space, or newline separated)",
            value=st.session_state["tickers_text"],
            placeholder="Enter tickers e.g. NVDA",
        )
    with col_btn:
        run_clicked = st.button("▶ Run Scan", type="primary", use_container_width=True)

high_beta_set = set(parse_ticker_input(high_beta_raw))
config = StrategyConfig(
    lookback_days=int(lookback_days),
    friday_min_rvol=float(friday_min_rvol),
    open_spike_rvol=float(open_spike_rvol),
    strict_spike_rvol=float(strict_spike_rvol),
    high_beta_tickers=high_beta_set,
    open_window_minutes=int(open_window_minutes),
    require_catalyst_flag=False,
)

if run_clicked:
    st.session_state["tickers_text"] = tickers_input
    parsed_tickers = parse_ticker_input(tickers_input)
    if not parsed_tickers:
        st.session_state.pop("scan_result", None)
        st.warning("Please enter at least one ticker symbol (e.g., **NVDA**) before clicking **Run Scan**.")
    else:
        with st.spinner(f"Evaluating {len(parsed_tickers)} ticker(s)..."):
            df, friday_date, monday_date = evaluate_portfolio(parsed_tickers, config)
            fig = build_plotly_chart(df, config)
        st.session_state["scan_result"] = {
            "df": df,
            "fig": fig,
            "friday_date": friday_date,
            "monday_date": monday_date,
            "friday_min_rvol": config.friday_min_rvol,
        }

# ---------------------------------------------------------------------------
# Execution & Dashboard Layout (Only rendered after clicking Run Scan)
# ---------------------------------------------------------------------------
scan_result = st.session_state.get("scan_result")

if scan_result is None:
    st.info("Enter a ticker symbol (e.g., **NVDA**) above and click **Run Scan** to generate the chart and results.")
else:
    df = scan_result["df"]
    fig = scan_result["fig"]
    friday_date = scan_result["friday_date"]
    monday_date = scan_result["monday_date"]
    active_fri_min = scan_result["friday_min_rvol"]

    fri_active_count = int(df["Fri_Active"].fillna(False).sum())
    spike_count = int(df["Spike"].fillna(False).sum())
    confirmed_count = int(df["Entry_Confirmed"].fillna(False).sum())

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Watchlist Size", f"{len(df)}")
    m2.metric(f"Friday Active (>{active_fri_min:.1f}x)", f"{fri_active_count} / {len(df)}")
    m3.metric("Monday Volume Spikes", f"{spike_count} / {len(df)}")
    m4.metric("Confirmed Entries", f"{confirmed_count} / {len(df)}")

    st.caption(f"Reference Sessions — **Friday:** `{friday_date}`  |  **Monday Reopen:** `{monday_date}`")

    tab_chart, tab_table = st.tabs(["📊 RVOL Comparison Chart", "📋 Confirmation Matrix"])

    with tab_chart:
        st.plotly_chart(
            fig,
            use_container_width=True,
            config={"displayModeBar": False, "responsive": True},
        )

    with tab_table:
        def highlight_status(row):
            if row["Entry_Confirmed"]:
                return ["background-color: rgba(22, 163, 74, 0.16)"] * len(row)
            if row["Spike"]:
                return ["background-color: rgba(217, 119, 6, 0.14)"] * len(row)
            return [""] * len(row)

        styled_df = df.style.apply(highlight_status, axis=1).format(
            {
                "Fri_Close": "${:.2f}",
                "Fri_RVOL": "{:.2f}x",
                "Mon_Open_RVOL": "{:.2f}x",
                "RVOL_Delta": "{:+.2f}x",
                "Gap_%": "{:+.2f}%",
            },
            na_rep="—",
        )
        st.dataframe(styled_df, use_container_width=True, hide_index=True)

        csv_bytes = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="⬇️ Download Results as CSV",
            data=csv_bytes,
            file_name=f"rvol_confirmation_{monday_date}.csv",
            mime="text/csv",
        )