import re
import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go
from datetime import date
from datetime import timedelta

# ---------------- Page config / styling ----------------
st.set_page_config(page_title="Commodities & Futures Hub", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 1.7rem; max-width: 1400px;}
div[data-testid="stMetricValue"] {font-size: 2.1rem;}
div[data-testid="stMetricLabel"] {opacity: 0.75;}
</style>
""", unsafe_allow_html=True)

# ---------------- Utilities ----------------
@st.cache_data(ttl=60 * 30)
def load_close(ticker: str, start: str, end: str) -> pd.Series:
    df = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True, threads=True)
    if df.empty or "Close" not in df:
        return pd.Series(dtype=float, name=ticker)
    s = df["Close"].dropna()
    s.name = ticker
    return s

def align2(a: pd.Series, b: pd.Series) -> pd.DataFrame:
    df = pd.concat([a, b], axis=1).dropna()
    return df

def pct_change(s: pd.Series, periods: int) -> float:
    s = s.dropna()
    if len(s) <= periods:
        return np.nan
    return (s.iloc[-1] / s.iloc[-(periods + 1)] - 1.0) * 100.0

def ytd_pct(s: pd.Series) -> float:
    s = s.dropna()
    if s.empty:
        return np.nan
    year = s.index[-1].year
    y0 = pd.Timestamp(year=year, month=1, day=1)
    ss = s.loc[s.index >= y0]
    if ss.empty:
        return np.nan
    return (ss.iloc[-1] / ss.iloc[0] - 1.0) * 100.0

def fmt_price(x):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    return f"{x:,.2f}"

def fmt_pct(x):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    sign = "+" if x >= 0 else ""
    return f"{sign}{x:.2f}%"

def color_pct(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return ""
    return "color: #1db954;" if v >= 0 else "color: #ff4d4d;"

def snapshot_display(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    # Force numeric (robust even if some cells contain objects)
    out["Price"] = pd.to_numeric(out["Price"], errors="coerce")
    for c in ["1D %", "1W %", "1M %", "YTD %"]:
        out[c] = pd.to_numeric(out[c], errors="coerce")

    # Format as strings
    out["Price"] = out["Price"].apply(lambda v: "—" if pd.isna(v) else f"{v:,.2f}")
    for c in ["1D %", "1W %", "1M %", "YTD %"]:
        out[c] = out[c].apply(lambda v: "—" if pd.isna(v) else f"{v:+.2f}%")

    return out



# Month codes mapping used for futures contract symbols. [web:85]
MONTH_CODE = {
    "F": "JAN", "G": "FEB", "H": "MAR", "J": "APR", "K": "MAY", "M": "JUN",
    "N": "JUL", "Q": "AUG", "U": "SEP", "V": "OCT", "X": "NOV", "Z": "DEC"
}

def contract_to_mmmYYYY(ticker: str) -> str:
    """
    Try to convert Yahoo futures contract tickers like:
    - CLZ26.NYM  -> DEC2026
    - KCH27.NYB  -> MAR2027
    - ZCH26.CBT  -> MAR2026
    If parsing fails, fall back to ticker.
    """
    base = ticker.split(".")[0]

    # Find last month-letter + 2-digit year pattern anywhere in base
    m = re.search(r"([FGHJKMNQUVXZ])(\d{2})$", base)
    if not m:
        # Sometimes there are extra chars at end; try last occurrence
        m = re.search(r"([FGHJKMNQUVXZ])(\d{2})", base)
    if not m:
        return ticker

    mon_code, yy = m.group(1), int(m.group(2))
    mon = MONTH_CODE.get(mon_code)
    if mon is None:
        return ticker

    # crude rule: 00-79 -> 2000s, 80-99 -> 1900s (adjust if needed)
    yyyy = 2000 + yy if yy <= 79 else 1900 + yy
    return f"{mon}{yyyy}"

@st.cache_data(ttl=60 * 30)
def last_prices_for_contracts(contracts_list):
    rows = []
    for t in contracts_list:
        try:
            info = yf.Ticker(t).fast_info
            last = info.get("last_price", None)
            if last is None:
                hist = yf.download(t, period="10d", progress=False, auto_adjust=True)
                last = None if hist.empty else float(hist["Close"].dropna().iloc[-1])
            rows.append((t, float(last) if last is not None else np.nan))
        except Exception:
            rows.append((t, np.nan))
    df = pd.DataFrame(rows, columns=["contract", "price"]).dropna(subset=["price"])
    df = df[df["price"].notna()]
    return df

# ---------------- Universe (snapshot + curves) ----------------
# Using Yahoo Finance futures tickers (continuous and/or specific contracts).
# For snapshot, continuous futures (e.g. GC=F) are simplest.
SNAPSHOT = {
    "METALS": [
        ("Gold", "GC=F"),
        ("Silver", "SI=F"),
        ("Copper", "HG=F"),
        ("Platinum", "PL=F"),
        ("Steel HRC", "HRC=F"),
        ("Nickel", "NICKEL=F"),   # may fail depending on Yahoo availability
        ("Palladium", "PA=F"),
        ("Lithium", "LIT=F"),     # proxy ETF; adjust if you want a futures/spot series
    ],
    "ENERGY": [
        ("Crude Oil WTI", "CL=F"),
        ("Brent Oil", "BZ=F"),
        ("Natural Gas", "NG=F"),
        ("Heating Oil", "HO=F"),
        ("RBOB Gasoline", "RB=F"),
    ],
    "AGRICULTURE": [
        ("Wheat", "ZW=F"),
        ("Corn", "ZC=F"),
        ("Soybeans", "ZS=F"),
        ("Cocoa", "CC=F"),
        ("Coffee", "KC=F"),
        ("Orange Juice", "OJ=F"),
        ("Sugar", "SB=F"),
        ("Cotton", "CT=F"),
        ("Live Cattle", "LE=F"),
        ("Lean Hogs", "HE=F"),
    ],
}

# Forward curve chains (your dropdown)
CHAIN = {
    "Coffee":      {"contracts": ["KCH26.NYB","KCK26.NYB","KCN26.NYB","KCU26.NYB","KCZ26.NYB","KCH27.NYB","KCK27.NYB","KCN27.NYB","KCU27.NYB","KCZ27.NYB"]},
    "Corn":        {"contracts": ["ZCH26.CBT","ZCK26.CBT","ZCN26.CBT","ZCU26.CBT","ZCZ26.CBT","ZCH27.CBT","ZCK27.CBT","ZCN27.CBT","ZCU27.CBT","ZCZ27.CBT"]},
    "Crude Oil":   {"contracts": ["CLH26.NYM","CLJ26.NYM","CLK26.NYM","CLM26.NYM","CLN26.NYM","CLQ26.NYM","CLU26.NYM","CLV26.NYM","CLX26.NYM","CLZ26.NYM"]},
    "Gold":        {"contracts": ["GCG26.CMX","GCJ26.CMX","GCM26.CMX","GCQ26.CMX","GCV26.CMX","GCZ26.CMX","GCG27.CMX","GCJ27.CMX","GCM27.CMX","GCQ27.CMX"]},
    "Heating Oil": {"contracts": ["HOH26.NYM","HOJ26.NYM","HOK26.NYM","HOM26.NYM","HON26.NYM","HOQ26.NYM","HOU26.NYM","HOV26.NYM","HOX26.NYM","HOZ26.NYM"]},
    "Natural Gas": {"contracts": ["NGH26.NYM","NGJ26.NYM","NGK26.NYM","NGM26.NYM","NGN26.NYM","NGQ26.NYM","NGU26.NYM","NGV26.NYM","NGX26.NYM","NGZ26.NYM"]},
    "Silver":      {"contracts": ["SIH26.CMX","SIK26.CMX","SIN26.CMX","SIU26.CMX","SIZ26.CMX","SIH27.CMX","SIK27.CMX","SIN27.CMX","SIU27.CMX","SIZ27.CMX"]},
}

# ---------------- Header ----------------
st.markdown("## 📦 Commodities & Futures Hub")
st.markdown("### 📊 Market Snapshot")

# Date window (affects snapshot calculations)
c1, c2 = st.columns([1, 1])
with c1:
    start = st.date_input("Start", value=date(2021, 1, 3))
with c2:
    end = st.date_input("End", value=date.today())

start_s, end_s = str(start), str(end)

# ---------------- Snapshot tables ----------------
@st.cache_data(ttl=60 * 30)


def _nearest_on_or_before(s: pd.Series, dt: pd.Timestamp):
    s = s.dropna()
    if s.empty:
        return np.nan
    # take last value on or before dt
    s2 = s.loc[s.index <= dt]
    if s2.empty:
        return np.nan
    return float(s2.iloc[-1])

@st.cache_data(ttl=60 * 30)
def build_snapshot_block(items, start_s, end_s):
    start_dt = pd.to_datetime(start_s)
    end_dt = pd.to_datetime(end_s)

    # IMPORTANT: download extra history so 1W/1M/YTD can be computed
    buffered_start = (start_dt - pd.Timedelta(days=120)).strftime("%Y-%m-%d")
    end_plus_one = (end_dt + pd.Timedelta(days=1)).strftime("%Y-%m-%d")  # makes end effectively inclusive with yf.download

    rows = []
    for name, ticker in items:
        s = load_close(ticker, buffered_start, end_plus_one).dropna()

        last = _nearest_on_or_before(s, end_dt)
        d_1d = _nearest_on_or_before(s, end_dt - pd.Timedelta(days=1))
        d_1w = _nearest_on_or_before(s, end_dt - pd.Timedelta(days=7))
        d_1m = _nearest_on_or_before(s, end_dt - pd.Timedelta(days=30))

        # YTD: use Jan 1st of end year
        y0 = pd.Timestamp(year=end_dt.year, month=1, day=1)
        d_y0 = _nearest_on_or_before(s, y0)

        def pct(a, b):
            if not np.isfinite(a) or not np.isfinite(b) or b == 0:
                return np.nan
            return (a / b - 1.0) * 100.0

        rows.append([
            name,
            last,
            pct(last, d_1d),
            pct(last, d_1w),
            pct(last, d_1m),
            pct(last, d_y0),
        ])

    return pd.DataFrame(rows, columns=["Asset", "Price", "1D %", "1W %", "1M %", "YTD %"])


tL, tM, tR = st.columns(3)

with tL:
    st.caption("METALS")
    df = build_snapshot_block(SNAPSHOT["METALS"], start_s, end_s)
    st.dataframe(snapshot_display(df), use_container_width=True, hide_index=True)


with tM:
    st.caption("ENERGY")
    df = build_snapshot_block(SNAPSHOT["ENERGY"], start_s, end_s)
    st.dataframe(snapshot_display(df), use_container_width=True, hide_index=True)


with tR:
    st.caption("AGRICULTURE")
    df = build_snapshot_block(SNAPSHOT["AGRICULTURE"], start_s, end_s)
    st.dataframe(snapshot_display(df), use_container_width=True, hide_index=True)


st.divider()

# ---------------- Ratios ----------------
st.markdown("## ⛓️ Macro Sentiment Ratios")

# Ratios from continuous futures closes
copper = load_close("HG=F", start_s, end_s)
gold = load_close("GC=F", start_s, end_s)
silver = load_close("SI=F", start_s, end_s)

df_cg = align2(copper, gold)
doctor_copper = (df_cg.iloc[:, 0] / df_cg.iloc[:, 1]) if not df_cg.empty else pd.Series(dtype=float)

df_gs = align2(gold, silver)
# Fix: bring it to a "0–120-ish" scale like your friend by multiplying by 100.
# Typical gold/silver ratio ~70-100 -> *100 gives 7,000-10,000; we want 70-100 -> keep as is.
# Your previous code used *100; here we REMOVE it.
risk_gauge = (df_gs.iloc[:, 0] / df_gs.iloc[:, 1]) if not df_gs.empty else pd.Series(dtype=float)

left, right = st.columns(2)

with left:
    st.markdown("### ⛏️ Doctor Copper (Copper/Gold)")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=doctor_copper.index, y=doctor_copper.values,
                             mode="lines", name="Copper/Gold",
                             line=dict(color="#fbbf24", width=2)))
    fig.update_layout(template="plotly_dark", height=320, margin=dict(l=10, r=10, t=30, b=10))
    st.plotly_chart(fig, use_container_width=True)

    with st.expander("💡 Understanding the Copper/Gold Ratio", expanded=True):
        st.markdown("""
- High / Rising: Signals economic optimism (industrial demand > safe haven).
- Low / Falling: Signals economic fear / recession (safe haven > industrial demand).
""")

with right:
    st.markdown("### 🛡️ Risk Gauge (Gold/Silver)")
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=risk_gauge.index, y=risk_gauge.values,
                              mode="lines", name="Gold/Silver",
                              line=dict(color="#38bdf8", width=2)))  # changed color
    # Fix axis: show 0–120-ish (optional clamp). If your ratio is around 60-100, this matches.
    fig2.update_yaxes(range=[0, 120])
    fig2.update_layout(template="plotly_dark", height=320, margin=dict(l=10, r=10, t=30, b=10))
    st.plotly_chart(fig2, use_container_width=True)

    with st.expander("💡 Understanding the Gold/Silver Ratio", expanded=True):
        st.markdown("""
- High (>80): Defensive / Risk-Off (Gold outperforms Silver).
- Low (<60): Risk-On / Inflationary (Silver outperforms Gold).
""")

st.caption("Note: Data pulled from Yahoo Finance via yfinance (continuous futures).")

st.divider()

# ---------------- Forward curves ----------------
st.markdown("## 📉 Futures Forward Curves")

sel = st.selectbox("Select Asset Chain", list(CHAIN.keys()), index=0)
contracts = CHAIN[sel]["contracts"]

curve = last_prices_for_contracts(contracts)

if curve.empty:
    st.warning("No contract prices returned for this chain (Yahoo tickers may need adjustment).")
    st.stop()

curve["month"] = curve["contract"].apply(contract_to_mmmYYYY)

# Determine structure
front = float(curve["price"].iloc[0])
back = float(curve["price"].iloc[-1])
spread_pct = (back / front - 1.0) * 100.0 if np.isfinite(front) and np.isfinite(back) else np.nan

is_backwardation = np.isfinite(spread_pct) and spread_pct < 0
structure = "BACKWARDATION (Downward Sloping)" if is_backwardation else "CONTANGO (Upward Sloping)"
curve_color = "#ff4d4d" if is_backwardation else "#22c55e"  # red if backwardation, green if contango

m1, m2, m3 = st.columns([1, 1, 2])
with m1:
    st.metric("Front Month", f"${front:,.2f}")
with m2:
    st.metric("Back Month", f"${back:,.2f}")
with m3:
    st.markdown(f"**Structure**  \n{structure}  \n{spread_pct:+.2f}%")

fig3 = go.Figure()
fig3.add_trace(go.Scatter(
    x=curve["month"],
    y=curve["price"],
    mode="lines+markers",
    name=sel,
    line=dict(color=curve_color, width=3),
    marker=dict(size=7, color=curve_color),
))
fig3.update_layout(
    template="plotly_dark",
    height=430,
    margin=dict(l=10, r=10, t=10, b=10),
    xaxis_title="Delivery Month",
    yaxis_title="Price",
)
st.plotly_chart(fig3, use_container_width=True)
