"""
NSE 500 Stock Screener — Technical + Fundamental analysis
---------------------------------------------------------
Free, delayed-data screener built on yfinance. Scans a universe of NSE stocks,
computes technical indicators and fundamental ratios, scores each stock with a
transparent composite, and lets you sort/filter to surface candidates.

IMPORTANT: This is an educational screening tool, not financial advice. It surfaces
data and rule-based signals; every trading decision is yours. Data is delayed
(yfinance), which is fine for swing/positional screening and rough intraday context,
but NOT a substitute for a real-time broker feed for true intraday execution.
"""

import time
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

# --------------------------------------------------------------------------------------
# Page setup
# --------------------------------------------------------------------------------------
st.set_page_config(page_title="NSE 500 Screener", page_icon="📈", layout="wide")


# --------------------------------------------------------------------------------------
# Stock universe
# --------------------------------------------------------------------------------------
# Built-in fallback list: a broad set of liquid NSE names so the app works out of the box.
# To use the FULL official Nifty 500, download the constituents CSV from
# https://www.niftyindices.com/indices/equity/broad-based-indices/nifty-500
# and drop it in the repo as "nifty500.csv" (it has a "Symbol" column). The app
# will detect and use it automatically.
BUILTIN_TICKERS = [
    "RELIANCE", "TCS", "HDFCBANK", "ICICIBANK", "INFY", "HINDUNILVR", "ITC", "SBIN",
    "BHARTIARTL", "BAJFINANCE", "KOTAKBANK", "LT", "AXISBANK", "ASIANPAINT", "MARUTI",
    "HCLTECH", "SUNPHARMA", "TITAN", "ULTRACEMCO", "WIPRO", "NESTLEIND", "ONGC",
    "TATAMOTORS", "POWERGRID", "NTPC", "M&M", "ADANIENT", "ADANIPORTS", "JSWSTEEL",
    "TATASTEEL", "COALINDIA", "BAJAJFINSV", "GRASIM", "HINDALCO", "TECHM", "BRITANNIA",
    "DIVISLAB", "DRREDDY", "CIPLA", "EICHERMOT", "HEROMOTOCO", "BPCL", "IOC",
    "INDUSINDBK", "APOLLOHOSP", "BAJAJ-AUTO", "TATACONSUM", "SBILIFE", "HDFCLIFE",
    "PIDILITIND", "DABUR", "GODREJCP", "HAVELLS", "DLF", "VEDL", "AMBUJACEM",
    "SHREECEM", "SIEMENS", "BOSCHLTD", "BERGEPAINT", "MARICO", "COLPAL", "GAIL",
    "ICICIPRULI", "ICICIGI", "BANKBARODA", "PNB", "CANBK", "IDFCFIRSTB", "FEDERALBNK",
    "AUBANK", "BANDHANBNK", "CHOLAFIN", "MUTHOOTFIN", "PEL", "LICHSGFIN", "SRF",
    "PIIND", "AARTIIND", "DEEPAKNTR", "TATACHEM", "UPL", "COROMANDEL", "BALKRISIND",
    "MRF", "APOLLOTYRE", "ASHOKLEY", "TVSMOTOR", "BHARATFORG", "MOTHERSON", "BEL",
    "HAL", "BHEL", "ABB", "CUMMINSIND", "VOLTAS", "BLUESTARCO", "POLYCAB", "DIXON",
    "PERSISTENT", "COFORGE", "LTIM", "MPHASIS", "OFSS", "TATAELXSI", "NAUKRI",
    "ZOMATO", "PAYTM", "NYKAA", "INDIGO", "TRENT", "DMART", "JUBLFOOD", "PAGEIND",
    "PETRONET", "GUJGASLTD", "TORNTPHARM", "LUPIN", "AUROPHARMA", "BIOCON", "ALKEM",
    "LAURUSLABS", "GLAND", "ZYDUSLIFE", "MANKIND", "MAXHEALTH", "FORTIS", "METROPOLIS",
    "LALPATHLAB", "ABBOTINDIA", "GLAXO", "PFIZER", "NMDC", "SAIL", "JINDALSTEL",
    "HINDZINC", "NATIONALUM", "MOIL", "RECLTD", "PFC", "IRFC", "IRCTC", "CONCOR",
    "TATAPOWER", "ADANIPOWER", "ADANIGREEN", "TORNTPOWER", "NHPC", "SJVN",
]


@st.cache_data(ttl=24 * 3600)
def load_universe():
    """Load tickers from nifty500.csv if present, else the built-in list."""
    try:
        df = pd.read_csv("nifty500.csv")
        col = next((c for c in df.columns if c.strip().lower() == "symbol"), None)
        if col:
            syms = df[col].dropna().astype(str).str.strip().str.upper().tolist()
            if syms:
                return sorted(set(syms)), "nifty500.csv (official)"
    except Exception:
        pass
    return sorted(set(BUILTIN_TICKERS)), "built-in list (liquid NSE names)"


# --------------------------------------------------------------------------------------
# Technical indicators (pure pandas/numpy — no TA-Lib needed)
# --------------------------------------------------------------------------------------
def rsi(series, period=14):
    delta = series.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def macd(series, fast=12, slow=26, signal=9):
    ema_fast = series.ewm(span=fast, adjust=False).mean()
    ema_slow = series.ewm(span=slow, adjust=False).mean()
    line = ema_fast - ema_slow
    sig = line.ewm(span=signal, adjust=False).mean()
    return line, sig, line - sig


def atr(df, period=14):
    high, low, close = df["High"], df["Low"], df["Close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [(high - low), (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    return tr.ewm(alpha=1 / period, adjust=False).mean()


def vwap(df):
    typical = (df["High"] + df["Low"] + df["Close"]) / 3
    return (typical * df["Volume"]).cumsum() / df["Volume"].cumsum().replace(0, np.nan)


# --------------------------------------------------------------------------------------
# Data fetching
# --------------------------------------------------------------------------------------
@st.cache_data(ttl=900, show_spinner=False)
def fetch_prices(tickers, period, interval):
    """Batch download OHLCV. Returns dict {ticker: DataFrame}."""
    yf_syms = [f"{t}.NS" for t in tickers]
    data = yf.download(
        yf_syms, period=period, interval=interval,
        group_by="ticker", auto_adjust=True, threads=True, progress=False,
    )
    out = {}
    for t, ys in zip(tickers, yf_syms):
        try:
            d = data[ys].dropna() if len(yf_syms) > 1 else data.dropna()
            if len(d) > 30:
                out[t] = d
        except Exception:
            continue
    return out


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def fetch_fundamentals(ticker):
    """Pull key fundamental ratios for one ticker (slow; cached)."""
    try:
        info = yf.Ticker(f"{ticker}.NS").info
        return {
            "pe": info.get("trailingPE"),
            "roe": info.get("returnOnEquity"),
            "de": info.get("debtToEquity"),
            "margin": info.get("profitMargins"),
            "growth": info.get("earningsGrowth"),
            "mcap": info.get("marketCap"),
            "sector": info.get("sector"),
        }
    except Exception:
        return {}


# --------------------------------------------------------------------------------------
# Scoring (transparent heuristics — tweak weights in the sidebar)
# --------------------------------------------------------------------------------------
def technical_score(df, intraday):
    close = df["Close"]
    price = float(close.iloc[-1])
    r = rsi(close)
    macd_line, macd_sig, _ = macd(close)
    sma20 = close.rolling(20).mean()
    sma50 = close.rolling(50).mean()
    sma200 = close.rolling(200).mean()
    vol = df["Volume"]
    avg_vol = vol.rolling(20).mean()

    rsi_now = float(r.iloc[-1]) if not np.isnan(r.iloc[-1]) else 50.0
    pts, reasons = 0, []

    # Trend alignment
    if price > sma20.iloc[-1]:
        pts += 15; reasons.append("Above 20-SMA")
    if not np.isnan(sma50.iloc[-1]) and price > sma50.iloc[-1]:
        pts += 15; reasons.append("Above 50-SMA")
    if not np.isnan(sma200.iloc[-1]) and sma50.iloc[-1] > sma200.iloc[-1]:
        pts += 15; reasons.append("50>200 (uptrend)")
    # Momentum (RSI sweet spot)
    if 50 <= rsi_now <= 70:
        pts += 20; reasons.append(f"RSI healthy ({rsi_now:.0f})")
    elif 40 <= rsi_now < 50:
        pts += 8
    elif rsi_now < 30:
        pts += 5; reasons.append(f"RSI oversold ({rsi_now:.0f})")
    # MACD
    if macd_line.iloc[-1] > macd_sig.iloc[-1]:
        pts += 15; reasons.append("MACD bullish")
    # Volume confirmation
    if not np.isnan(avg_vol.iloc[-1]) and vol.iloc[-1] > avg_vol.iloc[-1]:
        pts += 10; reasons.append("Volume > avg")
    # VWAP for intraday
    if intraday:
        v = vwap(df)
        if price > v.iloc[-1]:
            pts += 10; reasons.append("Above VWAP")

    metrics = {
        "Price": round(price, 2),
        "RSI": round(rsi_now, 1),
        "MACD>Sig": macd_line.iloc[-1] > macd_sig.iloc[-1],
        "Vol vs Avg": round(float(vol.iloc[-1] / avg_vol.iloc[-1]), 2)
        if not np.isnan(avg_vol.iloc[-1]) and avg_vol.iloc[-1] else None,
        "ATR%": round(float(atr(df).iloc[-1] / price * 100), 2),
    }
    return min(pts, 100), metrics, ", ".join(reasons)


def fundamental_score(f):
    if not f:
        return None, {}
    pts = 0
    pe, roe, de, margin, growth = (
        f.get("pe"), f.get("roe"), f.get("de"), f.get("margin"), f.get("growth"),
    )
    if pe and 0 < pe < 35:
        pts += 25
    elif pe and 35 <= pe < 60:
        pts += 10
    if roe and roe > 0.15:
        pts += 25
    elif roe and roe > 0.08:
        pts += 12
    if de is not None and de < 50:
        pts += 20
    elif de is not None and de < 100:
        pts += 10
    if margin and margin > 0.10:
        pts += 15
    elif margin and margin > 0:
        pts += 7
    if growth and growth > 0.10:
        pts += 15
    elif growth and growth > 0:
        pts += 7
    metrics = {
        "P/E": round(pe, 1) if pe else None,
        "ROE%": round(roe * 100, 1) if roe else None,
        "D/E": round(de, 1) if de is not None else None,
        "Margin%": round(margin * 100, 1) if margin else None,
        "Sector": f.get("sector"),
    }
    return min(pts, 100), metrics


# --------------------------------------------------------------------------------------
# UI
# --------------------------------------------------------------------------------------
st.title("📈 NSE 500 Screener — Technical + Fundamental")
st.caption(
    "Educational screening tool on delayed (yfinance) data. Not financial advice — "
    "it surfaces rule-based signals; decisions are yours."
)

universe, source_label = load_universe()

with st.sidebar:
    st.header("Settings")
    mode = st.radio(
        "Timeframe",
        ["Swing (daily)", "Intraday-ish (15m, delayed)"],
        help="Daily = positional/swing screening. 15m uses delayed intraday candles "
             "for rough intraday context — not a real-time execution feed.",
    )
    intraday = mode.startswith("Intraday")
    period, interval = ("1mo", "15m") if intraday else ("8mo", "1d")

    scan_n = st.slider(
        "How many stocks to scan", 20, len(universe), min(80, len(universe)), step=10,
        help="Scanning all of them on first run takes a few minutes (free data is slow).",
    )
    include_fundamentals = st.checkbox(
        "Include fundamental analysis", value=True,
        help="Slower (one extra request per stock) but adds P/E, ROE, D/E, margins.",
    )
    st.subheader("Composite weights")
    w_tech = st.slider("Technical weight", 0.0, 1.0, 0.6, 0.05)
    w_fund = 1.0 - w_tech
    st.caption(f"Fundamental weight: {w_fund:.2f}")
    top_n = st.slider("Show top N", 5, 50, 20, 5)

    st.markdown("---")
    st.caption(f"Universe: **{len(universe)}** stocks — {source_label}")

run = st.button("🔍 Run screen", type="primary", use_container_width=True)

if run:
    tickers = universe[:scan_n]
    prog = st.progress(0.0, text="Downloading price data…")
    prices = fetch_prices(tuple(tickers), period, interval)
    rows = []
    for i, t in enumerate(tickers):
        prog.progress((i + 1) / len(tickers), text=f"Analysing {t} ({i+1}/{len(tickers)})")
        df = prices.get(t)
        if df is None or len(df) < 30:
            continue
        try:
            ts, tmetrics, reasons = technical_score(df, intraday)
        except Exception:
            continue
        fs, fmetrics = (None, {})
        if include_fundamentals:
            fs, fmetrics = fundamental_score(fetch_fundamentals(t))
        if fs is None:
            composite = ts
        else:
            composite = round(w_tech * ts + w_fund * fs, 1)
        rows.append({
            "Ticker": t, "Score": composite, "Tech": ts,
            "Fund": fs if fs is not None else "—",
            **tmetrics, **fmetrics, "Signals": reasons,
        })
    prog.empty()

    if not rows:
        st.error("No data came back. Yahoo may be rate-limiting — wait a minute and retry, "
                 "or reduce the number of stocks scanned.")
    else:
        result = pd.DataFrame(rows).sort_values("Score", ascending=False).reset_index(drop=True)
        result.index += 1
        st.success(f"Screened {len(rows)} stocks. Showing top {min(top_n, len(rows))} by composite score.")
        st.dataframe(result.head(top_n), use_container_width=True)
        st.download_button(
            "⬇️ Download full results (CSV)",
            result.to_csv().encode(),
            file_name="nse_screen_results.csv",
            mime="text/csv",
        )
        with st.expander("How the score works"):
            st.markdown(
                "- **Technical (0–100):** trend alignment (price vs 20/50/200 SMA), "
                "RSI momentum zone, MACD cross, volume confirmation, VWAP (intraday).\n"
                "- **Fundamental (0–100):** P/E, ROE, debt/equity, profit margin, earnings growth.\n"
                "- **Composite:** weighted blend you control in the sidebar.\n\n"
                "These are transparent heuristics, not predictions. Always do your own checks."
            )
else:
    st.info("Set your parameters in the sidebar, then click **Run screen**. "
            "First run downloads data and can take a few minutes on free infrastructure.")
