from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import ccxt
import numpy as np
import pandas as pd
import requests
import streamlit as st
from streamlit_autorefresh import st_autorefresh

try:
  import plotly.graph_objects as go
  from plotly.subplots import make_subplots
  HAS_PLOTLY = True
except ImportError:
  HAS_PLOTLY = False
  import matplotlib.pyplot as plt

# ---------------------------------------------------------
# STREAMLIT PAGE CONFIGURATION (V8: 00:00-09:00 TREND + BOS + PULLBACK + RETEST)
# ---------------------------------------------------------
st.set_page_config(
    page_title="TWT Delta Pro V8 — 00:00–09:00 BOS + Pullback + Retest Sniper",
    page_icon="⚡",
    layout="wide",
)

hide_streamlit_style = """
    <style>
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    </style>
    """
st.markdown(hide_streamlit_style, unsafe_allow_html=True)

# 15-second real-time auto refresh
st_autorefresh(interval=15000, key="twt_delta_v8_refresh")

st.title("⚡ TRADE WITH TUCKYAA — Delta Pro V8 (00:00–09:00 Trend + BOS + Retest)")

# ONLY 4 ASSETS: Primary = Delta Exchange Perpetuals (exact match to Delta app)
ASSET_CONFIG = {
    "BTC/USDT": {
        "delta": "BTCUSD",
        "ccxt": ["BTC/USDT:USDT", "BTC/USDT"],
    },
    "GOLD (XAUTUSD)": {
        "delta": "XAUTUSD",
        "ccxt": ["XAUT/USDT:USDT", "XAUT/USDT", "PAXG/USDT"],
    },
    "SOL/USDT": {
        "delta": "SOLUSD",
        "ccxt": ["SOL/USDT:USDT", "SOL/USDT"],
    },
    "ETH/USDT": {
        "delta": "ETHUSD",
        "ccxt": ["ETH/USDT:USDT", "ETH/USDT"],
    },
}
ASSETS_4 = list(ASSET_CONFIG.keys())

DELTA_BASE_URLS = [
    ("Delta India", "https://api.india.delta.exchange/v2/history/candles"),
    ("Delta Global", "https://api.delta.exchange/v2/history/candles"),
]

RESOLUTION_SECONDS = {
    "5m": 5 * 60,
    "15m": 15 * 60,
    "30m": 30 * 60,
    "1h": 60 * 60,
    "4h": 4 * 60 * 60,
}

MAX_SIGNALS_PER_DAY_PER_ASSET = 2
MIN_COOLDOWN_BARS = 8  # Minimum 40 mins (8 x 5m candles) between Signal #1 and #2
SESSION_END_MINS = 9 * 60  # 00:00 AM to 09:00 AM IST trend detection window
IST_TZ = ZoneInfo("Asia/Kolkata")
HISTORY_FILE = Path("smc_delta_v8_history.json")


def get_decimals(price):
  if price < 1:
    return 4
  elif price < 10:
    return 3
  return 2


def compute_rsi(series, period=14):
  delta = series.diff()
  gain = delta.clip(lower=0.0)
  loss = (-delta).clip(lower=0.0)
  avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
  avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
  rs = avg_gain / avg_loss.replace(0, np.nan)
  return (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)


def compute_adx(df, period=14):
  high, low, close = df["High"], df["Low"], df["Close"]
  up_move, down_move = high.diff(), -low.diff()
  plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
  minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
  tr = pd.concat(
      [high - low, (high - close.shift(1)).abs(), (low - close.shift(1)).abs()],
      axis=1,
  ).max(axis=1)
  atr = tr.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
  plus_di = 100.0 * pd.Series(plus_dm, index=df.index).ewm(
      alpha=1.0 / period, min_periods=period, adjust=False
  ).mean() / atr.replace(0, np.nan)
  minus_di = 100.0 * pd.Series(minus_dm, index=df.index).ewm(
      alpha=1.0 / period, min_periods=period, adjust=False
  ).mean() / atr.replace(0, np.nan)
  dx = (100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)).fillna(0.0)
  return dx.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean().fillna(0.0)


def compute_choppiness(df, period=14):
  high, low, close = df["High"], df["Low"], df["Close"]
  tr = pd.concat(
      [high - low, (high - close.shift(1)).abs(), (low - close.shift(1)).abs()],
      axis=1,
  ).max(axis=1)
  tr_sum = tr.rolling(period).sum()
  rng = (high.rolling(period).max() - low.rolling(period).min()).replace(0, np.nan)
  return (100.0 * np.log10((tr_sum / rng).clip(lower=1e-9)) / np.log10(period)).fillna(50.0)


def get_closed_htf_trend(df_htf):
  if df_htf is None or len(df_htf) < 55:
    return 0
  ema20 = df_htf["Close"].ewm(span=20, adjust=False).mean()
  ema50 = df_htf["Close"].ewm(span=50, adjust=False).mean()
  c = float(df_htf["Close"].iloc[-2])
  o = float(df_htf["Open"].iloc[-2])
  e20 = float(ema20.iloc[-2])
  e50 = float(ema50.iloc[-2])
  if (c > e20 and e20 >= e50) or (c > o and c > e20 and c > e50):
    return 1
  if (c < e20 and e20 <= e50) or (c < o and c < e20 and c < e50):
    return -1
  return 0


def tf_badge(val):
  return "BULL ▲" if val == 1 else ("BEAR ▼" if val == -1 else "FLAT ●")


# ---------------------------------------------------------
# PERSISTENT HISTORY & DAILY LIMIT HELPERS
# ---------------------------------------------------------
def load_history():
  if HISTORY_FILE.exists():
    try:
      data = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
      if isinstance(data, list):
        return data
    except Exception:
      pass
  return []


def save_history(records):
  try:
    HISTORY_FILE.write_text(json.dumps(records, indent=2), encoding="utf-8")
  except Exception:
    pass


def get_daily_record_counts(records, asset_name):
  counts, existing_ids = {}, set()
  for r in records:
    if not isinstance(r, dict) or r.get("Asset") != asset_name:
      continue
    if r.get("Date"):
      counts[r["Date"]] = counts.get(r["Date"], 0) + 1
    if "id" in r:
      existing_ids.add(r["id"])
  return counts, existing_ids


def update_history(records, asset_name, signals, candles_5m):
  by_id = {r["id"]: r for r in records if isinstance(r, dict) and "id" in r}
  changed = False
  day_counts = {}
  for r in by_id.values():
    if r.get("Asset") == asset_name and r.get("Date"):
      day_counts[r["Date"]] = day_counts.get(r["Date"], 0) + 1

  for sig in signals:
    side = "BUY" if "BUY" in sig["Type"] else "SELL"
    raw_time = sig["Time"].replace(" IST", "")
    rec_id = f"{asset_name}|{sig['Date']}|{raw_time}|{side}"
    sig_date = sig["Date"]
    if rec_id not in by_id:
      if day_counts.get(sig_date, 0) >= MAX_SIGNALS_PER_DAY_PER_ASSET:
        continue
      by_id[rec_id] = {
          "id": rec_id,
          "Asset": asset_name,
          "Date": sig_date,
          "Time": sig["Time"],
          "Type": sig["Type"],
          "Session_Trend": sig.get("Session_Trend", "N/A"),
          "Grade": sig["Grade"],
          "Score": int(sig["Score"]),
          "Setup": sig["Setup"],
          "Entry": float(sig["Entry"]),
          "SL": float(sig["SL"]),
          "TP1": float(sig["TP1"]),
          "TP2": float(sig["TP2"]),
          "TP3": float(sig["TP3"]),
          "RR_TP2": sig["R:R (TP2)"],
          "TP1_Hit": False,
          "TP2_Hit": False,
          "TP3_Hit": False,
          "SL_Hit": False,
          "Status": "OPEN ⏳",
      }
      day_counts[sig_date] = day_counts.get(sig_date, 0) + 1
      changed = True

  for rec in by_id.values():
    if rec.get("Asset") != asset_name:
      continue
    is_buy = "BUY" in rec.get("Type", "")
    sl = float(rec.get("SL", 0))
    tp1 = float(rec.get("TP1", 0))
    tp2 = float(rec.get("TP2", 0))
    tp3 = float(rec.get("TP3", 0))
    raw_t = str(rec.get("Time", "")).replace(" IST", "")
    sig_key = f"{rec.get('Date', '')} {raw_t}"

    for c in candles_5m:
      if f"{c['date']} {c['time']}" <= sig_key:
        continue
      if is_buy:
        if c["high"] >= tp1:
          rec["TP1_Hit"] = True
        if c["high"] >= tp2:
          rec["TP2_Hit"] = True
        if c["high"] >= tp3:
          rec["TP3_Hit"] = True
        if c["low"] <= sl and not rec.get("TP1_Hit"):
          rec["SL_Hit"] = True
          break
      else:
        if c["low"] <= tp1:
          rec["TP1_Hit"] = True
        if c["low"] <= tp2:
          rec["TP2_Hit"] = True
        if c["low"] <= tp3:
          rec["TP3_Hit"] = True
        if c["high"] >= sl and not rec.get("TP1_Hit"):
          rec["SL_Hit"] = True
          break

    ns = (
        "TP3 HIT ✅"
        if rec.get("TP3_Hit")
        else (
            "TP2 HIT ✅"
            if rec.get("TP2_Hit")
            else (
                "TP1 HIT (Move SL to BE) ✅"
                if rec.get("TP1_Hit")
                else ("SL HIT ❌" if rec.get("SL_Hit") else "OPEN ⏳")
            )
        )
    )
    if rec.get("Status") != ns:
      rec["Status"] = ns
      changed = True

  return list(by_id.values()) if changed else records


# ---------------------------------------------------------
# SIDEBAR CONFIGURATION
# ---------------------------------------------------------
st.sidebar.markdown("### ⚙️ Delta Pro V8 Settings")
st.sidebar.markdown("---")

st.sidebar.success(
    "🔒 Locked V8 Strategy:\n"
    "• Window: 00:00 AM – 09:00 AM IST Trend Check\n"
    "• DOWNTREND → BOS (Break below Low) → Green Pullback → Retest Turn Down → SELL 🔴\n"
    "• UPTREND → BOS (Break above High) → Red Pullback → Retest Turn Up → BUY 🟢\n"
    "• Closed 5m Candles Only | Max 2 Signals/Asset/Day"
)

entry_start_choice = st.sidebar.selectbox(
    "⏰ Entry Allowed After (IST)",
    ["09:00 AM IST", "09:30 AM IST", "09:45 AM IST"],
    index=0,
)
entry_start_mins = (
    9 * 60
    if entry_start_choice == "09:00 AM IST"
    else (9 * 60 + 30 if entry_start_choice == "09:30 AM IST" else 9 * 60 + 45)
)

use_mtf_filter = st.sidebar.checkbox("🧭 Require 15m/30m/1H Trend Alignment", value=False)
min_mtf_agree = st.sidebar.slider("📊 Min Agreeing HTFs (out of 3)", 1, 3, 2)
use_chop_filter = st.sidebar.checkbox("🛡️ Block Choppy / Sideways Market (ADX/CHOP)", value=True)
min_adx = st.sidebar.slider("💪 Min ADX Strength (Below = Choppy)", 10.0, 35.0, 16.0, 1.0)
max_chop = st.sidebar.slider("🌀 Max Choppiness Index (Above = Sideways)", 45.0, 75.0, 62.0, 0.5)
retest_pad_atr = st.sidebar.slider("🔁 Retest Zone Tolerance (ATR)", 0.2, 1.2, 0.55, 0.05)
sl_atr_mult = st.sidebar.slider("🛡️ SL Structural Buffer (ATR)", 0.5, 2.0, 1.0, 0.1)
min_body_disp = st.sidebar.slider("⚡ Min BOS Candle Body %", 0.25, 0.75, 0.40, 0.05)
min_score = st.sidebar.slider("🎯 Min Confluence Score (0-100)", 40, 95, 55, 5)
min_rr = st.sidebar.slider("⚖️ Min Risk:Reward to TP2", 1.25, 4.0, 1.75, 0.25)
scan_lookback_bars = st.sidebar.slider("🕒 Scan Window (5m bars)", 120, 420, 320, 20)

st.sidebar.markdown("---")
st.sidebar.markdown("### 💰 Position Sizing Calculator")
account_balance = st.sidebar.number_input("Account Balance (USDT)", min_value=100.0, value=1000.0, step=100.0)
risk_pct = st.sidebar.slider("Risk per Trade (%)", min_value=0.25, max_value=5.0, value=1.0, step=0.25)

if st.sidebar.button("🗑️ Clear Saved History"):
  save_history([])
  st.rerun()


# ---------------------------------------------------------
# DATA FETCHING MODULE (DELTA LIVE + CCXT FALLBACK)
# ---------------------------------------------------------
def _fetch_delta_ohlcv(base_url, symbol, resolution, limit):
  end_ts = int(datetime.now(timezone.utc).timestamp())
  start_ts = end_ts - (limit * RESOLUTION_SECONDS[resolution])
  resp = requests.get(
      base_url,
      params={"resolution": resolution, "symbol": symbol, "start": str(start_ts), "end": str(end_ts)},
      headers={"Accept": "application/json", "User-Agent": "Mozilla/5.0"},
      timeout=12,
  )
  if resp.status_code != 200:
    return None
  payload = resp.json()
  rows = payload.get("result") if isinstance(payload, dict) else None
  if not rows or len(rows) < 20:
    return None
  df = pd.DataFrame(rows)
  df["timestamp"] = pd.to_datetime(df["time"], unit="s", utc=True)
  df = df.rename(columns={"open": "Open", "high": "High", "low": "Low", "close": "Close", "volume": "Volume"})
  for col in ["Open", "High", "Low", "Close", "Volume"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")
  df = df.dropna(subset=["Open", "High", "Low", "Close"]).set_index("timestamp")
  return df[~df.index.duplicated(keep="last")].sort_index()[["Open", "High", "Low", "Close", "Volume"]]


@st.cache_data(ttl=12)
def fetch_asset_data(asset_name):
  cfg = ASSET_CONFIG[asset_name]
  delta_sym = cfg["delta"]
  for label, base_url in DELTA_BASE_URLS:
    try:
      df_1h = _fetch_delta_ohlcv(base_url, delta_sym, "1h", 168)
      df_30m = _fetch_delta_ohlcv(base_url, delta_sym, "30m", 160)
      df_15m = _fetch_delta_ohlcv(base_url, delta_sym, "15m", 180)
      df_5m = _fetch_delta_ohlcv(base_url, delta_sym, "5m", 500)
      if all(x is not None for x in [df_1h, df_30m, df_15m, df_5m]):
        return f"{label} ({delta_sym})", df_1h, df_30m, df_15m, df_5m
    except Exception:
      continue

  for sym in cfg["ccxt"]:
    for ex_name, ex_cls in [("Bybit", ccxt.bybit), ("OKX", ccxt.okx), ("KuCoin", ccxt.kucoin), ("Binance", ccxt.binance)]:
      try:
        ex = ex_cls({"enableRateLimit": True, "timeout": 12000})
        ex.load_markets()
        if sym in ex.markets:
          def to_df(rows):
            df = pd.DataFrame(rows, columns=["timestamp", "Open", "High", "Low", "Close", "Volume"])
            df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
            return df.set_index("timestamp").sort_index()
          o1h = ex.fetch_ohlcv(sym, "1h", limit=168)
          o30m = ex.fetch_ohlcv(sym, "30m", limit=160)
          o15m = ex.fetch_ohlcv(sym, "15m", limit=180)
          o5m = ex.fetch_ohlcv(sym, "5m", limit=500)
          if all([o1h, o30m, o15m, o5m]):
            return f"{ex_name} ({sym})", to_df(o1h), to_df(o30m), to_df(o15m), to_df(o5m)
      except Exception:
        continue
  return None, None, None, None, None


# ---------------------------------------------------------
# PRO V8 ENGINE: 00:00–09:00 TREND → BOS → PULLBACK → RETEST
# ---------------------------------------------------------
class ProSMCEngineV8:

  def __init__(
      self,
      asset_name,
      feed_symbol,
      df_1h,
      df_30m,
      df_15m,
      df_5m,
      saved_day_counts,
      saved_ids,
      entry_start_mins=9 * 60,
      use_mtf_filter=False,
      min_mtf_agree=2,
      use_chop_filter=True,
      min_adx=16.0,
      max_chop=62.0,
      retest_pad_atr=0.55,
      sl_atr_mult=1.0,
      min_body_disp=0.40,
      min_score=55,
      min_rr=1.75,
      scan_window=320,
      account_balance=1000.0,
      risk_pct=1.0,
  ):
    self.asset_name = asset_name
    self.feed_symbol = feed_symbol
    self.df_1h = df_1h
    self.df_30m = df_30m
    self.df_15m = df_15m
    self.df_5m = df_5m
    self.user_tz = IST_TZ

    self.saved_day_counts = dict(saved_day_counts)
    self.saved_ids = set(saved_ids)
    self.entry_start_mins = entry_start_mins
    self.use_mtf_filter = use_mtf_filter
    self.min_mtf_agree = min_mtf_agree
    self.use_chop_filter = use_chop_filter
    self.min_adx = min_adx
    self.max_chop = max_chop
    self.retest_pad_atr = retest_pad_atr
    self.sl_atr_mult = sl_atr_mult
    self.min_body_disp = min_body_disp
    self.min_score = min_score
    self.min_rr = min_rr
    self.scan_window = scan_window
    self.account_balance = account_balance
    self.risk_pct = risk_pct

    self.candles_5m = []
    self.signals = []
    self.daily_sessions = {}  # 00:00–09:00 AM IST trend per day
    self.today_session = None

    self.t_15m = self.t_30m = self.t_1h = 0
    self.bull_htf_count = self.bear_htf_count = 0
    self.htf_is_bull = self.htf_is_bear = False
    self.htf_conflict = True
    self.is_confusing = False

    self.chart_markers = []
    self.active_bos_level = None
    self.active_bos_side = None
    self.stage_status = "WAITING"
    self.now_ist = datetime.now(self.user_tz)
    self.today_date = self.now_ist.strftime("%Y-%m-%d")
    self.today_signal_count = self.saved_day_counts.get(self.today_date, 0)

  def _build_00_09_sessions(self):
    """Analyze 00:00 AM to 09:00 AM IST candles each day to lock UPTREND / DOWNTREND."""
    by_day = {}
    for c in self.candles_5m:
      if 0 <= c["mins"] < SESSION_END_MINS:
        by_day.setdefault(c["date"], []).append(c)

    for d_str, bars in by_day.items():
      if len(bars) < 6:
        continue
      s_open = bars[0]["open"]
      s_close = bars[-1]["close"]
      s_high = max(b["high"] for b in bars)
      s_low = min(b["low"] for b in bars)
      s_range = max(s_high - s_low, 1e-9)
      s_mid = (s_high + s_low) / 2.0
      pct_move = ((s_close - s_open) / max(s_open, 1e-9)) * 100.0

      if s_close > s_open and s_close >= s_mid - 0.15 * s_range:
        trend = "UPTREND"
      elif s_close < s_open and s_close <= s_mid + 0.15 * s_range:
        trend = "DOWNTREND"
      else:
        trend = "SIDEWAYS"

      self.daily_sessions[d_str] = {
          "date": d_str,
          "open": s_open,
          "close": s_close,
          "high": s_high,
          "low": s_low,
          "mid": s_mid,
          "pct_move": pct_move,
          "trend": trend,
          "start_dt": bars[0]["dt_str"],
          "end_dt": bars[-1]["dt_str"],
      }

    if self.today_date in self.daily_sessions:
      self.today_session = self.daily_sessions[self.today_date]
    elif self.daily_sessions:
      self.today_session = self.daily_sessions[sorted(self.daily_sessions.keys())[-1]]

  def _is_still_valid(self, start_idx, side, sl, tp1):
    hit_tp1 = False
    for c in self.candles_5m[start_idx + 1 :]:
      if side == "BUY":
        if c["high"] >= tp1:
          hit_tp1 = True
        if c["low"] <= sl and not hit_tp1:
          return False
      else:
        if c["low"] <= tp1:
          hit_tp1 = True
        if c["high"] >= sl and not hit_tp1:
          return False
    return True

  def _get_htf_at_time(self, df_htf, dt_utc):
    if df_htf is None or len(df_htf) < 52:
      return 0
    sub = df_htf[df_htf.index < dt_utc]
    if len(sub) < 52:
      return 0
    e20 = sub["Close"].ewm(span=20, adjust=False).mean()
    e50 = sub["Close"].ewm(span=50, adjust=False).mean()
    c = float(sub["Close"].iloc[-1])
    o = float(sub["Open"].iloc[-1])
    v20 = float(e20.iloc[-1])
    v50 = float(e50.iloc[-1])
    if (c > v20 and v20 >= v50) or (c > o and c > v20 and c > v50):
      return 1
    if (c < v20 and v20 <= v50) or (c < o and c < v20 and c < v50):
      return -1
    return 0

  def _score_setup(self, c, side, htf_cnt, body_pct, wick_ratio, rr_tp2):
    sc = 40  # Session 00-09 Trend + BOS + Pullback + Retest core!
    reasons = ["00-09 BOS+Pullback+Retest"]

    if htf_cnt == 3:
      sc += 20
      reasons.append("3/3 HTF")
    elif htf_cnt == 2:
      sc += 14
      reasons.append("2/3 HTF")

    if (side == "BUY" and c["close"] > c["ema200"]) or (side == "SELL" and c["close"] < c["ema200"]):
      sc += 10
      reasons.append("EMA200✓")

    if wick_ratio >= 0.30:
      sc += 10
      reasons.append("Rejection Wick")
    if body_pct >= 0.45:
      sc += 6
      reasons.append("Strong Close")
    if c["vol_ratio"] >= 1.1:
      sc += 7
      reasons.append(f"Vol {c['vol_ratio']:.1f}x")
    if c["adx"] >= 20:
      sc += 4
      reasons.append(f"ADX {c['adx']:.0f}")
    if rr_tp2 >= 2.3:
      sc += 3

    sc = min(100, sc)
    grade = "A+ 🔥" if sc >= 80 else ("A ✅" if sc >= 68 else "B ⚡")
    return sc, grade, ", ".join(reasons)

  def calculate_and_scan(self):
    if any(df is None or df.empty for df in [self.df_1h, self.df_30m, self.df_15m, self.df_5m]):
      return

    self.t_15m = get_closed_htf_trend(self.df_15m)
    self.t_30m = get_closed_htf_trend(self.df_30m)
    self.t_1h = get_closed_htf_trend(self.df_1h)
    self.bull_htf_count = sum(1 for x in [self.t_15m, self.t_30m, self.t_1h] if x == 1)
    self.bear_htf_count = sum(1 for x in [self.t_15m, self.t_30m, self.t_1h] if x == -1)
    self.htf_is_bull = self.bull_htf_count >= self.min_mtf_agree and self.bear_htf_count == 0
    self.htf_is_bear = self.bear_htf_count >= self.min_mtf_agree and self.bull_htf_count == 0
    self.htf_conflict = (self.bull_htf_count > 0 and self.bear_htf_count > 0) or (
        self.bull_htf_count == 0 and self.bear_htf_count == 0
    )

    tr = np.maximum(
        self.df_5m["High"] - self.df_5m["Low"],
        np.maximum(
            abs(self.df_5m["High"] - self.df_5m["Close"].shift(1)),
            abs(self.df_5m["Low"] - self.df_5m["Close"].shift(1)),
        ),
    )
    atr_s = tr.rolling(14).mean()
    rsi_s = compute_rsi(self.df_5m["Close"], 14)
    adx_s = compute_adx(self.df_5m, 14)
    chop_s = compute_choppiness(self.df_5m, 14)
    ema20_s = self.df_5m["Close"].ewm(span=20, adjust=False).mean()
    ema50_s = self.df_5m["Close"].ewm(span=50, adjust=False).mean()
    ema200_s = self.df_5m["Close"].ewm(span=200, adjust=False).mean()
    vol_sma_s = self.df_5m["Volume"].rolling(20).mean()

    for idx, (dt_utc, r) in enumerate(self.df_5m.iterrows()):
      dt_ist = dt_utc.tz_convert(self.user_tz)
      cl = float(r["Close"])
      vol = float(r["Volume"])
      vavg = float(vol_sma_s.iloc[idx]) if not pd.isna(vol_sma_s.iloc[idx]) and vol_sma_s.iloc[idx] > 0 else max(vol, 1.0)
      self.candles_5m.append({
          "id": idx + 1,
          "time": dt_ist.strftime("%H:%M"),
          "date": dt_ist.strftime("%Y-%m-%d"),
          "dt_str": dt_ist.strftime("%Y-%m-%d %H:%M"),
          "dt_utc": dt_utc,
          "mins": dt_ist.hour * 60 + dt_ist.minute,
          "open": float(r["Open"]),
          "high": float(r["High"]),
          "low": float(r["Low"]),
          "close": cl,
          "volume": vol,
          "vol_ratio": vol / vavg if vavg > 0 else 1.0,
          "atr": float(atr_s.iloc[idx]) if not pd.isna(atr_s.iloc[idx]) else cl * 0.002,
          "rsi": float(rsi_s.iloc[idx]),
          "adx": float(adx_s.iloc[idx]),
          "chop": float(chop_s.iloc[idx]),
          "ema20": float(ema20_s.iloc[idx]),
          "ema50": float(ema50_s.iloc[idx]),
          "ema200": float(ema200_s.iloc[idx]),
      })

    if len(self.candles_5m) < 15:
      return

    self._build_00_09_sessions()
    if not self.today_session:
      self.stage_status = "00:00–09:00 DATA UNAVAILABLE"
      return

    day_counts = dict(self.saved_day_counts)
    last_signal_idx = -999
    active_scan_date = None

    # State machine for each day:
    # 0 = WAIT_BOS
    # 1 = BOS_DONE_WAIT_PULLBACK (wait for opposite-color pullback candle to BOS zone)
    # 2 = PULLBACK_RETEST_READY (wait for trend-color turn candle from BOS zone -> ENTRY!)
    state = 0
    bos_level = None
    bos_dt = None
    pullback_extreme = None
    pullback_dt = None

    closed_end_i = len(self.candles_5m) - 1
    start_i = max(6, closed_end_i - self.scan_window)

    for i in range(start_i, closed_end_i):
      c = self.candles_5m[i]
      c_date = c["date"]

      if c_date != active_scan_date:
        active_scan_date = c_date
        state = 0
        bos_level = bos_dt = pullback_extreme = pullback_dt = None

      # Wait until configured entry start (default 09:00 AM IST right after 00:00-09:00 closes)
      if c["mins"] < self.entry_start_mins:
        continue

      sess = self.daily_sessions.get(c_date)
      if not sess:
        continue

      s_trend = sess["trend"]
      if s_trend == "SIDEWAYS":
        continue

      cl, op, hi, lo, atr = c["close"], c["open"], c["high"], c["low"], c["atr"]
      dec = get_decimals(cl)
      is_green = cl > op
      is_red = cl < op
      c_range = max(hi - lo, 1e-9)
      body_pct = abs(cl - op) / c_range
      upper_wick = max(0.0, hi - max(op, cl))
      lower_wick = max(0.0, min(op, cl) - lo)

      h15 = self._get_htf_at_time(self.df_15m, c["dt_utc"])
      h30 = self._get_htf_at_time(self.df_30m, c["dt_utc"])
      h60 = self._get_htf_at_time(self.df_1h, c["dt_utc"])
      bull_cnt = sum(1 for x in [h15, h30, h60] if x == 1)
      bear_cnt = sum(1 for x in [h15, h30, h60] if x == -1)

      if self.use_chop_filter and (c["adx"] < self.min_adx or c["chop"] > self.max_chop):
        continue

      # ---------------------------------------------------
      # DOWNTREND: BOS below Low -> Green Pullback -> Retest Turn Red -> SELL
      # ---------------------------------------------------
      if s_trend == "DOWNTREND":
        if self.use_mtf_filter and not (bear_cnt >= self.min_mtf_agree and bull_cnt == 0):
          continue

        if state == 0:
          # Wait for closed RED candle breaking below 00:00–09:00 Low (BOS!)
          if is_red and body_pct >= self.min_body_disp and cl < sess["low"]:
            bos_level = sess["low"]
            bos_dt = c["dt_str"]
            pullback_extreme = hi
            state = 1
            if c_date == self.today_session["date"]:
              self.chart_markers.append((bos_dt, lo, "BOS ↓", "#ff5252", 18))

        elif state == 1:
          # Wait for GREEN pullback candle retracing UP to bos_level
          if hi > pullback_extreme:
            pullback_extreme = hi

          # Invalidate if price fully reclaims well above BOS level
          if cl > bos_level + 1.4 * atr:
            state = 0
            continue

          touched_bos = hi >= (bos_level - self.retest_pad_atr * atr)
          if is_green and touched_bos:
            pullback_extreme = hi
            pullback_dt = c["dt_str"]
            state = 2
            if c_date == self.today_session["date"]:
              self.chart_markers.append((pullback_dt, hi, "Green Pullback", "#76ff03", -18))

        elif state == 2:
          # Track highest wick during retest before turn-down candle
          if hi > pullback_extreme:
            pullback_extreme = hi

          # Invalidate if price runs too far above BOS level
          if cl > bos_level + 1.4 * atr:
            state = 0
            continue

          # Retest confirmation: CLOSED RED candle (or strong upper-wick pin rejection) turning DOWN!
          wick_ratio = upper_wick / c_range
          pin_sell = wick_ratio >= 0.42 and hi >= bos_level - self.retest_pad_atr * atr
          if (is_red or pin_sell) and cl <= bos_level + 0.25 * atr:
            rec_id = f"{self.asset_name}|{c_date}|{c['time']}|SELL"
            already = rec_id in self.saved_ids
            used = day_counts.get(c_date, 0)
            if (already or used < MAX_SIGNALS_PER_DAY_PER_ASSET) and (i - last_signal_idx >= MIN_COOLDOWN_BARS):
              sl = round(max(pullback_extreme, bos_level, hi) + self.sl_atr_mult * atr, dec)
              risk = max(sl - cl, 1e-9)
              tp1 = round(cl - 1.5 * risk, dec)
              tp2 = round(cl - 2.4 * risk, dec)
              tp3 = round(cl - 3.5 * risk, dec)
              rr_tp2 = round((cl - tp2) / risk, 2)
              score, grade, reasons = self._score_setup(c, "SELL", bear_cnt, body_pct, wick_ratio, rr_tp2)
              if score >= self.min_score and rr_tp2 >= self.min_rr and self._is_still_valid(i, "SELL", sl, tp1):
                qty = round((self.account_balance * (self.risk_pct / 100.0)) / risk, 4)
                self.signals.append({
                    "Asset": self.asset_name,
                    "Date": c_date,
                    "Time": f"{c['time']} IST",
                    "dt_str": c["dt_str"],
                    "Candle #": c["id"],
                    "Type": "SELL 🔴",
                    "Session_Trend": "DOWNTREND",
                    "BOS_Level": round(bos_level, dec),
                    "Grade": grade,
                    "Score": score,
                    "Setup": reasons,
                    "Entry": round(cl, dec),
                    "SL": sl,
                    "TP1": tp1,
                    "TP2": tp2,
                    "TP3": tp3,
                    "R:R (TP2)": f"1:{rr_tp2:.2f}",
                    "Qty (Risk)": qty,
                })
                if not already:
                  day_counts[c_date] = used + 1
                last_signal_idx = i
                # Reset to wait for next pullback/retest cycle (allows Signal #2 later)
                state = 1

      # ---------------------------------------------------
      # UPTREND: BOS above High -> Red Pullback -> Retest Turn Green -> BUY
      # ---------------------------------------------------
      elif s_trend == "UPTREND":
        if self.use_mtf_filter and not (bull_cnt >= self.min_mtf_agree and bear_cnt == 0):
          continue

        if state == 0:
          # Wait for closed GREEN candle breaking above 00:00–09:00 High (BOS!)
          if is_green and body_pct >= self.min_body_disp and cl > sess["high"]:
            bos_level = sess["high"]
            bos_dt = c["dt_str"]
            pullback_extreme = lo
            state = 1
            if c_date == self.today_session["date"]:
              self.chart_markers.append((bos_dt, hi, "BOS ↑", "#00e676", -18))

        elif state == 1:
          if lo < pullback_extreme:
            pullback_extreme = lo

          if cl < bos_level - 1.4 * atr:
            state = 0
            continue

          touched_bos = lo <= (bos_level + self.retest_pad_atr * atr)
          if is_red and touched_bos:
            pullback_extreme = lo
            pullback_dt = c["dt_str"]
            state = 2
            if c_date == self.today_session["date"]:
              self.chart_markers.append((pullback_dt, lo, "Red Pullback", "#ff4081", 18))

        elif state == 2:
          if lo < pullback_extreme:
            pullback_extreme = lo

          if cl < bos_level - 1.4 * atr:
            state = 0
            continue

          wick_ratio = lower_wick / c_range
          pin_buy = wick_ratio >= 0.42 and lo <= bos_level + self.retest_pad_atr * atr
          if (is_green or pin_buy) and cl >= bos_level - 0.25 * atr:
            rec_id = f"{self.asset_name}|{c_date}|{c['time']}|BUY"
            already = rec_id in self.saved_ids
            used = day_counts.get(c_date, 0)
            if (already or used < MAX_SIGNALS_PER_DAY_PER_ASSET) and (i - last_signal_idx >= MIN_COOLDOWN_BARS):
              sl = round(min(pullback_extreme, bos_level, lo) - self.sl_atr_mult * atr, dec)
              risk = max(cl - sl, 1e-9)
              tp1 = round(cl + 1.5 * risk, dec)
              tp2 = round(cl + 2.4 * risk, dec)
              tp3 = round(cl + 3.5 * risk, dec)
              rr_tp2 = round((tp2 - cl) / risk, 2)
              score, grade, reasons = self._score_setup(c, "BUY", bull_cnt, body_pct, wick_ratio, rr_tp2)
              if score >= self.min_score and rr_tp2 >= self.min_rr and self._is_still_valid(i, "BUY", sl, tp1):
                qty = round((self.account_balance * (self.risk_pct / 100.0)) / risk, 4)
                self.signals.append({
                    "Asset": self.asset_name,
                    "Date": c_date,
                    "Time": f"{c['time']} IST",
                    "dt_str": c["dt_str"],
                    "Candle #": c["id"],
                    "Type": "BUY 🟢",
                    "Session_Trend": "UPTREND",
                    "BOS_Level": round(bos_level, dec),
                    "Grade": grade,
                    "Score": score,
                    "Setup": reasons,
                    "Entry": round(cl, dec),
                    "SL": sl,
                    "TP1": tp1,
                    "TP2": tp2,
                    "TP3": tp3,
                    "R:R (TP2)": f"1:{rr_tp2:.2f}",
                    "Qty (Risk)": qty,
                })
                if not already:
                  day_counts[c_date] = used + 1
                last_signal_idx = i
                state = 1

    # Live status
    self.active_bos_level = bos_level
    self.active_bos_side = self.today_session["trend"]
    lc = self.candles_5m[-2]
    self.is_confusing = self.use_chop_filter and (lc["adx"] < self.min_adx or lc["chop"] > self.max_chop)
    self.today_signal_count = day_counts.get(self.today_date, 0)

    if self.now_ist.hour * 60 + self.now_ist.minute < self.entry_start_mins:
      self.stage_status = "WAIT 09:00 AM IST ⏰"
    elif self.today_signal_count >= MAX_SIGNALS_PER_DAY_PER_ASSET:
      self.stage_status = "DAILY LIMIT HIT (2/2) 🔒"
    elif self.today_session["trend"] == "SIDEWAYS":
      self.stage_status = "00-09 SIDEWAYS (NO TRADE) 🚫"
    elif self.is_confusing:
      self.stage_status = "CHOPPY (ADX/CHOP BLOCK) 🚫"
    elif state == 0:
      self.stage_status = (
          "DOWNTREND: WAIT BOS BELOW LOW ⏳"
          if self.today_session["trend"] == "DOWNTREND"
          else "UPTREND: WAIT BOS ABOVE HIGH ⏳"
      )
    elif state == 1:
      self.stage_status = (
          "BOS ↓ DONE: WAIT GREEN PULLBACK ↩"
          if self.today_session["trend"] == "DOWNTREND"
          else "BOS ↑ DONE: WAIT RED PULLBACK ↩"
      )
    else:
      self.stage_status = (
          "RETEST READY: WAIT TURN RED (SELL) 🎯"
          if self.today_session["trend"] == "DOWNTREND"
          else "RETEST READY: WAIT TURN GREEN (BUY) 🎯"
      )

    self.signals.sort(key=lambda x: x["Candle #"])


# ---------------------------------------------------------
# TRADINGVIEW-STYLE INTERACTIVE CHART (PLOTLY)
# ---------------------------------------------------------
def render_tradingview_chart(engine, selected_asset, dec):
  plot_candles = engine.candles_5m[-200:]
  df_plot = pd.DataFrame(plot_candles)
  curr_p = plot_candles[-1]["close"]
  min_dt = plot_candles[0]["dt_str"]
  sess = engine.today_session

  if HAS_PLOTLY:
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.02, row_heights=[0.82, 0.18])
    fig.add_trace(
        go.Candlestick(
            x=df_plot["dt_str"],
            open=df_plot["open"],
            high=df_plot["high"],
            low=df_plot["low"],
            close=df_plot["close"],
            increasing_line_color="#26a69a",
            increasing_fillcolor="#26a69a",
            decreasing_line_color="#ef5350",
            decreasing_fillcolor="#ef5350",
            name=selected_asset,
        ),
        row=1,
        col=1,
    )
    fig.add_trace(go.Scatter(x=df_plot["dt_str"], y=df_plot["ema20"], mode="lines", line=dict(color="#00e5ff", width=1), name="EMA 20"), row=1, col=1)
    fig.add_trace(go.Scatter(x=df_plot["dt_str"], y=df_plot["ema50"], mode="lines", line=dict(color="#ffab00", width=1.1), name="EMA 50"), row=1, col=1)
    fig.add_trace(go.Scatter(x=df_plot["dt_str"], y=df_plot["ema200"], mode="lines", line=dict(color="#b388ff", width=1.6), name="EMA 200"), row=1, col=1)

    vol_cols = ["rgba(38,166,154,0.45)" if cl >= op else "rgba(239,83,80,0.45)" for op, cl in zip(df_plot["open"], df_plot["close"])]
    fig.add_trace(go.Bar(x=df_plot["dt_str"], y=df_plot["volume"], marker_color=vol_cols, name="Volume", showlegend=False), row=2, col=1)

    if sess:
      box_col = "rgba(255, 82, 82, 0.10)" if sess["trend"] == "DOWNTREND" else ("rgba(0, 230, 118, 0.10)" if sess["trend"] == "UPTREND" else "rgba(255, 193, 7, 0.08)")
      fig.add_hrect(
          y0=sess["low"],
          y1=sess["high"],
          fillcolor=box_col,
          line_width=0,
          annotation_text=f"00:00–09:00 IST ({sess['trend']} {sess['pct_move']:+.2f}%)",
          annotation_position="top left",
          annotation_font_color="white",
          annotation_font_size=10,
          row=1,
          col=1,
      )
      fig.add_hline(y=sess["high"], line_dash="dashdot", line_color="#00e676", line_width=1.6, annotation_text=f"00–09 High (BUY BOS): {sess['high']:.{dec}f}", annotation_position="top right", annotation_font_color="#00e676", row=1, col=1)
      fig.add_hline(y=sess["low"], line_dash="dashdot", line_color="#ff5252", line_width=1.6, annotation_text=f"00–09 Low (SELL BOS): {sess['low']:.{dec}f}", annotation_position="bottom right", annotation_font_color="#ff5252", row=1, col=1)

    live_col = "#26a69a" if curr_p >= plot_candles[-1]["open"] else "#ef5350"
    fig.add_hline(y=curr_p, line_dash="dot", line_color=live_col, line_width=1.2, annotation_text=f"LIVE {curr_p:.{dec}f}", annotation_position="right", annotation_bgcolor=live_col, annotation_font_color="white", annotation_font_size=11, row=1, col=1)

    for dt_s, price, lbl, col, y_off in engine.chart_markers:
      if dt_s >= min_dt:
        fig.add_annotation(x=dt_s, y=price, text=lbl, showarrow=True, arrowhead=2, arrowcolor=col, ay=y_off, font=dict(color=col, size=10), row=1, col=1)

    for sig in engine.signals:
      if sig["dt_str"] < min_dt:
        continue
      is_b = "BUY" in sig["Type"]
      badge_col = "#00c853" if is_b else "#d50000"
      fig.add_annotation(
          x=sig["dt_str"],
          y=sig["Entry"],
          text=f"<b>{'BUY' if is_b else 'SELL'} RETEST @ {sig['Entry']:.{dec}f}</b>",
          showarrow=True,
          arrowhead=2,
          arrowcolor=badge_col,
          ay=28 if is_b else -28,
          bgcolor=badge_col,
          bordercolor="white",
          borderwidth=1,
          font=dict(color="white", size=10),
          row=1,
          col=1,
      )
      fig.add_hline(y=sig["SL"], line_dash="dot", line_color="#ff5252", line_width=1.0, annotation_text=f"SL: {sig['SL']:.{dec}f}", annotation_position="bottom right", annotation_font_color="#ff5252", row=1, col=1)
      fig.add_hline(y=sig["TP1"], line_dash="dot", line_color="#69f0ae", line_width=1.0, annotation_text=f"TP1: {sig['TP1']:.{dec}f}", annotation_position="top right", annotation_font_color="#69f0ae", row=1, col=1)

    fig.update_layout(
        title=f"{selected_asset} 5m — {engine.feed_symbol} | {engine.stage_status}",
        template="plotly_dark",
        paper_bgcolor="#131722",
        plot_bgcolor="#131722",
        height=660,
        margin=dict(l=15, r=70, t=48, b=20),
        xaxis_rangeslider_visible=False,
        hovermode="x unified",
        dragmode="pan",
    )
    fig.update_xaxes(showgrid=True, gridcolor="#1e222d", type="category", nticks=12)
    fig.update_yaxes(side="right", showgrid=True, gridcolor="#1e222d", row=1, col=1)
    fig.update_yaxes(side="right", showgrid=False, row=2, col=1)
    st.plotly_chart(fig, use_container_width=True, config={"scrollZoom": True, "displaylogo": False})
  else:
    st.warning("⚠️ Interactive chart ke liye `requirements.txt` mein `plotly` add karo.")


# ---------------------------------------------------------
# SCAN ALL 4 ASSETS IN PARALLEL
# ---------------------------------------------------------
engines = {}
active_signals = []
history_records = load_history()


def _scan_one(asset_name):
  saved_counts, saved_ids = get_daily_record_counts(history_records, asset_name)
  feed_sym, df_1h, df_30m, df_15m, df_5m = fetch_asset_data(asset_name)
  if all(x is not None for x in [df_1h, df_30m, df_15m, df_5m]):
    eng = ProSMCEngineV8(
        asset_name=asset_name,
        feed_symbol=feed_sym,
        df_1h=df_1h,
        df_30m=df_30m,
        df_15m=df_15m,
        df_5m=df_5m,
        saved_day_counts=saved_counts,
        saved_ids=saved_ids,
        entry_start_mins=entry_start_mins,
        use_mtf_filter=use_mtf_filter,
        min_mtf_agree=min_mtf_agree,
        use_chop_filter=use_chop_filter,
        min_adx=min_adx,
        max_chop=max_chop,
        retest_pad_atr=retest_pad_atr,
        sl_atr_mult=sl_atr_mult,
        min_body_disp=min_body_disp,
        min_score=min_score,
        min_rr=min_rr,
        scan_window=scan_lookback_bars,
        account_balance=account_balance,
        risk_pct=risk_pct,
    )
    eng.calculate_and_scan()
    return asset_name, eng
  return asset_name, None


with st.spinner("⚡ Fetching Live Delta Data (5m, 15m, 30m, 1H) for BTC, GOLD, SOL, ETH..."):
  with ThreadPoolExecutor(max_workers=4) as pool:
    for fut in as_completed([pool.submit(_scan_one, n) for n in ASSETS_4]):
      name, eng = fut.result()
      if eng and eng.candles_5m:
        engines[name] = eng
        active_signals.extend(eng.signals)
        history_records = update_history(history_records, name, eng.signals, eng.candles_5m)

save_history(history_records)

# ---------------------------------------------------------
# TOP METRICS + LIVE 00:00–09:00 TREND CARDS
# ---------------------------------------------------------
closed_trades = [r for r in history_records if r.get("Status") != "OPEN ⏳"]
wins = [r for r in closed_trades if "TP" in r.get("Status", "")]
win_rate = (len(wins) / len(closed_trades) * 100.0) if closed_trades else 0.0

k1, k2, k3, k4 = st.columns(4)
k1.metric("Active Pro V8 Signals", len(active_signals))
k2.metric("Saved Total Trades", len(history_records))
k3.metric("Historical Win Rate", f"{win_rate:.1f}%" if closed_trades else "N/A")
k4.metric("Session Window", "00:00–09:00 AM IST")

st.markdown("#### 🛡️ Live 4-Asset 00:00–09:00 Trend & BOS/Retest Stage")
q_cols = st.columns(4)
for idx, asset in enumerate(ASSETS_4):
  eng = engines.get(asset)
  if eng and eng.today_session:
    sess = eng.today_session
    p_live = eng.candles_5m[-1]["close"]
    lc = eng.candles_5m[-2]
    tr_icon = "🔴 DOWN" if sess["trend"] == "DOWNTREND" else ("🟢 UP" if sess["trend"] == "UPTREND" else "🟡 FLAT")
    q_cols[idx].metric(
        label=f"{asset} ({eng.today_signal_count}/{MAX_SIGNALS_PER_DAY_PER_ASSET}) | {tr_icon}",
        value=f"{p_live:.{get_decimals(p_live)}f}",
        delta=f"00–09: {sess['pct_move']:+.2f}% | 15m:{tf_badge(eng.t_15m)} 1H:{tf_badge(eng.t_1h)}",
        delta_color="off",
    )
    q_cols[idx].caption(f"{eng.stage_status} | ADX {lc['adx']:.1f} | CHOP {lc['chop']:.1f}")
  else:
    q_cols[idx].metric(label=asset, value="Offline", delta="Feed Error", delta_color="off")

st.subheader("🔥 Live 4-Asset Delta Pro V8 Sniper Signals (BOS → Pullback → Retest)")
if active_signals:
  st.dataframe(pd.DataFrame(active_signals).drop(columns=["dt_str"], errors="ignore"), use_container_width=True)
else:
  st.info(
      "ℹ️ Abhi BTC, GOLD (XAUTUSD), SOL ya ETH mein **00:00–09:00 Trend → BOS → Pullback Candle → Retest Turn** "
      "setup complete nahi hua hai."
  )

st.markdown("---")
st.subheader("📊 Live TradingView-Style Chart Inspector (Delta Pro V8)")
selected_asset = st.selectbox("🔍 Select Asset", options=ASSETS_4, index=0)
engine = engines.get(selected_asset)

if engine and engine.candles_5m and engine.today_session:
  sess = engine.today_session
  curr_c = engine.candles_5m[-2]
  curr_p = engine.candles_5m[-1]["close"]
  dec = get_decimals(curr_p)
  c1, c2, c3, c4 = st.columns(4)
  c1.metric(f"{selected_asset} — {engine.feed_symbol}", f"{curr_p:.{dec}f}")
  c2.metric(f"00:00–09:00 Low – High ({sess['date']})", f"{sess['low']:.{dec}f} – {sess['high']:.{dec}f}")
  c3.metric("00–09 Trend", f"{sess['trend']} ({sess['pct_move']:+.2f}%)")
  c4.metric("ADX / CHOP / RSI", f"{curr_c['adx']:.1f} / {curr_c['chop']:.1f} / {curr_c['rsi']:.1f}")
  render_tradingview_chart(engine, selected_asset, dec)
else:
  st.error(f"{selected_asset} data fetch failed or 00:00–09:00 session data unavailable.")

if history_records:
  st.markdown("### 📜 4-Asset Delta Pro V8 Trade History (Saved)")
  st.dataframe(pd.DataFrame(history_records).drop(columns=["id"], errors="ignore"), use_container_width=True)
