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
# STREAMLIT PAGE CONFIGURATION (V7: 20-ASSET BREADTH + 09:30/09:45 BOS/RETEST)
# ---------------------------------------------------------
st.set_page_config(
    page_title="TWT Delta Pro V7 — 20-Asset Breadth + 01:30 4H + ORB BOS",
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
st_autorefresh(interval=15000, key="twt_delta_v7_refresh")

st.title("⚡ TRADE WITH TUCKYAA — Delta Pro V7 (20-Asset Breadth + ORB BOS/Retest)")

# TRADABLE SNIPER ASSETS (STRICTLY ONLY 4)
ASSET_CONFIG = {
    "BTC/USDT": {"delta": "BTCUSD", "ccxt": ["BTC/USDT:USDT", "BTC/USDT"]},
    "GOLD (XAUTUSD)": {"delta": "XAUTUSD", "ccxt": ["XAUT/USDT:USDT", "XAUT/USDT", "PAXG/USDT"]},
    "SOL/USDT": {"delta": "SOLUSD", "ccxt": ["SOL/USDT:USDT", "SOL/USDT"]},
    "ETH/USDT": {"delta": "ETHUSD", "ccxt": ["ETH/USDT:USDT", "ETH/USDT"]},
}
ASSETS_4 = list(ASSET_CONFIG.keys())

# 20-ASSET MARKET BREADTH SCANNER (DATA ONLY — NOT ADDED AS TRADE SIGNALS)
BREADTH_20_ASSETS = [
    ("BTC", "BTCUSD", "BTC/USDT"),
    ("ETH", "ETHUSD", "ETH/USDT"),
    ("SOL", "SOLUSD", "SOL/USDT"),
    ("GOLD", "XAUTUSD", "XAUT/USDT"),
    ("LINK", "LINKUSD", "LINK/USDT"),
    ("XRP", "XRPUSD", "XRP/USDT"),
    ("BNB", "BNBUSD", "BNB/USDT"),
    ("ADA", "ADAUSD", "ADA/USDT"),
    ("AVAX", "AVAXUSD", "AVAX/USDT"),
    ("DOGE", "DOGEUSD", "DOGE/USDT"),
    ("DOT", "DOTUSD", "DOT/USDT"),
    ("LTC", "LTCUSD", "LTC/USDT"),
    ("UNI", "UNIUSD", "UNI/USDT"),
    ("ATOM", "ATOMUSD", "ATOM/USDT"),
    ("AAVE", "AAVEUSD", "AAVE/USDT"),
    ("NEAR", "NEARUSD", "NEAR/USDT"),
    ("ARB", "ARBUSD", "ARB/USDT"),
    ("SUI", "SUIUSD", "SUI/USDT"),
    ("BCH", "BCHUSD", "BCH/USDT"),
    ("POL", "POLUSD", "POL/USDT"),
]
BREADTH_TFS = ["15m", "30m", "1h", "4h", "1d"]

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
    "1d": 24 * 60 * 60,
}

MAX_SIGNALS_PER_DAY_PER_ASSET = 2
MIN_COOLDOWN_BARS = 8
ENTRY_START_MINS = 9 * 60 + 45  # Strictly AFTER 09:45 AM IST
IST_TZ = ZoneInfo("Asia/Kolkata")
HISTORY_FILE = Path("smc_delta_v7_history.json")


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


def compute_macd(series, fast=12, slow=26, signal=9):
  ema_fast = series.ewm(span=fast, adjust=False).mean()
  ema_slow = series.ewm(span=slow, adjust=False).mean()
  macd_line = ema_fast - ema_slow
  signal_line = macd_line.ewm(span=signal, adjust=False).mean()
  return macd_line, signal_line, macd_line - signal_line


def compute_adx(df, period=14):
  high, low, close = df["High"], df["Low"], df["Close"]
  up_move, down_move = high.diff(), -low.diff()
  plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
  minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
  tr = pd.concat([high - low, (high - close.shift(1)).abs(), (low - close.shift(1)).abs()], axis=1).max(axis=1)
  atr = tr.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
  plus_di = 100.0 * pd.Series(plus_dm, index=df.index).ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean() / atr.replace(0, np.nan)
  minus_di = 100.0 * pd.Series(minus_dm, index=df.index).ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean() / atr.replace(0, np.nan)
  dx = (100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)).fillna(0.0)
  return dx.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean().fillna(0.0)


def compute_choppiness(df, period=14):
  high, low, close = df["High"], df["Low"], df["Close"]
  tr = pd.concat([high - low, (high - close.shift(1)).abs(), (low - close.shift(1)).abs()], axis=1).max(axis=1)
  tr_sum = tr.rolling(period).sum()
  rng = (high.rolling(period).max() - low.rolling(period).min()).replace(0, np.nan)
  return (100.0 * np.log10((tr_sum / rng).clip(lower=1e-9)) / np.log10(period)).fillna(50.0)


def get_closed_htf_trend(df_htf):
  if df_htf is None or len(df_htf) < 55:
    return 0
  ema20 = df_htf["Close"].ewm(span=20, adjust=False).mean()
  ema50 = df_htf["Close"].ewm(span=50, adjust=False).mean()
  c, o = float(df_htf["Close"].iloc[-2]), float(df_htf["Open"].iloc[-2])
  e20, e50 = float(ema20.iloc[-2]), float(ema50.iloc[-2])
  if (c > e20 and e20 >= e50) or (c > o and c > e20 and c > e50):
    return 1
  if (c < e20 and e20 <= e50) or (c < o and c < e20 and c < e50):
    return -1
  return 0


def tf_badge(val):
  return "BULL ▲" if val == 1 else ("BEAR ▼" if val == -1 else "FLAT ●")


# ---------------------------------------------------------
# PERSISTENT HISTORY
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
          "Mode": sig.get("Mode", "TREND"),
          "ORB_Bias": sig.get("ORB_Bias", "N/A"),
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
    sl, tp1, tp2, tp3 = float(rec["SL"]), float(rec["TP1"]), float(rec["TP2"]), float(rec["TP3"])
    sig_key = f"{rec.get('Date', '')} {str(rec.get('Time', '')).replace(' IST', '')}"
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
    ns = "TP3 HIT ✅" if rec["TP3_Hit"] else ("TP2 HIT ✅" if rec["TP2_Hit"] else ("TP1 HIT (SL→BE) ✅" if rec["TP1_Hit"] else ("SL HIT ❌" if rec["SL_Hit"] else "OPEN ⏳")))
    if rec.get("Status") != ns:
      rec["Status"] = ns
      changed = True

  return list(by_id.values()) if changed else records


# ---------------------------------------------------------
# SIDEBAR CONFIGURATION
# ---------------------------------------------------------
st.sidebar.markdown("### ⚙️ Delta Pro V7 Sniper Settings")
st.sidebar.markdown("---")

st.sidebar.success(
    "🔒 Locked V7 Rules:\n"
    "• Anchor: 01:30 AM IST 4H High & Low\n"
    "• Entry Window: Strictly AFTER 09:45 AM IST\n"
    "• ORB Direction: 09:30 High / 09:45 Low → Retest → BOS\n"
    "• Breadth: 20-Asset Scanner (15m/30m/1H/4H/1D) Data-Only\n"
    "• Trade Assets: ONLY BTC, GOLD, SOL, ETH (Max 2/Day)\n"
    "• Filters: MACD+RSI, ADX/CHOP Shield, Closed 5m Only"
)

entry_mode = st.sidebar.selectbox("🎯 Entry Mode", ["Smart Dual (Auto)", "Trend Continuation Only", "Reversal Sweep Only"], index=0)
require_breadth = st.sidebar.checkbox("🌐 Require 20-Asset Breadth Bias Agreement", value=True)
breadth_pct_thresh = st.sidebar.slider("🌐 Min Green/Red % Across 20 Assets", 52, 75, 58, 2)
require_orb_bos = st.sidebar.checkbox("🧭 Require 09:30/09:45 Break → Retest → BOS", value=True)
use_macd_rsi_filter = st.sidebar.checkbox("📈 Require MACD + RSI Momentum Confirmation", value=True)
use_mtf_filter = st.sidebar.checkbox("📊 Block Trades Against 15m/30m/1H Trend", value=True)
min_mtf_agree = st.sidebar.slider("Min Agreeing HTFs (out of 3)", 1, 3, 2)
use_chop_filter = st.sidebar.checkbox("🛡️ No Trade When Market Is Choppy/Confusing", value=True)
min_adx = st.sidebar.slider("💪 Min ADX Strength", 10.0, 35.0, 18.0, 1.0)
max_chop = st.sidebar.slider("🌀 Max Choppiness Index", 45.0, 75.0, 61.8, 0.5)
sl_atr_mult = st.sidebar.slider("🛡️ SL Structural Buffer (ATR)", 0.5, 2.0, 1.0, 0.1)
require_prev_zone = st.sidebar.checkbox("🧱 Require Prev Demand/Supply Zone", value=False)
require_sweep_before_entry = st.sidebar.checkbox("🦈 Require Liquidity Sweep (Reversal Mode)", value=True)
min_body_disp = st.sidebar.slider("⚡ Min Displacement Body %", 0.25, 0.75, 0.45, 0.05)
max_chase_atr = st.sidebar.slider("🚫 Anti-Chase Max Candle (ATR)", 1.0, 3.0, 1.8, 0.1)
min_score = st.sidebar.slider("🎯 Min Confluence Score (0-100)", 40, 95, 62, 5)
min_rr = st.sidebar.slider("⚖️ Min R:R to TP2", 1.25, 4.0, 1.75, 0.25)
scan_lookback_bars = st.sidebar.slider("🕒 Scan Window (5m bars)", 80, 300, 220, 12)

st.sidebar.markdown("---")
st.sidebar.markdown("### 💰 Position Sizing Calculator")
account_balance = st.sidebar.number_input("Account Balance (USDT)", min_value=100.0, value=1000.0, step=100.0)
risk_pct = st.sidebar.slider("Risk per Trade (%)", min_value=0.25, max_value=5.0, value=1.0, step=0.25)

if st.sidebar.button("🗑️ Clear Saved History"):
  save_history([])
  st.rerun()


# ---------------------------------------------------------
# DATA FETCHING (DELTA LIVE + CCXT FALLBACK)
# ---------------------------------------------------------
def _fetch_delta_ohlcv(base_url, symbol, resolution, limit, min_rows=20):
  end_ts = int(datetime.now(timezone.utc).timestamp())
  start_ts = end_ts - (limit * RESOLUTION_SECONDS[resolution])
  resp = requests.get(
      base_url,
      params={"resolution": resolution, "symbol": symbol, "start": str(start_ts), "end": str(end_ts)},
      headers={"Accept": "application/json", "User-Agent": "Mozilla/5.0"},
      timeout=10,
  )
  if resp.status_code != 200:
    return None
  rows = resp.json().get("result") if isinstance(resp.json(), dict) else None
  if not rows or len(rows) < min_rows:
    return None
  df = pd.DataFrame(rows)
  df["timestamp"] = pd.to_datetime(df["time"], unit="s", utc=True)
  df = df.rename(columns={"open": "Open", "high": "High", "low": "Low", "close": "Close", "volume": "Volume"})
  for col in ["Open", "High", "Low", "Close", "Volume"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")
  return df.dropna(subset=["Open", "High", "Low", "Close"]).set_index("timestamp").sort_index()[["Open", "High", "Low", "Close", "Volume"]]


@st.cache_data(ttl=12)
def fetch_asset_data(asset_name):
  cfg = ASSET_CONFIG[asset_name]
  delta_sym = cfg["delta"]
  for label, base_url in DELTA_BASE_URLS:
    try:
      df_4h = _fetch_delta_ohlcv(base_url, delta_sym, "4h", 90)
      df_1h = _fetch_delta_ohlcv(base_url, delta_sym, "1h", 168)
      df_30m = _fetch_delta_ohlcv(base_url, delta_sym, "30m", 160)
      df_15m = _fetch_delta_ohlcv(base_url, delta_sym, "15m", 240)
      df_5m = _fetch_delta_ohlcv(base_url, delta_sym, "5m", 450)
      if all(x is not None for x in [df_4h, df_1h, df_30m, df_15m, df_5m]):
        return f"{label} ({delta_sym})", df_4h, df_1h, df_30m, df_15m, df_5m
    except Exception:
      continue
  for sym in cfg["ccxt"]:
    for ex_name, ex_cls in [("Bybit", ccxt.bybit), ("OKX", ccxt.okx), ("Binance", ccxt.binance)]:
      try:
        ex = ex_cls({"enableRateLimit": True, "timeout": 12000})
        ex.load_markets()
        if sym in ex.markets:
          def to_df(rows):
            df = pd.DataFrame(rows, columns=["timestamp", "Open", "High", "Low", "Close", "Volume"])
            df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
            return df.set_index("timestamp").sort_index()
          o4h, o1h = ex.fetch_ohlcv(sym, "4h", limit=90), ex.fetch_ohlcv(sym, "1h", limit=168)
          o30m, o15m, o5m = ex.fetch_ohlcv(sym, "30m", limit=160), ex.fetch_ohlcv(sym, "15m", limit=240), ex.fetch_ohlcv(sym, "5m", limit=450)
          if all([o4h, o1h, o30m, o15m, o5m]):
            return f"{ex_name} ({sym})", to_df(o4h), to_df(o1h), to_df(o30m), to_df(o15m), to_df(o5m)
      except Exception:
        continue
  return None, None, None, None, None, None


# ---------------------------------------------------------
# 20-ASSET MARKET BREADTH SCANNER (15m / 30m / 1H / 4H / 1D)
# ---------------------------------------------------------
def _fetch_one_breadth(item):
  label, delta_sym, ccxt_sym = item
  row = {"Asset": label}
  green_cnt = 0
  red_cnt = 0
  total_cnt = 0

  for tf in BREADTH_TFS:
    df = None
    for _, base_url in DELTA_BASE_URLS:
      try:
        df = _fetch_delta_ohlcv(base_url, delta_sym, tf, 4, min_rows=2)
        if df is not None:
          break
      except Exception:
        continue
    if df is None:
      try:
        ex = ccxt.bybit({"enableRateLimit": False, "timeout": 8000})
        rows = ex.fetch_ohlcv(ccxt_sym, tf, limit=4)
        if rows and len(rows) >= 2:
          df = pd.DataFrame(rows, columns=["timestamp", "Open", "High", "Low", "Close", "Volume"])
      except Exception:
        df = None

    if df is not None and len(df) >= 2:
      c_last = float(df["Close"].iloc[-1])
      o_last = float(df["Open"].iloc[-1])
      if c_last > o_last:
        row[tf.upper()] = "🟢"
        green_cnt += 1
      elif c_last < o_last:
        row[tf.upper()] = "🔴"
        red_cnt += 1
      else:
        row[tf.upper()] = "⚪"
      total_cnt += 1
    else:
      row[tf.upper()] = "—"

  row["Score"] = f"{green_cnt}G / {red_cnt}R"
  row["Bias"] = "BUY 🟢" if green_cnt > red_cnt else ("SELL 🔴" if red_cnt > green_cnt else "MIXED 🟡")
  return row, green_cnt, red_cnt, total_cnt


@st.cache_data(ttl=60)
def fetch_20_asset_breadth(thresh_pct=58):
  rows = []
  total_g = total_r = total_all = 0
  with ThreadPoolExecutor(max_workers=8) as pool:
    futs = [pool.submit(_fetch_one_breadth, it) for it in BREADTH_20_ASSETS]
    for f in as_completed(futs):
      r, g, rd, tot = f.result()
      rows.append(r)
      total_g += g
      total_r += rd
      total_all += tot

  order = {it[0]: idx for idx, it in enumerate(BREADTH_20_ASSETS)}
  rows.sort(key=lambda x: order.get(x["Asset"], 99))

  g_pct = (total_g / total_all * 100.0) if total_all > 0 else 50.0
  r_pct = (total_r / total_all * 100.0) if total_all > 0 else 50.0

  if g_pct >= thresh_pct:
    bias = "BUY"
  elif r_pct >= thresh_pct:
    bias = "SELL"
  else:
    bias = "MIXED"

  return {
      "rows": rows,
      "green": total_g,
      "red": total_r,
      "total": total_all,
      "green_pct": g_pct,
      "red_pct": r_pct,
      "bias": bias,
      "checked_at": datetime.now(IST_TZ).strftime("%H:%M IST"),
  }


# ---------------------------------------------------------
# PRO V7 ENGINE
# ---------------------------------------------------------
class ProSMCEngineV7:

  def __init__(
      self,
      asset_name,
      feed_symbol,
      df_4h,
      df_1h,
      df_30m,
      df_15m,
      df_5m,
      saved_day_counts,
      saved_ids,
      breadth_info,
      require_breadth=True,
      entry_mode="Smart Dual (Auto)",
      require_orb_bos=True,
      use_macd_rsi_filter=True,
      use_mtf_filter=True,
      min_mtf_agree=2,
      use_chop_filter=True,
      min_adx=18.0,
      max_chop=61.8,
      sl_atr_mult=1.0,
      require_prev_zone=False,
      require_sweep=True,
      min_body_disp=0.45,
      max_chase_atr=1.8,
      min_score=62,
      min_rr=1.75,
      scan_window=220,
      account_balance=1000.0,
      risk_pct=1.0,
  ):
    self.asset_name = asset_name
    self.feed_symbol = feed_symbol
    self.df_4h = df_4h
    self.df_1h = df_1h
    self.df_30m = df_30m
    self.df_15m = df_15m
    self.df_5m = df_5m
    self.user_tz = IST_TZ

    self.saved_day_counts = dict(saved_day_counts)
    self.saved_ids = set(saved_ids)
    self.breadth_info = breadth_info
    self.require_breadth = require_breadth
    self.entry_mode = entry_mode
    self.require_orb_bos = require_orb_bos
    self.use_macd_rsi_filter = use_macd_rsi_filter
    self.use_mtf_filter = use_mtf_filter
    self.min_mtf_agree = min_mtf_agree
    self.use_chop_filter = use_chop_filter
    self.min_adx = min_adx
    self.max_chop = max_chop
    self.sl_atr_mult = sl_atr_mult
    self.require_prev_zone = require_prev_zone
    self.require_sweep = require_sweep
    self.min_body_disp = min_body_disp
    self.max_chase_atr = max_chase_atr
    self.min_score = min_score
    self.min_rr = min_rr
    self.scan_window = scan_window
    self.account_balance = account_balance
    self.risk_pct = risk_pct

    self.candles_5m = []
    self.signals = []
    self.daily_130_anchors = {}
    self.anchor_130_high = None
    self.anchor_130_low = None
    self.anchor_130_date = None

    self.daily_orb_levels = {}
    self.orb_930_high = None
    self.orb_945_low = None
    self.orb_bias = "WAIT"
    self.orb_stage_txt = "WAIT BREAK"

    self.t_15m = self.t_30m = self.t_1h = 0
    self.bull_htf_count = self.bear_htf_count = 0
    self.htf_is_bull = self.htf_is_bear = False
    self.htf_conflict = True
    self.is_confusing = False
    self.market_regime = "NEUTRAL"

    self.prev_demand_zones = []
    self.prev_supply_zones = []
    self.active_bull_fvg = None
    self.active_bear_fvg = None
    self.chart_markers = []
    self.ote_boxes = []
    self.entry_start_dt = None
    self.stage_status = "WAITING"
    self.now_ist = datetime.now(self.user_tz)
    self.today_date = self.now_ist.strftime("%Y-%m-%d")
    self.today_signal_count = self.saved_day_counts.get(self.today_date, 0)

  def _extract_130_4h_anchors(self):
    if self.df_4h is None or self.df_4h.empty:
      return
    for dt_utc, row in self.df_4h.iterrows():
      dt_ist = dt_utc.tz_convert(self.user_tz)
      if dt_ist.hour == 1 and dt_ist.minute == 30:
        d_str = dt_ist.strftime("%Y-%m-%d")
        close_dt_ist = dt_ist + timedelta(hours=4)
        self.daily_130_anchors[d_str] = {
            "date": d_str,
            "high": float(row["High"]),
            "low": float(row["Low"]),
            "is_closed": self.now_ist >= close_dt_ist,
        }
    latest = self.daily_130_anchors.get(self.today_date) or (
        self.daily_130_anchors[sorted(self.daily_130_anchors.keys())[-1]] if self.daily_130_anchors else None
    )
    if latest:
      self.anchor_130_date, self.anchor_130_high, self.anchor_130_low = latest["date"], latest["high"], latest["low"]

  def _extract_15m_orb_levels(self):
    if self.df_15m is None or self.df_15m.empty:
      return
    for dt_utc, row in self.df_15m.iterrows():
      dt_ist = dt_utc.tz_convert(self.user_tz)
      d_str = dt_ist.strftime("%Y-%m-%d")
      self.daily_orb_levels.setdefault(d_str, {"high_930": None, "low_945": None})
      if dt_ist.hour == 9 and dt_ist.minute == 30:
        self.daily_orb_levels[d_str]["high_930"] = float(row["High"])
      elif dt_ist.hour == 9 and dt_ist.minute == 45:
        self.daily_orb_levels[d_str]["low_945"] = float(row["Low"])
    lv = self.daily_orb_levels.get(self.anchor_130_date or self.today_date)
    if lv:
      self.orb_930_high, self.orb_945_low = lv.get("high_930"), lv.get("low_945")

  def _find_zones(self, anchor_low, anchor_high):
    dz, sz = [], []
    for i in range(2, max(2, len(self.candles_5m) - 8)):
      c, nxt, nxt2 = self.candles_5m[i], self.candles_5m[i + 1], self.candles_5m[i + 2]
      if c["close"] < c["open"] and nxt["close"] > c["high"] and nxt2["close"] > nxt["open"]:
        zh = max(c["open"], c["high"])
        if zh > c["low"]:
          dz.append({"low": c["low"], "high": zh, "date": c["date"], "source": "5m Demand OB"})
      if c["close"] > c["open"] and nxt["close"] < c["low"] and nxt2["close"] < nxt["open"]:
        zl = min(c["open"], c["low"])
        if c["high"] > zl:
          sz.append({"low": zl, "high": c["high"], "date": c["date"], "source": "5m Supply OB"})
    self.prev_demand_zones, self.prev_supply_zones = dz[-10:], sz[-10:]

  def _zone_match(self, price_low, price_high, atr, side):
    pad = 0.6 * atr
    for z in (self.prev_demand_zones if side == "BUY" else self.prev_supply_zones):
      if price_low <= z["high"] + pad and price_high >= z["low"] - pad:
        return z
    return None

  def _macd_rsi_ok(self, c, side):
    if not self.use_macd_rsi_filter:
      return True
    if side == "BUY":
      return (c["macd_hist"] > 0 or c["macd"] > c["macd_sig"]) and (40.0 <= c["rsi"] <= 78.0)
    return (c["macd_hist"] < 0 or c["macd"] < c["macd_sig"]) and (22.0 <= c["rsi"] <= 60.0)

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
    c, o, v20, v50 = float(sub["Close"].iloc[-1]), float(sub["Open"].iloc[-1]), float(e20.iloc[-1]), float(e50.iloc[-1])
    if (c > v20 and v20 >= v50) or (c > o and c > v20 and c > v50):
      return 1
    if (c < v20 and v20 <= v50) or (c < o and c < v20 and c < v50):
      return -1
    return 0

  def _score_setup(self, c, mode, side, htf_cnt, orb_conf, breadth_match, zone_hit, fvg_hit, sweep_rsi, rr_tp2):
    sc = 18 if mode == "TREND" else 14
    reasons = ["Break&Retest" if mode == "TREND" else "Liq Sweep+OTE"]
    if orb_conf:
      sc += 16
      reasons.append("ORB Retest+BOS✓")
    if breadth_match:
      sc += 12
      reasons.append("20-Asset Breadth✓")
    if (side == "BUY" and c["macd_hist"] > 0 and c["rsi"] >= 45) or (side == "SELL" and c["macd_hist"] < 0 and c["rsi"] <= 55):
      sc += 10
      reasons.append("MACD+RSI✓")
    if mode == "TREND":
      sc += 16 if htf_cnt == 3 else (11 if htf_cnt == 2 else 0)
      if htf_cnt >= 2:
        reasons.append(f"{htf_cnt}/3 HTF")
    else:
      sc += 12
    if (side == "BUY" and c["close"] > c["ema200"]) or (side == "SELL" and c["close"] < c["ema200"]):
      sc += 7
      reasons.append("EMA200✓")
    if fvg_hit:
      sc += 8
      reasons.append("FVG✓")
    if zone_hit is not None:
      sc += 6
      reasons.append(zone_hit["source"])
    if (side == "BUY" and sweep_rsi is not None and c["rsi"] > sweep_rsi) or (side == "SELL" and sweep_rsi is not None and c["rsi"] < sweep_rsi):
      sc += 5
      reasons.append("RSI Div")
    if c["vol_ratio"] >= 1.1:
      sc += 4
      reasons.append(f"Vol {c['vol_ratio']:.1f}x")
    if rr_tp2 >= 2.4:
      sc += 4
    sc = min(100, sc)
    return sc, ("A+ 🔥" if sc >= 80 else ("A ✅" if sc >= 68 else "B ⚡")), ", ".join(reasons)

  def calculate_and_scan(self):
    if any(df is None or df.empty for df in [self.df_4h, self.df_1h, self.df_30m, self.df_15m, self.df_5m]):
      return
    self._extract_130_4h_anchors()
    self._extract_15m_orb_levels()
    if self.anchor_130_low is None or self.anchor_130_high is None:
      self.stage_status = "01:30 AM 4H NOT FOUND"
      return

    self.t_15m = get_closed_htf_trend(self.df_15m)
    self.t_30m = get_closed_htf_trend(self.df_30m)
    self.t_1h = get_closed_htf_trend(self.df_1h)
    self.bull_htf_count = sum(1 for x in [self.t_15m, self.t_30m, self.t_1h] if x == 1)
    self.bear_htf_count = sum(1 for x in [self.t_15m, self.t_30m, self.t_1h] if x == -1)
    self.htf_is_bull = self.bull_htf_count >= self.min_mtf_agree and self.bear_htf_count == 0
    self.htf_is_bear = self.bear_htf_count >= self.min_mtf_agree and self.bull_htf_count == 0
    self.htf_conflict = (self.bull_htf_count > 0 and self.bear_htf_count > 0) or (self.bull_htf_count == 0 and self.bear_htf_count == 0)

    tr = np.maximum(
        self.df_5m["High"] - self.df_5m["Low"],
        np.maximum(abs(self.df_5m["High"] - self.df_5m["Close"].shift(1)), abs(self.df_5m["Low"] - self.df_5m["Close"].shift(1))),
    )
    atr_s = tr.rolling(14).mean()
    rsi_s = compute_rsi(self.df_5m["Close"], 14)
    macd_s, macd_sig_s, macd_hist_s = compute_macd(self.df_5m["Close"])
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
      d_str = dt_ist.strftime("%Y-%m-%d")
      mins = dt_ist.hour * 60 + dt_ist.minute
      c_obj = {
          "id": idx + 1, "time": dt_ist.strftime("%H:%M"), "date": d_str,
          "dt_str": dt_ist.strftime("%Y-%m-%d %H:%M"), "dt_utc": dt_utc, "mins": mins,
          "open": float(r["Open"]), "high": float(r["High"]), "low": float(r["Low"]), "close": cl,
          "volume": vol, "vol_ratio": vol / vavg if vavg > 0 else 1.0,
          "atr": float(atr_s.iloc[idx]) if not pd.isna(atr_s.iloc[idx]) else cl * 0.002,
          "rsi": float(rsi_s.iloc[idx]), "macd": float(macd_s.iloc[idx]),
          "macd_sig": float(macd_sig_s.iloc[idx]), "macd_hist": float(macd_hist_s.iloc[idx]),
          "adx": float(adx_s.iloc[idx]), "chop": float(chop_s.iloc[idx]),
          "ema20": float(ema20_s.iloc[idx]), "ema50": float(ema50_s.iloc[idx]), "ema200": float(ema200_s.iloc[idx]),
      }
      self.candles_5m.append(c_obj)
      if d_str == self.anchor_130_date and mins >= ENTRY_START_MINS and self.entry_start_dt is None:
        self.entry_start_dt = c_obj["dt_str"]

    if len(self.candles_5m) < 10:
      return
    self._find_zones(self.anchor_130_low, self.anchor_130_high)

    b_bias = self.breadth_info.get("bias", "MIXED")
    breadth_buy_ok = (not self.require_breadth) or (b_bias == "BUY")
    breadth_sell_ok = (not self.require_breadth) or (b_bias == "SELL")

    day_counts = dict(self.saved_day_counts)
    last_signal_idx = -999
    active_scan_date = None
    bull_fvg = bear_fvg = None

    # ORB 3-Step Confirmation State: Break → Retest → BOS
    orb_state = "WAIT"
    orb_bos_hi = None
    orb_bos_lo = None
    orb_retested = False
    confirmed_orb_bias = "WAIT"

    b_state = s_state = bd_state = bo_state = 0
    b_ind_low = b_swp_low = b_swp_dt = b_swp_id = b_swp_rsi = b_choch = b_imp_hi = b_ote_top = b_ote_bot = b_ote_start = None
    b_swept = b_pb = False
    s_ind_hi = s_swp_hi = s_swp_dt = s_swp_id = s_swp_rsi = s_choch = s_imp_lo = s_ote_top = s_ote_bot = s_ote_start = None
    s_swept = s_pb = False
    bd_low = bd_idx = bo_hi = bo_idx = None
    bd_retested = bo_retested = False

    allow_cont = self.entry_mode != "Reversal Sweep Only"
    allow_rev = self.entry_mode != "Trend Continuation Only"
    closed_end_i = len(self.candles_5m) - 1
    start_i = max(6, closed_end_i - self.scan_window)

    for i in range(start_i, closed_end_i):
      c, c_prev2 = self.candles_5m[i], self.candles_5m[i - 2]
      c_date = c["date"]
      if c_date != active_scan_date:
        active_scan_date = c_date
        orb_state, orb_bos_hi, orb_bos_lo, orb_retested, confirmed_orb_bias = "WAIT", None, None, False, "WAIT"
        b_state = s_state = bd_state = bo_state = 0

      if c["low"] > c_prev2["high"] and (c["low"] - c_prev2["high"]) >= 0.15 * c["atr"]:
        bull_fvg = {"bot": c_prev2["high"], "top": c["low"]}
        self.active_bull_fvg = bull_fvg
      if c["high"] < c_prev2["low"] and (c_prev2["low"] - c["high"]) >= 0.15 * c["atr"]:
        bear_fvg = {"bot": c["high"], "top": c_prev2["low"]}
        self.active_bear_fvg = bear_fvg

      if c["mins"] < ENTRY_START_MINS:
        continue
      day_anchor = self.daily_130_anchors.get(c_date)
      if not day_anchor or not day_anchor["is_closed"]:
        continue

      cl, op, hi, lo, atr = c["close"], c["open"], c["high"], c["low"], c["atr"]
      is_green, is_red = cl > op, cl < op
      c_range = max(hi - lo, 1e-9)
      body_pct = abs(cl - op) / c_range
      upper_wick = max(0.0, hi - max(op, cl))
      lower_wick = max(0.0, min(op, cl) - lo)
      is_disp = body_pct >= self.min_body_disp
      anti_chase_ok = c_range <= self.max_chase_atr * atr

      # --- 09:30 AM (15m) HIGH / 09:45 AM (15m) LOW -> RETEST -> BOS ---
      orb_lv = self.daily_orb_levels.get(c_date, {})
      h930, l945 = orb_lv.get("high_930"), orb_lv.get("low_945")

      if h930 is not None and l945 is not None:
        if orb_state == "WAIT":
          if is_green and cl > h930:
            orb_state, orb_bos_hi, orb_retested = "BO_UP", hi, False
          elif is_red and cl < l945:
            orb_state, orb_bos_lo, orb_retested = "BO_DN", lo, False
        elif orb_state == "BO_UP":
          if cl < l945:
            orb_state, orb_bos_lo, orb_retested = "BO_DN", lo, False
          else:
            if hi > orb_bos_hi and not orb_retested:
              orb_bos_hi = hi
            if lo <= h930 + 0.35 * atr:
              orb_retested = True
            if orb_retested and is_green and cl > orb_bos_hi:
              confirmed_orb_bias = "BUY"
              orb_state = "CONF_BUY"
        elif orb_state == "BO_DN":
          if cl > h930:
            orb_state, orb_bos_hi, orb_retested = "BO_UP", hi, False
          else:
            if lo < orb_bos_lo and not orb_retested:
              orb_bos_lo = lo
            if hi >= l945 - 0.35 * atr:
              orb_retested = True
            if orb_retested and is_red and cl < orb_bos_lo:
              confirmed_orb_bias = "SELL"
              orb_state = "CONF_SELL"
        elif orb_state == "CONF_BUY" and is_red and cl < l945:
          confirmed_orb_bias, orb_state, orb_bos_lo, orb_retested = "WAIT", "BO_DN", lo, False
        elif orb_state == "CONF_SELL" and is_green and cl > h930:
          confirmed_orb_bias, orb_state, orb_bos_hi, orb_retested = "WAIT", "BO_UP", hi, False

      if c_date == self.anchor_130_date:
        self.orb_bias = confirmed_orb_bias
        self.orb_stage_txt = {
            "WAIT": "WAIT 09:30/09:45 BREAK",
            "BO_UP": "BO UP → WAIT RETEST+BOS",
            "BO_DN": "BO DN → WAIT RETEST+BOS",
            "CONF_BUY": "BUY CONFIRMED (BOS) ✅",
            "CONF_SELL": "SELL CONFIRMED (BOS) ✅",
        }.get(orb_state, "WAIT")

      orb_buy_ok = (not self.require_orb_bos) or (confirmed_orb_bias == "BUY")
      orb_sell_ok = (not self.require_orb_bos) or (confirmed_orb_bias == "SELL")

      anchor_low, anchor_high = day_anchor["low"], day_anchor["high"]
      eq_50 = (anchor_low + anchor_high) / 2.0
      disc_25 = anchor_low + 0.25 * (anchor_high - anchor_low)
      prem_75 = anchor_low + 0.75 * (anchor_high - anchor_low)
      dec = get_decimals(cl)

      h15 = self._get_htf_at_time(self.df_15m, c["dt_utc"])
      h30 = self._get_htf_at_time(self.df_30m, c["dt_utc"])
      h60 = self._get_htf_at_time(self.df_1h, c["dt_utc"])
      bull_cnt = sum(1 for x in [h15, h30, h60] if x == 1)
      bear_cnt = sum(1 for x in [h15, h30, h60] if x == -1)
      is_bull_htf = bull_cnt >= self.min_mtf_agree and bear_cnt == 0
      is_bear_htf = bear_cnt >= self.min_mtf_agree and bull_cnt == 0
      htf_mixed = (bull_cnt > 0 and bear_cnt > 0) or (bull_cnt == 0 and bear_cnt == 0)

      bar_confusing = self.use_chop_filter and (c["adx"] < self.min_adx or c["chop"] > self.max_chop or htf_mixed)
      strong_bear = is_bear_htf and cl < c["ema200"]
      strong_bull = is_bull_htf and cl > c["ema200"]

      in_bull_fvg = bull_fvg is not None and lo <= bull_fvg["top"] + 0.25 * atr and hi >= bull_fvg["bot"] - 0.25 * atr
      in_bear_fvg = bear_fvg is not None and hi >= bear_fvg["bot"] - 0.25 * atr and lo <= bear_fvg["top"] + 0.25 * atr

      # HARD NO-MIDDLE-ZONE BLOCK (01:30 AM 4H Low–High)
      if anchor_low <= cl <= anchor_high:
        b_state = s_state = bd_state = bo_state = 0
        continue

      # BELOW 01:30 AM 4H LOW
      if cl < anchor_low:
        s_state = bo_state = 0
        if allow_cont and not bar_confusing and orb_sell_ok and breadth_sell_ok and (strong_bear or (is_bear_htf and cl <= c["ema50"])):
          b_state = 0
          if bd_state == 0:
            if is_red and is_disp and cl < anchor_low - 0.15 * atr:
              bd_low, bd_idx, bd_retested, bd_state = lo, i, False, 1
          elif bd_state == 1:
            if lo < bd_low and not bd_retested:
              bd_low = lo
            if hi >= anchor_low - 0.45 * atr or in_bear_fvg or (hi >= c["ema20"] - 0.15 * atr and cl <= c["ema20"] + 0.15 * atr):
              bd_retested = True
            if bd_retested and (is_red or upper_wick / c_range >= 0.40) and anti_chase_ok and self._macd_rsi_ok(c, "SELL"):
              rec_id = f"{self.asset_name}|{c_date}|{c['time']}|SELL"
              already = rec_id in self.saved_ids
              used = day_counts.get(c_date, 0)
              if (already or used < MAX_SIGNALS_PER_DAY_PER_ASSET) and (i - last_signal_idx >= MIN_COOLDOWN_BARS):
                sl = round(max(hi, anchor_low, c["ema20"]) + self.sl_atr_mult * atr, dec)
                risk = max(sl - cl, 1e-9)
                tp1, tp2, tp3 = round(cl - 1.5 * risk, dec), round(cl - 2.4 * risk, dec), round(cl - 3.5 * risk, dec)
                rr_tp2 = round((cl - tp2) / risk, 2)
                zh = self._zone_match(lo, hi, atr, "SELL")
                score, grade, reasons = self._score_setup(c, "TREND", "SELL", bear_cnt, confirmed_orb_bias == "SELL", b_bias == "SELL", zh, in_bear_fvg, None, rr_tp2)
                if score >= self.min_score and rr_tp2 >= self.min_rr and self._is_still_valid(i, "SELL", sl, tp1):
                  qty = round((self.account_balance * (self.risk_pct / 100.0)) / risk, 4)
                  self.signals.append({"Asset": self.asset_name, "Date": c_date, "Time": f"{c['time']} IST", "dt_str": c["dt_str"], "Candle #": c["id"], "Type": "SELL 🔴", "Mode": "TREND B&R", "ORB_Bias": confirmed_orb_bias, "Grade": grade, "Score": score, "Setup": reasons, "Entry": round(cl, dec), "SL": sl, "TP1": tp1, "TP2": tp2, "TP3": tp3, "R:R (TP2)": f"1:{rr_tp2:.2f}", "Qty (Risk)": qty})
                  if not already:
                    day_counts[c_date] = used + 1
                  last_signal_idx, bd_state = i, 0
            if i - bd_idx > 36:
              bd_state = 0
        elif allow_rev and not bar_confusing and orb_buy_ok and breadth_buy_ok and not strong_bear and (not self.use_mtf_filter or not is_bear_htf):
          bd_state = 0
          if b_state == 0 and is_green:
            p3 = min(x["low"] for x in self.candles_5m[i - 3 : i + 1])
            b_ind_low = b_swp_low = p3
            b_swp_id, b_swp_dt, b_swp_rsi, b_choch, b_swept, b_state = c["id"], c["dt_str"], c["rsi"], hi, False, 1
          elif b_state == 1:
            if hi > b_choch and not is_red:
              b_choch = hi
            if lo < b_ind_low:
              b_swp_low, b_swp_id, b_swp_dt, b_swp_rsi, b_swept = lo, c["id"], c["dt_str"], c["rsi"], True
              b_choch, b_state = max(x["high"] for x in self.candles_5m[max(0, i - 4) : i]), 2
          elif b_state == 2:
            if lo < b_swp_low:
              b_swp_low, b_swp_id, b_swp_dt, b_swp_rsi = lo, c["id"], c["dt_str"], c["rsi"]
            pc = self.candles_5m[i - 1]
            if is_green and is_disp and ((cl >= b_ind_low and cl > max(pc["high"], pc["open"])) or cl > b_choch):
              b_imp_hi = hi
              b_ote_top = min(b_imp_hi - 0.35 * max(b_imp_hi - b_swp_low, atr), anchor_low)
              b_ote_bot, b_ote_start, b_pb, b_state = b_swp_low, c["dt_str"], False, 3
          elif b_state == 3:
            if lo < b_swp_low - 0.4 * atr:
              b_swp_low, b_pb, b_state = lo, False, 2
              continue
            if lo <= b_ote_top:
              b_pb = True
            if b_pb and (is_green or lower_wick / c_range >= 0.45) and anti_chase_ok and self._macd_rsi_ok(c, "BUY"):
              rec_id = f"{self.asset_name}|{c_date}|{c['time']}|BUY"
              already = rec_id in self.saved_ids
              used = day_counts.get(c_date, 0)
              if (already or used < MAX_SIGNALS_PER_DAY_PER_ASSET) and (i - last_signal_idx >= MIN_COOLDOWN_BARS):
                zh = self._zone_match(lo, hi, atr, "BUY")
                if (not self.require_prev_zone) or zh is not None:
                  sl = round(min(b_swp_low, lo) - self.sl_atr_mult * atr, dec)
                  risk = max(cl - sl, 1e-9)
                  tp1, tp2, tp3 = round(max(eq_50, cl + 1.5 * risk), dec), round(max(prem_75, cl + 2.3 * risk), dec), round(max(anchor_high, cl + 3.2 * risk), dec)
                  rr_tp2 = round((tp2 - cl) / risk, 2)
                  score, grade, reasons = self._score_setup(c, "SWEEP", "BUY", bull_cnt, confirmed_orb_bias == "BUY", b_bias == "BUY", zh, in_bull_fvg, b_swp_rsi, rr_tp2)
                  if score >= self.min_score and rr_tp2 >= self.min_rr and self._is_still_valid(i, "BUY", sl, tp1):
                    qty = round((self.account_balance * (self.risk_pct / 100.0)) / risk, 4)
                    self.signals.append({"Asset": self.asset_name, "Date": c_date, "Time": f"{c['time']} IST", "dt_str": c["dt_str"], "Candle #": c["id"], "Type": "BUY 🟢", "Mode": "SWEEP REV", "ORB_Bias": confirmed_orb_bias, "Grade": grade, "Score": score, "Setup": reasons, "Entry": round(cl, dec), "SL": sl, "TP1": tp1, "TP2": tp2, "TP3": tp3, "R:R (TP2)": f"1:{rr_tp2:.2f}", "Qty (Risk)": qty})
                    if b_swp_dt:
                      self.chart_markers.append((b_swp_dt, b_swp_id, b_swp_low, "Liq Sweep", "#00e5ff", -18))
                    if b_ote_start:
                      self.ote_boxes.append((b_ote_start, self.candles_5m[min(len(self.candles_5m) - 1, i + 4)]["dt_str"], b_ote_bot, b_ote_top, "rgba(0, 230, 118, 0.16)"))
                    if not already:
                      day_counts[c_date] = used + 1
                    last_signal_idx, b_state = i, 0
        else:
          b_state = bd_state = 0

      # ABOVE 01:30 AM 4H HIGH
      elif cl > anchor_high:
        b_state = bd_state = 0
        if allow_cont and not bar_confusing and orb_buy_ok and breadth_buy_ok and (strong_bull or (is_bull_htf and cl >= c["ema50"])):
          s_state = 0
          if bo_state == 0:
            if is_green and is_disp and cl > anchor_high + 0.15 * atr:
              bo_hi, bo_idx, bo_retested, bo_state = hi, i, False, 1
          elif bo_state == 1:
            if hi > bo_hi and not bo_retested:
              bo_hi = hi
            if lo <= anchor_high + 0.45 * atr or in_bull_fvg or (lo <= c["ema20"] + 0.15 * atr and cl >= c["ema20"] - 0.15 * atr):
              bo_retested = True
            if bo_retested and (is_green or lower_wick / c_range >= 0.40) and anti_chase_ok and self._macd_rsi_ok(c, "BUY"):
              rec_id = f"{self.asset_name}|{c_date}|{c['time']}|BUY"
              already = rec_id in self.saved_ids
              used = day_counts.get(c_date, 0)
              if (already or used < MAX_SIGNALS_PER_DAY_PER_ASSET) and (i - last_signal_idx >= MIN_COOLDOWN_BARS):
                sl = round(min(lo, anchor_high, c["ema20"]) - self.sl_atr_mult * atr, dec)
                risk = max(cl - sl, 1e-9)
                tp1, tp2, tp3 = round(cl + 1.5 * risk, dec), round(cl + 2.4 * risk, dec), round(cl + 3.5 * risk, dec)
                rr_tp2 = round((tp2 - cl) / risk, 2)
                zh = self._zone_match(lo, hi, atr, "BUY")
                score, grade, reasons = self._score_setup(c, "TREND", "BUY", bull_cnt, confirmed_orb_bias == "BUY", b_bias == "BUY", zh, in_bull_fvg, None, rr_tp2)
                if score >= self.min_score and rr_tp2 >= self.min_rr and self._is_still_valid(i, "BUY", sl, tp1):
                  qty = round((self.account_balance * (self.risk_pct / 100.0)) / risk, 4)
                  self.signals.append({"Asset": self.asset_name, "Date": c_date, "Time": f"{c['time']} IST", "dt_str": c["dt_str"], "Candle #": c["id"], "Type": "BUY 🟢", "Mode": "TREND B&R", "ORB_Bias": confirmed_orb_bias, "Grade": grade, "Score": score, "Setup": reasons, "Entry": round(cl, dec), "SL": sl, "TP1": tp1, "TP2": tp2, "TP3": tp3, "R:R (TP2)": f"1:{rr_tp2:.2f}", "Qty (Risk)": qty})
                  if not already:
                    day_counts[c_date] = used + 1
                  last_signal_idx, bo_state = i, 0
            if i - bo_idx > 36:
              bo_state = 0
        elif allow_rev and not bar_confusing and orb_sell_ok and breadth_sell_ok and not strong_bull and (not self.use_mtf_filter or not is_bull_htf):
          bo_state = 0
          if s_state == 0 and is_red:
            p3 = max(x["high"] for x in self.candles_5m[i - 3 : i + 1])
            s_ind_hi = s_swp_hi = p3
            s_swp_id, s_swp_dt, s_swp_rsi, s_choch, s_swept, s_state = c["id"], c["dt_str"], c["rsi"], lo, False, 1
          elif s_state == 1:
            if lo < s_choch and not is_green:
              s_choch = lo
            if hi > s_ind_hi:
              s_swp_hi, s_swp_id, s_swp_dt, s_swp_rsi, s_swept = hi, c["id"], c["dt_str"], c["rsi"], True
              s_choch, s_state = min(x["low"] for x in self.candles_5m[max(0, i - 4) : i]), 2
          elif s_state == 2:
            if hi > s_swp_hi:
              s_swp_hi, s_swp_id, s_swp_dt, s_swp_rsi = hi, c["id"], c["dt_str"], c["rsi"]
            pc = self.candles_5m[i - 1]
            if is_red and is_disp and ((cl <= s_ind_hi and cl < min(pc["low"], pc["open"])) or cl < s_choch):
              s_imp_lo = lo
              s_ote_bot = max(s_imp_lo + 0.35 * max(s_swp_hi - s_imp_lo, atr), anchor_high)
              s_ote_top, s_ote_start, s_pb, s_state = s_swp_hi, c["dt_str"], False, 3
          elif s_state == 3:
            if hi > s_swp_hi + 0.4 * atr:
              s_swp_hi, s_pb, s_state = hi, False, 2
              continue
            if hi >= s_ote_bot:
              s_pb = True
            if s_pb and (is_red or upper_wick / c_range >= 0.45) and anti_chase_ok and self._macd_rsi_ok(c, "SELL"):
              rec_id = f"{self.asset_name}|{c_date}|{c['time']}|SELL"
              already = rec_id in self.saved_ids
              used = day_counts.get(c_date, 0)
              if (already or used < MAX_SIGNALS_PER_DAY_PER_ASSET) and (i - last_signal_idx >= MIN_COOLDOWN_BARS):
                zh = self._zone_match(lo, hi, atr, "SELL")
                if (not self.require_prev_zone) or zh is not None:
                  sl = round(max(s_swp_hi, hi) + self.sl_atr_mult * atr, dec)
                  risk = max(sl - cl, 1e-9)
                  tp1, tp2, tp3 = round(min(eq_50, cl - 1.5 * risk), dec), round(min(disc_25, cl - 2.3 * risk), dec), round(min(anchor_low, cl - 3.2 * risk), dec)
                  rr_tp2 = round((cl - tp2) / risk, 2)
                  score, grade, reasons = self._score_setup(c, "SWEEP", "SELL", bear_cnt, confirmed_orb_bias == "SELL", b_bias == "SELL", zh, in_bear_fvg, s_swp_rsi, rr_tp2)
                  if score >= self.min_score and rr_tp2 >= self.min_rr and self._is_still_valid(i, "SELL", sl, tp1):
                    qty = round((self.account_balance * (self.risk_pct / 100.0)) / risk, 4)
                    self.signals.append({"Asset": self.asset_name, "Date": c_date, "Time": f"{c['time']} IST", "dt_str": c["dt_str"], "Candle #": c["id"], "Type": "SELL 🔴", "Mode": "SWEEP REV", "ORB_Bias": confirmed_orb_bias, "Grade": grade, "Score": score, "Setup": reasons, "Entry": round(cl, dec), "SL": sl, "TP1": tp1, "TP2": tp2, "TP3": tp3, "R:R (TP2)": f"1:{rr_tp2:.2f}", "Qty (Risk)": qty})
                    if s_swp_dt:
                      self.chart_markers.append((s_swp_dt, s_swp_id, s_swp_high, "Liq Sweep", "#ff5252", 18))
                    if s_ote_start:
                      self.ote_boxes.append((s_ote_start, self.candles_5m[min(len(self.candles_5m) - 1, i + 4)]["dt_str"], s_ote_bot, s_ote_top, "rgba(255, 82, 82, 0.16)"))
                    if not already:
                      day_counts[c_date] = used + 1
                    last_signal_idx, s_state = i, 0
        else:
          s_state = bo_state = 0

    lc = self.candles_5m[-2]
    curr_cl = self.candles_5m[-1]["close"]
    self.is_confusing = self.use_chop_filter and (lc["adx"] < self.min_adx or lc["chop"] > self.max_chop or self.htf_conflict)
    self.market_regime = "CHOPPY / MIXED 🚫" if self.is_confusing else ("STRONG BEAR ▼" if self.htf_is_bear and lc["close"] < lc["ema200"] else ("STRONG BULL ▲" if self.htf_is_bull and lc["close"] > lc["ema200"] else ("BEARISH BIAS ▼" if self.htf_is_bear else ("BULLISH BIAS ▲" if self.htf_is_bull else "NEUTRAL ⚪"))))
    self.today_signal_count = day_counts.get(self.today_date, 0)

    if self.now_ist.hour * 60 + self.now_ist.minute < ENTRY_START_MINS:
      self.stage_status = "WAIT 09:45 AM IST ⏰"
    elif self.today_signal_count >= MAX_SIGNALS_PER_DAY_PER_ASSET:
      self.stage_status = "DAILY LIMIT HIT (2/2) 🔒"
    elif self.anchor_130_low <= curr_cl <= self.anchor_130_high:
      self.stage_status = "01:30 MIDDLE ZONE 🚫"
    elif self.is_confusing:
      self.stage_status = "NO TRADE: CHOP 🚫"
    else:
      self.stage_status = self.orb_stage_txt

    self.signals.sort(key=lambda x: x["Candle #"])


# ---------------------------------------------------------
# PLOTLY TRADINGVIEW CHART
# ---------------------------------------------------------
def render_tradingview_chart(engine, selected_asset, dec):
  plot_candles = engine.candles_5m[-160:]
  df_plot = pd.DataFrame(plot_candles)
  curr_p = plot_candles[-1]["close"]
  min_dt, max_dt = plot_candles[0]["dt_str"], plot_candles[-1]["dt_str"]

  if HAS_PLOTLY:
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.02, row_heights=[0.66, 0.14, 0.20])
    fig.add_trace(go.Candlestick(x=df_plot["dt_str"], open=df_plot["open"], high=df_plot["high"], low=df_plot["low"], close=df_plot["close"], increasing_line_color="#26a69a", increasing_fillcolor="#26a69a", decreasing_line_color="#ef5350", decreasing_fillcolor="#ef5350", name=selected_asset), row=1, col=1)
    fig.add_trace(go.Scatter(x=df_plot["dt_str"], y=df_plot["ema20"], mode="lines", line=dict(color="#00e5ff", width=1), name="EMA 20"), row=1, col=1)
    fig.add_trace(go.Scatter(x=df_plot["dt_str"], y=df_plot["ema50"], mode="lines", line=dict(color="#ffab00", width=1.1), name="EMA 50"), row=1, col=1)
    fig.add_trace(go.Scatter(x=df_plot["dt_str"], y=df_plot["ema200"], mode="lines", line=dict(color="#b388ff", width=1.6), name="EMA 200"), row=1, col=1)

    vol_cols = ["rgba(38,166,154,0.45)" if cl >= op else "rgba(239,83,80,0.45)" for op, cl in zip(df_plot["open"], df_plot["close"])]
    fig.add_trace(go.Bar(x=df_plot["dt_str"], y=df_plot["volume"], marker_color=vol_cols, name="Volume", showlegend=False), row=2, col=1)

    macd_cols = ["#00e676" if h >= 0 else "#ff5252" for h in df_plot["macd_hist"]]
    fig.add_trace(go.Bar(x=df_plot["dt_str"], y=df_plot["macd_hist"], marker_color=macd_cols, name="MACD Hist", showlegend=False), row=3, col=1)
    fig.add_trace(go.Scatter(x=df_plot["dt_str"], y=df_plot["macd"], mode="lines", line=dict(color="#00e5ff", width=1.1), name="MACD"), row=3, col=1)
    fig.add_trace(go.Scatter(x=df_plot["dt_str"], y=df_plot["macd_sig"], mode="lines", line=dict(color="#ffab00", width=1.1), name="Signal"), row=3, col=1)

    fig.add_hrect(y0=engine.anchor_130_low, y1=engine.anchor_130_high, fillcolor="rgba(255,179,0,0.08)", line_width=0, annotation_text="01:30 4H MIDDLE ZONE (NO ENTRY)", annotation_position="top left", annotation_font_color="rgba(255,193,7,0.65)", annotation_font_size=10, row=1, col=1)
    fig.add_hline(y=engine.anchor_130_high, line_dash="dashdot", line_color="#ffab00", line_width=1.6, annotation_text=f"01:30 4H High: {engine.anchor_130_high:.{dec}f}", annotation_position="top right", annotation_font_color="#ffab00", row=1, col=1)
    fig.add_hline(y=engine.anchor_130_low, line_dash="dashdot", line_color="#00e5ff", line_width=1.6, annotation_text=f"01:30 4H Low: {engine.anchor_130_low:.{dec}f}", annotation_position="bottom right", annotation_font_color="#00e5ff", row=1, col=1)

    if engine.orb_930_high is not None:
      fig.add_hline(y=engine.orb_930_high, line_dash="dot", line_color="#76ff03", line_width=1.4, annotation_text=f"09:30 15m HIGH: {engine.orb_930_high:.{dec}f}", annotation_position="top left", annotation_font_color="#76ff03", row=1, col=1)
    if engine.orb_945_low is not None:
      fig.add_hline(y=engine.orb_945_low, line_dash="dot", line_color="#ff4081", line_width=1.4, annotation_text=f"09:45 15m LOW: {engine.orb_945_low:.{dec}f}", annotation_position="bottom left", annotation_font_color="#ff4081", row=1, col=1)

    live_col = "#26a69a" if curr_p >= plot_candles[-1]["open"] else "#ef5350"
    fig.add_hline(y=curr_p, line_dash="dot", line_color=live_col, line_width=1.2, annotation_text=f"LIVE {curr_p:.{dec}f}", annotation_position="right", annotation_bgcolor=live_col, annotation_font_color="white", annotation_font_size=11, row=1, col=1)

    for x0, x1, y0, y1, col in engine.ote_boxes:
      if x1 >= min_dt:
        fig.add_shape(type="rect", x0=max(x0, min_dt), x1=min(x1, max_dt), y0=y0, y1=y1, fillcolor=col, line=dict(color=col, width=1), row=1, col=1)
    for dt_s, _, price, lbl, col, y_off in engine.chart_markers:
      if dt_s >= min_dt:
        fig.add_annotation(x=dt_s, y=price, text=f"🦈 {lbl}", showarrow=True, arrowhead=2, arrowcolor=col, ay=y_off, font=dict(color=col, size=10), row=1, col=1)
    for sig in engine.signals:
      if sig["dt_str"] < min_dt:
        continue
      is_b = "BUY" in sig["Type"]
      badge_col = "#00c853" if is_b else "#d50000"
      fig.add_annotation(x=sig["dt_str"], y=sig["Entry"], text=f"<b>{'BUY' if is_b else 'SELL'} {sig['Mode']} @ {sig['Entry']:.{dec}f}</b>", showarrow=True, arrowhead=2, arrowcolor=badge_col, ay=28 if is_b else -28, bgcolor=badge_col, bordercolor="white", borderwidth=1, font=dict(color="white", size=10), row=1, col=1)
      fig.add_hline(y=sig["SL"], line_dash="dot", line_color="#ff5252", line_width=1.0, annotation_text=f"SL: {sig['SL']:.{dec}f}", annotation_position="bottom right", annotation_font_color="#ff5252", row=1, col=1)
      fig.add_hline(y=sig["TP1"], line_dash="dot", line_color="#69f0ae", line_width=1.0, annotation_text=f"TP1: {sig['TP1']:.{dec}f}", annotation_position="top right", annotation_font_color="#69f0ae", row=1, col=1)

    fig.update_layout(title=f"{selected_asset} 5m — {engine.feed_symbol} | ORB: {engine.orb_stage_txt} | {engine.market_regime}", template="plotly_dark", paper_bgcolor="#131722", plot_bgcolor="#131722", height=720, margin=dict(l=15, r=70, t=48, b=20), xaxis_rangeslider_visible=False, hovermode="x unified", dragmode="pan")
    fig.update_xaxes(showgrid=True, gridcolor="#1e222d", type="category", nticks=12)
    fig.update_yaxes(side="right", showgrid=True, gridcolor="#1e222d", row=1, col=1)
    fig.update_yaxes(side="right", showgrid=False, row=2, col=1)
    fig.update_yaxes(side="right", showgrid=True, gridcolor="#1e222d", row=3, col=1)
    st.plotly_chart(fig, use_container_width=True, config={"scrollZoom": True, "displaylogo": False})
  else:
    st.warning("⚠️ Interactive chart ke liye `requirements.txt` mein `plotly` add karo.")


# ---------------------------------------------------------
# 1) FETCH 20-ASSET BREADTH FIRST (DATA ONLY — 60s CACHE)
# ---------------------------------------------------------
with st.spinner("🌐 Scanning 20-Asset Global Market Breadth (15m / 30m / 1H / 4H / 1D)..."):
  breadth = fetch_20_asset_breadth(thresh_pct=breadth_pct_thresh)

b_label = (
    "BUY SIDE 🟢 (Majority Green)" if breadth["bias"] == "BUY"
    else ("SELL SIDE 🔴 (Majority Red)" if breadth["bias"] == "SELL" else "MIXED / NEUTRAL 🟡")
)
st.info(
    f"🌐 **20-Asset Market Breadth Compass (Data Only — Updated {breadth['checked_at']}):** "
    f"**{b_label}** | Green: **{breadth['green']}** ({breadth['green_pct']:.1f}%) vs "
    f"Red: **{breadth['red']}** ({breadth['red_pct']:.1f}%) across `{breadth['total']}` candles (15m/30m/1H/4H/1D)."
)

with st.expander("📋 View All 20 Assets Candle Status (BTC, ETH, SOL, GOLD, LINK + 15 More — Data Only)", expanded=False):
  if breadth["rows"]:
    st.dataframe(pd.DataFrame(breadth["rows"]), use_container_width=True, hide_index=True)

# ---------------------------------------------------------
# 2) SCAN THE 4 TRADABLE SNIPER ASSETS
# ---------------------------------------------------------
engines = {}
active_signals = []
history_records = load_history()


def _scan_one(asset_name):
  saved_counts, saved_ids = get_daily_record_counts(history_records, asset_name)
  feed_sym, df_4h, df_1h, df_30m, df_15m, df_5m = fetch_asset_data(asset_name)
  if all(x is not None for x in [df_4h, df_1h, df_30m, df_15m, df_5m]):
    eng = ProSMCEngineV7(
        asset_name=asset_name, feed_symbol=feed_sym,
        df_4h=df_4h, df_1h=df_1h, df_30m=df_30m, df_15m=df_15m, df_5m=df_5m,
        saved_day_counts=saved_counts, saved_ids=saved_ids,
        breadth_info=breadth, require_breadth=require_breadth,
        entry_mode=entry_mode, require_orb_bos=require_orb_bos,
        use_macd_rsi_filter=use_macd_rsi_filter, use_mtf_filter=use_mtf_filter,
        min_mtf_agree=min_mtf_agree, use_chop_filter=use_chop_filter,
        min_adx=min_adx, max_chop=max_chop, sl_atr_mult=sl_atr_mult,
        require_prev_zone=require_prev_zone, require_sweep=require_sweep_before_entry,
        min_body_disp=min_body_disp, max_chase_atr=max_chase_atr,
        min_score=min_score, min_rr=min_rr, scan_window=scan_lookback_bars,
        account_balance=account_balance, risk_pct=risk_pct,
    )
    eng.calculate_and_scan()
    return asset_name, eng
  return asset_name, None


with st.spinner("⚡ Scanning 4 Tradable Sniper Assets (BTC, GOLD, SOL, ETH)..."):
  with ThreadPoolExecutor(max_workers=4) as pool:
    for fut in as_completed([pool.submit(_scan_one, n) for n in ASSETS_4]):
      name, eng = fut.result()
      if eng and eng.candles_5m:
        engines[name] = eng
        active_signals.extend(eng.signals)
        history_records = update_history(history_records, name, eng.signals, eng.candles_5m)

save_history(history_records)

# ---------------------------------------------------------
# TOP METRICS + 4-ASSET REGIME CARDS
# ---------------------------------------------------------
closed_trades = [r for r in history_records if r.get("Status") != "OPEN ⏳"]
wins = [r for r in closed_trades if "TP" in r.get("Status", "")]
win_rate = (len(wins) / len(closed_trades) * 100.0) if closed_trades else 0.0

k1, k2, k3, k4 = st.columns(4)
k1.metric("Active Pro V7 Signals", len(active_signals))
k2.metric("20-Asset Breadth", f"{breadth['bias']} ({breadth['green_pct']:.0f}% G)")
k3.metric("Saved Win Rate", f"{win_rate:.1f}%" if closed_trades else "N/A")
k4.metric("Tradable Assets", "ONLY 4 (BTC/GOLD/SOL/ETH)")

st.markdown("#### 🛡️ Live 4-Asset Regime (ORB Break → Retest → BOS + 15m/30m/1H)")
q_cols = st.columns(4)
for idx, asset in enumerate(ASSETS_4):
  eng = engines.get(asset)
  if eng:
    lc = eng.candles_5m[-2]
    p_live = eng.candles_5m[-1]["close"]
    q_cols[idx].metric(
        label=f"{asset} ({eng.today_signal_count}/{MAX_SIGNALS_PER_DAY_PER_ASSET}) | {eng.orb_bias}",
        value=f"{p_live:.{get_decimals(p_live)}f}",
        delta=f"15m:{tf_badge(eng.t_15m)} 30m:{tf_badge(eng.t_30m)} 1H:{tf_badge(eng.t_1h)}",
        delta_color="off",
    )
    q_cols[idx].caption(f"{eng.stage_status} | MACD_H {lc['macd_hist']:+.2f} | RSI {lc['rsi']:.1f} | ADX {lc['adx']:.1f}")
  else:
    q_cols[idx].metric(label=asset, value="Offline", delta="Feed Error", delta_color="off")

st.subheader("🔥 Live 4-Asset Delta Pro V7 Sniper Signals")
if active_signals:
  st.dataframe(pd.DataFrame(active_signals).drop(columns=["dt_str"], errors="ignore"), use_container_width=True)
else:
  st.info(
      "ℹ️ Abhi BTC, GOLD (XAUTUSD), SOL ya ETH mein **09:45 AM IST ke baad** 20-Asset Breadth + "
      "09:30/09:45 Retest+BOS + 01:30 4H outside zone + MACD/RSI confirmation complete nahi hua hai."
  )

st.markdown("---")
st.subheader("📊 Live TradingView-Style Chart Inspector (Delta Pro V7)")
selected_asset = st.selectbox("🔍 Select Asset", options=ASSETS_4, index=0)
engine = engines.get(selected_asset)

if engine and engine.candles_5m and engine.anchor_130_low is not None:
  curr_c = engine.candles_5m[-2]
  curr_p = engine.candles_5m[-1]["close"]
  dec = get_decimals(curr_p)
  c1, c2, c3, c4 = st.columns(4)
  c1.metric(f"{selected_asset} — {engine.feed_symbol}", f"{curr_p:.{dec}f}")
  c2.metric(f"01:30 4H Low – High ({engine.anchor_130_date})", f"{engine.anchor_130_low:.{dec}f} – {engine.anchor_130_high:.{dec}f}")
  c3.metric("09:30 Hi | 09:45 Lo", f"{engine.orb_930_high:.{dec}f} | {engine.orb_945_low:.{dec}f}" if engine.orb_930_high and engine.orb_945_low else "N/A")
  c4.metric("ORB Stage", engine.orb_stage_txt)
  render_tradingview_chart(engine, selected_asset, dec)
else:
  st.error(f"{selected_asset} data fetch failed or 01:30 AM 4H candle unavailable.")

if history_records:
  st.markdown("### 📜 4-Asset Delta Pro V7 Trade History (Saved)")
  st.dataframe(pd.DataFrame(history_records).drop(columns=["id"], errors="ignore"), use_container_width=True)
