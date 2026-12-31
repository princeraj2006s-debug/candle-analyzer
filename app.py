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
# STREAMLIT PAGE CONFIGURATION (V4 DELTA LIVE + TRADINGVIEW)
# ---------------------------------------------------------
st.set_page_config(
    page_title="TWT Delta Live V4 — TradingView SMC Sniper",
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
st_autorefresh(interval=15000, key="twt_delta_v4_refresh")

st.title("⚡ TRADE WITH TUCKYAA — Delta Live V4 (TradingView Chart)")

# ONLY 4 ASSETS: Primary = Delta Exchange Perpetuals (exact match to Delta app)
# Fallback = CCXT (XAUT/USDT first for Gold — NEVER PAXG before XAUT!)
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
    "1h": 60 * 60,
    "4h": 4 * 60 * 60,
}

MAX_SIGNALS_PER_DAY_PER_ASSET = 2
MIN_COOLDOWN_BARS = 8  # Minimum 40 mins (8 x 5m candles) between Signal #1 and #2
ENTRY_START_MINS = 9 * 60 + 30  # Strictly after 09:30 AM IST (05:30 AM 4H closed)
IST_TZ = ZoneInfo("Asia/Kolkata")
HISTORY_FILE = Path("smc_delta_v4_history.json")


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
  rsi = 100.0 - (100.0 / (1.0 + rs))
  return rsi.fillna(50.0)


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
  counts = {}
  existing_ids = set()
  for r in records:
    if not isinstance(r, dict) or r.get("Asset") != asset_name:
      continue
    d = r.get("Date")
    if d:
      counts[d] = counts.get(d, 0) + 1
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
      tp3_val = (
          sig.get("TP3 (05:30 4H High)")
          if side == "BUY"
          else sig.get("TP3 (05:30 4H Low)")
      )
      by_id[rec_id] = {
          "id": rec_id,
          "Asset": asset_name,
          "Date": sig_date,
          "Time": sig["Time"],
          "Type": sig["Type"],
          "Grade": sig["Grade"],
          "Score": int(sig["Score"]),
          "Setup": sig["Setup"],
          "Entry": float(sig["Entry"]),
          "SL": float(sig["SL"]),
          "TP1": float(sig["TP1 (0.50 EQ)"]),
          "TP2": float(
              sig["TP2 (0.75 Prem)"]
              if side == "BUY"
              else sig["TP2 (0.25 Disc)"]
          ),
          "TP3": float(tp3_val),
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
      c_key = f"{c['date']} {c['time']}"
      if c_key <= sig_key:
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

    if rec.get("TP3_Hit"):
      new_status = "TP3 HIT ✅"
    elif rec.get("TP2_Hit"):
      new_status = "TP2 HIT ✅"
    elif rec.get("TP1_Hit"):
      new_status = "TP1 HIT ✅"
    elif rec.get("SL_Hit"):
      new_status = "SL HIT ❌"
    else:
      new_status = "OPEN ⏳"

    if rec.get("Status") != new_status:
      rec["Status"] = new_status
      changed = True

  return list(by_id.values()) if changed else records


# ---------------------------------------------------------
# SIDEBAR CONFIGURATION
# ---------------------------------------------------------
st.sidebar.markdown("### ⚙️ Delta Live V4 Sniper Settings")
st.sidebar.markdown("---")

st.sidebar.success(
    "🔒 Locked V4 Rules:\n"
    "• Feed: Live Delta Perpetuals (XAUTUSD, BTCUSD, SOLUSD, ETHUSD)\n"
    "• Anchor: 05:30 AM 4H High & Low (IST)\n"
    "• Entry Window: Strictly AFTER 09:30 AM IST\n"
    "• Middle Zone (Low–High): HARD BLOCKED 🚫\n"
    "• Anti-Chase: Sweep → CHoCH → OTE/OB Pullback\n"
    "• Daily Cap: Max 2 Signals / Asset / Day"
)

require_prev_zone = st.sidebar.checkbox(
    "🧱 Require Previous Demand/Supply Zone Confluence", value=False
)
require_sweep_before_entry = st.sidebar.checkbox(
    "🦈 Require Liquidity Sweep / Stop-Hunt First", value=True
)
max_chase_atr = st.sidebar.slider(
    "🚫 Anti-Chase Max Trigger Candle Size (ATR)",
    min_value=1.0,
    max_value=3.0,
    value=1.8,
    step=0.1,
)
min_score = st.sidebar.slider(
    "🎯 Min Confluence Score (0-100)", min_value=35, max_value=90, value=60, step=5
)
min_rr = st.sidebar.slider(
    "⚖️ Min Risk:Reward to TP2", min_value=1.25, max_value=4.0, value=1.75, step=0.25
)
scan_lookback_bars = st.sidebar.slider(
    "🕒 Signal Scan Window (5m bars)", min_value=80, max_value=300, value=200, step=12
)

st.sidebar.markdown("---")
st.sidebar.markdown("### 💰 Position Sizing Calculator")
account_balance = st.sidebar.number_input(
    "Account Balance (USDT)", min_value=100.0, value=1000.0, step=100.0
)
risk_pct = st.sidebar.slider(
    "Risk per Trade (%)", min_value=0.25, max_value=5.0, value=1.0, step=0.25
)

if st.sidebar.button("🗑️ Clear Saved History"):
  save_history([])
  st.rerun()


# ---------------------------------------------------------
# DATA FETCHING MODULE (DELTA EXCHANGE LIVE + CCXT FALLBACK)
# ---------------------------------------------------------
def _fetch_delta_ohlcv(base_url, symbol, resolution, limit):
  end_ts = int(datetime.now(timezone.utc).timestamp())
  sec = RESOLUTION_SECONDS[resolution]
  start_ts = end_ts - (limit * sec)
  resp = requests.get(
      base_url,
      params={
          "resolution": resolution,
          "symbol": symbol,
          "start": str(start_ts),
          "end": str(end_ts),
      },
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
  df = df.rename(
      columns={
          "open": "Open",
          "high": "High",
          "low": "Low",
          "close": "Close",
          "volume": "Volume",
      }
  )
  for col in ["Open", "High", "Low", "Close", "Volume"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")
  df = df.dropna(subset=["Open", "High", "Low", "Close"]).set_index("timestamp")
  df = df[~df.index.duplicated(keep="last")].sort_index()
  return df[["Open", "High", "Low", "Close", "Volume"]]


@st.cache_data(ttl=12)
def fetch_asset_data(asset_name):
  cfg = ASSET_CONFIG[asset_name]
  delta_sym = cfg["delta"]

  # 1) Primary: Live Delta Exchange Perpetual Feed (exact match to Delta app!)
  for label, base_url in DELTA_BASE_URLS:
    try:
      df_4h = _fetch_delta_ohlcv(base_url, delta_sym, "4h", 80)
      df_1h = _fetch_delta_ohlcv(base_url, delta_sym, "1h", 168)
      df_5m = _fetch_delta_ohlcv(base_url, delta_sym, "5m", 450)
      if df_4h is not None and df_1h is not None and df_5m is not None:
        return f"{label} ({delta_sym})", df_4h, df_1h, df_5m
    except Exception:
      continue

  # 2) Fallback: Bybit / OKX / KuCoin / Binance (XAUT/USDT prioritized over PAXG!)
  exchanges_to_try = [
      ("Bybit", ccxt.bybit),
      ("OKX", ccxt.okx),
      ("KuCoin", ccxt.kucoin),
      ("Binance", ccxt.binance),
  ]
  for sym in cfg["ccxt"]:
    for ex_name, ex_class in exchanges_to_try:
      try:
        exchange = ex_class({"enableRateLimit": True, "timeout": 12000})
        exchange.load_markets()
        if sym in exchange.markets:
          ohlcv_4h = exchange.fetch_ohlcv(sym, timeframe="4h", limit=80)
          ohlcv_1h = exchange.fetch_ohlcv(sym, timeframe="1h", limit=168)
          ohlcv_5m = exchange.fetch_ohlcv(sym, timeframe="5m", limit=450)
          if ohlcv_4h and ohlcv_1h and ohlcv_5m:
            def to_df(rows):
              df = pd.DataFrame(
                  rows, columns=["timestamp", "Open", "High", "Low", "Close", "Volume"]
              )
              df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
              return df.set_index("timestamp").sort_index()

            return f"{ex_name} ({sym})", to_df(ohlcv_4h), to_df(ohlcv_1h), to_df(ohlcv_5m)
      except Exception:
        continue
  return None, None, None, None


# ---------------------------------------------------------
# PRO INSTITUTIONAL SMC SNIPER V4 ENGINE
# ---------------------------------------------------------
class ProInstitutionalSMCEngine:

  def __init__(
      self,
      asset_name,
      feed_symbol,
      df_4h,
      df_1h,
      df_5m,
      saved_day_counts,
      saved_ids,
      require_prev_zone=False,
      require_sweep=True,
      max_chase_atr=1.8,
      min_score=60,
      min_rr=1.75,
      scan_window=200,
      account_balance=1000.0,
      risk_pct=1.0,
  ):
    self.asset_name = asset_name
    self.feed_symbol = feed_symbol
    self.df_4h = df_4h
    self.df_1h = df_1h
    self.df_5m = df_5m
    self.user_tz = IST_TZ
    self.saved_day_counts = dict(saved_day_counts)
    self.saved_ids = set(saved_ids)
    self.require_prev_zone = require_prev_zone
    self.require_sweep = require_sweep
    self.max_chase_atr = max_chase_atr
    self.min_score = min_score
    self.min_rr = min_rr
    self.scan_window = scan_window
    self.account_balance = account_balance
    self.risk_pct = risk_pct

    self.candles_5m = []
    self.signals = []

    self.daily_530_anchors = {}
    self.anchor_530_high = None
    self.anchor_530_low = None
    self.anchor_530_date = None
    self.anchor_530_closed = False

    self.prev_demand_zones = []
    self.prev_supply_zones = []
    self.active_demand_zone = None
    self.active_supply_zone = None
    self.chart_markers = []
    self.ote_boxes = []
    self.entry_start_dt = None
    self.stage_status = "WAITING"
    self.now_ist = datetime.now(self.user_tz)
    self.today_date = self.now_ist.strftime("%Y-%m-%d")
    self.today_signal_count = self.saved_day_counts.get(self.today_date, 0)

  def _extract_530_4h_anchors(self):
    if self.df_4h is None or self.df_4h.empty:
      return
    for dt_utc, row in self.df_4h.iterrows():
      dt_ist = dt_utc.tz_convert(self.user_tz)
      if dt_ist.hour == 5 and dt_ist.minute == 30:
        d_str = dt_ist.strftime("%Y-%m-%d")
        close_dt_ist = dt_ist + timedelta(hours=4)
        self.daily_530_anchors[d_str] = {
            "date": d_str,
            "open_dt": dt_ist,
            "close_dt": close_dt_ist,
            "open": float(row["Open"]),
            "high": float(row["High"]),
            "low": float(row["Low"]),
            "close": float(row["Close"]),
            "is_closed": self.now_ist >= close_dt_ist,
        }

    if self.today_date in self.daily_530_anchors:
      latest = self.daily_530_anchors[self.today_date]
    elif self.daily_530_anchors:
      latest = self.daily_530_anchors[sorted(self.daily_530_anchors.keys())[-1]]
    else:
      return

    self.anchor_530_date = latest["date"]
    self.anchor_530_high = latest["high"]
    self.anchor_530_low = latest["low"]
    self.anchor_530_closed = latest["is_closed"]

  def _find_previous_demand_supply_zones(self, anchor_low, anchor_high):
    demand_zones = []
    supply_zones = []

    if self.df_1h is not None and len(self.df_1h) >= 6:
      rows = list(self.df_1h.iterrows())
      for i in range(1, len(rows) - 2):
        dt_utc, r = rows[i]
        dt_local = dt_utc.tz_convert(self.user_tz)
        date_str = dt_local.strftime("%Y-%m-%d")
        o, h, l, cl = float(r["Open"]), float(r["High"]), float(r["Low"]), float(r["Close"])
        nxt1 = rows[i + 1][1]
        nxt2 = rows[i + 2][1]

        if l < anchor_low and (date_str < self.today_date or i < len(rows) - 8):
          if float(nxt1["Close"]) > max(o, cl) and float(nxt2["High"]) > h:
            z_high = min(max(o, cl, l + (h - l) * 0.6), anchor_low)
            if z_high > l:
              demand_zones.append({
                  "low": l,
                  "high": z_high,
                  "date": date_str,
                  "source": "Prev-1H Demand",
              })

        if h > anchor_high and (date_str < self.today_date or i < len(rows) - 8):
          if float(nxt1["Close"]) < min(o, cl) and float(nxt2["Low"]) < l:
            z_low = max(min(o, cl, h - (h - l) * 0.6), anchor_high)
            if h > z_low:
              supply_zones.append({
                  "low": z_low,
                  "high": h,
                  "date": date_str,
                  "source": "Prev-1H Supply",
              })

    for i in range(2, max(2, len(self.candles_5m) - 10)):
      c = self.candles_5m[i]
      nxt = self.candles_5m[i + 1]
      nxt2 = self.candles_5m[i + 2]
      if c["low"] < anchor_low and c["close"] < c["open"]:
        if nxt["close"] > c["high"] and nxt2["close"] > nxt["open"]:
          z_high = min(max(c["open"], c["high"]), anchor_low)
          if z_high > c["low"]:
            demand_zones.append({
                "low": c["low"],
                "high": z_high,
                "date": c["date"],
                "source": "Prev-5m Demand",
            })
      if c["high"] > anchor_high and c["close"] > c["open"]:
        if nxt["close"] < c["low"] and nxt2["close"] < nxt["open"]:
          z_low = max(min(c["open"], c["low"]), anchor_high)
          if c["high"] > z_low:
            supply_zones.append({
                "low": z_low,
                "high": c["high"],
                "date": c["date"],
                "source": "Prev-5m Supply",
            })

    self.prev_demand_zones = demand_zones[-8:]
    self.prev_supply_zones = supply_zones[-8:]
    if self.prev_demand_zones:
      self.prev_demand_zones.sort(key=lambda z: abs(anchor_low - z["high"]))
      self.active_demand_zone = self.prev_demand_zones[0]
    if self.prev_supply_zones:
      self.prev_supply_zones.sort(key=lambda z: abs(z["low"] - anchor_high))
      self.active_supply_zone = self.prev_supply_zones[0]

  def _zone_match(self, price_low, price_high, atr, side):
    zones = self.prev_demand_zones if side == "BUY" else self.prev_supply_zones
    pad = 0.6 * atr
    for z in zones:
      if price_low <= (z["high"] + pad) and price_high >= (z["low"] - pad):
        return z
    return None

  def _is_still_valid(self, start_idx, side, sl, tp1):
    subsequent = self.candles_5m[start_idx + 1 :]
    if not subsequent:
      return True
    hit_tp1 = False
    for c in subsequent:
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

  def _score_pro_setup(self, c, swept, sweep_rsi, zone_hit, rr_tp2, side):
    score = 0
    reasons = []

    if swept:
      score += 25
      reasons.append("Liq Sweep")

    score += 20
    reasons.append("OTE/OB Retest")

    if zone_hit is not None:
      score += 15
      reasons.append(zone_hit["source"])

    if side == "BUY":
      if c["rsi"] <= 45:
        score += 8
      if sweep_rsi is not None and c["rsi"] > sweep_rsi:
        score += 7
        reasons.append("Bull RSI Div")
    else:
      if c["rsi"] >= 55:
        score += 8
      if sweep_rsi is not None and c["rsi"] < sweep_rsi:
        score += 7
        reasons.append("Bear RSI Div")

    rng = max(c["high"] - c["low"], 1e-9)
    wick = (
        max(0.0, min(c["open"], c["close"]) - c["low"])
        if side == "BUY"
        else max(0.0, c["high"] - max(c["open"], c["close"]))
    )
    if (wick / rng) >= 0.20:
      score += 8
      reasons.append("Wick Reject")
    if c["vol_ratio"] >= 1.1:
      score += 7
      reasons.append(f"Vol {c['vol_ratio']:.1f}x")

    if rr_tp2 >= 2.5:
      score += 10
      reasons.append(f"RR 1:{rr_tp2:.1f}")
    elif rr_tp2 >= self.min_rr:
      score += 6

    score = min(100, score)
    if score >= 80:
      grade = "A+ 🔥"
    elif score >= 68:
      grade = "A ✅"
    else:
      grade = "B ⚡"
    return score, grade, ", ".join(reasons)

  def calculate_and_scan(self):
    if (
        self.df_4h is None or self.df_4h.empty
        or self.df_1h is None or self.df_1h.empty
        or self.df_5m is None or self.df_5m.empty
    ):
      return

    self._extract_530_4h_anchors()
    if self.anchor_530_low is None or self.anchor_530_high is None:
      self.stage_status = "05:30 AM 4H CANDLE NOT FOUND"
      return

    tr = np.maximum(
        self.df_5m["High"] - self.df_5m["Low"],
        np.maximum(
            abs(self.df_5m["High"] - self.df_5m["Close"].shift(1)),
            abs(self.df_5m["Low"] - self.df_5m["Close"].shift(1)),
        ),
    )
    atr_s = tr.rolling(14).mean()
    rsi_s = compute_rsi(self.df_5m["Close"], period=14)
    vol_sma_s = self.df_5m["Volume"].rolling(20).mean()

    for idx, (dt_utc, r) in enumerate(self.df_5m.iterrows()):
      dt_ist = dt_utc.tz_convert(self.user_tz)
      atr = float(atr_s.iloc[idx]) if not pd.isna(atr_s.iloc[idx]) else float(r["Close"]) * 0.002
      rsi = float(rsi_s.iloc[idx]) if not pd.isna(rsi_s.iloc[idx]) else 50.0
      vol = float(r["Volume"])
      vol_avg = (
          float(vol_sma_s.iloc[idx])
          if not pd.isna(vol_sma_s.iloc[idx]) and vol_sma_s.iloc[idx] > 0
          else max(vol, 1.0)
      )
      mins_from_midnight = dt_ist.hour * 60 + dt_ist.minute
      d_str = dt_ist.strftime("%Y-%m-%d")
      c_obj = {
          "id": idx + 1,
          "time": dt_ist.strftime("%H:%M"),
          "date": d_str,
          "dt_str": dt_ist.strftime("%Y-%m-%d %H:%M"),
          "dt_ist": dt_ist,
          "mins": mins_from_midnight,
          "open": float(r["Open"]),
          "high": float(r["High"]),
          "low": float(r["Low"]),
          "close": float(r["Close"]),
          "volume": vol,
          "vol_ratio": vol / vol_avg if vol_avg > 0 else 1.0,
          "atr": atr,
          "rsi": rsi,
      }
      self.candles_5m.append(c_obj)
      if (
          d_str == self.anchor_530_date
          and mins_from_midnight >= ENTRY_START_MINS
          and self.entry_start_dt is None
      ):
        self.entry_start_dt = c_obj["dt_str"]

    if not self.candles_5m:
      return

    self._find_previous_demand_supply_zones(self.anchor_530_low, self.anchor_530_high)

    day_counts = dict(self.saved_day_counts)
    last_signal_idx = -999
    active_scan_date = None

    b_state = 0
    b_inducement_low = None
    b_sweep_low = None
    b_sweep_id = None
    b_sweep_dt = None
    b_sweep_rsi = None
    b_choch_level = None
    b_impulse_high = None
    b_ote_top = None
    b_ote_bot = None
    b_ote_start_dt = None
    b_swept_flag = False
    b_pulled_back = False

    s_state = 0
    s_inducement_high = None
    s_sweep_high = None
    s_sweep_id = None
    s_sweep_dt = None
    s_sweep_rsi = None
    s_choch_level = None
    s_impulse_low = None
    s_ote_top = None
    s_ote_bot = None
    s_ote_start_dt = None
    s_swept_flag = False
    s_pulled_back = False

    start_i = max(6, len(self.candles_5m) - self.scan_window)
    for i in range(start_i, len(self.candles_5m)):
      c = self.candles_5m[i]
      c_date = c["date"]

      if c_date != active_scan_date:
        active_scan_date = c_date
        b_state = 0
        s_state = 0

      if c["mins"] < ENTRY_START_MINS:
        continue

      day_anchor = self.daily_530_anchors.get(c_date)
      if not day_anchor or not day_anchor["is_closed"]:
        continue

      anchor_low = day_anchor["low"]
      anchor_high = day_anchor["high"]
      eq_50 = (anchor_low + anchor_high) / 2.0
      disc_25 = anchor_low + 0.25 * (anchor_high - anchor_low)
      prem_75 = anchor_low + 0.75 * (anchor_high - anchor_low)

      cl = c["close"]
      op = c["open"]
      hi = c["high"]
      lo = c["low"]
      atr = c["atr"]
      dec = get_decimals(cl)

      is_green = cl > op
      is_red = cl < op
      c_range = hi - lo

      # HARD NO-MIDDLE-ZONE GUARD
      if anchor_low <= cl <= anchor_high:
        b_state = 0
        s_state = 0
        continue

      # BUY PATH: STRICTLY BELOW 05:30 AM 4H LOW
      if cl < anchor_low and lo < anchor_low:
        s_state = 0

        if b_state == 0:
          if is_green:
            prev_3_low = min(x["low"] for x in self.candles_5m[i - 3 : i + 1])
            b_inducement_low = prev_3_low
            b_sweep_low = prev_3_low
            b_sweep_id = c["id"]
            b_sweep_dt = c["dt_str"]
            b_sweep_rsi = c["rsi"]
            b_choch_level = hi
            b_swept_flag = False
            b_state = 1

        elif b_state == 1:
          if hi > b_choch_level and not is_red:
            b_choch_level = hi

          if lo < b_inducement_low:
            b_sweep_low = lo
            b_sweep_id = c["id"]
            b_sweep_dt = c["dt_str"]
            b_sweep_rsi = c["rsi"]
            b_swept_flag = True
            b_choch_level = max(x["high"] for x in self.candles_5m[max(0, i - 4) : i])
            b_state = 2
          elif (not self.require_sweep) and is_green and cl > b_choch_level:
            b_impulse_high = hi
            leg = max(b_impulse_high - b_sweep_low, atr)
            b_ote_top = b_impulse_high - 0.382 * leg
            b_ote_bot = b_sweep_low
            b_ote_start_dt = c["dt_str"]
            b_pulled_back = False
            b_state = 3

        elif b_state == 2:
          if lo < b_sweep_low:
            b_sweep_low = lo
            b_sweep_id = c["id"]
            b_sweep_dt = c["dt_str"]
            b_sweep_rsi = c["rsi"]

          prev_c = self.candles_5m[i - 1]
          local_high_break = cl > max(prev_c["high"], prev_c["open"])
          strong_reclaim = is_green and (cl >= b_inducement_low) and local_high_break
          choch_break = is_green and (cl > b_choch_level)

          if strong_reclaim or choch_break:
            b_impulse_high = hi
            leg = max(b_impulse_high - b_sweep_low, atr)
            b_ote_top = min(b_impulse_high - 0.35 * leg, anchor_low)
            b_ote_bot = b_sweep_low
            b_ote_start_dt = c["dt_str"]
            b_pulled_back = False
            b_state = 3

        elif b_state == 3:
          if lo < b_sweep_low - 0.4 * atr:
            b_sweep_low = lo
            b_sweep_id = c["id"]
            b_sweep_dt = c["dt_str"]
            b_sweep_rsi = c["rsi"]
            b_pulled_back = False
            b_state = 2
            continue

          if hi > b_impulse_high and not b_pulled_back:
            b_impulse_high = hi
            leg = max(b_impulse_high - b_sweep_low, atr)
            b_ote_top = min(b_impulse_high - 0.35 * leg, anchor_low)

          if lo <= b_ote_top:
            b_pulled_back = True

          lower_wick = max(0.0, min(op, cl) - lo)
          pin_reject = (lower_wick / max(c_range, 1e-9)) >= 0.45 and lo <= b_ote_top
          anti_chase_ok = (c_range <= self.max_chase_atr * atr) and (cl <= b_impulse_high + 0.35 * atr)

          if b_pulled_back and (is_green or pin_reject) and anti_chase_ok:
            rec_id = f"{self.asset_name}|{c_date}|{c['time']}|BUY"
            already_saved = rec_id in self.saved_ids
            current_day_used = day_counts.get(c_date, 0)

            can_emit = (
                (already_saved or current_day_used < MAX_SIGNALS_PER_DAY_PER_ASSET)
                and (i - last_signal_idx >= MIN_COOLDOWN_BARS)
            )
            if can_emit:
              zone_hit = self._zone_match(lo, hi, atr, "BUY")
              if (not self.require_prev_zone) or (zone_hit is not None):
                sl_base = min(b_sweep_low, lo)
                sl = round(sl_base - 0.75 * atr, dec)
                risk = max(cl - sl, 1e-9)
                tp1 = round(max(eq_50, cl + 1.5 * risk), dec)
                tp2 = round(max(prem_75, cl + 2.3 * risk), dec)
                tp3 = round(max(anchor_high, cl + 3.2 * risk), dec)
                rr_tp2 = round((tp2 - cl) / risk, 2)

                score, grade, reasons = self._score_pro_setup(
                    c, b_swept_flag, b_sweep_rsi, zone_hit, rr_tp2, "BUY"
                )
                if (
                    score >= self.min_score
                    and rr_tp2 >= self.min_rr
                    and self._is_still_valid(i, "BUY", sl, tp1)
                ):
                  risk_usd = self.account_balance * (self.risk_pct / 100.0)
                  qty = round(risk_usd / risk, 4)
                  self.signals.append({
                      "Asset": self.asset_name,
                      "Feed": self.feed_symbol,
                      "Date": c_date,
                      "Time": f"{c['time']} IST",
                      "dt_str": c["dt_str"],
                      "Candle #": c["id"],
                      "Type": "BUY 🟢",
                      "Grade": grade,
                      "Score": score,
                      "Setup": f"Pro Sweep+Pullback ({reasons})",
                      "Entry": round(cl, dec),
                      "SL": sl,
                      "TP1 (0.50 EQ)": tp1,
                      "TP2 (0.75 Prem)": tp2,
                      "TP3 (05:30 4H High)": tp3,
                      "R:R (TP2)": f"1:{rr_tp2:.2f}",
                      "Qty (Risk)": qty,
                  })
                  if b_sweep_dt:
                    self.chart_markers.append(
                        (b_sweep_dt, b_sweep_id, b_sweep_low, "Liq Sweep", "#00e5ff", -18)
                    )
                  if b_ote_start_dt:
                    end_idx = min(len(self.candles_5m) - 1, i + 4)
                    self.ote_boxes.append(
                        (b_ote_start_dt, self.candles_5m[end_idx]["dt_str"], b_ote_bot, b_ote_top, "rgba(0, 230, 118, 0.18)", "OTE Buy Zone")
                    )
                  if not already_saved:
                    day_counts[c_date] = current_day_used + 1
                  last_signal_idx = i
                  b_state = 0

      # SELL PATH: STRICTLY ABOVE 05:30 AM 4H HIGH
      elif cl > anchor_high and hi > anchor_high:
        b_state = 0

        if s_state == 0:
          if is_red:
            prev_3_high = max(x["high"] for x in self.candles_5m[i - 3 : i + 1])
            s_inducement_high = prev_3_high
            s_sweep_high = prev_3_high
            s_sweep_id = c["id"]
            s_sweep_dt = c["dt_str"]
            s_sweep_rsi = c["rsi"]
            s_choch_level = lo
            s_swept_flag = False
            s_state = 1

        elif s_state == 1:
          if lo < s_choch_level and not is_green:
            s_choch_level = lo

          if hi > s_inducement_high:
            s_sweep_high = hi
            s_sweep_id = c["id"]
            s_sweep_dt = c["dt_str"]
            s_sweep_rsi = c["rsi"]
            s_swept_flag = True
            s_choch_level = min(x["low"] for x in self.candles_5m[max(0, i - 4) : i])
            s_state = 2
          elif (not self.require_sweep) and is_red and cl < s_choch_level:
            s_impulse_low = lo
            leg = max(s_sweep_high - s_impulse_low, atr)
            s_ote_bot = s_impulse_low + 0.382 * leg
            s_ote_top = s_sweep_high
            s_ote_start_dt = c["dt_str"]
            s_pulled_back = False
            s_state = 3

        elif s_state == 2:
          if hi > s_sweep_high:
            s_sweep_high = hi
            s_sweep_id = c["id"]
            s_sweep_dt = c["dt_str"]
            s_sweep_rsi = c["rsi"]

          prev_c = self.candles_5m[i - 1]
          local_low_break = cl < min(prev_c["low"], prev_c["open"])
          strong_reclaim = is_red and (cl <= s_inducement_high) and local_low_break
          choch_break = is_red and (cl < s_choch_level)

          if strong_reclaim or choch_break:
            s_impulse_low = lo
            leg = max(s_sweep_high - s_impulse_low, atr)
            s_ote_bot = max(s_impulse_low + 0.35 * leg, anchor_high)
            s_ote_top = s_sweep_high
            s_ote_start_dt = c["dt_str"]
            s_pulled_back = False
            s_state = 3

        elif s_state == 3:
          if hi > s_sweep_high + 0.4 * atr:
            s_sweep_high = hi
            s_sweep_id = c["id"]
            s_sweep_dt = c["dt_str"]
            s_sweep_rsi = c["rsi"]
            s_pulled_back = False
            s_state = 2
            continue

          if lo < s_impulse_low and not s_pulled_back:
            s_impulse_low = lo
            leg = max(s_sweep_high - s_impulse_low, atr)
            s_ote_bot = max(s_impulse_low + 0.35 * leg, anchor_high)

          if hi >= s_ote_bot:
            s_pulled_back = True

          upper_wick = max(0.0, hi - max(op, cl))
          pin_reject = (upper_wick / max(c_range, 1e-9)) >= 0.45 and hi >= s_ote_bot
          anti_chase_ok = (c_range <= self.max_chase_atr * atr) and (cl >= s_impulse_low - 0.35 * atr)

          if s_pulled_back and (is_red or pin_reject) and anti_chase_ok:
            rec_id = f"{self.asset_name}|{c_date}|{c['time']}|SELL"
            already_saved = rec_id in self.saved_ids
            current_day_used = day_counts.get(c_date, 0)

            can_emit = (
                (already_saved or current_day_used < MAX_SIGNALS_PER_DAY_PER_ASSET)
                and (i - last_signal_idx >= MIN_COOLDOWN_BARS)
            )
            if can_emit:
              zone_hit = self._zone_match(lo, hi, atr, "SELL")
              if (not self.require_prev_zone) or (zone_hit is not None):
                sl_base = max(s_sweep_high, hi)
                sl = round(sl_base + 0.75 * atr, dec)
                risk = max(sl - cl, 1e-9)
                tp1 = round(min(eq_50, cl - 1.5 * risk), dec)
                tp2 = round(min(disc_25, cl - 2.3 * risk), dec)
                tp3 = round(min(anchor_low, cl - 3.2 * risk), dec)
                rr_tp2 = round((cl - tp2) / risk, 2)

                score, grade, reasons = self._score_pro_setup(
                    c, s_swept_flag, s_sweep_rsi, zone_hit, rr_tp2, "SELL"
                )
                if (
                    score >= self.min_score
                    and rr_tp2 >= self.min_rr
                    and self._is_still_valid(i, "SELL", sl, tp1)
                ):
                  risk_usd = self.account_balance * (self.risk_pct / 100.0)
                  qty = round(risk_usd / risk, 4)
                  self.signals.append({
                      "Asset": self.asset_name,
                      "Feed": self.feed_symbol,
                      "Date": c_date,
                      "Time": f"{c['time']} IST",
                      "dt_str": c["dt_str"],
                      "Candle #": c["id"],
                      "Type": "SELL 🔴",
                      "Grade": grade,
                      "Score": score,
                      "Setup": f"Pro Sweep+Pullback ({reasons})",
                      "Entry": round(cl, dec),
                      "SL": sl,
                      "TP1 (0.50 EQ)": tp1,
                      "TP2 (0.25 Disc)": tp2,
                      "TP3 (05:30 4H Low)": tp3,
                      "R:R (TP2)": f"1:{rr_tp2:.2f}",
                      "Qty (Risk)": qty,
                  })
                  if s_sweep_dt:
                    self.chart_markers.append(
                        (s_sweep_dt, s_sweep_id, s_sweep_high, "Liq Sweep", "#ff5252", 18)
                    )
                  if s_ote_start_dt:
                    end_idx = min(len(self.candles_5m) - 1, i + 4)
                    self.ote_boxes.append(
                        (s_ote_start_dt, self.candles_5m[end_idx]["dt_str"], s_ote_bot, s_ote_top, "rgba(255, 82, 82, 0.18)", "OTE Sell Zone")
                    )
                  if not already_saved:
                    day_counts[c_date] = current_day_used + 1
                  last_signal_idx = i
                  s_state = 0

    self.today_signal_count = day_counts.get(self.today_date, 0)
    curr_cl = self.candles_5m[-1]["close"]

    if self.now_ist.hour * 60 + self.now_ist.minute < ENTRY_START_MINS:
      self.stage_status = "WAITING FOR 09:30 AM IST ⏰"
    elif self.today_signal_count >= MAX_SIGNALS_PER_DAY_PER_ASSET:
      self.stage_status = "DAILY LIMIT REACHED (2/2) 🔒"
    elif self.anchor_530_low <= curr_cl <= self.anchor_530_high:
      self.stage_status = "MIDDLE ZONE — NO ENTRY 🚫"
    elif b_state == 3:
      self.stage_status = "BUY ARMED: Waiting OTE Pullback 🎯"
    elif b_state == 2:
      self.stage_status = "LIQ SWEPT: Waiting Bullish CHoCH 🦈"
    elif b_state == 1:
      self.stage_status = "BELOW 05:30 LOW: Watching Sweep"
    elif s_state == 3:
      self.stage_status = "SELL ARMED: Waiting OTE Pullback 🎯"
    elif s_state == 2:
      self.stage_status = "LIQ SWEPT: Waiting Bearish CHoCH 🦈"
    elif s_state == 1:
      self.stage_status = "ABOVE 05:30 HIGH: Watching Sweep"
    elif self.signals:
      self.stage_status = f"ACTIVE PRO SIGNAL ({self.today_signal_count}/2 Today) ✅"
    else:
      self.stage_status = "SCANNING OUTSIDE 05:30 4H ⏳"

    self.signals.sort(key=lambda x: x["Candle #"])


# ---------------------------------------------------------
# TRADINGVIEW-STYLE INTERACTIVE CHART RENDERER (PLOTLY)
# ---------------------------------------------------------
def render_tradingview_chart(engine, selected_asset, dec):
  plot_candles = engine.candles_5m[-160:]
  df_plot = pd.DataFrame(plot_candles)
  curr_p = plot_candles[-1]["close"]
  min_dt = plot_candles[0]["dt_str"]
  max_dt = plot_candles[-1]["dt_str"]

  if HAS_PLOTLY:
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.02,
        row_heights=[0.82, 0.18],
    )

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

    vol_colors = [
        "rgba(38, 166, 154, 0.45)" if cl >= op else "rgba(239, 83, 80, 0.45)"
        for op, cl in zip(df_plot["open"], df_plot["close"])
    ]
    fig.add_trace(
        go.Bar(
            x=df_plot["dt_str"],
            y=df_plot["volume"],
            marker_color=vol_colors,
            name="Volume",
            showlegend=False,
        ),
        row=2,
        col=1,
    )

    fig.add_hrect(
        y0=engine.anchor_530_low,
        y1=engine.anchor_530_high,
        fillcolor="rgba(255, 179, 0, 0.08)",
        line_width=0,
        annotation_text="05:30 4H MIDDLE ZONE (NO ENTRY)",
        annotation_position="top left",
        annotation_font_color="rgba(255, 193, 7, 0.65)",
        annotation_font_size=10,
        row=1,
        col=1,
    )

    if engine.active_demand_zone:
      dz = engine.active_demand_zone
      fig.add_hrect(
          y0=dz["low"],
          y1=dz["high"],
          fillcolor="rgba(0, 191, 165, 0.18)",
          line_width=0,
          annotation_text=f"{dz['source']} ({dz['date']})",
          annotation_position="bottom left",
          annotation_font_color="#00e5ff",
          annotation_font_size=10,
          row=1,
          col=1,
      )
    if engine.active_supply_zone:
      sz = engine.active_supply_zone
      fig.add_hrect(
          y0=sz["low"],
          y1=sz["high"],
          fillcolor="rgba(255, 23, 68, 0.18)",
          line_width=0,
          annotation_text=f"{sz['source']} ({sz['date']})",
          annotation_position="top left",
          annotation_font_color="#ff5252",
          annotation_font_size=10,
          row=1,
          col=1,
      )

    fig.add_hline(
        y=engine.anchor_530_high,
        line_dash="dashdot",
        line_color="#ffab00",
        line_width=1.6,
        annotation_text=f"05:30 4H High: {engine.anchor_530_high:.{dec}f}",
        annotation_position="top right",
        annotation_font_color="#ffab00",
        row=1,
        col=1,
    )
    fig.add_hline(
        y=engine.anchor_530_low,
        line_dash="dashdot",
        line_color="#00e5ff",
        line_width=1.6,
        annotation_text=f"05:30 4H Low: {engine.anchor_530_low:.{dec}f}",
        annotation_position="bottom right",
        annotation_font_color="#00e5ff",
        row=1,
        col=1,
    )

    live_col = "#26a69a" if curr_p >= plot_candles[-1]["open"] else "#ef5350"
    fig.add_hline(
        y=curr_p,
        line_dash="dot",
        line_color=live_col,
        line_width=1.2,
        annotation_text=f"LIVE {curr_p:.{dec}f}",
        annotation_position="right",
        annotation_bgcolor=live_col,
        annotation_font_color="white",
        annotation_font_size=11,
        row=1,
        col=1,
    )

    if engine.entry_start_dt and engine.entry_start_dt >= min_dt:
      fig.add_vline(
          x=engine.entry_start_dt,
          line_dash="dash",
          line_color="#b388ff",
          line_width=1.3,
          row=1,
          col=1,
      )
      fig.add_annotation(
          x=engine.entry_start_dt,
          y=engine.anchor_530_high,
          text="09:30 AM IST Start",
          showarrow=False,
          yshift=14,
          font=dict(color="#b388ff", size=10),
          row=1,
          col=1,
      )

    for x0, x1, y0, y1, col, lbl in engine.ote_boxes:
      if x1 >= min_dt:
        fig.add_shape(
            type="rect",
            x0=max(x0, min_dt),
            x1=min(x1, max_dt),
            y0=y0,
            y1=y1,
            fillcolor=col,
            line=dict(color=col, width=1),
            row=1,
            col=1,
        )

    for dt_s, _, price, lbl, col, y_off in engine.chart_markers:
      if dt_s >= min_dt:
        fig.add_annotation(
            x=dt_s,
            y=price,
            text=f"🦈 {lbl}",
            showarrow=True,
            arrowhead=2,
            arrowcolor=col,
            ay=y_off,
            font=dict(color=col, size=10),
            row=1,
            col=1,
        )

    for sig in engine.signals:
      if sig["dt_str"] < min_dt:
        continue
      is_b = "BUY" in sig["Type"]
      badge_col = "#00c853" if is_b else "#d50000"
      fig.add_annotation(
          x=sig["dt_str"],
          y=sig["Entry"],
          text=f"<b>{'BUY' if is_b else 'SELL'} {sig['Grade']} @ {sig['Entry']:.{dec}f}</b>",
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
      fig.add_hline(
          y=sig["SL"],
          line_dash="dot",
          line_color="#ff5252",
          line_width=1.0,
          annotation_text=f"SL: {sig['SL']:.{dec}f}",
          annotation_position="bottom right",
          annotation_font_color="#ff5252",
          row=1,
          col=1,
      )
      fig.add_hline(
          y=sig["TP1 (0.50 EQ)"],
          line_dash="dot",
          line_color="#69f0ae",
          line_width=1.0,
          annotation_text=f"TP1: {sig['TP1 (0.50 EQ)']:.{dec}f}",
          annotation_position="top right",
          annotation_font_color="#69f0ae",
          row=1,
          col=1,
      )

    fig.update_layout(
        title=f"{selected_asset} 5m — {engine.feed_symbol} | Real-Time Delta V4 Chart",
        template="plotly_dark",
        paper_bgcolor="#131722",
        plot_bgcolor="#131722",
        height=640,
        margin=dict(l=15, r=70, t=48, b=20),
        xaxis_rangeslider_visible=False,
        hovermode="x unified",
        dragmode="pan",
    )
    fig.update_xaxes(
        showgrid=True,
        gridcolor="#1e222d",
        showspikes=True,
        spikemode="across",
        spikesnap="cursor",
        spikecolor="#787b86",
        spikethickness=1,
        type="category",
        nticks=12,
    )
    fig.update_yaxes(
        side="right",
        showgrid=True,
        gridcolor="#1e222d",
        showspikes=True,
        spikemode="across",
        spikecolor="#787b86",
        spikethickness=1,
        row=1,
        col=1,
    )
    fig.update_yaxes(side="right", showgrid=False, row=2, col=1)

    st.plotly_chart(
        fig,
        use_container_width=True,
        config={"scrollZoom": True, "displaylogo": False},
    )
  else:
    st.warning("⚠️ Real-time interactive TradingView chart ke liye `requirements.txt` mein `plotly` add karo.")
    fig, ax = plt.subplots(figsize=(13, 6.5), dpi=105)
    for c in plot_candles:
      col = "#26a69a" if c["close"] >= c["open"] else "#ef5350"
      ax.bar(c["id"], max(abs(c["close"] - c["open"]), curr_p * 0.00025), bottom=min(c["open"], c["close"]), color=col, width=0.62)
      ax.vlines(c["id"], c["low"], c["high"], color=col, linewidth=1.1)
    ax.axhline(engine.anchor_530_high, color="#ffab00", linestyle="-.", linewidth=1.5)
    ax.axhline(engine.anchor_530_low, color="#00e5ff", linestyle="-.", linewidth=1.5)
    ax.set_facecolor("#131722")
    fig.patch.set_facecolor("#1e222d")
    ax.tick_params(colors="white")
    st.pyplot(fig)


# ---------------------------------------------------------
# SCAN ALL 4 ASSETS + UPDATE PERSISTENT HISTORY
# ---------------------------------------------------------
engines = {}
active_signals = []
history_records = load_history()


def _scan_one(asset_name):
  saved_counts, saved_ids = get_daily_record_counts(history_records, asset_name)
  feed_sym, df_4h, df_1h, df_5m = fetch_asset_data(asset_name)
  if df_4h is not None and df_1h is not None and df_5m is not None:
    eng = ProInstitutionalSMCEngine(
        asset_name=asset_name,
        feed_symbol=feed_sym,
        df_4h=df_4h,
        df_1h=df_1h,
        df_5m=df_5m,
        saved_day_counts=saved_counts,
        saved_ids=saved_ids,
        require_prev_zone=require_prev_zone,
        require_sweep=require_sweep_before_entry,
        max_chase_atr=max_chase_atr,
        min_score=min_score,
        min_rr=min_rr,
        scan_window=scan_lookback_bars,
        account_balance=account_balance,
        risk_pct=risk_pct,
    )
    eng.calculate_and_scan()
    return asset_name, eng
  return asset_name, None


with st.spinner("⚡ Fetching Live Delta Exchange Perpetual Data (BTC, GOLD XAUTUSD, SOL, ETH)..."):
  with ThreadPoolExecutor(max_workers=4) as pool:
    futures = [pool.submit(_scan_one, name) for name in ASSETS_4]
    for fut in as_completed(futures):
      name, eng = fut.result()
      if eng and eng.candles_5m:
        engines[name] = eng
        active_signals.extend(eng.signals)
        history_records = update_history(
            history_records, name, eng.signals, eng.candles_5m
        )

save_history(history_records)

# ---------------------------------------------------------
# TOP PERFORMANCE & DAILY QUOTA STRIP
# ---------------------------------------------------------
closed_trades = [r for r in history_records if r.get("Status") != "OPEN ⏳"]
wins = [r for r in closed_trades if "TP" in r.get("Status", "")]
win_rate = (len(wins) / len(closed_trades) * 100.0) if closed_trades else 0.0

k1, k2, k3, k4 = st.columns(4)
k1.metric("Active Pro Signals", len(active_signals))
k2.metric("Saved Total Trades", len(history_records))
k3.metric("Historical Win Rate", f"{win_rate:.1f}%" if closed_trades else "N/A")
k4.metric("Live Feed", "Delta Perpetuals ⚡")

st.markdown("#### 🛡️ Live 4-Asset Prices, Daily Quota & Stage")
q_cols = st.columns(4)
for idx, asset in enumerate(ASSETS_4):
  eng = engines.get(asset)
  if eng:
    used = eng.today_signal_count
    q_cols[idx].metric(
        label=f"{asset} ({used}/{MAX_SIGNALS_PER_DAY_PER_ASSET} Today)",
        value=f"{eng.candles_5m[-1]['close']:.{get_decimals(eng.candles_5m[-1]['close'])}f}",
        delta=eng.stage_status,
        delta_color="off",
    )
  else:
    q_cols[idx].metric(label=asset, value="Offline", delta="Feed Error", delta_color="off")

st.subheader("🔥 Live 4-Asset Delta V4 Sniper Signals")
if active_signals:
  sig_df = pd.DataFrame(active_signals).drop(columns=["dt_str"], errors="ignore")
  st.dataframe(sig_df, width="stretch")
else:
  st.info(
      "ℹ️ Abhi BTC, GOLD (XAUTUSD), SOL ya ETH mein 09:30 AM IST ke baad Liquidity Sweep + CHoCH + "
      "OTE Pullback setup complete nahi hua hai."
  )

# ---------------------------------------------------------
# INDIVIDUAL ASSET INSPECTOR (TRADINGVIEW INTERACTIVE CHART)
# ---------------------------------------------------------
st.markdown("---")
st.subheader("📊 Live TradingView-Style Chart Inspector (Delta V4)")

selected_asset = st.selectbox("🔍 Select Asset", options=ASSETS_4, index=1)
engine = engines.get(selected_asset)

if engine and engine.candles_5m and engine.anchor_530_low is not None:
  curr_c = engine.candles_5m[-1]
  curr_p = curr_c["close"]
  dec = get_decimals(curr_p)

  c1, c2, c3, c4 = st.columns(4)
  c1.metric(f"{selected_asset} — {engine.feed_symbol}", f"{curr_p:.{dec}f}")
  c2.metric(
      f"05:30 AM 4H Low – High ({engine.anchor_530_date})",
      f"{engine.anchor_530_low:.{dec}f} – {engine.anchor_530_high:.{dec}f}",
  )
  c3.metric("Live RSI / Vol", f"RSI {curr_c['rsi']:.1f} | {curr_c['vol_ratio']:.1f}x Vol")
  c4.metric("Daily Quota", f"{engine.today_signal_count} / {MAX_SIGNALS_PER_DAY_PER_ASSET}")

  render_tradingview_chart(engine, selected_asset, dec)
else:
  st.error(f"{selected_asset} data fetch failed or 05:30 AM 4H candle unavailable.")

# ---------------------------------------------------------
# PERSISTENT HISTORY TABLE
# ---------------------------------------------------------
if history_records:
  st.markdown("### 📜 4-Asset Delta V4 Trade History (Saved)")
  hist_df = pd.DataFrame(history_records).drop(columns=["id"], errors="ignore")
  st.dataframe(hist_df, width="stretch")
