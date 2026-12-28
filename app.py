from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import ccxt
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_autorefresh import st_autorefresh

# ---------------------------------------------------------
# STREAMLIT PAGE CONFIGURATION (V3 PRO SMC SNIPER)
# ---------------------------------------------------------
st.set_page_config(
    page_title="TWT Pro SMC Sniper V3 (Sweep + CHoCH + Pullback)",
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

st_autorefresh(interval=30000, key="twt_pro_v3_refresh")

st.title("⚡ TRADE WITH TUCKYAA — Pro SMC Sniper V3 (Sweep + CHoCH + Pullback)")

# ONLY 4 ASSETS: BTC, GOLD, SOL, ETH
ASSET_CONFIG = {
    "BTC/USDT": ["BTC/USDT"],
    "GOLD (XAU)": ["PAXG/USDT", "XAUT/USDT"],
    "SOL/USDT": ["SOL/USDT"],
    "ETH/USDT": ["ETH/USDT"],
}
ASSETS_4 = list(ASSET_CONFIG.keys())

MAX_SIGNALS_PER_DAY_PER_ASSET = 2
MIN_COOLDOWN_BARS = 8  # Minimum 40 mins (8 x 5m candles) between Signal #1 and #2
ENTRY_START_MINS = 9 * 60 + 30  # Strictly after 09:30 AM IST (05:30 AM 4H closed)
IST_TZ = ZoneInfo("Asia/Kolkata")
HISTORY_FILE = Path("smc_pro_v3_history.json")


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
  """Returns {date_str: count} and set of existing signal IDs for an asset."""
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
st.sidebar.markdown("### ⚙️ Pro V3 Sniper Settings")
st.sidebar.markdown("---")

st.sidebar.success(
    "🔒 Locked Pro V3 Rules:\n"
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

st.sidebar.markdown("---")
st.sidebar.text("Pro Entry Flow (BUY):")
st.sidebar.text("1. Below 05:30 4H Low (After 09:30)")
st.sidebar.text("2. Sweep Initial Low (Stop-Hunt)")
st.sidebar.text("3. Bullish CHoCH / Displacement")
st.sidebar.text("4. Pullback into OTE / OB Discount")
st.sidebar.text("5. Sniper Entry (No Candle Chasing!)")


# ---------------------------------------------------------
# DATA FETCHING MODULE (CRYPTO + GOLD)
# ---------------------------------------------------------
@st.cache_data(ttl=30)
def fetch_asset_data(asset_name):
  candidate_symbols = ASSET_CONFIG.get(asset_name, [asset_name])
  exchanges_to_try = [ccxt.binance, ccxt.bybit, ccxt.kucoin]

  for sym in candidate_symbols:
    for ex_class in exchanges_to_try:
      try:
        exchange = ex_class({"enableRateLimit": True, "timeout": 15000})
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
              return df.set_index("timestamp")

            return (
                sym,
                to_df(ohlcv_4h),
                to_df(ohlcv_1h),
                to_df(ohlcv_5m),
            )
      except Exception:
        continue
  return None, None, None, None


# ---------------------------------------------------------
# PRO INSTITUTIONAL SMC SNIPER V3 ENGINE
# ---------------------------------------------------------
class ProInstitutionalSMCEngine:
  """
  Pro Institutional Anti-Pullback Entry Model (V3):
  1. 05:30 AM IST 4H Candle High & Low strictly per day.
  2. Entries strictly AFTER 09:30 AM IST (after 05:30 4H candle closes).
  3. Hard No-Middle-Zone block (zero entries between 05:30 Low & High).
  4. Liquidity Sweep (Stop-Hunt) -> CHoCH -> OTE/OB Discount Pullback -> Sniper Entry.
  5. Anti-Chase filter blocks giant impulse candle tops.
  6. Max 2 signals per day per asset.
  """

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
    self.chart_markers = []  # (candle_id, price, label, color, offset_y)
    self.ote_boxes = []  # (start_id, end_id, z_low, z_high, color, label)
    self.entry_start_candle_id = None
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
          and self.entry_start_candle_id is None
      ):
        self.entry_start_candle_id = c_obj["id"]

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
    b_sweep_rsi = None
    b_choch_level = None
    b_impulse_high = None
    b_ote_top = None
    b_ote_bot = None
    b_ote_start_id = None
    b_swept_flag = False
    b_pulled_back = False

    s_state = 0
    s_inducement_high = None
    s_sweep_high = None
    s_sweep_id = None
    s_sweep_rsi = None
    s_choch_level = None
    s_impulse_low = None
    s_ote_top = None
    s_ote_bot = None
    s_ote_start_id = None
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
            b_sweep_rsi = c["rsi"]
            b_swept_flag = True
            b_choch_level = max(x["high"] for x in self.candles_5m[max(0, i - 4) : i])
            b_state = 2
          elif (not self.require_sweep) and is_green and cl > b_choch_level:
            b_impulse_high = hi
            leg = max(b_impulse_high - b_sweep_low, atr)
            b_ote_top = b_impulse_high - 0.382 * leg
            b_ote_bot = b_sweep_low
            b_ote_start_id = c["id"]
            b_pulled_back = False
            b_state = 3

        elif b_state == 2:
          if lo < b_sweep_low:
            b_sweep_low = lo
            b_sweep_id = c["id"]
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
            b_ote_start_id = c["id"]
            b_pulled_back = False
            b_state = 3

        elif b_state == 3:
          if lo < b_sweep_low - 0.4 * atr:
            b_sweep_low = lo
            b_sweep_id = c["id"]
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
                  if b_sweep_id:
                    self.chart_markers.append(
                        (b_sweep_id, b_sweep_low, "🦈 Liq Sweep", "#00e5ff", -16)
                    )
                  if b_ote_start_id:
                    self.ote_boxes.append(
                        (b_ote_start_id, c["id"] + 4, b_ote_bot, b_ote_top, "#00e676", "OTE Buy Zone")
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
            s_sweep_rsi = c["rsi"]
            s_swept_flag = True
            s_choch_level = min(x["low"] for x in self.candles_5m[max(0, i - 4) : i])
            s_state = 2
          elif (not self.require_sweep) and is_red and cl < s_choch_level:
            s_impulse_low = lo
            leg = max(s_sweep_high - s_impulse_low, atr)
            s_ote_bot = s_impulse_low + 0.382 * leg
            s_ote_top = s_sweep_high
            s_ote_start_id = c["id"]
            s_pulled_back = False
            s_state = 3

        elif s_state == 2:
          if hi > s_sweep_high:
            s_sweep_high = hi
            s_sweep_id = c["id"]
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
            s_ote_start_id = c["id"]
            s_pulled_back = False
            s_state = 3

        elif s_state == 3:
          if hi > s_sweep_high + 0.4 * atr:
            s_sweep_high = hi
            s_sweep_id = c["id"]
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
                  if s_sweep_id:
                    self.chart_markers.append(
                        (s_sweep_id, s_sweep_high, "🦈 Liq Sweep", "#ff5252", 12)
                    )
                  if s_ote_start_id:
                    self.ote_boxes.append(
                        (s_ote_start_id, c["id"] + 4, s_ote_bot, s_ote_top, "#ff5252", "OTE Sell Zone")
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


with st.spinner("⚡ Scanning BTC, GOLD, SOL & ETH with Pro V3 Sweep + CHoCH + Pullback..."):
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
k4.metric("Entry Model", "Sweep → CHoCH → OTE Pullback")

st.markdown("#### 🛡️ Live 4-Asset Daily Quota & Institutional Stage")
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

st.subheader("🔥 Live 4-Asset Pro V3 Sniper Signals (Anti-Chase Pullback Entries)")
if active_signals:
  st.dataframe(pd.DataFrame(active_signals), width="stretch")
else:
  st.info(
      "ℹ️ Abhi BTC, GOLD, SOL ya ETH mein 09:30 AM IST ke baad Liquidity Sweep + CHoCH + "
      "Discount/Premium OTE Pullback complete nahi hua hai. Overextended spikes blocked hain."
  )

# ---------------------------------------------------------
# INDIVIDUAL ASSET INSPECTOR
# ---------------------------------------------------------
st.markdown("---")
st.subheader("📊 Individual Asset Chart Inspector (Pro V3 — 05:30 AM 4H + Sweep/OTE)")

selected_asset = st.selectbox("🔍 Select Asset", options=ASSETS_4, index=0)
engine = engines.get(selected_asset)

if engine and engine.candles_5m and engine.anchor_530_low is not None:
  curr_c = engine.candles_5m[-1]
  curr_p = curr_c["close"]
  dec = get_decimals(curr_p)

  c1, c2, c3, c4 = st.columns(4)
  c1.metric(f"{selected_asset} ({engine.feed_symbol})", f"{curr_p:.{dec}f}")
  c2.metric(
      f"05:30 AM 4H Low – High ({engine.anchor_530_date})",
      f"{engine.anchor_530_low:.{dec}f} – {engine.anchor_530_high:.{dec}f}",
  )
  c3.metric("Live RSI / Vol", f"RSI {curr_c['rsi']:.1f} | {curr_c['vol_ratio']:.1f}x Vol")
  c4.metric("Daily Quota", f"{engine.today_signal_count} / {MAX_SIGNALS_PER_DAY_PER_ASSET}")

  plot_candles = engine.candles_5m[-160:]
  fig, ax = plt.subplots(figsize=(13, 6.5), dpi=105)

  for c in plot_candles:
    col = "#26a69a" if c["close"] >= c["open"] else "#ef5350"
    body_bot = min(c["open"], c["close"])
    body_h = max(abs(c["close"] - c["open"]), curr_p * 0.00025)
    ax.bar(c["id"], body_h, bottom=body_bot, color=col, width=0.62, edgecolor=col)
    ax.vlines(c["id"], c["low"], c["high"], color=col, linewidth=1.1)

  ax.axhspan(
      engine.anchor_530_low,
      engine.anchor_530_high,
      color="#ffb300",
      alpha=0.10,
      label="05:30 4H MIDDLE ZONE (NO ENTRY 🚫)",
  )

  if engine.active_demand_zone:
    dz = engine.active_demand_zone
    ax.axhspan(
        dz["low"],
        dz["high"],
        color="#00bfa5",
        alpha=0.22,
        label=f"{dz['source']} ({dz['date']})",
    )
  if engine.active_supply_zone:
    sz = engine.active_supply_zone
    ax.axhspan(
        sz["low"],
        sz["high"],
        color="#ff1744",
        alpha=0.22,
        label=f"{sz['source']} ({sz['date']})",
    )

  ax.axhline(
      engine.anchor_530_high,
      color="#ffab00",
      linestyle="-.",
      linewidth=1.7,
      label=f"05:30 AM 4H High (SELL Above): {engine.anchor_530_high:.{dec}f}",
  )
  ax.axhline(
      engine.anchor_530_low,
      color="#00e5ff",
      linestyle="-.",
      linewidth=1.7,
      label=f"05:30 AM 4H Low (BUY Below): {engine.anchor_530_low:.{dec}f}",
  )

  min_plot_id = plot_candles[0]["id"]
  if engine.entry_start_candle_id and engine.entry_start_candle_id >= min_plot_id:
    ax.axvline(
        engine.entry_start_candle_id,
        color="#b388ff",
        linestyle="--",
        linewidth=1.3,
        label="09:30 AM IST (Entry Start)",
    )

  for x1, x2, y1, y2, col, lbl in engine.ote_boxes:
    if x2 >= min_plot_id:
      ax.fill_between(
          [max(x1, min_plot_id), x2],
          y1,
          y2,
          color=col,
          alpha=0.20,
          label=lbl,
      )

  for cid, price, lbl, col, y_off in engine.chart_markers:
    if cid >= min_plot_id:
      ax.scatter(cid, price, color=col, s=65, zorder=5)
      ax.annotate(
          lbl,
          (cid, price),
          textcoords="offset points",
          xytext=(0, y_off),
          ha="center",
          color=col,
          fontsize=8,
          weight="bold",
      )

  for sig in engine.signals:
    if sig["Candle #"] < min_plot_id:
      continue
    is_b = "BUY" in sig["Type"]
    ax.text(
        sig["Candle #"],
        sig["Entry"],
        f" {'BUY' if is_b else 'SELL'} {sig['Grade']} ({sig['Time']}) ",
        color="white",
        weight="bold",
        fontsize=8,
        bbox=dict(
            boxstyle="round,pad=0.22",
            facecolor="#00c853" if is_b else "#d50000",
            alpha=0.95,
        ),
        ha="center",
        va="center",
        zorder=6,
    )
    ax.axhline(sig["SL"], color="#ff5252", linestyle=":", linewidth=0.9, alpha=0.75)
    ax.axhline(sig["TP1 (0.50 EQ)"], color="#69f0ae", linestyle=":", linewidth=0.9, alpha=0.75)

  ax.set_title(
      f"{selected_asset} 5m — Pro V3 Liquidity Sweep + CHoCH + OTE Pullback Sniper",
      color="white",
      fontsize=13,
  )
  ax.set_facecolor("#131722")
  fig.patch.set_facecolor("#1e222d")
  ax.tick_params(colors="white")
  ax.grid(color="#2a2e39", linestyle="--", linewidth=0.5)
  ax.legend(
      loc="upper left",
      facecolor="#1e222d",
      edgecolor="none",
      labelcolor="white",
      fontsize=8,
  )
  st.pyplot(fig)
else:
  st.error(f"{selected_asset} data fetch failed or 05:30 AM 4H candle unavailable.")

# ---------------------------------------------------------
# PERSISTENT HISTORY TABLE
# ---------------------------------------------------------
if history_records:
  st.markdown("### 📜 4-Asset Pro V3 SMC Trade History (Saved)")
  hist_df = pd.DataFrame(history_records).drop(columns=["id"], errors="ignore")
  st.dataframe(hist_df, width="stretch")
