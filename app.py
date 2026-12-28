from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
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
# STREAMLIT PAGE CONFIGURATION (4-ASSET SNIPER SMC ENGINE)
# ---------------------------------------------------------
st.set_page_config(
    page_title="TWT 4-Asset Institutional SMC Sniper",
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

st_autorefresh(interval=30000, key="twt_4_asset_refresh")

st.title("⚡ TRADE WITH TUCKYAA — 4-Asset Institutional SMC Sniper")

# ONLY 4 ASSETS: BTC, GOLD, SOL, ETH
ASSET_CONFIG = {
    "BTC/USDT": ["BTC/USDT"],
    "GOLD (XAU)": ["PAXG/USDT", "XAUT/USDT"],
    "SOL/USDT": ["SOL/USDT"],
    "ETH/USDT": ["ETH/USDT"],
}
ASSETS_4 = list(ASSET_CONFIG.keys())

MAX_SIGNALS_PER_DAY_PER_ASSET = 2
MIN_COOLDOWN_BARS = 6  # Minimum 30 mins (6 x 5m candles) between Signal #1 and #2
HISTORY_FILE = Path("smc_4_assets_history.json")

FIB_COLORS = {
    "0.00": "#00e5ff",
    "0.25": "#76ff03",
    "0.50": "#ffd54f",
    "0.75": "#ff6d00",
    "1.00": "#e040fb",
}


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

  # Track per-day counts already stored for this asset to enforce hard 2/day cap
  day_counts = {}
  for r in by_id.values():
    if r.get("Asset") == asset_name and r.get("Date"):
      day_counts[r["Date"]] = day_counts.get(r["Date"], 0) + 1

  for sig in signals:
    side = "BUY" if "BUY" in sig["Type"] else "SELL"
    rec_id = f"{asset_name}|{sig['Date']}|{sig['Time']}|{side}"
    sig_date = sig["Date"]

    if rec_id not in by_id:
      if day_counts.get(sig_date, 0) >= MAX_SIGNALS_PER_DAY_PER_ASSET:
        continue
      tp3_val = (
          sig.get("TP3 (Range High)")
          if side == "BUY"
          else sig.get("TP3 (Range Low)")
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
    sig_key = f"{rec.get('Date', '')} {rec.get('Time', '')}"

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
st.sidebar.markdown("### ⚙️ 4-Asset SMC Sniper Settings")
st.sidebar.markdown("---")

IANA_TIMEZONES = [
    "Asia/Kolkata",
    "UTC",
    "America/New_York",
    "Europe/London",
    "Asia/Singapore",
]
selected_tz_name = st.sidebar.selectbox(
    "🌍 Trading Timezone (IANA)", options=IANA_TIMEZONES, index=0
)
active_tz = ZoneInfo(selected_tz_name)

macro_tf = st.sidebar.selectbox(
    "📐 Macro Structure TF", options=["8h", "4h", "1d"], index=0
)
strict_530_930 = st.sidebar.checkbox(
    "⏰ Enforce 05:30 4H Anchor + 09:30+ Session", value=True
)
require_prev_zone = st.sidebar.checkbox(
    "🧱 Require Previous Demand/Supply Zone Confluence", value=False
)
min_wick_ratio = st.sidebar.slider(
    "🕯️ Min Rejection Wick Ratio", min_value=0.10, max_value=0.50, value=0.20, step=0.05
)
min_score = st.sidebar.slider(
    "🎯 Min Confluence Score (0-100)", min_value=30, max_value=90, value=55, step=5
)
min_rr = st.sidebar.slider(
    "⚖️ Min Risk:Reward to TP2", min_value=1.0, max_value=4.0, value=1.5, step=0.25
)
scan_lookback_bars = st.sidebar.slider(
    "🕒 Signal Scan Window (5m bars)", min_value=60, max_value=300, value=180, step=12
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
st.sidebar.text("Assets       : BTC, GOLD, SOL, ETH")
st.sidebar.text("Daily Cap    : Max 2 Signals / Asset / Day")
st.sidebar.text("BUY Rule     : Strictly BELOW Low (G->R->G)")
st.sidebar.text("SELL Rule    : Strictly ABOVE High (R->G->R)")
st.sidebar.text("Middle Zone  : HARD BLOCKED 🚫")


# ---------------------------------------------------------
# DATA FETCHING MODULE (CRYPTO + GOLD)
# ---------------------------------------------------------
@st.cache_data(ttl=30)
def fetch_asset_data(asset_name, macro_timeframe="8h"):
  candidate_symbols = ASSET_CONFIG.get(asset_name, [asset_name])
  exchanges_to_try = [ccxt.binance, ccxt.bybit, ccxt.kucoin]

  for sym in candidate_symbols:
    for ex_class in exchanges_to_try:
      try:
        exchange = ex_class({"enableRateLimit": True, "timeout": 15000})
        exchange.load_markets()
        if sym in exchange.markets:
          ohlcv_4h = exchange.fetch_ohlcv(sym, timeframe="4h", limit=80)
          ohlcv_macro = exchange.fetch_ohlcv(sym, timeframe=macro_timeframe, limit=80)
          ohlcv_1h = exchange.fetch_ohlcv(sym, timeframe="1h", limit=168)
          ohlcv_5m = exchange.fetch_ohlcv(sym, timeframe="5m", limit=450)
          if ohlcv_4h and ohlcv_macro and ohlcv_1h and ohlcv_5m:
            def to_df(rows):
              df = pd.DataFrame(
                  rows, columns=["timestamp", "Open", "High", "Low", "Close", "Volume"]
              )
              df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
              return df.set_index("timestamp")

            return (
                sym,
                to_df(ohlcv_4h),
                to_df(ohlcv_macro),
                to_df(ohlcv_1h),
                to_df(ohlcv_5m),
            )
      except Exception:
        continue
  return None, None, None, None, None


# ---------------------------------------------------------
# INSTITUTIONAL SMC SNIPER ENGINE
# ---------------------------------------------------------
class InstitutionalSMCSniperEngine:
  """
  Core Rules:
  1. Max 2 signals per day per asset (enforced across live scan + saved history).
  2. BUY ONLY strictly below Anchor Low; SELL ONLY strictly above Anchor High.
  3. HARD NO-MIDDLE-ZONE filter: zero entries between Anchor Low and Anchor High.
  4. BUY Pattern below Low:
       Green Bounce #1 below Low -> Red Pullback below Low -> Green Confirmation #2
       at the same bounce point as Green #1, ideally aligned with a Previous Demand Zone
       (from previous day / earlier historical origin below Low).
  5. SELL Pattern above High (mirror):
       Red Rejection #1 above High -> Green Pullback above High -> Red Confirmation #2
       at the same rejection point as Red #1, ideally aligned with a Previous Supply Zone.
  6. Confluence Scoring: Previous Zone + Volume Spike + RSI Extreme/Divergence + Wick/Body + R:R.
  """

  def __init__(
      self,
      asset_name,
      feed_symbol,
      df_4h,
      df_macro,
      df_1h,
      df_5m,
      user_tz,
      saved_day_counts,
      saved_ids,
      min_wick=0.20,
      min_score=55,
      min_rr=1.5,
      scan_window=180,
      strict_session=True,
      require_prev_zone=False,
      account_balance=1000.0,
      risk_pct=1.0,
  ):
    self.asset_name = asset_name
    self.feed_symbol = feed_symbol
    self.df_4h = df_4h
    self.df_macro = df_macro
    self.df_1h = df_1h
    self.df_5m = df_5m
    self.user_tz = user_tz
    self.saved_day_counts = dict(saved_day_counts)
    self.saved_ids = set(saved_ids)
    self.min_wick = min_wick
    self.min_score = min_score
    self.min_rr = min_rr
    self.scan_window = scan_window
    self.strict_session = strict_session
    self.require_prev_zone = require_prev_zone
    self.account_balance = account_balance
    self.risk_pct = risk_pct

    self.candles_5m = []
    self.signals = []
    self.range_high = None
    self.range_low = None
    self.fib_levels = {}

    self.anchor_530_high = None
    self.anchor_530_low = None
    self.anchor_530_date = None

    self.prev_demand_zones = []  # Historical / previous-day demand zones below Low
    self.prev_supply_zones = []  # Historical / previous-day supply zones above High
    self.active_demand_zone = None
    self.active_supply_zone = None
    self.bounce_markers = []  # (candle_id, price, label, color)
    self.stage_status = "WAITING"
    self.today_date = datetime.now(user_tz).strftime("%Y-%m-%d")
    self.today_signal_count = self.saved_day_counts.get(self.today_date, 0)

  def _find_530_4h_anchor(self):
    if self.df_4h is None or self.df_4h.empty:
      return
    candidates = []
    for dt_utc, row in self.df_4h.iterrows():
      dt_local = dt_utc.tz_convert(self.user_tz)
      if dt_local.hour == 5 and dt_local.minute == 30:
        candidates.append((dt_local, float(row["High"]), float(row["Low"])))
    if candidates:
      candidates.sort(key=lambda x: x[0])
      dt_local, h, l = candidates[-1]
      self.anchor_530_date = dt_local.strftime("%Y-%m-%d")
      self.anchor_530_high = h
      self.anchor_530_low = l

  def _compute_macro_range_and_fib(self):
    lookback = self.df_macro.iloc[:-1] if len(self.df_macro) > 25 else self.df_macro
    window = lookback.tail(24)

    self.range_high = float(window["High"].max())
    self.range_low = float(window["Low"].min())
    rng = max(self.range_high - self.range_low, 1e-9)

    self.fib_levels = {
        "0.00": self.range_low,
        "0.25": self.range_low + 0.25 * rng,
        "0.50": self.range_low + 0.50 * rng,
        "0.75": self.range_low + 0.75 * rng,
        "1.00": self.range_high,
    }

  def _find_previous_demand_supply_zones(self, anchor_low, anchor_high):
    """
    Detects previous-day / historical institutional Demand Zones below anchor_low
    (where buyers previously launched upward from below the low) and Supply Zones
    above anchor_high (where sellers previously dropped price from above the high).
    """
    demand_zones = []
    supply_zones = []

    # 1) Previous day(s) 1H institutional origin zones
    if self.df_1h is not None and len(self.df_1h) >= 6:
      rows = list(self.df_1h.iterrows())
      for i in range(1, len(rows) - 2):
        dt_utc, r = rows[i]
        dt_local = dt_utc.tz_convert(self.user_tz)
        date_str = dt_local.strftime("%Y-%m-%d")
        o, h, l, cl = float(r["Open"]), float(r["High"]), float(r["Low"]), float(r["Close"])
        nxt1 = rows[i + 1][1]
        nxt2 = rows[i + 2][1]

        # Bullish origin below anchor_low (previous day or earlier)
        if l < anchor_low and (date_str < self.today_date or i < len(rows) - 8):
          impulse_up = (
              float(nxt1["Close"]) > max(o, cl)
              and float(nxt2["High"]) > h
          )
          if impulse_up:
            z_low = l
            z_high = min(max(o, cl, l + (h - l) * 0.6), anchor_low)
            if z_high > z_low:
              demand_zones.append({
                  "low": z_low,
                  "high": z_high,
                  "date": date_str,
                  "source": "Prev-1H Demand",
              })

        # Bearish origin above anchor_high (previous day or earlier)
        if h > anchor_high and (date_str < self.today_date or i < len(rows) - 8):
          impulse_dn = (
              float(nxt1["Close"]) < min(o, cl)
              and float(nxt2["Low"]) < l
          )
          if impulse_dn:
            z_high = h
            z_low = max(min(o, cl, h - (h - l) * 0.6), anchor_high)
            if z_high > z_low:
              supply_zones.append({
                  "low": z_low,
                  "high": z_high,
                  "date": date_str,
                  "source": "Prev-1H Supply",
              })

    # 2) Earlier 5m origin zones (previous day or earlier swings below Low / above High)
    for i in range(2, max(2, len(self.candles_5m) - 10)):
      c = self.candles_5m[i]
      nxt = self.candles_5m[i + 1]
      nxt2 = self.candles_5m[i + 2]
      if c["low"] < anchor_low and c["close"] < c["open"]:
        if nxt["close"] > c["high"] and nxt2["close"] > nxt["open"]:
          z_low = c["low"]
          z_high = min(max(c["open"], c["high"]), anchor_low)
          if z_high > z_low:
            demand_zones.append({
                "low": z_low,
                "high": z_high,
                "date": c["date"],
                "source": "Prev-5m Demand",
            })
      if c["high"] > anchor_high and c["close"] > c["open"]:
        if nxt["close"] < c["low"] and nxt2["close"] < nxt["open"]:
          z_high = c["high"]
          z_low = max(min(c["open"], c["low"]), anchor_high)
          if z_high > z_low:
            supply_zones.append({
                "low": z_low,
                "high": z_high,
                "date": c["date"],
                "source": "Prev-5m Supply",
            })

    self.prev_demand_zones = demand_zones[-8:]
    self.prev_supply_zones = supply_zones[-8:]

    # Pick nearest active demand below anchor_low and supply above anchor_high for chart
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

  def _score_setup(self, c, first_bounce_rsi, zone_hit, rr_tp2, side):
    score = 0
    reasons = []

    # 1) Previous Demand / Supply Zone alignment (+25)
    if zone_hit is not None:
      score += 25
      reasons.append(zone_hit["source"])

    # 2) Volume spike (+20)
    if c["vol_ratio"] >= 1.25:
      score += 20
      reasons.append(f"Vol {c['vol_ratio']:.1f}x")
    elif c["vol_ratio"] >= 1.0:
      score += 10

    # 3) RSI Extreme & Divergence (+20)
    if side == "BUY":
      if c["rsi"] <= 40:
        score += 12
        reasons.append(f"RSI {c['rsi']:.0f}")
      if first_bounce_rsi is not None and c["rsi"] > first_bounce_rsi:
        score += 8
        reasons.append("Bull RSI Div")
    else:
      if c["rsi"] >= 60:
        score += 12
        reasons.append(f"RSI {c['rsi']:.0f}")
      if first_bounce_rsi is not None and c["rsi"] < first_bounce_rsi:
        score += 8
        reasons.append("Bear RSI Div")

    # 4) Rejection wick & candle strength (+20)
    rng = max(c["high"] - c["low"], 1e-9)
    body = abs(c["close"] - c["open"])
    if side == "BUY":
      wick = max(0.0, min(c["open"], c["close"]) - c["low"])
    else:
      wick = max(0.0, c["high"] - max(c["open"], c["close"]))

    wick_ratio = wick / rng
    body_ratio = body / rng
    if wick_ratio >= self.min_wick:
      score += 12
      reasons.append("Strong Wick")
    if body_ratio >= 0.35:
      score += 8

    # 5) Risk:Reward quality (+15)
    if rr_tp2 >= 2.5:
      score += 15
      reasons.append(f"RR 1:{rr_tp2:.1f}")
    elif rr_tp2 >= self.min_rr:
      score += 10

    score = min(100, score)
    if score >= 80:
      grade = "A+ 🔥"
    elif score >= 65:
      grade = "A ✅"
    else:
      grade = "B ⚡"
    return score, grade, ", ".join(reasons) if reasons else "Double-Tap Reversal"

  def calculate_and_scan(self):
    if (
        self.df_macro is None or self.df_macro.empty
        or self.df_1h is None or self.df_1h.empty
        or self.df_5m is None or self.df_5m.empty
    ):
      return

    self._find_530_4h_anchor()
    self._compute_macro_range_and_fib()

    # Indicators on 5m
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
      dt_user = dt_utc.tz_convert(self.user_tz)
      atr = float(atr_s.iloc[idx]) if not pd.isna(atr_s.iloc[idx]) else float(r["Close"]) * 0.002
      rsi = float(rsi_s.iloc[idx]) if not pd.isna(rsi_s.iloc[idx]) else 50.0
      vol = float(r["Volume"])
      vol_avg = float(vol_sma_s.iloc[idx]) if not pd.isna(vol_sma_s.iloc[idx]) and vol_sma_s.iloc[idx] > 0 else max(vol, 1.0)
      mins_from_midnight = dt_user.hour * 60 + dt_user.minute
      self.candles_5m.append({
          "id": idx + 1,
          "time": dt_user.strftime("%H:%M"),
          "date": dt_user.strftime("%Y-%m-%d"),
          "dt_user": dt_user,
          "mins": mins_from_midnight,
          "open": float(r["Open"]),
          "high": float(r["High"]),
          "low": float(r["Low"]),
          "close": float(r["Close"]),
          "volume": vol,
          "vol_ratio": vol / vol_avg if vol_avg > 0 else 1.0,
          "atr": atr,
          "rsi": rsi,
      })

    if not self.candles_5m:
      return

    anchor_low = self.anchor_530_low if self.anchor_530_low is not None else self.range_low
    anchor_high = self.anchor_530_high if self.anchor_530_high is not None else self.range_high
    self.anchor_530_low = anchor_low
    self.anchor_530_high = anchor_high

    self._find_previous_demand_supply_zones(anchor_low, anchor_high)

    eq_50 = (anchor_low + anchor_high) / 2.0
    disc_25 = anchor_low + 0.25 * (anchor_high - anchor_low)
    prem_75 = anchor_low + 0.75 * (anchor_high - anchor_low)

    # Track daily signal count combining saved history + new signals
    day_counts = dict(self.saved_day_counts)
    last_signal_idx = -999

    # BUY State Machine (Strictly BELOW anchor_low):
    # Green Bounce #1 below Low -> Red Pullback below Low -> Green Confirmation #2 at same point
    buy_state = 0
    buy_bounce_low = None
    buy_bounce_rsi = None
    buy_bounce_id = None

    # SELL State Machine (Strictly ABOVE anchor_high):
    # Red Rejection #1 above High -> Green Pullback above High -> Red Confirmation #2 at same point
    sell_state = 0
    sell_reject_high = None
    sell_reject_rsi = None
    sell_reject_id = None

    start_i = max(4, len(self.candles_5m) - self.scan_window)
    for i in range(start_i, len(self.candles_5m)):
      c = self.candles_5m[i]
      if self.strict_session and c["mins"] < (9 * 60 + 30):
        continue

      c_date = c["date"]
      cl = c["close"]
      op = c["open"]
      hi = c["high"]
      lo = c["low"]
      atr = c["atr"]
      dec = get_decimals(cl)

      is_green = cl > op
      is_red = cl < op
      point_tol = max(1.2 * atr, cl * 0.0025)

      # HARD NO-MIDDLE-ZONE GUARD:
      # If price is inside [anchor_low, anchor_high], NEVER generate a signal.
      in_middle_zone = (anchor_low <= cl <= anchor_high)
      if in_middle_zone:
        # Price re-entered middle zone; reset pending sub-low / above-high bounce states
        buy_state = 0
        sell_state = 0
        continue

      # ------------------------------------------------------
      # BUY PATH: STRICTLY BELOW ANCHOR LOW (cl < anchor_low)
      # ------------------------------------------------------
      if cl < anchor_low and lo < anchor_low:
        sell_state = 0

        if buy_state == 0:
          # Step 1: First GREEN bounce candle below Low
          rng = max(hi - lo, 1e-9)
          lower_wick = max(0.0, op - lo)
          if is_green and ((lower_wick / rng) >= (self.min_wick * 0.6) or (cl - op) > 0.3 * atr):
            buy_state = 1
            buy_bounce_low = lo
            buy_bounce_rsi = c["rsi"]
            buy_bounce_id = c["id"]

        elif buy_state == 1:
          # Step 2: RED pullback candle still below Low testing near bounce point
          if lo < buy_bounce_low - 1.5 * atr:
            # Broke down lower; wait for fresh green bounce
            buy_state = 0
          elif is_red and lo <= (buy_bounce_low + 1.8 * atr):
            buy_state = 2

        elif buy_state == 2:
          # Step 3: Second GREEN candle at the SAME point as Green #1, still below Low
          if lo < buy_bounce_low - 1.5 * atr:
            buy_state = 0
          elif is_green and abs(lo - buy_bounce_low) <= point_tol:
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
                sl_base = min(buy_bounce_low, lo, zone_hit["low"] if zone_hit else lo)
                sl = round(sl_base - 1.1 * atr, dec)
                risk = max(cl - sl, 1e-9)
                tp1 = round(max(eq_50, cl + 1.5 * risk), dec)
                tp2 = round(max(prem_75, cl + 2.2 * risk), dec)
                tp3 = round(max(anchor_high, self.range_high, cl + 3.0 * risk), dec)
                rr_tp2 = round((tp2 - cl) / risk, 2)

                score, grade, reasons = self._score_setup(
                    c, buy_bounce_rsi, zone_hit, rr_tp2, "BUY"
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
                      "Time": c["time"],
                      "Candle #": c["id"],
                      "Type": "BUY 🟢",
                      "Grade": grade,
                      "Score": score,
                      "Setup": f"Below-Low G->R->G ({reasons})",
                      "Entry": round(cl, dec),
                      "SL": sl,
                      "TP1 (0.50 EQ)": tp1,
                      "TP2 (0.75 Prem)": tp2,
                      "TP3 (Range High)": tp3,
                      "R:R (TP2)": f"1:{rr_tp2:.2f}",
                      "Qty (Risk)": qty,
                  })
                  self.bounce_markers.append(
                      (buy_bounce_id, buy_bounce_low, "G1 Bounce", "#00e5ff")
                  )
                  if not already_saved:
                    day_counts[c_date] = current_day_used + 1
                  last_signal_idx = i
                  buy_state = 0

      # ------------------------------------------------------
      # SELL PATH: STRICTLY ABOVE ANCHOR HIGH (cl > anchor_high)
      # ------------------------------------------------------
      elif cl > anchor_high and hi > anchor_high:
        buy_state = 0

        if sell_state == 0:
          # Step 1: First RED rejection candle above High
          rng = max(hi - lo, 1e-9)
          upper_wick = max(0.0, hi - op)
          if is_red and ((upper_wick / rng) >= (self.min_wick * 0.6) or (op - cl) > 0.3 * atr):
            sell_state = 1
            sell_reject_high = hi
            sell_reject_rsi = c["rsi"]
            sell_reject_id = c["id"]

        elif sell_state == 1:
          # Step 2: GREEN pullback candle still above High testing near rejection point
          if hi > sell_reject_high + 1.5 * atr:
            sell_state = 0
          elif is_green and hi >= (sell_reject_high - 1.8 * atr):
            sell_state = 2

        elif sell_state == 2:
          # Step 3: Second RED candle at the SAME point as Red #1, still above High
          if hi > sell_reject_high + 1.5 * atr:
            sell_state = 0
          elif is_red and abs(hi - sell_reject_high) <= point_tol:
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
                sl_base = max(sell_reject_high, hi, zone_hit["high"] if zone_hit else hi)
                sl = round(sl_base + 1.1 * atr, dec)
                risk = max(sl - cl, 1e-9)
                tp1 = round(min(eq_50, cl - 1.5 * risk), dec)
                tp2 = round(min(disc_25, cl - 2.2 * risk), dec)
                tp3 = round(min(anchor_low, self.range_low, cl - 3.0 * risk), dec)
                rr_tp2 = round((cl - tp2) / risk, 2)

                score, grade, reasons = self._score_setup(
                    c, sell_reject_rsi, zone_hit, rr_tp2, "SELL"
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
                      "Time": c["time"],
                      "Candle #": c["id"],
                      "Type": "SELL 🔴",
                      "Grade": grade,
                      "Score": score,
                      "Setup": f"Above-High R->G->R ({reasons})",
                      "Entry": round(cl, dec),
                      "SL": sl,
                      "TP1 (0.50 EQ)": tp1,
                      "TP2 (0.25 Disc)": tp2,
                      "TP3 (Range Low)": tp3,
                      "R:R (TP2)": f"1:{rr_tp2:.2f}",
                      "Qty (Risk)": qty,
                  })
                  self.bounce_markers.append(
                      (sell_reject_id, sell_reject_high, "R1 Reject", "#ff5252")
                  )
                  if not already_saved:
                    day_counts[c_date] = current_day_used + 1
                  last_signal_idx = i
                  sell_state = 0

    self.today_signal_count = day_counts.get(self.today_date, 0)
    curr_cl = self.candles_5m[-1]["close"]

    if self.today_signal_count >= MAX_SIGNALS_PER_DAY_PER_ASSET:
      self.stage_status = "DAILY LIMIT REACHED (2/2) 🔒"
    elif anchor_low <= curr_cl <= anchor_high:
      self.stage_status = "MIDDLE ZONE — NO ENTRY 🚫"
    elif buy_state == 2:
      self.stage_status = "BUY READY: Waiting Green #2 🟢"
    elif buy_state == 1:
      self.stage_status = "BELOW LOW: G1 Bounce Done"
    elif sell_state == 2:
      self.stage_status = "SELL READY: Waiting Red #2 🔴"
    elif sell_state == 1:
      self.stage_status = "ABOVE HIGH: R1 Reject Done"
    elif self.signals:
      self.stage_status = f"ACTIVE SIGNAL ({self.today_signal_count}/2 Today) ✅"
    else:
      self.stage_status = "SCANNING EXTREMES ⏳"

    self.signals.sort(key=lambda x: x["Candle #"])


# ---------------------------------------------------------
# SCAN ALL 4 ASSETS + UPDATE PERSISTENT HISTORY
# ---------------------------------------------------------
engines = {}
active_signals = []
history_records = load_history()


def _scan_one(asset_name):
  saved_counts, saved_ids = get_daily_record_counts(history_records, asset_name)
  feed_sym, df_4h, df_macro, df_1h, df_5m = fetch_asset_data(asset_name, macro_tf)
  if df_4h is not None and df_macro is not None and df_1h is not None and df_5m is not None:
    eng = InstitutionalSMCSniperEngine(
        asset_name=asset_name,
        feed_symbol=feed_sym,
        df_4h=df_4h,
        df_macro=df_macro,
        df_1h=df_1h,
        df_5m=df_5m,
        user_tz=active_tz,
        saved_day_counts=saved_counts,
        saved_ids=saved_ids,
        min_wick=min_wick_ratio,
        min_score=min_score,
        min_rr=min_rr,
        scan_window=scan_lookback_bars,
        strict_session=strict_530_930,
        require_prev_zone=require_prev_zone,
        account_balance=account_balance,
        risk_pct=risk_pct,
    )
    eng.calculate_and_scan()
    return asset_name, eng
  return asset_name, None


with st.spinner("⚡ Scanning BTC, GOLD, SOL & ETH (Max 2/day, No Middle Zone)..."):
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
k1.metric("Active Signals Found", len(active_signals))
k2.metric("Saved Total Trades", len(history_records))
k3.metric("Historical Win Rate", f"{win_rate:.1f}%" if closed_trades else "N/A")
k4.metric("Daily Cap Rule", f"Max {MAX_SIGNALS_PER_DAY_PER_ASSET} / Asset / Day")

st.markdown("#### 🛡️ Live 4-Asset Daily Quota & Zone Status")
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

st.subheader("🔥 Live 4-Asset Sniper Signals (Strictly Outside Low/High)")
if active_signals:
  st.dataframe(pd.DataFrame(active_signals), width="stretch")
else:
  st.info(
      "ℹ️ Abhi BTC, GOLD, SOL ya ETH mein Low ke neeche (G→R→G) ya High ke upar (R→G→R) "
      "valid sniper setup complete nahi hua hai. Middle zone entries strictly blocked hain."
  )

# ---------------------------------------------------------
# INDIVIDUAL ASSET INSPECTOR
# ---------------------------------------------------------
st.markdown("---")
st.subheader("📊 Individual Asset Chart Inspector")

selected_asset = st.selectbox("🔍 Select Asset", options=ASSETS_4, index=0)
engine = engines.get(selected_asset)

if engine and engine.candles_5m:
  curr_c = engine.candles_5m[-1]
  curr_p = curr_c["close"]
  dec = get_decimals(curr_p)

  c1, c2, c3, c4 = st.columns(4)
  c1.metric(f"{selected_asset} ({engine.feed_symbol})", f"{curr_p:.{dec}f}")
  c2.metric(
      "Anchor Low – High (No-Trade Middle)",
      f"{engine.anchor_530_low:.{dec}f} – {engine.anchor_530_high:.{dec}f}",
  )
  c3.metric("Live RSI / Vol", f"RSI {curr_c['rsi']:.1f} | {curr_c['vol_ratio']:.1f}x Vol")
  c4.metric("Daily Quota", f"{engine.today_signal_count} / {MAX_SIGNALS_PER_DAY_PER_ASSET}")

  # Plot recent 160 candles for crisp visibility
  plot_candles = engine.candles_5m[-160:]
  fig, ax = plt.subplots(figsize=(13, 6.5), dpi=105)

  for c in plot_candles:
    col = "#26a69a" if c["close"] >= c["open"] else "#ef5350"
    body_bot = min(c["open"], c["close"])
    body_h = max(abs(c["close"] - c["open"]), curr_p * 0.00025)
    ax.bar(c["id"], body_h, bottom=body_bot, color=col, width=0.62, edgecolor=col)
    ax.vlines(c["id"], c["low"], c["high"], color=col, linewidth=1.1)

  # Shade NO-TRADE MIDDLE ZONE between Anchor Low and Anchor High
  ax.axhspan(
      engine.anchor_530_low,
      engine.anchor_530_high,
      color="#ffb300",
      alpha=0.09,
      label="NO-TRADE MIDDLE ZONE 🚫",
  )

  # Previous Demand Zone (below Low) & Previous Supply Zone (above High)
  if engine.active_demand_zone:
    dz = engine.active_demand_zone
    ax.axhspan(
        dz["low"],
        dz["high"],
        color="#00bfa5",
        alpha=0.24,
        label=f"{dz['source']} ({dz['date']})",
    )
  if engine.active_supply_zone:
    sz = engine.active_supply_zone
    ax.axhspan(
        sz["low"],
        sz["high"],
        color="#ff1744",
        alpha=0.24,
        label=f"{sz['source']} ({sz['date']})",
    )

  ax.axhline(
      engine.anchor_530_high,
      color="#ffab00",
      linestyle="-.",
      linewidth=1.5,
      label=f"Anchor High (SELL Above): {engine.anchor_530_high:.{dec}f}",
  )
  ax.axhline(
      engine.anchor_530_low,
      color="#00e5ff",
      linestyle="-.",
      linewidth=1.5,
      label=f"Anchor Low (BUY Below): {engine.anchor_530_low:.{dec}f}",
  )

  min_plot_id = plot_candles[0]["id"]
  for cid, price, lbl, col in engine.bounce_markers:
    if cid >= min_plot_id:
      ax.scatter(cid, price, color=col, s=55, zorder=5)
      ax.annotate(
          lbl,
          (cid, price),
          textcoords="offset points",
          xytext=(0, -14 if "G1" in lbl else 10),
          ha="center",
          color=col,
          fontsize=7.5,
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
    ax.axhline(sig["SL"], color="#ff5252", linestyle=":", linewidth=0.9, alpha=0.7)
    ax.axhline(sig["TP1 (0.50 EQ)"], color="#69f0ae", linestyle=":", linewidth=0.9, alpha=0.7)

  ax.set_title(
      f"{selected_asset} 5m — Extreme-Only G→R→G / R→G→R Sniper (Max 2/Day)",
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
  st.error(f"{selected_asset} data fetch failed.")

# ---------------------------------------------------------
# PERSISTENT HISTORY TABLE
# ---------------------------------------------------------
if history_records:
  st.markdown("### 📜 4-Asset SMC Trade History (Saved)")
  hist_df = pd.DataFrame(history_records).drop(columns=["id"], errors="ignore")
  st.dataframe(hist_df, width="stretch")
