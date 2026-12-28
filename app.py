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
# STREAMLIT PAGE CONFIGURATION (10 ASSETS SMC)
# ---------------------------------------------------------
st.set_page_config(
    page_title="TWT 10-Asset Institutional SMC Engine",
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

st_autorefresh(interval=30000, key="twt_10_refresh")

st.title("⚡ TRADE WITH TUCKYAA — 10-Asset Institutional SMC Engine")

ASSETS_10 = [
    "BTC/USDT",
    "ETH/USDT",
    "SOL/USDT",
    "XRP/USDT",
    "BNB/USDT",
    "DOGE/USDT",
    "ADA/USDT",
    "AVAX/USDT",
    "LINK/USDT",
    "SUI/USDT",
]

HISTORY_FILE = Path("smc_10_assets_history.json")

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
  else:
    return 2


# ---------------------------------------------------------
# PERSISTENT HISTORY HELPERS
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


def update_history(records, symbol, signals, candles_5m):
  by_id = {r["id"]: r for r in records if isinstance(r, dict) and "id" in r}
  changed = False

  for sig in signals:
    side = "BUY" if "BUY" in sig["Type"] else "SELL"
    rec_id = f"{symbol}|{sig['Date']}|{sig['Time']}|{side}"
    tp3_val = sig.get("TP3 (Range High)") if side == "BUY" else sig.get("TP3 (Range Low)")
    if rec_id not in by_id:
      by_id[rec_id] = {
          "id": rec_id,
          "Asset": symbol,
          "Date": sig["Date"],
          "Time": sig["Time"],
          "Type": sig["Type"],
          "Setup": sig["Setup"],
          "Entry": float(sig["Entry"]),
          "SL": float(sig["SL"]),
          "TP1": float(sig["TP1 (0.50 EQ)"]),
          "TP2": float(sig["TP2 (0.75 Prem)"] if side == "BUY" else sig["TP2 (0.25 Disc)"]),
          "TP3": float(tp3_val),
          "TP1_Hit": False,
          "TP2_Hit": False,
          "TP3_Hit": False,
          "SL_Hit": False,
          "Status": "OPEN ⏳",
      }
      changed = True

  for rec in by_id.values():
    if rec.get("Asset") != symbol:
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
st.sidebar.markdown("### ⚙️ 10-Asset SMC Configurations")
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
require_bos = st.sidebar.checkbox("🧱 Require Range Break / Retest", value=True)
min_wick_ratio = st.sidebar.slider(
    "🕯️ Min Rejection Wick Ratio", min_value=0.10, max_value=0.50, value=0.25, step=0.05
)
scan_lookback_bars = st.sidebar.slider(
    "🕒 Signal Scan Window (5m bars)", min_value=60, max_value=240, value=144, step=12
)
strict_530_930 = st.sidebar.checkbox(
    "⏰ Enforce 05:30 4H Anchor + 09:30+ Session", value=True
)

if st.sidebar.button("🗑️ Clear Saved History"):
  save_history([])
  st.rerun()

st.sidebar.markdown("---")
st.sidebar.text(f"Assets       : {len(ASSETS_10)} Coins")
st.sidebar.text("Anchor       : 05:30 4H High/Low")
st.sidebar.text("Trade Window : After 09:30")
st.sidebar.text("BUY Model    : Sweep->R1->R2(BOS)->R3")


# ---------------------------------------------------------
# DATA FETCHING MODULE
# ---------------------------------------------------------
@st.cache_data(ttl=30)
def fetch_asset_data(symbol, macro_timeframe="8h"):
  exchanges_to_try = [
      (ccxt.binance, symbol),
      (ccxt.bybit, symbol),
      (ccxt.kucoin, symbol),
  ]

  for ex_class, sym in exchanges_to_try:
    try:
      exchange = ex_class({"enableRateLimit": True, "timeout": 15000})
      exchange.load_markets()
      if sym in exchange.markets:
        ohlcv_4h = exchange.fetch_ohlcv(sym, timeframe="4h", limit=60)
        ohlcv_macro = exchange.fetch_ohlcv(sym, timeframe=macro_timeframe, limit=80)
        ohlcv_1h = exchange.fetch_ohlcv(sym, timeframe="1h", limit=120)
        ohlcv_5m = exchange.fetch_ohlcv(sym, timeframe="5m", limit=350)
        if ohlcv_4h and ohlcv_macro and ohlcv_1h and ohlcv_5m:
          def to_df(rows):
            df = pd.DataFrame(
                rows, columns=["timestamp", "Open", "High", "Low", "Close", "Volume"]
            )
            df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
            return df.set_index("timestamp")

          return to_df(ohlcv_4h), to_df(ohlcv_macro), to_df(ohlcv_1h), to_df(ohlcv_5m)
    except Exception:
      continue
  return None, None, None, None


# ---------------------------------------------------------
# INSTITUTIONAL SMC ENGINE (05:30 4H + 09:30+ MULTI-RETEST)
# ---------------------------------------------------------
class InstitutionalSMCEngine:

  def __init__(
      self,
      symbol,
      df_4h,
      df_macro,
      df_1h,
      df_5m,
      user_tz,
      require_bos=True,
      min_wick=0.25,
      scan_window=144,
      strict_session=True,
  ):
    self.symbol = symbol
    self.df_4h = df_4h
    self.df_macro = df_macro
    self.df_1h = df_1h
    self.df_5m = df_5m
    self.user_tz = user_tz
    self.require_bos = require_bos
    self.min_wick = min_wick
    self.scan_window = scan_window
    self.strict_session = strict_session

    self.candles_5m = []
    self.signals = []
    self.range_high = None
    self.range_low = None
    self.fib_levels = {}
    self.extreme_demand = None
    self.extreme_supply = None
    self.bos_detected = False
    self.demand_touched = False
    self.supply_touched = False

    self.anchor_530_high = None
    self.anchor_530_low = None
    self.anchor_530_date = None
    self.buyer_demand_zone = None   # Retest 3 / Nearest historical demand
    self.seller_supply_zone = None   # Retest 2 / Flip supply
    self.stage_status = "WAITING"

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

    low_idx = int(window["Low"].values.argmin())
    low_row = window.iloc[low_idx]
    d_bot = float(low_row["Low"])
    d_top = max(float(low_row["Open"]), float(low_row["Close"]), d_bot + rng * 0.04)
    self.extreme_demand = (
        d_bot,
        min(max(d_top, self.fib_levels["0.25"]), self.fib_levels["0.25"] * 1.01),
    )

    high_idx = int(window["High"].values.argmax())
    high_row = window.iloc[high_idx]
    s_top = float(high_row["High"])
    s_bot = min(float(high_row["Open"]), float(high_row["Close"]), s_top - rng * 0.04)
    self.extreme_supply = (
        max(min(s_bot, self.fib_levels["0.75"]), self.fib_levels["0.75"] * 0.99),
        s_top,
    )

    recent_1h = self.df_1h.tail(12)
    broke_high = bool((recent_1h["High"] > self.range_high * 0.999).any())
    broke_low = bool((recent_1h["Low"] < self.range_low * 1.001).any())
    back_inside = (self.range_low <= float(recent_1h["Close"].iloc[-1]) <= self.range_high)
    self.bos_detected = (broke_high or broke_low) and back_inside

  def _find_nearest_zones(self, current_price, session_candles):
    # Historical demand nearest below current price
    demand_candidates = []
    supply_candidates = []
    for i in range(2, len(self.candles_5m) - 1):
      c = self.candles_5m[i]
      nxt = self.candles_5m[i + 1]
      if c["close"] < c["open"] and nxt["close"] > c["high"]:
        z = (c["low"], max(c["open"], c["high"]))
        demand_candidates.append((abs(current_price - z[1]), z))
      if c["close"] > c["open"] and nxt["close"] < c["low"]:
        z = (min(c["open"], c["low"]), c["high"])
        supply_candidates.append((abs(current_price - z[0]), z))

    # Also check buyer pullback inside session_candles
    if session_candles:
      bulls = [c for c in session_candles if c["close"] > c["open"]]
      if bulls:
        b_low = min(c["low"] for c in bulls[-4:])
        b_high = max(c["close"] for c in bulls[-4:])
        demand_candidates.append((abs(current_price - b_high), (b_low, b_high)))

    if demand_candidates:
      demand_candidates.sort(key=lambda x: x[0])
      self.buyer_demand_zone = demand_candidates[0][1]
    else:
      self.buyer_demand_zone = self.extreme_demand

    if supply_candidates:
      supply_candidates.sort(key=lambda x: x[0])
      self.seller_supply_zone = supply_candidates[0][1]
    else:
      self.seller_supply_zone = self.extreme_supply

  def _is_rejection_candle(self, recent_slice, c, side):
    o, h, l, cl = float(c["open"]), float(c["high"]), float(c["low"]), float(c["close"])
    rng = max(h - l, 1e-9)
    body_top = max(o, cl)
    body_bot = min(o, cl)

    if side == "BUY":
      lower_wick = max(0.0, body_bot - l)
      wick_ok = (lower_wick / rng) >= self.min_wick
      bull_close = cl > o
      prev_high = max(float(x["high"]) for x in recent_slice[:-1]) if len(recent_slice) > 1 else cl
      two_green = (
          len(recent_slice) >= 2
          and recent_slice[-2]["close"] > recent_slice[-2]["open"]
          and bull_close
      )
      return bull_close and wick_ok and (cl > prev_high or two_green)
    else:
      upper_wick = max(0.0, h - body_top)
      wick_ok = (upper_wick / rng) >= self.min_wick
      bear_close = cl < o
      prev_low = min(float(x["low"]) for x in recent_slice[:-1]) if len(recent_slice) > 1 else cl
      two_red = (
          len(recent_slice) >= 2
          and recent_slice[-2]["close"] < recent_slice[-2]["open"]
          and bear_close
      )
      return bear_close and wick_ok and (cl < prev_low or two_red)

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

  def calculate_and_scan(self):
    if (
        self.df_macro is None or self.df_macro.empty
        or self.df_1h is None or self.df_1h.empty
        or self.df_5m is None or self.df_5m.empty
    ):
      return

    self._find_530_4h_anchor()
    self._compute_macro_range_and_fib()
    now_utc = datetime.now(timezone.utc)

    tr = np.maximum(
        self.df_5m["High"] - self.df_5m["Low"],
        np.maximum(
            abs(self.df_5m["High"] - self.df_5m["Close"].shift(1)),
            abs(self.df_5m["Low"] - self.df_5m["Close"].shift(1)),
        ),
    )
    atr_s = tr.rolling(14).mean()

    for idx, (dt_utc, r) in enumerate(self.df_5m.iterrows()):
      dt_user = dt_utc.tz_convert(self.user_tz)
      atr = float(atr_s.iloc[idx]) if not pd.isna(atr_s.iloc[idx]) else float(r["Close"]) * 0.002
      age_min = (now_utc - dt_utc).total_seconds() / 60.0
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
          "atr": atr,
          "age_min": age_min,
      })

    if not self.candles_5m:
      return

    anchor_low = self.anchor_530_low if self.anchor_530_low is not None else self.range_low
    anchor_high = self.anchor_530_high if self.anchor_530_high is not None else self.range_high

    session_930 = [
        c for c in self.candles_5m
        if (not self.strict_session) or (c["mins"] >= 9 * 60 + 30)
    ]
    self._find_nearest_zones(self.candles_5m[-1]["close"], session_930)

    d_low, d_high = self.buyer_demand_zone or self.extreme_demand
    s_low, s_high = self.seller_supply_zone or self.extreme_supply
    eq_50 = self.fib_levels["0.50"]

    # Stateful 6-step BUY tracker after 09:30
    swept_530_low = False
    buyer_push_marked = False
    retest1_bear_done = False
    retest2_bos_done = False
    retest3_zone_touched = False
    first_buy = None

    # Stateful SELL tracker after 09:30 (mirror: sweep 5:30 high -> R1 -> R2 BOS -> R3)
    swept_530_high = False
    seller_push_marked = False
    sell_r1_done = False
    sell_r2_bos_done = False
    sell_r3_touched = False
    first_sell = None

    scan_indices = [
        i for i in range(max(4, len(self.candles_5m) - self.scan_window), len(self.candles_5m))
        if (not self.strict_session) or (self.candles_5m[i]["mins"] >= 9 * 60 + 30)
    ]

    for i in scan_indices:
      c = self.candles_5m[i]
      recent_slice = self.candles_5m[max(0, i - 3) : i + 1]
      cl = c["close"]
      atr = c["atr"]
      dec = get_decimals(cl)

      # --- BUY PATH ---
      if c["low"] < anchor_low:
        swept_530_low = True
        self.demand_touched = True

      if swept_530_low and not buyer_push_marked:
        green_cnt = sum(1 for x in recent_slice if x["close"] > x["open"])
        if green_cnt >= 2 and cl > anchor_low:
          buyer_push_marked = True

      if buyer_push_marked and not retest1_bear_done:
        # Retest 1: sellers push back / break local low
        prev_low = min(x["low"] for x in self.candles_5m[max(0, i - 4) : i])
        if c["close"] < c["open"] and (c["low"] <= prev_low or c["low"] <= d_high):
          retest1_bear_done = True

      if retest1_bear_done and not retest2_bos_done:
        # Retest 2: buyers reclaim above anchor_low + BOS over recent swing high / supply
        swing_high = max(x["high"] for x in self.candles_5m[max(0, i - 6) : i])
        if cl > anchor_low and (cl > swing_high or c["high"] >= s_low):
          retest2_bos_done = True

      if retest2_bos_done:
        if c["low"] <= d_high:
          retest3_zone_touched = True
        if (
            not first_buy
            and retest3_zone_touched
            and ((not self.require_bos) or self.bos_detected or retest2_bos_done)
            and self._is_rejection_candle(recent_slice, c, "BUY")
        ):
          sl = round(min(d_low, c["low"], anchor_low) - 1.2 * atr, dec)
          tp1 = round(max(eq_50, cl + 1.2 * atr), dec)
          if self._is_still_valid(i, "BUY", sl, tp1):
            first_buy = {
                "Asset": self.symbol,
                "Date": c["date"],
                "Time": c["time"],
                "Candle #": c["id"],
                "Type": "BUY 🟢",
                "Setup": "05:30 Sweep + R1 + R2(BOS) + R3",
                "Entry": round(cl, dec),
                "SL": sl,
                "TP1 (0.50 EQ)": tp1,
                "TP2 (0.75 Prem)": round(max(self.fib_levels["0.75"], cl + 2.5 * atr), dec),
                "TP3 (Range High)": round(max(anchor_high, self.range_high), dec),
            }

      # --- SELL PATH ---
      if c["high"] > anchor_high:
        swept_530_high = True
        self.supply_touched = True

      if swept_530_high and not seller_push_marked:
        red_cnt = sum(1 for x in recent_slice if x["close"] < x["open"])
        if red_cnt >= 2 and cl < anchor_high:
          seller_push_marked = True

      if seller_push_marked and not sell_r1_done:
        prev_high = max(x["high"] for x in self.candles_5m[max(0, i - 4) : i])
        if c["close"] > c["open"] and (c["high"] >= prev_high or c["high"] >= s_low):
          sell_r1_done = True

      if sell_r1_done and not sell_r2_bos_done:
        swing_low = min(x["low"] for x in self.candles_5m[max(0, i - 6) : i])
        if cl < anchor_high and (cl < swing_low or c["low"] <= d_high):
          sell_r2_bos_done = True

      if sell_r2_bos_done:
        if c["high"] >= s_low:
          sell_r3_touched = True
        if (
            not first_sell
            and sell_r3_touched
            and ((not self.require_bos) or self.bos_detected or sell_r2_bos_done)
            and self._is_rejection_candle(recent_slice, c, "SELL")
        ):
          sl = round(max(s_high, c["high"], anchor_high) + 1.2 * atr, dec)
          tp1 = round(min(eq_50, cl - 1.2 * atr), dec)
          if self._is_still_valid(i, "SELL", sl, tp1):
            first_sell = {
                "Asset": self.symbol,
                "Date": c["date"],
                "Time": c["time"],
                "Candle #": c["id"],
                "Type": "SELL 🔴",
                "Setup": "05:30 Sweep + R1 + R2(BOS) + R3",
                "Entry": round(cl, dec),
                "SL": sl,
                "TP1 (0.50 EQ)": tp1,
                "TP2 (0.25 Disc)": round(min(self.fib_levels["0.25"], cl - 2.5 * atr), dec),
                "TP3 (Range Low)": round(min(anchor_low, self.range_low), dec),
            }

    if first_buy:
      self.stage_status = "BUY R3 ENTRY ✅"
    elif retest3_zone_touched:
      self.stage_status = "BUY R3 RETEST ⏳"
    elif retest2_bos_done:
      self.stage_status = "BUY R2 BOS DONE"
    elif retest1_bear_done:
      self.stage_status = "BUY R1 DONE"
    elif swept_530_low:
      self.stage_status = "05:30 LOW SWEPT"
    elif first_sell:
      self.stage_status = "SELL R3 ENTRY ✅"
    elif swept_530_high:
      self.stage_status = "05:30 HIGH SWEPT"
    else:
      self.stage_status = "WAITING 05:30/09:30"

    self.signals = [s for s in (first_buy, first_sell) if s is not None]
    self.signals.sort(key=lambda x: x["Candle #"])


# ---------------------------------------------------------
# SCAN ALL 10 ASSETS + UPDATE PERSISTENT HISTORY
# ---------------------------------------------------------
engines = {}
active_signals = []
history_records = load_history()


def _scan_one(sym):
  df_4h, df_macro, df_1h, df_5m = fetch_asset_data(sym, macro_tf)
  if df_4h is not None and df_macro is not None and df_1h is not None and df_5m is not None:
    eng = InstitutionalSMCEngine(
        sym,
        df_4h,
        df_macro,
        df_1h,
        df_5m,
        active_tz,
        require_bos=require_bos,
        min_wick=min_wick_ratio,
        scan_window=scan_lookback_bars,
        strict_session=strict_530_930,
    )
    eng.calculate_and_scan()
    return sym, eng
  return sym, None


with st.spinner("⚡ Scanning 10 assets with 05:30 4H + 09:30+ Multi-Retest SMC..."):
  with ThreadPoolExecutor(max_workers=5) as pool:
    futures = [pool.submit(_scan_one, sym) for sym in ASSETS_10]
    for fut in as_completed(futures):
      sym, eng = fut.result()
      if eng and eng.candles_5m:
        engines[sym] = eng
        active_signals.extend(eng.signals)
        history_records = update_history(history_records, sym, eng.signals, eng.candles_5m)

save_history(history_records)

st.subheader("🔥 Live 10-Asset SMC Signal Scanner")
if active_signals:
  st.dataframe(pd.DataFrame(active_signals), width="stretch")
else:
  st.info("ℹ️ Abhi kisi bhi asset mein 05:30 4H sweep + 09:30+ R1/R2/R3 entry setup complete nahi hua.")

# ---------------------------------------------------------
# INDIVIDUAL ASSET INSPECTOR
# ---------------------------------------------------------
st.markdown("---")
st.subheader("📊 Individual Asset Inspector")

selected_symbol = st.selectbox("🔍 Select Asset", options=ASSETS_10, index=0)
engine = engines.get(selected_symbol)

if engine and engine.candles_5m:
  curr_p = engine.candles_5m[-1]["close"]
  dec = get_decimals(curr_p)
  c1, c2, c3, c4 = st.columns(4)
  c1.metric(f"{selected_symbol} Price", f"{curr_p:.{dec}f}")
  c2.metric("05:30 4H Range", f"{engine.anchor_530_low:.{dec}f} – {engine.anchor_530_high:.{dec}f}" if engine.anchor_530_low else "N/A")
  c3.metric("Setup Stage", engine.stage_status)
  c4.metric("Saved History Entries", len(history_records))

  fig, ax = plt.subplots(figsize=(12, 6), dpi=100)
  for c in engine.candles_5m:
    col = "#26a69a" if c["close"] >= c["open"] else "#ef5350"
    body_bot = min(c["open"], c["close"])
    body_h = max(abs(c["close"] - c["open"]), curr_p * 0.0003)
    ax.bar(c["id"], body_h, bottom=body_bot, color=col, width=0.6, edgecolor=col)
    ax.vlines(c["id"], c["low"], c["high"], color=col, linewidth=1.1)

  if engine.buyer_demand_zone:
    ax.axhspan(
        engine.buyer_demand_zone[0],
        engine.buyer_demand_zone[1],
        color="#00bfa5",
        alpha=0.22,
        label="Buyer Demand / R3 Zone",
    )
  if engine.seller_supply_zone:
    ax.axhspan(
        engine.seller_supply_zone[0],
        engine.seller_supply_zone[1],
        color="#ff1744",
        alpha=0.22,
        label="Seller Supply / R2 Zone",
    )

  if engine.anchor_530_high is not None:
    ax.axhline(engine.anchor_530_high, color="#ffab00", linestyle="-.", linewidth=1.4, label=f"05:30 4H High: {engine.anchor_530_high:.{dec}f}")
  if engine.anchor_530_low is not None:
    ax.axhline(engine.anchor_530_low, color="#00e5ff", linestyle="-.", linewidth=1.4, label=f"05:30 4H Low: {engine.anchor_530_low:.{dec}f}")

  for lvl_name, lvl_val in engine.fib_levels.items():
    style = "--" if lvl_name in ("0.25", "0.75") else ":"
    line_col = FIB_COLORS.get(lvl_name, "#ffffff")
    ax.axhline(
        lvl_val,
        color=line_col,
        linestyle=style,
        linewidth=1.1,
        alpha=0.6,
        label=f"Fib {lvl_name}: {lvl_val:.{dec}f}",
    )

  for sig in engine.signals:
    is_b = "BUY" in sig["Type"]
    ax.text(
        sig["Candle #"],
        sig["Entry"],
        f" {'BUY' if is_b else 'SELL'} ({sig['Time']}) ",
        color="white",
        weight="bold",
        fontsize=8,
        bbox=dict(boxstyle="round,pad=0.2", facecolor="#00e676" if is_b else "#ff5252", alpha=0.95),
        ha="center",
        va="center",
    )

  ax.set_title(f"{selected_symbol} 5m — 05:30 4H Anchor & 09:30+ Multi-Retest SMC", color="white", fontsize=13)
  ax.set_facecolor("#131722")
  fig.patch.set_facecolor("#1e222d")
  ax.tick_params(colors="white")
  ax.grid(color="#2a2e39", linestyle="--", linewidth=0.5)
  ax.legend(loc="upper left", facecolor="#1e222d", edgecolor="none", labelcolor="white", fontsize=8)
  st.pyplot(fig)
else:
  st.error(f"{selected_symbol} data fetch failed.")

# ---------------------------------------------------------
# PERSISTENT HISTORY TABLE
# ---------------------------------------------------------
if history_records:
  st.markdown("### 📜 10-Asset SMC Trade History (Saved)")
  hist_df = pd.DataFrame(history_records).drop(columns=["id"], errors="ignore")
  st.dataframe(hist_df, width="stretch")
