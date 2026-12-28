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
    "🕒 Signal Scan Window (5m bars)", min_value=60, max_value=240, value=120, step=15
)

if st.sidebar.button("🗑️ Clear Saved History"):
  save_history([])
  st.rerun()

st.sidebar.markdown("---")
st.sidebar.text(f"Assets       : {len(ASSETS_10)} Coins")
st.sidebar.text("Fib Quarters : 0.25 / 0.50 / 0.75")
st.sidebar.text("BUY Zone     : Touch Demand + Reject")
st.sidebar.text("SELL Zone    : Touch Supply + Reject")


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
        ohlcv_macro = exchange.fetch_ohlcv(sym, timeframe=macro_timeframe, limit=80)
        ohlcv_1h = exchange.fetch_ohlcv(sym, timeframe="1h", limit=120)
        ohlcv_5m = exchange.fetch_ohlcv(sym, timeframe="5m", limit=350)
        if ohlcv_macro and ohlcv_1h and ohlcv_5m:
          def to_df(rows):
            df = pd.DataFrame(
                rows, columns=["timestamp", "Open", "High", "Low", "Close", "Volume"]
            )
            df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
            return df.set_index("timestamp")

          return to_df(ohlcv_macro), to_df(ohlcv_1h), to_df(ohlcv_5m)
    except Exception:
      continue
  return None, None, None


# ---------------------------------------------------------
# INSTITUTIONAL SMC ENGINE (ETM FX MODEL)
# ---------------------------------------------------------
class InstitutionalSMCEngine:

  def __init__(
      self,
      symbol,
      df_macro,
      df_1h,
      df_5m,
      user_tz,
      require_bos=True,
      min_wick=0.25,
      scan_window=120,
  ):
    self.symbol = symbol
    self.df_macro = df_macro
    self.df_1h = df_1h
    self.df_5m = df_5m
    self.user_tz = user_tz
    self.require_bos = require_bos
    self.min_wick = min_wick
    self.scan_window = scan_window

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
    self.extreme_demand = (d_bot, min(max(d_top, self.fib_levels["0.25"]), self.fib_levels["0.25"] * 1.01))

    high_idx = int(window["High"].values.argmax())
    high_row = window.iloc[high_idx]
    s_top = float(high_row["High"])
    s_bot = min(float(high_row["Open"]), float(high_row["Close"]), s_top - rng * 0.04)
    self.extreme_supply = (max(min(s_bot, self.fib_levels["0.75"]), self.fib_levels["0.75"] * 0.99), s_top)

    recent_1h = self.df_1h.tail(12)
    broke_high = bool((recent_1h["High"] > self.range_high * 0.999).any())
    broke_low = bool((recent_1h["Low"] < self.range_low * 1.001).any())
    back_inside = (self.range_low <= float(recent_1h["Close"].iloc[-1]) <= self.range_high)
    self.bos_detected = (broke_high or broke_low) and back_inside

  def _is_confirmed_rejection(self, recent_slice, c, side, zone_low, zone_high):
    o, h, l, cl = float(c["open"]), float(c["high"]), float(c["low"]), float(c["close"])
    rng = max(h - l, 1e-9)
    body_top = max(o, cl)
    body_bot = min(o, cl)

    if side == "BUY":
      lower_wick = max(0.0, body_bot - l)
      wick_ok = (lower_wick / rng) >= self.min_wick
      # Must physically touch/penetrate the Extreme Demand box
      touched_demand = (l <= zone_high) and (cl >= zone_low * 0.995)
      bull_close = cl > o
      prev_highs = max(float(x["high"]) for x in recent_slice[:-1]) if len(recent_slice) > 1 else cl
      two_green = (
          len(recent_slice) >= 2
          and recent_slice[-2]["close"] > recent_slice[-2]["open"]
          and bull_close
      )
      shift_ok = (cl > prev_highs) or two_green
      return touched_demand and bull_close and wick_ok and shift_ok
    else:
      upper_wick = max(0.0, h - body_top)
      wick_ok = (upper_wick / rng) >= self.min_wick
      # Must physically touch/penetrate the Extreme Supply box
      touched_supply = (h >= zone_low) and (cl <= zone_high * 1.005)
      bear_close = cl < o
      prev_lows = min(float(x["low"]) for x in recent_slice[:-1]) if len(recent_slice) > 1 else cl
      two_red = (
          len(recent_slice) >= 2
          and recent_slice[-2]["close"] < recent_slice[-2]["open"]
          and bear_close
      )
      shift_ok = (cl < prev_lows) or two_red
      return touched_supply and bear_close and wick_ok and shift_ok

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
      self.candles_5m.append({
          "id": idx + 1,
          "time": dt_user.strftime("%H:%M"),
          "date": dt_user.strftime("%Y-%m-%d"),
          "dt_user": dt_user,
          "open": float(r["Open"]),
          "high": float(r["High"]),
          "low": float(r["Low"]),
          "close": float(r["Close"]),
          "atr": atr,
          "age_min": age_min,
      })

    first_buy = None
    first_sell = None
    d_low, d_high = self.extreme_demand
    s_low, s_high = self.extreme_supply
    eq_50 = self.fib_levels["0.50"]

    start_i = max(2, len(self.candles_5m) - self.scan_window)
    demand_touched_in_window = False
    supply_touched_in_window = False

    for i in range(start_i, len(self.candles_5m)):
      c = self.candles_5m[i]
      recent_slice = self.candles_5m[max(0, i - 2) : i + 1]
      cl = c["close"]
      atr = c["atr"]
      dec = get_decimals(cl)

      if c["low"] <= d_high:
        demand_touched_in_window = True
      if c["high"] >= s_low:
        supply_touched_in_window = True

      bos_ok = (not self.require_bos) or self.bos_detected

      if not first_buy and demand_touched_in_window and bos_ok and cl <= self.fib_levels["0.25"]:
        if self._is_confirmed_rejection(recent_slice, c, "BUY", d_low, d_high):
          sl = round(min(d_low, c["low"]) - 1.2 * atr, dec)
          tp1 = round(max(eq_50, cl + 1.2 * atr), dec)
          if self._is_still_valid(i, "BUY", sl, tp1):
            first_buy = {
                "Asset": self.symbol,
                "Date": c["date"],
                "Time": c["time"],
                "Candle #": c["id"],
                "Type": "BUY 🟢",
                "Setup": "Demand Touched + Shift",
                "Entry": round(cl, dec),
                "SL": sl,
                "TP1 (0.50 EQ)": tp1,
                "TP2 (0.75 Prem)": round(max(self.fib_levels["0.75"], cl + 2.5 * atr), dec),
                "TP3 (Range High)": round(self.range_high, dec),
            }

      if not first_sell and supply_touched_in_window and bos_ok and cl >= self.fib_levels["0.75"]:
        if self._is_confirmed_rejection(recent_slice, c, "SELL", s_low, s_high):
          sl = round(max(s_high, c["high"]) + 1.2 * atr, dec)
          tp1 = round(min(eq_50, cl - 1.2 * atr), dec)
          if self._is_still_valid(i, "SELL", sl, tp1):
            first_sell = {
                "Asset": self.symbol,
                "Date": c["date"],
                "Time": c["time"],
                "Candle #": c["id"],
                "Type": "SELL 🔴",
                "Setup": "Supply Touched + Shift",
                "Entry": round(cl, dec),
                "SL": sl,
                "TP1 (0.50 EQ)": tp1,
                "TP2 (0.25 Disc)": round(min(self.fib_levels["0.25"], cl - 2.5 * atr), dec),
                "TP3 (Range Low)": round(self.range_low, dec),
            }

    self.demand_touched = demand_touched_in_window
    self.supply_touched = supply_touched_in_window
    self.signals = [s for s in (first_buy, first_sell) if s is not None]
    self.signals.sort(key=lambda x: x["Candle #"])


# ---------------------------------------------------------
# SCAN ALL 10 ASSETS + UPDATE PERSISTENT HISTORY
# ---------------------------------------------------------
engines = {}
active_signals = []
history_records = load_history()


def _scan_one(sym):
  df_macro, df_1h, df_5m = fetch_asset_data(sym, macro_tf)
  if df_macro is not None and df_1h is not None and df_5m is not None:
    eng = InstitutionalSMCEngine(
        sym,
        df_macro,
        df_1h,
        df_5m,
        active_tz,
        require_bos=require_bos,
        min_wick=min_wick_ratio,
        scan_window=scan_lookback_bars,
    )
    eng.calculate_and_scan()
    return sym, eng
  return sym, None


with st.spinner("⚡ Scanning 10 assets with Touch-First Quarter Fib SMC..."):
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
  st.info("ℹ️ Abhi kisi bhi asset mein Extreme Zone touch + confirmed rejection nahi mila.")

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
  c2.metric("Demand Touched", "YES ✅" if engine.demand_touched else "NO ⏳")
  c3.metric("Supply Touched", "YES ✅" if engine.supply_touched else "NO ⏳")
  c4.metric("Saved History Entries", len(history_records))

  fig, ax = plt.subplots(figsize=(12, 6), dpi=100)
  for c in engine.candles_5m:
    col = "#26a69a" if c["close"] >= c["open"] else "#ef5350"
    body_bot = min(c["open"], c["close"])
    body_h = max(abs(c["close"] - c["open"]), curr_p * 0.0003)
    ax.bar(c["id"], body_h, bottom=body_bot, color=col, width=0.6, edgecolor=col)
    ax.vlines(c["id"], c["low"], c["high"], color=col, linewidth=1.1)

  if engine.extreme_demand:
    ax.axhspan(
        engine.extreme_demand[0],
        engine.extreme_demand[1],
        color="#00bfa5",
        alpha=0.22,
        label="Extreme Demand (Discount)",
    )
  if engine.extreme_supply:
    ax.axhspan(
        engine.extreme_supply[0],
        engine.extreme_supply[1],
        color="#ff1744",
        alpha=0.22,
        label="Extreme Supply (Premium)",
    )

  for lvl_name, lvl_val in engine.fib_levels.items():
    style = "--" if lvl_name in ("0.25", "0.75") else ":"
    line_col = FIB_COLORS.get(lvl_name, "#ffffff")
    ax.axhline(
        lvl_val,
        color=line_col,
        linestyle=style,
        linewidth=1.5,
        alpha=0.9,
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

  ax.set_title(f"{selected_symbol} 5m — {macro_tf.upper()} Range & Quarter Fib SMC", color="white", fontsize=13)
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
