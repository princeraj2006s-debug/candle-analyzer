from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import ccxt
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_autorefresh import st_autorefresh

SYMBOL = "BTC/USDT"
SWING = 3              # swing high/low: dono taraf 3 candle
TRIGGER_LOOKBACK = 5   # 5m entry: pichhle 5 candle ka high/low todna
TAP_WINDOW = 24        # zone touch ke baad 2 ghante tak confirmation
RR1, RR2 = 2, 3        # Risk : Reward
ACTIVE_MIN = 40        # itne minute trade box me, phir history me
COLUMNS = ["timestamp", "Open", "High", "Low", "Close", "Volume"]


# ---------------- DATA ----------------
def to_df(ohlcv, minutes):
  df = pd.DataFrame(ohlcv, columns=COLUMNS)
  df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
  df = df.set_index("timestamp")
  # Adhoori (chal rahi) candle hatao, warna signal aake gayab hota hai
  closed = df.index + pd.Timedelta(minutes=minutes) <= datetime.now(timezone.utc)
  return df[closed]


@st.cache_data(ttl=25)
def fetch_data():
  for ex_class in (ccxt.binance, ccxt.bybit, ccxt.kucoin):
    try:
      ex = ex_class({"enableRateLimit": True, "timeout": 15000})
      df_1h = to_df(ex.fetch_ohlcv(SYMBOL, "1h", limit=500), 60)
      df_5m = to_df(ex.fetch_ohlcv(SYMBOL, "5m", limit=1000), 5)
      if len(df_1h) > 50 and len(df_5m) > 50:
        return df_1h, df_5m, ex.id
    except Exception:
      continue
  return None, None, None


# ---------------- STRATEGY ----------------
def find_zones(df, need_sweep=True):
  """1H: structure break (BOS) aur uska extreme order block."""
  o, h, l, c = (df[x].to_numpy() for x in ["Open", "High", "Low", "Close"])
  highs, lows, zones, events = [], [], [], []
  broken_high = broken_low = -1

  for i in range(len(df)):
    p = i - SWING  # swing 3 candle baad hi confirm hota hai
    if p >= SWING:
      if h[p] == h[p - SWING:i + 1].max():
        highs.append(p)
      if l[p] == l[p - SWING:i + 1].min():
        lows.append(p)
    known = df.index[i] + pd.Timedelta(hours=1)

    for side in (1, -1):
      pivots = highs if side == 1 else lows
      if not pivots:
        continue
      s = pivots[-1]
      if side == 1:
        if s == broken_high or c[i] <= h[s]:
          continue
        broken_high = s
        ext = s + int(np.argmin(l[s:i + 1]))
      else:
        if s == broken_low or c[i] >= l[s]:
          continue
        broken_low = s
        ext = s + int(np.argmax(h[s:i + 1]))
      events.append((known, side))

      # Liquidity sweep: move shuru hone se pehle purana low/high toota?
      older = [x for x in (lows if side == 1 else highs) if x < ext]
      if older:
        ref = older[-1]
        swept = l[ext] < l[ref] if side == 1 else h[ext] > h[ref]
      else:
        swept = False
      if need_sweep and not swept:
        continue

      # Order block: extreme ke paas aakhri ulti-color candle
      ob = ext
      for j in range(ext, max(ext - 6, -1), -1):
        if (c[j] < o[j]) if side == 1 else (c[j] > o[j]):
          ob = j
          break
      zones.append({
          "side": side,
          "low": float(min(l[ob], l[ext]) if side == 1 else l[ob]),
          "high": float(h[ob] if side == 1 else max(h[ob], h[ext])),
          "known": known,
      })
  return zones, events


def add_atr(df):
  df = df.copy()
  prev = df["Close"].shift(1)
  tr = pd.concat([df["High"] - df["Low"], (df["High"] - prev).abs(),
                  (df["Low"] - prev).abs()], axis=1).max(axis=1)
  df["ATR"] = tr.rolling(14).mean()
  return df


def find_signals(df_1h, df_5m, zones, events):
  """5m: zone touch -> confirmation candle -> entry."""
  df = add_atr(df_5m)
  o, h, l, c, atr = (df[x].to_numpy() for x in ["Open", "High", "Low", "Close", "ATR"])
  signals = []

  for z in zones:
    side, tap = z["side"], None
    start = int(df.index.searchsorted(z["known"]))
    # 5m data se pehle hi touch ho chuka zone dobara use mat karo
    old = df_1h[(df_1h.index >= z["known"]) & (df_1h.index < df.index[0])]
    if (side == 1 and (old["Low"] <= z["high"]).any()) or (side == -1 and (old["High"] >= z["low"]).any()):
      continue

    for i in range(start, len(df)):
      close_time = df.index[i] + pd.Timedelta(minutes=5)
      # Ulti direction ka BOS = setup cancel
      if any(z["known"] < t <= close_time and s != side for t, s in events):
        break
      # Zone ke paar close = zone fail
      if (side == 1 and c[i] < z["low"]) or (side == -1 and c[i] > z["high"]):
        break
      if tap is None:
        if (side == 1 and l[i] <= z["high"]) or (side == -1 and h[i] >= z["low"]):
          tap = i
        else:
          continue
      if i - tap > TAP_WINDOW:
        break
      if i < max(TRIGGER_LOOKBACK, 14):
        continue
      if side == 1:
        ok = c[i] > o[i] and c[i] > h[i - TRIGGER_LOOKBACK:i].max()
      else:
        ok = c[i] < o[i] and c[i] < l[i - TRIGGER_LOOKBACK:i].min()
      if not ok:
        continue

      entry = float(c[i])
      sl = z["low"] - 0.25 * atr[i] if side == 1 else z["high"] + 0.25 * atr[i]
      risk = abs(entry - sl)
      tp1, tp2 = entry + side * RR1 * risk, entry + side * RR2 * risk

      result = "Open"
      for k in range(i + 1, len(df)):
        hit_sl = l[k] <= sl if side == 1 else h[k] >= sl
        hit_tp = h[k] >= tp1 if side == 1 else l[k] <= tp1
        if hit_sl:  # dono ek candle me ho to loss maano
          result = "SL hit ❌"
          break
        if hit_tp:
          result = "TP1 hit ✅"
          break

      signals.append({
          "time": df.index[i], "Type": "BUY 🟢" if side == 1 else "SELL 🔴",
          "Entry": round(entry, 2), "Stop Loss": round(float(sl), 2),
          "TP 1 (1:2)": round(float(tp1), 2), "TP 2 (1:3)": round(float(tp2), 2),
          "Result": result,
      })
      break  # ek zone se sirf ek trade

  # Ek hi candle par do zone se same signal na aaye
  unique = {(s["time"], s["Type"]): s for s in signals}
  return sorted(unique.values(), key=lambda s: s["time"])


# ---------------- UI ----------------
def signal_time(s):
  # signal candle band hone par aata hai = candle open + 5 minute
  return s["time"] + pd.Timedelta(minutes=5)


def split_trades(signals, now):
  cut = pd.Timedelta(minutes=ACTIVE_MIN)
  active = [s for s in signals if now - signal_time(s) < cut]
  history = [s for s in signals if now - signal_time(s) >= cut]
  return active[::-1], history[::-1]  # naya sabse upar
def main():
  st.set_page_config(page_title="TWT BTC SMC Bot", page_icon="⚡", layout="wide")
  st_autorefresh(interval=30000, key="twt_btc_refresh")
  st.title("⚡ TRADE WITH TUCKYAA — BTC Smart Money Engine")
  st.caption("1H structure + extreme order block → 5m confirmation. Sirf signal, order nahi lagata.")

  tz = ZoneInfo(st.sidebar.selectbox("🌍 Timezone", ["Asia/Kolkata", "UTC"]))
  need_sweep = st.sidebar.checkbox("Liquidity sweep zaroori", value=True)
  capital = st.sidebar.number_input("Capital (USDT)", min_value=10.0, value=100.0)
  risk_pct = st.sidebar.slider("Risk per trade (%)", 0.25, 2.0, 1.0, 0.25)

  df_1h, df_5m, source = fetch_data()
  if df_1h is None:
    st.error("BTC data fetch nahi hua. Internet ya exchange access check karo.")
    return

  zones, events = find_zones(df_1h, need_sweep)
  signals = find_signals(df_1h, df_5m, zones, events)
  price = float(df_5m["Close"].iloc[-1])
  trend = events[-1][1] if events else 0

  a, b = st.columns(2)
  a.metric("BTC (last closed 5m)", f"{price:,.2f}")
  b.metric("1H Trend", {1: "Bullish 🟢", -1: "Bearish 🔴", 0: "Unclear"}[trend])
  st.caption(f"Data: {source}")

  now = datetime.now(timezone.utc)
  active, history = split_trades(signals, now)

  st.subheader("📦 Trade Box")
  with st.container(border=True):
    if not active:
      st.info("Abhi koi trade nahi. Naya trade aayega to yahin dikhega.")
    for s in active:
      at = signal_time(s).astimezone(tz).strftime("%d-%m %I:%M %p")
      age = int((now - signal_time(s)).total_seconds() // 60)
      st.markdown(f"### {s['Type']} | 🕒 {at}")
      st.write(f"Entry **{s['Entry']}** | SL **{s['Stop Loss']}** | "
               f"TP1 **{s['TP 1 (1:2)']}** | TP2 **{s['TP 2 (1:3)']}**")
      st.write(f"{age} minute pehle aaya | Status: **{s['Result']}**")
      if s["Result"] != "Open" or age > 5:
        st.warning("Is trade me ab nayi entry mat lo.")
      else:
        risk_usdt = capital * risk_pct / 100
        qty = risk_usdt / abs(s["Entry"] - s["Stop Loss"])
        st.write(f"Size: **{qty:.5f} BTC** ({qty * s['Entry']:,.2f} USDT), "
                 f"SL par lagbhag {risk_usdt:.2f} USDT loss + fees.")
        if qty * s["Entry"] > capital:
          st.warning("Ye size capital se bada hai, leverage lagega. Size chhota karo.")

    st.divider()
    st.subheader("📜 Purane Trades (History)")
    if not history:
      st.write("Abhi history khali hai.")
    else:
      table = pd.DataFrame(history)
      table["time"] = (table["time"] + pd.Timedelta(minutes=5)).dt.tz_convert(tz).dt.strftime("%d-%m %I:%M %p")
      st.dataframe(table.rename(columns={"time": f"Entry time ({tz.key})"}), hide_index=True)
      wins = sum("TP1" in s["Result"] for s in history)
      losses = sum("SL" in s["Result"] for s in history)
      st.caption(f"Closed: {wins} win, {losses} loss. Sirf pichhle kuch din, fees shamil nahi.")

  view = df_5m.tail(200)
  fig, ax = plt.subplots(figsize=(12, 6))
  x = np.arange(len(view))
  colors = np.where(view["Close"] >= view["Open"], "#26a69a", "#ef5350")
  ax.vlines(x, view["Low"], view["High"], color=colors, linewidth=1)
  ax.bar(x, (view["Close"] - view["Open"]).abs(),
         bottom=view[["Open", "Close"]].min(axis=1), color=colors, width=0.7)
  for side, col, name in [(1, "#00897b", "Demand OB"), (-1, "#e53935", "Supply OB")]:
    same = [z for z in zones if z["side"] == side]
    if same:  # sirf latest zone
      ax.axhspan(same[-1]["low"], same[-1]["high"], color=col, alpha=0.25, label=name)
  for s in signals:
    if s["time"] in view.index:
      buy = "BUY" in s["Type"]
      ax.scatter(view.index.get_loc(s["time"]), s["Entry"], s=120, zorder=5,
                 marker="^" if buy else "v", color="blue" if buy else "black")
  step = max(len(view) // 8, 1)
  ax.set_xticks(x[::step])
  ax.set_xticklabels(view.index[::step].tz_convert(tz).strftime("%H:%M"))
  ax.set_title("BTC/USDT 5m")
  if ax.get_legend_handles_labels()[0]:
    ax.legend(loc="upper left")
  st.pyplot(fig)
  plt.close(fig)


if __name__ == "__main__":
  main()
