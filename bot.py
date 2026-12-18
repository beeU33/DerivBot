import asyncio
import csv
import datetime
import json
import os
import pandas as pd
import requests
import websockets

DERIV_APP_ID = os.environ.get("DERIV_APP_ID", "1089")
DERIV_TOKEN = os.environ["DERIV_API_TOKEN"]  # Use a Virtual/Demo (VRTC) token
TELEGRAM_BOT_TOKEN = os.environ["TELEGRAM_BOT_TOKEN"]
TELEGRAM_CHAT_ID = os.environ["TELEGRAM_CHAT_ID"]

SYMBOL = "R_50"
GRANULARITY = 900  # 15 minutes
TICK_WINDOW = 100
EVEN_ODD_THRESHOLD = 56  # Flag when >= 56 of 100 ticks are Even or Odd
EVEN_ODD_TICKS = 1
RISE_FALL_DURATION_HINT = "1x M15 candle (or Multiplier SL/TP)"
MAX_ENTRY_DRIFT_ATR = 0.25
DECIMALS = 4  # Verify against your Deriv R_50 quote precision
LOG_FILE = "r50_log.csv"


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
  df["ema20"] = df["close"].ewm(span=20, adjust=False).mean()
  df["ema50"] = df["close"].ewm(span=50, adjust=False).mean()

  delta = df["close"].diff()
  gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
  loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
  rs = gain / loss.replace(0, 1e-10)
  df["rsi"] = 100 - (100 / (1 + rs))

  prev_close = df["close"].shift(1)
  tr = pd.concat(
      [
          df["high"] - df["low"],
          (df["high"] - prev_close).abs(),
          (df["low"] - prev_close).abs(),
      ],
      axis=1,
  ).max(axis=1)
  df["atr"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
  return df


def send_telegram(text: str) -> None:
  url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
  requests.post(
      url,
      json={"chat_id": TELEGRAM_CHAT_ID, "text": text, "parse_mode": "Markdown"},
      timeout=15,
  ).raise_for_status()


def log_row(row: dict) -> None:
  file_exists = os.path.isfile(LOG_FILE)
  with open(LOG_FILE, "a", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=row.keys())
    if not file_exists:
      writer.writeheader()
    writer.writerow(row)


async def run_r50_bot() -> None:
  uri = f"wss://ws.derivws.com/websockets/v3?app_id={DERIV_APP_ID}"
  async with websockets.connect(uri, ping_interval=20) as ws:
    # 1. Authorize with Virtual/Demo token
    await ws.send(json.dumps({"authorize": DERIV_TOKEN}))
    auth_res = json.loads(await ws.recv())
    if "error" in auth_res:
      raise RuntimeError(f"Auth failed: {auth_res['error']}")

    # 2. Directional M15 candles
    await ws.send(
        json.dumps({
            "ticks_history": SYMBOL,
            "adjust_start_time": 1,
            "count": 120,
            "end": "latest",
            "style": "candles",
            "granularity": GRANULARITY,
        })
    )
    candles_res = json.loads(await ws.recv())
    if "error" in candles_res:
      raise RuntimeError(f"Candles failed: {candles_res['error']}")

    df = pd.DataFrame(candles_res["candles"])
    for col in ["open", "high", "low", "close"]:
      df[col] = df[col].astype(float)
    df = add_indicators(df)
    last = df.iloc[-2]  # Last closed candle

    bullish = last["ema20"] > last["ema50"]
    bearish = last["ema20"] < last["ema50"]
    near_ema20 = abs(last["close"] - last["ema20"]) <= 0.75 * last["atr"]

    dir_signal = "NONE"
    if bullish and near_ema20 and last["close"] > last["open"] and last["rsi"] < 68:
      dir_signal = "RISE_PULLBACK"
    elif bearish and near_ema20 and last["close"] < last["open"] and last["rsi"] > 32:
      dir_signal = "FALL_PULLBACK"

    # 3. Last N ticks for Even/Odd imbalance alert (diagnostic/paper only)
    await ws.send(
        json.dumps({
            "ticks_history": SYMBOL,
            "count": TICK_WINDOW,
            "end": "latest",
            "style": "ticks",
        })
    )
    ticks_res = json.loads(await ws.recv())
    if "error" in ticks_res:
      raise RuntimeError(f"Ticks failed: {ticks_res['error']}")

    prices = ticks_res["history"]["prices"]
    last_digits = [int(f"{float(p):.{DECIMALS}f}"[-1]) for p in prices]
    even_count = sum(1 for d in last_digits if d % 2 == 0)
    odd_count = len(last_digits) - even_count

    digit_signal = "NONE"
    if even_count >= EVEN_ODD_THRESHOLD:
      digit_signal = "ODD_SIGNAL"
    elif odd_count >= EVEN_ODD_THRESHOLD:
      digit_signal = "EVEN_SIGNAL"

    entry_timing = (
        f"Enter at next M15 open (skip if drifted > {MAX_ENTRY_DRIFT_ATR} ATR)"
    )

    ts = datetime.datetime.now(datetime.timezone.utc).isoformat()
    log_row({
        "timestamp_utc": ts,
        "symbol": SYMBOL,
        "close": round(last["close"], DECIMALS),
        "ema20": round(last["ema20"], DECIMALS),
        "ema50": round(last["ema50"], DECIMALS),
        "rsi": round(last["rsi"], 2),
        "atr": round(last["atr"], DECIMALS),
        "dir_signal": dir_signal,
        "even_last_100": even_count,
        "odd_last_100": odd_count,
        "digit_signal": digit_signal,
        "even_odd_ticks": EVEN_ODD_TICKS,
        "entry_timing": entry_timing,
    })

    alerts = []
    if dir_signal != "NONE":
      alerts.append(
          f"*Directional ({dir_signal})*\n"
          f"When to enter: `{entry_timing}`\n"
          f"Duration / exit: `{RISE_FALL_DURATION_HINT}`\n"
          f"Close: `{last['close']:.{DECIMALS}f}` | EMA20: `{last['ema20']:.{DECIMALS}f}`\n"
          f"RSI(14): `{last['rsi']:.1f}` | ATR(14): `{last['atr']:.{DECIMALS}f}`"
      )
    if digit_signal != "NONE":
      alerts.append(
          f"*Even/Odd ({digit_signal})*\n"
          f"When to enter: `Immediate on alert (demo test only)`\n"
          f"Suggested ticks: `{EVEN_ODD_TICKS}`\n"
          f"Last {TICK_WINDOW} ticks: Even `{even_count}` / Odd `{odd_count}` "
          f"(threshold `>={EVEN_ODD_THRESHOLD}`)"
      )

    if alerts:
      msg = (
          f"*Deriv {SYMBOL} Signals*\n\n"
          + "\n\n".join(alerts)
          + "\n\n_Demo log only — verify live quote & manage risk manually._"
      )
      send_telegram(msg)
      print(f"Alert sent: dir={dir_signal}, digit={digit_signal}")
    else:
      print(
          f"No signal | dir={dir_signal} | Even/Odd={even_count}/{odd_count}"
      )


if __name__ == "__main__":
  asyncio.run(run_r50_bot())
