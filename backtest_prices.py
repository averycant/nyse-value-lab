"""Build an adjusted month-end Yahoo Finance price panel for Streamlit."""
from pathlib import Path
import time

import pandas as pd
import yfinance as yf
from yfinance.exceptions import YFRateLimitError

yf.config.debug.hide_exceptions = False

ROOT = Path(__file__).resolve().parent
history = pd.read_csv(ROOT / "data/snapshot.csv", parse_dates=["fiscal_date"])
symbols = sorted(set(history.loc[history.f_score.notna(), "ticker"]) - {"ASTL", "ASTL.TO"})
symbols = ["SPY", *[symbol for symbol in symbols if symbol != "SPY"]]
start = history.loc[history.f_score.notna(), "fiscal_date"].min().strftime("%Y-%m-%d")
today = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
output = ROOT / "data/backtest_prices.csv"
panel = pd.read_csv(output, index_col=0, parse_dates=True) if output.exists() else pd.DataFrame()
pending = [symbol for symbol in symbols if symbol not in panel.columns]
for symbol in pending:
    try:
        data = yf.Ticker(symbol).history(start=start, interval="1mo", auto_adjust=True, timeout=12)
    except YFRateLimitError:
        print("Yahoo paused requests. Rerun later to resume the saved price panel.", flush=True)
        break
    except (yf.exceptions.YFException, ValueError) as error:
        print(f"{symbol}: {error}", flush=True)
        time.sleep(2)
        continue
    if not data.empty:
        closes = data["Close"].rename(symbol)
        dates = pd.DatetimeIndex(closes.index).tz_localize(None)
        closes.index = dates.to_period("M").to_timestamp("M")
        closes = closes.loc[closes.index < today].dropna()
        if not closes.empty:
            panel = pd.concat([panel, closes], axis=1).sort_index()
            panel.index.name = "Date"
            panel.to_csv(output.with_suffix(".tmp"), float_format="%.6f")
            output.with_suffix(".tmp").replace(output)
            print(f"{len(panel.columns)} of {len(symbols)} price series saved ({symbol})", flush=True)
    time.sleep(2)
