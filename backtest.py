"""Monthly simulation of an annually rebalanced Piotroski screen."""
import numpy as np
import pandas as pd


def simulate(history, prices, start, end, benchmark, count, minimum_score, lag, cost_bps):
    market = prices.loc[start:end, benchmark].dropna()
    if len(market) < 2:
        raise ValueError("Choose a range with at least two benchmark month-end prices.")
    dates = market.index
    prices = prices.reindex(dates)
    reports = history.sort_values("fiscal_date").copy()
    reports["available"] = reports.fiscal_date + pd.to_timedelta(lag, unit="D")
    weights = pd.Series(dtype=float)
    equity, peak = 1.0, 1.0
    curve, allocations = [], []
    stopped = None
    for step, date in enumerate(dates):
        if step:
            prior = dates[step - 1]
            closes = prices.loc[date, weights.index]
            missing = closes.index[closes.isna()]
            if len(missing):
                stopped = f"Simulation stopped before {date:%b %Y}. Missing held prices for {', '.join(missing)}."
                break
            position_growth = weights * closes / prices.loc[prior, weights.index]
            cash = max(0.0, 1 - weights.sum())
            growth = position_growth.sum() + cash
            equity *= growth
            weights = position_growth / growth
        if step % 12 == 0 and step < len(dates) - 1:
            available = reports[reports.available.le(date)].drop_duplicates("ticker", keep="last")
            eligible = available[
                available.f_score.ge(minimum_score)
                & available.fiscal_date.ge(date - pd.Timedelta(days=550))
                & available.ticker.isin(prices.loc[date].dropna().index)
            ]
            picks = eligible.sort_values(["f_score", "gpa", "ticker"],
                                         ascending=[False, False, True]).head(count)
            target = pd.Series(1 / len(picks), index=picks.ticker) if len(picks) else pd.Series(dtype=float)
            delta = target.subtract(weights, fill_value=0).abs().sum()
            equity *= 1 - delta * cost_bps / 10_000
            weights = target
            allocations.append({"Rebalance": date.date(), "Eligible": len(eligible),
                                "Held": len(picks), "Holdings": ", ".join(picks.ticker) or "Cash",
                                "Stock traded (% NAV)": round(delta * 100, 1)})
        peak = max(peak, equity)
        curve.append({"Date": date, "Strategy": equity, benchmark: market.loc[date] / market.iloc[0],
                      "Drawdown": equity / peak - 1})
    return pd.DataFrame(curve).set_index("Date"), pd.DataFrame(allocations), stopped
