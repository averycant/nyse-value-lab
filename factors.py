"""Annual financial factors and peer-relative ranking."""
import numpy as np
import pandas as pd

SIGNALS = {
    "positive_roa": "Positive return on assets",
    "positive_cfo": "Positive operating cash flow",
    "higher_roa": "Return on assets improved",
    "cash_over_income": "Operating cash flow exceeded net income",
    "lower_leverage": "Long-term debt / average assets fell",
    "higher_liquidity": "Current ratio improved",
    "no_dilution": "No reported increase in share count*",
    "higher_margin": "Gross margin improved",
    "higher_turnover": "Asset turnover improved",
}
METRICS = {
    "ebit_ev": ("EBIT / EV", True, True),
    "fcf_yield": ("Free cash flow yield", True, True),
    "earnings_yield": ("Earnings yield", True, True),
    "book_market": ("Book / market", True, False),
    "gpa": ("Gross profit / assets", True, True),
    "roa": ("Return on assets", True, True),
    "gross_margin": ("Gross margin", True, True),
    "asset_turnover": ("Asset turnover", True, False),
    "current_ratio": ("Current ratio", True, False),
    "leverage": ("Long-term debt / average assets", False, True),
    "sta": ("Scaled total accruals", False, True),
    "debt_equity": ("Debt / equity", False, False),
    "pe": ("P/E", False, False),
    "pb": ("P/B", False, False),
}
GROUPS = {
    "Value": ["ebit_ev", "fcf_yield", "earnings_yield", "book_market"],
    "Operating quality": ["gpa", "roa", "gross_margin", "asset_turnover"],
    "Cash discipline": ["sta"],
}

def ratio(a, b):
    return a / b if np.isfinite(a) and np.isfinite(b) and b > 0 else np.nan

def improved(a, b):
    return float(a > b) if np.isfinite(a) and np.isfinite(b) else np.nan

def annual_factors(current, prior, older, market_cap=np.nan, ev=np.nan):
    def period(row, prev):
        average_assets = (row.assets + prev.assets) / 2
        return {
            "roa": ratio(row.net_income, prev.assets),
            "cfo_assets": ratio(row.cfo, prev.assets),
            "gross_margin": ratio(row.gross_profit, row.revenue),
            "asset_turnover": ratio(row.revenue, prev.assets),
            "leverage": ratio(row.long_debt, average_assets),
            "current_ratio": ratio(row.current_assets, row.current_liabilities),
            "sta": ratio(row.net_income - row.cfo, average_assets),
            "gpa": ratio(row.gross_profit, row.assets),
        }
    now, last = period(current, prior), period(prior, older)
    signals = {
        "positive_roa": improved(now["roa"], 0),
        "positive_cfo": improved(now["cfo_assets"], 0),
        "higher_roa": improved(now["roa"], last["roa"]),
        "cash_over_income": improved(now["cfo_assets"], now["roa"]),
        "lower_leverage": improved(last["leverage"], now["leverage"]),
        "higher_liquidity": improved(now["current_ratio"], last["current_ratio"]),
        "no_dilution": improved(prior.shares * 1.005, current.shares)
            if prior.shares > 0 and current.shares > 0 else np.nan,
        "higher_margin": improved(now["gross_margin"], last["gross_margin"]),
        "higher_turnover": improved(now["asset_turnover"], last["asset_turnover"]),
    }
    observed = sum(np.isfinite(list(signals.values())))
    score = np.nansum(list(signals.values())) if observed == 9 else np.nan
    return {
        **now, **signals, "f_score": score, "signals_observed": observed,
        "ebit_ev": ratio(current.ebit, ev),
        "fcf_yield": ratio(current.cfo - abs(current.capex), market_cap),
        "earnings_yield": ratio(current.net_income, market_cap),
        "book_market": ratio(current.equity, market_cap) if current.equity > 0 else np.nan,
        "debt_equity": ratio(current.total_debt, current.equity),
        "pe": ratio(market_cap, current.net_income),
        "pb": ratio(market_cap, current.equity),
    }

def peer_relative(data, level, minimum_peers):
    result = data.copy()
    for key, (_, higher, _) in METRICS.items():
        groups = result.groupby(level, dropna=True)[key]
        counts = groups.transform("count")
        ranks = groups.rank(method="average", ascending=higher)
        enough = counts >= minimum_peers
        result[f"{key}_pct"] = (100 * (ranks - 1) / (counts - 1)).where(enough)
        result[f"{key}_median"] = groups.transform("median").where(enough)
        result[f"{key}_n"] = counts
    result["Financial strength"] = result["f_score"] / 9 * 100
    for group, columns in GROUPS.items():
        values = result[[f"{key}_pct" for key in columns]]
        result[group] = values.mean(axis=1).where(values.count(axis=1) >= min(2, len(columns)))
    return result

def weighted_rank(data, weights):
    active = [name for name, weight in weights.items() if weight > 0]
    if not active:
        return pd.Series(np.nan, index=data.index)
    return data[active].mul(pd.Series(weights)[active]).sum(
        axis=1, min_count=len(active)
    ) / sum(weights[name] for name in active)
