"""Closed-loop simulations on historical prices, for figure 7.

The price paths are sliding windows of T months of the monthly prices of each stock in TICKERS, with a
new window starting every STEP months from FIRST, rescaled to start at P_1. The MPC policy uses the
price model of the synthetic experiment, with the volatility re-estimated every month from past daily
returns and the same mean log return MU. Sales are subject to blackouts. Simulates the MPC policy for
every gamma and the four simple policies on every window, and saves the results to
results/real_data.npz, which figure7_real_data.py loads (or creates, by calling this module, if it
does not exist yet).

The daily prices are downloaded from Yahoo Finance on the first run and cached in data/.

    python real_data.py              # all stocks
    python real_data.py --workers 4  # number of processes (default: all cores)
"""

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import disposition as dp
from simulate import run_mpc_job

TICKERS = ["AAPL", "MSFT", "CSCO"]
START, END = "1999-01-01", "2026-12-01"   # download range; END is exclusive
FIRST, STEP = "2005-01", 3                # first window start, and months between window starts
HALF_LIFE = 63                            # of the EWMA volatility estimate, trading days
DAYS = 21                                 # trading days per month

DATA = dp.ROOT / "data"
RESULT_FILE = dp.RESULTS / "real_data.npz"


def load_prices():
    """Daily closes adjusted for splits and dividends, one column per ticker; cached as CSV."""
    path = DATA / f"prices_{'_'.join(TICKERS)}_{START}_{END}.csv"
    if path.exists():
        return pd.read_csv(path, index_col=0, parse_dates=True)[TICKERS]
    import yfinance as yf

    print(f"downloading daily prices of {', '.join(TICKERS)} from Yahoo Finance")
    prices = yf.download(TICKERS, start=START, end=END, auto_adjust=True, progress=False)["Close"][TICKERS]
    prices.index.name = "Date"
    DATA.mkdir(exist_ok=True)
    prices.to_csv(path)
    return prices


def monthly_windows(daily):
    """The start months, price paths (n x T, starting at P_1) and volatility paths (n x T) of one stock.

    The monthly price is the last close of the month. Entry t of a volatility path is the monthly
    volatility estimated from the daily returns up to the end of month t of the window, as an
    exponentially weighted moving average of their squares, so it uses no later data.
    """
    r = np.log(daily).diff().dropna()
    vol = np.sqrt(DAYS * (r**2).ewm(halflife=HALF_LIFE, min_periods=HALF_LIFE).mean())
    monthly = pd.DataFrame({"price": daily, "sigma": vol}).groupby(daily.index.to_period("M")).last()
    starts, prices, sigmas = [], [], []
    for start in pd.period_range(FIRST, monthly.index[-1], freq="M")[::STEP]:
        window = monthly.loc[start : start + dp.T - 1]
        if len(window) < dp.T or window.isna().any().any():
            continue
        starts.append(str(start))
        prices.append(dp.P_1 * window["price"].to_numpy() / window["price"].iloc[0])
        sigmas.append(window["sigma"].to_numpy())
    return np.array(starts), np.array(prices), np.array(sigmas)


def simulate(workers=None):
    """Run all policies on the windows of every stock and save the results."""
    c = dp.sales_limit(blackout=True)
    daily = load_prices()
    windows = {tk: monthly_windows(daily[tk].dropna()) for tk in TICKERS}
    jobs = [(p, gamma, c, sigma)
            for tk in TICKERS for gamma in dp.GAMMAS for p, sigma in zip(*windows[tk][1:])]

    start = time.time()
    print(f"simulating MPC on historical prices, with blackouts: {len(dp.GAMMAS)} values of gamma x "
          f"{' + '.join(str(len(windows[tk][0])) for tk in TICKERS)} windows")
    out = {}
    with ProcessPoolExecutor(workers) as pool:
        results = pool.map(run_mpc_job, jobs, chunksize=4)
        for tk in TICKERS:
            starts, prices, sigmas = windows[tk]
            sales = np.array([next(results) for _ in range(len(dp.GAMMAS) * len(prices))])
            sales = sales.reshape(len(dp.GAMMAS), len(prices), dp.T, dp.T)
            print(f"  {tk} done ({time.time() - start:.0f} s)")
            assert np.allclose(sales.sum(axis=2), dp.g)          # every lot is sold
            assert np.all(sales[:, :, c == 0, :] == 0)           # no sales in a blackout

            out |= {f"{tk}_starts": starts, f"{tk}_prices": prices, f"{tk}_sigmas": sigmas, f"{tk}_sales": sales}
            for i, gamma in enumerate(dp.GAMMAS):
                out[f"{tk}_gamma_{gamma:g}"] = np.array([dp.excess_proceeds(S, p) for S, p in zip(sales[i], prices)])
            for name in dp.SIMPLE_POLICIES:
                out[f"{tk}_{name}"] = np.array([dp.excess_proceeds(dp.simple_policy(name, p, c), p) for p in prices])

    dp.RESULTS.mkdir(exist_ok=True)
    np.savez_compressed(RESULT_FILE, **out)
    print(f"saved {RESULT_FILE}")


def load():
    """The simulation results: for each ticker, the normalized EP of each policy on every window, keyed
    by gamma (float) or by the name of a simple policy.

    The EP of a window is normalized by V^(1), the IL value forecasted in its first period, with the
    volatility estimate of that period.
    """
    if not RESULT_FILE.exists():
        simulate()
    ep = {}
    with np.load(RESULT_FILE) as f:
        for tk in TICKERS:
            V_1 = np.array([dp.il_value(dp.conditional_moments(p, 0, dp.MU, sigma[0])[0])
                            for p, sigma in zip(f[f"{tk}_prices"], f[f"{tk}_sigmas"])])
            ep[tk] = {gamma: f[f"{tk}_gamma_{gamma:g}"] / V_1 for gamma in dp.GAMMAS}
            ep[tk] |= {name: f[f"{tk}_{name}"] / V_1 for name in dp.SIMPLE_POLICIES}
    return ep


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=os.cpu_count(), help="number of processes")
    simulate(parser.parse_args().workers)
