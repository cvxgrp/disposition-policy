"""Closed-loop simulations on synthetic prices, shared by figures 1-6 and tables 1-2.

Simulates the MPC policy for every gamma and the four simple policies on N_SIMS price paths, without
blackouts (figures 1-3, table 1) and with blackouts (figures 4-6, table 2). The results are saved to
results/synthetic.npz and results/synthetic_blackout.npz, which the figure scripts load (or create,
by calling this module, if they do not exist yet).

    python simulate.py              # both settings
    python simulate.py --blackout   # with blackouts only
    python simulate.py --workers 4  # number of processes (default: all cores)
"""

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import disposition as dp

_problem = None


def run_mpc_job(args):
    """Worker: one MPC simulation, for the job (p, gamma, c, sigma), with sigma the volatility used by
    the controller (a scalar, or one estimate per period). Each process compiles the planning problem once."""
    global _problem
    if _problem is None:
        _problem = dp.planning_problem()
    p, gamma, c, sigma = args
    return dp.run_mpc(_problem, p, gamma, c, sigma=sigma)


def result_file(blackout):
    return dp.RESULTS / f"synthetic{'_blackout' if blackout else ''}.npz"


def simulate(blackout, workers=None):
    """Run all policies on the synthetic price paths and save the results."""
    c = dp.sales_limit(blackout)
    prices = dp.simulate_prices(dp.N_SIMS)
    jobs = [(p, gamma, c, dp.SIGMA) for gamma in dp.GAMMAS for p in prices]

    start = time.time()
    print(f"simulating MPC, {'with' if blackout else 'without'} blackouts: "
          f"{len(dp.GAMMAS)} values of gamma x {dp.N_SIMS} price paths")
    sales = np.empty((len(dp.GAMMAS), dp.N_SIMS, dp.T, dp.T))
    with ProcessPoolExecutor(workers) as pool:
        for k, S in enumerate(pool.map(run_mpc_job, jobs, chunksize=10)):
            sales[divmod(k, dp.N_SIMS)] = S
            if (k + 1) % dp.N_SIMS == 0:
                print(f"  gamma = {dp.GAMMAS[k // dp.N_SIMS]:g} done ({time.time() - start:.0f} s)")
    assert np.allclose(sales.sum(axis=2), dp.g)                  # every lot is sold

    ep = {f"gamma_{gamma:g}": np.array([dp.excess_proceeds(S, p) for S, p in zip(sales[i], prices)])
          for i, gamma in enumerate(dp.GAMMAS)}
    for name in dp.SIMPLE_POLICIES:
        ep[name] = np.array([dp.excess_proceeds(dp.simple_policy(name, p, c), p) for p in prices])

    dp.RESULTS.mkdir(exist_ok=True)
    np.savez_compressed(result_file(blackout), prices=prices, sales=sales, **ep)
    print(f"saved {result_file(blackout)}")


def load(blackout):
    """The simulation results: price paths, MPC sales (indexed like GAMMAS), and the normalized EP
    E / V^(1) of each policy, keyed by gamma (float) or by the name of a simple policy."""
    if not result_file(blackout).exists():
        simulate(blackout)
    with np.load(result_file(blackout)) as f:
        V_1 = dp.il_value(dp.conditional_moments(f["prices"][0], 0)[0])   # the same on every path
        ep = {gamma: f[f"gamma_{gamma:g}"] / V_1 for gamma in dp.GAMMAS}
        ep |= {name: f[name] / V_1 for name in dp.SIMPLE_POLICIES}
        return f["prices"], f["sales"], ep


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--blackout", action="store_true", help="only simulate with blackouts")
    parser.add_argument("--workers", type=int, default=os.cpu_count(), help="number of processes")
    args = parser.parse_args()
    for blackout in [True] if args.blackout else [False, True]:
        simulate(blackout, args.workers)
