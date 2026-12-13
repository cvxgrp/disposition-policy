# Tax-Aware Asset Disposition Policy via Convex Optimization

Code for the paper [Tax-Aware Asset Disposition Policy via Convex Optimization](https://stanford.edu/~boyd/papers/disposition.html).

## Installation

Requires Python 3.10 or later.

```bash
git clone https://github.com/cvxgrp/disposition-policy.git
cd disposition-policy
pip install -r requirements.txt
```

The figures render their text with LaTeX if a LaTeX installation is found, as in the paper. Without
one, they fall back to matplotlib's built-in math rendering.

## Reproducing the results

| Script | Paper |
| --- | --- |
| `figure1_tradeoff.py` | Figure 1 |
| `figure2_distribution.py` | Figure 2 and table 1 (printed) |
| `figure3_schedules.py` | Figure 3 |
| `figure4_tradeoff_blackout.py` | Figure 4 |
| `figure5_distribution_blackout.py` | Figure 5 and table 2 (printed) |
| `figure6_schedules_blackout.py` | Figure 6 |
| `figure7_real_data.py` | Figure 7 |

Figures 1 to 6 share one set of closed-loop simulations: the MPC policy for 9 values of the risk
aversion and the 4 simple policies, on 1000 price paths, without and with blackouts. Run them once with

```bash
python simulate.py
```

which uses all cores and takes about 75 minutes on a 10-core laptop (Apple M1 Pro). The results are saved in
`results/`. Then run each figure script, for example

```bash
python figure2_distribution.py
```

Figures are saved as PDF in `figures/`. If a figure script finds no saved simulation results, it
runs the simulation itself first.

Figure 7 has its own simulations, on historical prices, run with

```bash
python real_data.py
```

The daily prices are downloaded from Yahoo Finance with [yfinance](https://github.com/ranaroussi/yfinance)
on the first run and cached in `data/`. Yahoo occasionally revises its historical data, so the results
can differ slightly from those in the paper.

## Code

- `disposition.py`: the problem data, the price model, the MPC planning problem (as in figure 8 of
  the paper), the MPC policy, and the simple policies.
- `simulate.py`: the closed-loop simulations on synthetic prices.
- `real_data.py`: the historical prices, the volatility estimates, and the closed-loop simulations on
  historical prices.

## Citation

<a name="ref1"></a>
Please cite the following paper if you use this software:

```
@article{SCB26,
    title={Tax-Aware Asset Disposition Policy via Convex Optimization},
    author={Maximilian Schaller and Daniel Cederberg and Stephen Boyd},
    note={available on arXiv at \url{https://arxiv.org/pdf/2612.XXXXX}},
    year={2026}
}
```
