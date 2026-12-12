"""Tax-aware disposition via shrinking-horizon MPC: data, price model, planning problem, policies.

Notation follows the paper. Periods are 0-indexed here, so the paper's t = 1, ..., T is t = 0, ..., T-1,
and delta^(t-1) becomes DELTA**t.
"""

import shutil
from pathlib import Path

import cvxpy as cp
import numpy as np

ROOT = Path(__file__).resolve().parent
FIGURES = ROOT / "figures"
RESULTS = ROOT / "results"

# Synthetic experiment (section 5.1 of the paper).
T = 48                                    # horizon, months
MU = 0.1 / 12                             # monthly mean log return (10% annualized)
SIGMA = 0.3 / np.sqrt(12)                 # monthly volatility (30% annualized)
DELTA = 1.01 ** (-1 / 12)                 # monthly discount factor
RHO_ST, RHO_LT = 0.4, 0.2                 # short- and long-term capital gain tax rates
P_1 = 100.0                               # initial price, USD
GAMMAS = [0.35, 0.5, 0.7, 1.0, 1.4, 2.0, 2.8, 4.0, 5.6]
SIMPLE_POLICIES = ["IL", "LTL", "LT", "H"]
N_SIMS = 1000
SEED = 0

periods = np.arange(T)
g = np.where((periods % 3 == 0) & (periods < 36), 100.0, 0.0)   # 100 shares in each of the first 12 quarters
d = DELTA**periods                                               # discount factors, D = diag(d)
D = np.diag(d)
_lag = periods[:, None] - periods[None, :]                       # t - tau
R = np.where(_lag < 0, 0.0, np.where(_lag < 12, RHO_ST, RHO_LT))  # R[t, tau] = rho(t - tau), lower triangular


def sales_limit(blackout):
    """The sales limit c. With blackouts, no sales in each grant month and the month after. Without
    a limit, c_t = 1^T g, the total number of shares, which never binds."""
    c = np.full(T, g.sum())
    if blackout:
        c[(g > 0) | np.r_[False, g[:-1] > 0]] = 0.0
    return c


# Price model (section 3.3): geometric Brownian motion.

def simulate_prices(n, seed=SEED, mu=MU, sigma=SIGMA, p_1=P_1):
    """n price paths of length T, starting at p_1."""
    v = np.random.default_rng(seed).normal(mu, sigma, (n, T - 1))
    return p_1 * np.exp(np.hstack([np.zeros((n, 1)), np.cumsum(v, axis=1)]))


def conditional_moments(p, t, mu=MU, sigma=SIGMA):
    """The conditional mean p^(t) of the prices given p_0, ..., p_t, and a factor F with F^T F = Sigma^(t).

    Sigma^(t)_ij = p^(t)_i p^(t)_j sum_{k = t+1}^{min(i, j)} w_k with w_k = e^{(k-t) sigma^2} - e^{(k-t-1) sigma^2},
    so F_ki = sqrt(w_k) p^(t)_i for i >= k > t, and 0 otherwise. Only p[:t+1] is used.
    """
    p_bar = np.where(periods <= t, p, p[t] * np.exp((periods - t) * (mu + sigma**2 / 2)))
    w = np.where(periods > t, np.exp((periods - t) * sigma**2) - np.exp((periods - t - 1) * sigma**2), 0.0)
    F = np.sqrt(w)[:, None] * np.where(periods[None, :] >= periods[:, None], p_bar[None, :], 0.0)
    return p_bar, F


def il_value(p_bar):
    """V^(t), the IL value forecasted with the price vector p_bar = p^(t)."""
    return d @ (g * p_bar)


def excess_proceeds(S, p):
    """The excess proceeds E(S) = P - L - V, from their definition."""
    P = d @ (S.sum(axis=1) * p)
    L = d @ (R * S * (p[:, None] - p[None, :])).sum(axis=1)
    V = d @ (g * p)
    return P - L - V


# Planning problem (problem (4) of the paper, implemented as in its figure 8).

def planning_problem():
    """The MPC planning problem, as a DPP-compliant CVXPY problem. Its parameters are set by name."""
    Z = cp.Variable((T, T), nonneg=True, name="Z")
    z = cp.sum(Z, axis=1)
    a = cp.Variable(T)
    y = cp.Variable(T)

    p_t = cp.Parameter(T, name="p_t")             # p^(t) / V^(t)
    gamma = cp.Parameter(nonneg=True, name="gamma")
    F_t = cp.Parameter((T, T), name="F_t")         # F / V^(t), with F^T F = Sigma^(t)
    g_t = cp.Parameter(T, name="g_t")              # grant forecast g^(t)
    c_t = cp.Parameter(T, name="c_t")              # sales limit forecast c^(t)
    past = cp.Parameter((T, T), name="past")       # 1 on rows u < t, else 0
    S = cp.Parameter((T, T), name="S")             # past * (sales already made)
    W = cp.Parameter((T, T), name="W")             # 1 on wash sale entries (u, v), else 0

    RZ = cp.multiply(R, Z)
    problem = cp.Problem(
        cp.Maximize(a @ p_t - gamma * cp.sum_squares(y)),
        [
            a == D @ (z - g_t) - cp.sum(D @ RZ - RZ.T @ D, axis=1),
            y == F_t @ a,
            cp.upper_tri(Z) == 0,
            cp.multiply(W, Z) == 0,
            cp.sum(Z, axis=0) == g_t,
            z <= c_t,
            cp.multiply(past, Z) == S,
        ],
    )
    assert problem.is_dpp()
    return problem


def run_mpc(problem, p, gamma, c, mu=MU, sigma=SIGMA):
    """Run the shrinking-horizon MPC policy on the price path p; return the executed sales S.

    mu and sigma are the price model parameters used by the controller: scalars, or arrays with the
    estimates used in each period. problem is a planning_problem(), reused across calls.
    """
    mus, sigmas = np.broadcast_to(mu, T), np.broadcast_to(sigma, T)
    prm = problem.param_dict
    prm["gamma"].value = gamma
    prm["g_t"].value = g                          # grants and limits are known in advance
    prm["c_t"].value = c
    Z = problem.var_dict["Z"]

    S = np.zeros((T, T))
    for t in range(T):
        remaining = g - S.sum(axis=0)             # shares left in each lot
        remaining[t + 1:] = 0.0
        if t == T - 1:                            # sell what is left
            S[t] = remaining
            break
        if c[t] == 0:                             # blackout: nothing to decide
            continue

        p_bar, F = conditional_moments(p, t, mus[t], sigmas[t])
        V_t = il_value(p_bar)
        prm["p_t"].value, prm["F_t"].value = p_bar / V_t, F / V_t
        mask = (periods < t)[:, None] * np.ones(T)
        prm["past"].value, prm["S"].value = mask, mask * S
        W = np.zeros((T, T))
        if g[t] > 0:                              # wash sale rule, only known for the current period
            W[t, : t + 1] = p[t] < p[: t + 1]
        prm["W"].value = W

        problem.solve(solver=cp.CLARABEL, warm_start=False)   # no solver reuse: results independent of history
        assert problem.status in ("optimal", "optimal_inaccurate"), problem.status
        S[t] = np.clip(Z.value[t], 0.0, remaining)   # round-off must not oversell a lot
    return S


# Simple policies (section 3.1), extended to sales limits and the wash sale rule.

_SELL = {
    "IL": lambda tau, t, p: True,                                  # immediate liquidation
    "LT": lambda tau, t, p: t >= tau + 12,                         # sell when long term
    "LTL": lambda tau, t, p: t >= tau + 12 or p[t] < p[tau],       # sell when long term or a loss
    "H": lambda tau, t, p: False,                                  # hold
}


def simple_policy(name, p, c):
    """Sales S of a simple policy. Each lot is sold whole in the first period in which the policy says
    sell and selling is allowed (no blackout, no wash sale), and in the last period at the latest."""
    sell = _SELL[name]
    S = np.zeros((T, T))
    for tau in np.flatnonzero(g > 0):
        t = tau
        while t < T - 1 and not (sell(tau, t, p) and c[t] > 0 and not (g[t] > 0 and p[t] < p[tau])):
            t += 1
        S[t, tau] = g[tau]
    return S


# Figures

def plot_style(font_size=12):
    """matplotlib rc parameters for the figures; LaTeX text if a LaTeX installation is found."""
    return {"text.usetex": shutil.which("latex") is not None, "font.family": "serif", "font.size": font_size}
