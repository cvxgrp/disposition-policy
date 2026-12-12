"""Figure 3: closed-loop sales of the MPC policy with gamma = 2 at the 20th, 50th, and 80th percentile
of the normalized EP, without blackouts."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.ticker import MultipleLocator

import disposition as dp
import simulate

GAMMA = 2.0
PERCENTILES = [20, 50, 80]
INK, MUTED, GRID = "0.15", "0.45", "0.9"
FS = 24
YEAR_HUES = ["#2a78d6", "#eb6834", "#1baf7a"]   # one hue per grant year, earlier lots in a year darker


def lot_colors():
    lots = np.flatnonzero(dp.g > 0)
    colors = {}
    for year in np.unique(lots // 12):
        in_year = lots[lots // 12 == year]
        for tau, x in zip(in_year, np.linspace(0.3, -0.45, len(in_year))):
            rgb = np.array(to_rgb(YEAR_HUES[year]))
            colors[tau] = tuple(rgb * (1 - x) if x > 0 else rgb + (1 - rgb) * -x)
    return colors


def style(ax):
    ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=FS)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)


def plot_schedules(blackout):
    prices, sales, ep = simulate.load(blackout)
    sales = sales[dp.GAMMAS.index(GAMMA)]
    c = dp.sales_limit(blackout)
    ep = ep[GAMMA]
    order = np.argsort(ep)
    picks = order[np.round(np.array(PERCENTILES) / 100 * (len(order) - 1)).astype(int)]

    lots = np.flatnonzero(dp.g > 0)
    colors = lot_colors()
    months = dp.periods
    top = sales[picks].sum(axis=2).max()

    with plt.rc_context(dp.plot_style(FS)):
        fig = plt.figure(figsize=(20, 9), layout="constrained")
        for k, (subfig, i, pct) in enumerate(zip(fig.subfigures(1, len(picks), hspace=0.04), picks, PERCENTILES)):
            ax, ax_h, ax_p = subfig.subplots(3, 1, sharex=True, height_ratios=[1.5, 1, 1])
            S = sales[i]                                       # S[t, tau]: sold in month t from lot tau

            # grants (below zero) and sales (above zero), earliest lot at the bottom of each stack
            ax.bar(lots, -dp.g[lots], width=0.75, color=[colors[tau] for tau in lots], edgecolor="white", lw=1, zorder=2)
            bottom = np.zeros(dp.T)
            for tau in lots:
                ax.bar(months, S[:, tau], width=0.75, bottom=bottom, color=colors[tau], edgecolor="white", lw=1, zorder=2)
                bottom += S[:, tau]
            for t in months[c == 0]:                           # blackouts
                ax.axvspan(t - 0.5, t + 0.5, color=GRID, alpha=0.5, zorder=0)
            ax.axhline(0, color=MUTED, lw=1, zorder=3)
            ax.set_ylim(-1.1 * dp.g.max(), 1.1 * top)
            ax.yaxis.set_major_formatter(lambda y, _: f"{abs(y):.0f}")
            ax.set_title(rf"{pct}th percentile: $E = {ep[i]:.2f}$", fontsize=FS, color=INK)
            style(ax)

            held = np.cumsum(dp.g - S.sum(axis=1))           # shares held at the end of each month
            ax_h.bar(months, held, width=0.75, color=MUTED, edgecolor="white", lw=1, zorder=2)
            ax_h.set_ylim(0, 1.05 * dp.g.sum())
            style(ax_h)

            p = prices[i]
            ax_p.plot(months, dp.P_1 * np.exp(months * (dp.MU + dp.SIGMA**2 / 2)), color=MUTED, lw=1.5, ls="--")
            ax_p.plot(months, p, color=INK, lw=1.5)
            ax_p.scatter(lots, p[lots], color=[colors[tau] for tau in lots], s=20, zorder=3)
            ax_p.set_ylim(0, None)
            ax_p.set_xlim(-0.5, dp.T - 0.5)
            ax_p.xaxis.set_major_locator(MultipleLocator(12))
            ax_p.xaxis.set_minor_locator(MultipleLocator(3))
            ax_p.set_xlabel("month", color=INK, fontsize=FS)
            style(ax_p)

            if k == 0:                                         # y labels in the first column only
                ax.set_ylabel("grants / sales", color=INK, fontsize=FS)
                ax_h.set_ylabel("shares held", color=INK, fontsize=FS)
                ax_p.set_ylabel("price (USD)", color=INK, fontsize=FS)
            subfig.align_ylabels()

        fig.legend(
            handles=[plt.Line2D([], [], color=INK, lw=1.5, label="realized price"),
                     plt.Line2D([], [], color=MUTED, lw=1.5, ls="--", label="expected price at month 0")],
            frameon=False, fontsize=FS, ncols=2, loc="outside upper right", borderpad=1,
        )
        fig.suptitle(rf"grants (below zero) and sales (above zero), $\gamma={GAMMA:g}$", color=INK,
                     fontsize=FS + 4, x=0.01, ha="left")

        dp.FIGURES.mkdir(exist_ok=True)
        out = dp.FIGURES / f"shrinking_horizon_schedules_20_50_80{'_blackout' if blackout else ''}.pdf"
        fig.savefig(out, bbox_inches="tight")
        print(f"saved {out}")


if __name__ == "__main__":
    plot_schedules(blackout=False)
