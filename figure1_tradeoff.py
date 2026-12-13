"""Figure 1: empirical mean and standard deviation of the normalized EP, without blackouts."""

import matplotlib.pyplot as plt
import numpy as np

import disposition as dp
import simulate

INK, MUTED = "#1f1f1e", "#8a8985"


def draw_tradeoff(ax, ep, labeled=dp.GAMMAS, name_offset=(8, 0), name_va="center"):
    """Draw the mean of the normalized EP against its standard deviation on ax: the MPC policies as a
    curve, with the gammas in labeled marked, and the simple policies as squares, with their names
    placed at name_offset. ep is keyed by gamma and by the name of a simple policy. Returns the
    standard deviations and means of the MPC policies (indexed like GAMMAS), and the (standard
    deviation, mean) of each simple policy."""
    std = np.array([ep[gamma].std() for gamma in dp.GAMMAS])
    mean = np.array([ep[gamma].mean() for gamma in dp.GAMMAS])
    simple = {name: (ep[name].std(), ep[name].mean()) for name in dp.SIMPLE_POLICIES}
    il, h = simple["IL"], simple["H"]

    # the MPC curve from IL (gamma -> infinity) through decreasing gamma to H (gamma = 0)
    dec = np.argsort(dp.GAMMAS)[::-1]
    ax.plot([il[0], *std[dec], h[0]], [il[1], *mean[dec], h[1]], color="blue", linewidth=2, zorder=2)
    ax.plot(std, mean, "o", color="blue", markersize=8, markeredgecolor="white", zorder=2)
    for k, gamma in enumerate(dp.GAMMAS):
        if gamma in labeled:
            ax.annotate(rf"$\gamma = {gamma:g}$", (std[k], mean[k]), textcoords="offset points",
                        xytext=(-8, 2), ha="right", va="bottom", fontsize=11, color=INK)

    for name, (s, m) in simple.items():
        ax.plot(s, m, "s", color=INK, markersize=7, markeredgecolor="white", zorder=3)
        ax.annotate(name, (s, m), textcoords="offset points", xytext=name_offset, ha="left", va=name_va,
                    fontsize=11, color=INK)
    ax.spines[["top", "right"]].set_visible(False)
    return std, mean, simple


def plot_tradeoff(blackout):
    _, _, ep = simulate.load(blackout)

    with plt.rc_context(dp.plot_style()):
        fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
        std, mean, simple = draw_tradeoff(ax, ep)
        il, h = simple["IL"], simple["H"]
        ax.plot([il[0], h[0]], [il[1], h[1]], color=MUTED, linestyle="--", linewidth=1.5, zorder=1)

        top = int(np.argmax(dp.GAMMAS))
        f = 0.75                                  # label gamma -> infinity this far from IL to the largest gamma
        ax.annotate(r"$\gamma \rightarrow \infty$", ((1 - f) * il[0] + f * std[top], (1 - f) * il[1] + f * mean[top]),
                    textcoords="offset points", xytext=(-8, 0), ha="right", va="center", fontsize=11, color=INK)
        ax.xaxis.set_major_formatter(lambda x, _: f"${x:.2f}$")
        ax.set_xlabel("empirical standard deviation of EP (normalized)")
        ax.set_ylabel("empirical mean of EP (normalized)")

        dp.FIGURES.mkdir(exist_ok=True)
        out = dp.FIGURES / f"shrinking_horizon_tradeoff{'_blackout' if blackout else ''}.pdf"
        fig.savefig(out, bbox_inches="tight")
        print(f"saved {out}")


if __name__ == "__main__":
    plot_tradeoff(blackout=False)
