"""Figure 2 and table 1: empirical CDFs and summary statistics of the normalized EP, without blackouts."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import disposition as dp
import simulate

INK = "#1f1f1e"
SHOWN = [5.6, 4.0, 2.0, 1.0]            # MPC policies in the figure and the table


def print_table(ep):
    """The table of the paper: mean, median, 10th percentile and P(E < 0) of each policy."""
    names = SHOWN + dp.SIMPLE_POLICIES
    table = pd.DataFrame(
        {
            "Mean": [ep[n].mean() for n in names],
            "Median": [np.median(ep[n]) for n in names],
            "10th percentile": [np.percentile(ep[n], 10) for n in names],
            "P(E < 0)": [(ep[n] < 0).mean() for n in names],
        },
        index=pd.Index([f"gamma = {n:.1f}" if n in SHOWN else n for n in names], name="Policy"),
    )
    print(table.to_string(float_format=lambda x: f"{x:.2f}"))


def plot_distribution(blackout):
    _, _, ep = simulate.load(blackout)
    print_table(ep)

    panels = [[(rf"$\gamma = {gamma:g}$", ep[gamma], "blue") for gamma in SHOWN],
              [(name, ep[name], "0.35") for name in dp.SIMPLE_POLICIES]]
    lo, hi = -0.2, 0.5                    # the CDFs run on beyond this window; only the view is cut

    with plt.rc_context(dp.plot_style()):
        fig, axes = plt.subplots(2, 4, figsize=(10, 5), sharex=True, sharey=True, constrained_layout=True)
        for row, ax_row in zip(panels, axes):
            for (title, x, color), ax in zip(row, ax_row):
                x = np.sort(x)
                cdf = np.arange(1, len(x) + 1) / len(x)
                ax.step(np.r_[lo - 1, x, hi + 1], np.r_[0, cdf, 1], where="post", color=color, linewidth=1.5)
                ax.axvline(np.median(x), color=color, alpha=0.45, linestyle=":", linewidth=1.2)
                ax.axvline(x.mean(), color=color, alpha=0.45, linestyle="--", linewidth=1.2)
                ax.set_title(title, fontsize=12, color=INK)
                ax.xaxis.set_tick_params(labelbottom=True)
                ax.spines[["top", "right"]].set_visible(False)
        axes[0, 0].set_xlim(lo, hi)
        axes[0, 0].set_ylim(0, 1.02)
        axes[0, 0].set_xticks([-0.2, 0, 0.2, 0.4])
        for ax in axes[1]:
            ax.set_xlabel("EP (normalized)")
        for ax in axes[:, 0]:
            ax.set_ylabel("CDF")
        fig.legend(handles=[plt.Line2D([], [], color="blue", alpha=0.45, ls=":", lw=1.2, label="median"),
                            plt.Line2D([], [], color="blue", alpha=0.45, ls="--", lw=1.2, label="mean")],
                   loc="outside upper center", ncol=2, frameon=False, fontsize=11)

        dp.FIGURES.mkdir(exist_ok=True)
        out = dp.FIGURES / f"shrinking_horizon_distribution{'_blackout' if blackout else ''}.pdf"
        fig.savefig(out, bbox_inches="tight")
        print(f"saved {out}")


if __name__ == "__main__":
    plot_distribution(blackout=False)
