"""Figure 7: empirical mean and standard deviation of the normalized EP on historical prices (Apple,
Microsoft, and Cisco), over sliding 48-month windows, with blackouts."""

import matplotlib.pyplot as plt

import disposition as dp
import real_data
from figure1_tradeoff import INK, draw_tradeoff

LABELED = [0.5, 1.0, 2.0, 4.0]          # label a few values of gamma, so the labels do not overlap


def plot_real_data():
    ep = real_data.load()

    with plt.rc_context(dp.plot_style()):
        n = len(real_data.TICKERS)
        fig, axes = plt.subplots(1, n, figsize=(5 * n, 4), constrained_layout=True, squeeze=False)
        for ax, tk in zip(axes[0], real_data.TICKERS):       # one panel per stock, each with its own axes
            draw_tradeoff(ax, ep[tk], labeled=LABELED, name_offset=(8, -2), name_va="top")
            ax.set_xlim(0, None)
            ax.set_ylim(min(0, ax.get_ylim()[0]), None)
            ax.set_title(tk, fontsize=12, color=INK)
            ax.set_xlabel("standard deviation of EP (normalized)")
        axes[0, 0].set_ylabel("mean of EP (normalized)")

        dp.FIGURES.mkdir(exist_ok=True)
        out = dp.FIGURES / "shrinking_horizon_real_tradeoff_blackout.pdf"
        fig.savefig(out, bbox_inches="tight")
        print(f"saved {out}")


if __name__ == "__main__":
    plot_real_data()
