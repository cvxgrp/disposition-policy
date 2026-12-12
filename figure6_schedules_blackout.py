"""Figure 6: closed-loop sales of the MPC policy with gamma = 2 at the 20th, 50th, and 80th percentile
of the normalized EP, with blackouts."""

from figure3_schedules import plot_schedules

if __name__ == "__main__":
    plot_schedules(blackout=True)
