"""Shared layout for the metric response and its low-frequency correction."""

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


def metric_figure():
    """Reserve space for the legend and the correction outside the main axes."""
    fig = plt.figure(figsize=(7.2, 5.0), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=(0.09, 1), width_ratios=(1.8, 1))
    legend_axis = fig.add_subplot(grid[0, :])
    legend_axis.set_axis_off()
    main = fig.add_subplot(grid[1, 0])

    correction_grid = grid[1, 1].subgridspec(3, 1, height_ratios=(0.15, 0.7, 0.15))
    correction = fig.add_subplot(correction_grid[1, 0])
    correction.xaxis.set_major_locator(MaxNLocator(nbins=4))
    correction.tick_params(labelsize=8)
    return fig, main, correction, legend_axis


def add_metric_legend(main, legend_axis):
    handles, labels = main.get_legend_handles_labels()
    legend_axis.legend(handles, labels, loc="center", ncols=len(labels),
                       frameon=False, fontsize=9)
