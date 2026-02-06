import matplotlib.pyplot as plt


def plot_experiment_results(
    x_values,
    results_uncertain,
    results_certain,
    x_label,
    title_suffix,
    use_log_scale=True,
    figsize=(14, 10),
):
    """
    Plot experiment results comparing uncertain and certain data across 4 metrics.
    """
    metrics = ["mean", "median", "mode", "min"]

    fig, axes = plt.subplots(2, 2, figsize=figsize)
    axes = axes.flatten()

    for idx, metric in enumerate(metrics):
        ax = axes[idx]

        ax.plot(
            x_values,
            results_uncertain[metric],
            marker="o",
            label="Uncertain (with noise)",
            linewidth=2,
            markersize=8,
        )
        ax.plot(
            x_values,
            results_certain[metric],
            marker="s",
            label="Certain (no noise)",
            linewidth=2,
            markersize=8,
        )

        ax.set_xlabel(x_label, fontsize=11)
        ax.set_ylabel("Error", fontsize=11)
        ax.set_title(
            f"{metric.capitalize()} Error vs {title_suffix}",
            fontsize=12,
            fontweight="bold",
        )
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)

        if use_log_scale:
            ax.set_xscale("log")

    plt.tight_layout()
    plt.savefig(f"../plots/{title_suffix}.png", dpi=150, bbox_inches="tight")
    return fig, axes
