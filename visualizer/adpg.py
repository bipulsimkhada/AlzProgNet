import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from utils import set_pub_style

set_pub_style(
    {
        "axes.grid": False
    }
)

def adpg_visualizer(
    y_true,
    y_pred_mean,
    y_pred_sd,
    rid,
    viscode,
    ax=None,
    show_row_labels: bool = True,
):
    """
    Visualize AD progression predictions for one sample.

    Parameters
    ----------
    y_true : array-like, shape (4, 3)
        Ground-truth values for T0, T6, T12, T24 x CN, MCI, D.
    y_pred_mean : array-like, shape (4, 3)
        Predicted mean probabilities/values.
    y_pred_sd : array-like, shape (4, 3)
        Predicted standard deviations.
    rid : int or float
        Subject RID.
    viscode : int, float, or str
        VISCODE associated with the sample.
    ax : matplotlib.axes.Axes, optional
        Existing axes to draw into. Creates a new figure if None.
    show_row_labels : bool, default=True
        Whether to display "Predicted" / "Actual" row labels on the bottom table.

    Returns
    -------
    fig, ax
    """
    y_true = np.asarray(y_true)
    y_pred_mean = np.asarray(y_pred_mean)
    y_pred_sd = np.asarray(y_pred_sd)

    expected_shape = (4, 3)
    for name, arr in [
        ("y_true", y_true),
        ("y_pred_mean", y_pred_mean),
        ("y_pred_sd", y_pred_sd),
    ]:
        if arr.shape != expected_shape:
            raise ValueError(f"{name} must have shape {expected_shape}, got {arr.shape}")

    mean_plot = y_pred_mean.T
    sd_plot = y_pred_sd.T

    cn_cmap = LinearSegmentedColormap.from_list("CN_green", ["#F1F8F2", "#A5D6A7", "#2E7D32"])
    mci_cmap = LinearSegmentedColormap.from_list("MCI_blue", ["#EFF6FF", "#90CAF9", "#1565C0"])
    d_cmap = LinearSegmentedColormap.from_list("D_red", ["#FFF1F1", "#EF9A9A", "#C62828"])
    cmaps = [cn_cmap, mci_cmap, d_cmap]

    created_fig = ax is None
    if created_fig:
        fig, ax = plt.subplots(1, 1, figsize=(7, 5))
    else:
        fig = ax.get_figure()

    for class_idx in range(3):
        row_data = mean_plot[class_idx][np.newaxis, :]
        ax.imshow(
            row_data,
            aspect="auto",
            cmap=cmaps[class_idx],
            vmin=0,
            vmax=1,
            extent=[-0.5, 3.5, class_idx + 0.5, class_idx - 0.5],
            interpolation="nearest",
        )

    try:
        rid_text = str(int(rid))
    except (ValueError, TypeError):
        rid_text = str(rid)

    try:
        viscode_text = f"m{int(viscode)}"
    except (ValueError, TypeError):
        viscode_text = str(viscode)

    ax.set_title(f"RID: {rid_text}, VISCODE: {viscode_text}", fontsize=12, pad=8)

    x_ticks = [0, 1, 2, 3]
    x_labels = ["T0", "T6", "T12", "T24"]
    ax.set_xticks(x_ticks)
    ax.set_xticklabels(x_labels)

    y_ticks = [0, 1, 2]
    y_labels = ["CN", "MCI", "D"]
    ax.set_yticks(y_ticks)
    ax.set_yticklabels(y_labels)
    ax.tick_params(axis="both", which="both", length=0)

    for class_idx in range(3):
        for time_idx in range(4):
            value = mean_plot[class_idx, time_idx]
            if np.isfinite(value):
                ax.text(
                    time_idx,
                    class_idx,
                    f"{value:.2f}",
                    color="black",
                    fontsize=13,
                    fontweight="semibold",
                    ha="center",
                    va="center",
                )

    for x in range(1, len(x_ticks)):
        ax.axvline(x=x - 0.5, color="white", linewidth=1.2, zorder=5)

    for y in [0.5, 1.5]:
        ax.axhline(y=y, color="white", linewidth=1.2, zorder=5)

    ax.axhline(y=-0.5, color="black", linewidth=0.8, zorder=6)
    ax.axhline(y=2.5, color="black", linewidth=0.8, zorder=6)

    pred_classes = np.argmax(y_pred_mean, axis=1)
    true_classes = np.argmax(y_true, axis=1)
    pred_labels = [y_labels[c] for c in pred_classes]
    true_labels = [y_labels[c] for c in true_classes]

    table_kwargs = dict(
        cellText=[pred_labels, true_labels],
        cellLoc="center",
        bbox=[0.0, -0.34, 1.0, 0.20],
    )
    if show_row_labels:
        table_kwargs["rowLabels"] = ["Predicted", "Actual"]
        table_kwargs["rowLoc"] = "center"

    table = ax.table(**table_kwargs)
    table.auto_set_font_size(False)
    table.set_fontsize(10)

    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("black")
        cell.set_linewidth(0.6)
        cell.set_text_props(weight="bold")
        if col == -1:
            cell.set_facecolor("#E8E8E8")
        elif row == 0:
            cell.set_facecolor("#FFFFFF")
        elif row == 1:
            cell.set_facecolor("#F2F2F2")

    ax.axhspan(-1, -0.5, facecolor="#FFD54F", zorder=0)
    ax.text(
        -0.63,
        -0.75,
        "±",
        color="black",
        fontsize=11,
        fontweight="bold",
        ha="center",
        va="center",
    )

    max_sd = np.max(sd_plot, axis=0)
    for time_idx in range(4):
        if np.isfinite(max_sd[time_idx]):
            ax.text(
                time_idx,
                -0.75,
                f"{max_sd[time_idx]:.2f}",
                color="black",
                fontsize=13,
                fontweight="semibold",
                ha="center",
                va="center",
            )

    ax.set_ylim(2.5, -1)

    for spine in ax.spines.values():
        spine.set_edgecolor("silver")
        spine.set_linewidth(1)

    if created_fig:
        fig.tight_layout()

    return fig, ax