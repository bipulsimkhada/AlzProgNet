import numpy as np
from experiments.configs.alzprognet import MODALITIES
import matplotlib.pyplot as plt

def compute_time_class_weights(y_train):
    labels = np.argmax(y_train, axis=-1)

    num_times = labels.shape[1]
    num_classes = y_train.shape[-1]

    weights = np.zeros(
        (num_times, num_classes),
        dtype=np.float32
    )

    for t in range(num_times):
        counts = np.bincount(
            labels[:, t],
            minlength=num_classes
        )

        total = counts.sum()

        weights[t] = np.divide(
            total,
            num_classes * counts,
            out=np.zeros(num_classes, dtype=np.float32),
            where=counts != 0
        )

    return weights

def split_modalities(X, combo):
    return [
        X[:, MODALITIES[m][1]]
        for m in combo
        if m in MODALITIES
    ]

def set_pub_style(kwargs=None):
    if kwargs is None:
        kwargs = {}

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.labelweight": "bold",
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        **kwargs,
    })