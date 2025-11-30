# src/visualization.py
# -*- coding: utf-8 -*-
"""
Các hàm vẽ dùng chung cho EDA (Notebook 01, 02) và Modeling (Notebook 03).

Bao gồm:
- plot_histogram
- plot_boxplot
- plot_bar_categories
- plot_boxplot_by_category
- plot_scatter
- plot_correlation_heatmap
- plot_loss_curve
- plot_true_vs_pred
- plot_residuals_hist
"""

from typing import Sequence, List, Optional

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set(style="whitegrid")
plt.rcParams["figure.dpi"] = 120



# 1. HISTOGRAM & BOX PLOT



def plot_histogram(
    values: np.ndarray,
    title: str = "",
    xlabel: str = "",
    ylabel: str = "Count",
    bins: int = 50,
    xlim: Optional[tuple[float, float]] = None,
):
    """
    Vẽ histogram cho 1 biến số (có thể chứa NaN).
    """
    arr = np.asarray(values, dtype=float)
    arr = arr[~np.isnan(arr)]

    plt.figure(figsize=(7, 4))
    plt.hist(arr, bins=bins, edgecolor="black")
    if xlim is not None:
        plt.xlim(*xlim)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.show()


def plot_boxplot(
    values: np.ndarray,
    title: str = "",
    ylabel: str = "",
):
    """
    Vẽ boxplot đơn cho 1 biến số.
    """
    arr = np.asarray(values, dtype=float)
    arr = arr[~np.isnan(arr)]

    plt.figure(figsize=(4, 5))
    plt.boxplot(arr, vert=True)
    plt.title(title)
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.show()




# 2. CATEGORICAL PLOTS


def plot_bar_categories(
    categories: Sequence[str],
    counts: Sequence[int] | Sequence[float],
    title: str = "",
    xlabel: str = "",
    ylabel: str = "Count",
    rotate_xticks: bool = True,
    bar_width: float = 0.6,
):
    """
    Vẽ bar chart: category vs count.
    """
    cats = [str(c) for c in categories]
    cnts = np.asarray(counts, dtype=float)

    x = np.arange(len(cats))

    plt.figure(figsize=(7, 4))
    plt.bar(x, cnts, width=bar_width)
    plt.xticks(
        x,
        cats,
        rotation=45 if rotate_xticks else 0,
        ha="right" if rotate_xticks else "center",
    )
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.show()


def plot_boxplot_by_category(
    values: np.ndarray,
    categories: Sequence[str],
    title: str = "",
    xlabel: str = "",
    ylabel: str = "",
    figsize: tuple[float, float] = (7, 4),
):
    """
    Vẽ boxplot của 1 biến số theo category.
    values: mảng số (1D), có thể chứa np.nan.
    categories: list/array các nhãn (string) cùng độ dài.
    """
    values = np.asarray(values, dtype=float)
    categories = np.asarray(categories)

    # Bỏ các phần tử có NaN
    mask = ~np.isnan(values)
    values = values[mask]
    categories = categories[mask]

    unique_cats = np.unique(categories)
    data_groups: List[np.ndarray] = [values[categories == c] for c in unique_cats]

    plt.figure(figsize=figsize)
    plt.boxplot(data_groups, labels=unique_cats, vert=True)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.show()


# 3. SCATTER & CORRELATION


def plot_scatter(
    x: np.ndarray,
    y: np.ndarray,
    title: str = "",
    xlabel: str = "",
    ylabel: str = "",
    alpha: float = 0.3,
):
    """
    Vẽ scatter plot cho 2 biến số.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    mask = ~np.isnan(x) & ~np.isnan(y)
    x = x[mask]
    y = y[mask]

    plt.figure(figsize=(6, 4))
    plt.scatter(x, y, alpha=alpha)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.show()


def plot_correlation_heatmap(
    corr: np.ndarray,
    labels: Sequence[str],
    title: str = "",
):
    """
    Vẽ heatmap cho ma trận tương quan.
    """
    corr = np.asarray(corr, dtype=float)
    labels = list(labels)

    plt.figure(figsize=(6, 5))
    sns.heatmap(
        corr,
        xticklabels=labels,
        yticklabels=labels,
        annot=False,
        cmap="coolwarm",
        center=0.0,
    )
    plt.title(title)
    plt.tight_layout()
    plt.show()




# 4. PLOTS DÙNG CHO MODELING (NOTEBOOK 03)




def plot_loss_curve(
    loss_history: Sequence[float],
    title: str = "Training loss",
    xlabel: str = "Epoch",
    ylabel: str = "MSE",
):
    """
    Vẽ đường cong loss theo epoch cho Gradient Descent.
    """
    losses = np.asarray(loss_history, dtype=float)

    plt.figure(figsize=(6, 4))
    plt.plot(np.arange(len(losses)), losses)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.show()


def plot_true_vs_pred(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    title: str = "True vs Predicted",
    xlabel: str = "True values",
    ylabel: str = "Predicted values",
    alpha: float = 0.3,
):
    """
    Vẽ scatter giữa y_true và y_pred, kèm đường chéo y=x.
    """
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()

    plt.figure(figsize=(6, 6))
    plt.scatter(y_true, y_pred, alpha=alpha)
    # vẽ đường y = x
    min_val = min(np.min(y_true), np.min(y_pred))
    max_val = max(np.max(y_true), np.max(y_pred))
    plt.plot([min_val, max_val], [min_val, max_val], linestyle="--")
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.show()


def plot_residuals_hist(
    residuals: np.ndarray,
    title: str = "Residuals distribution",
    xlabel: str = "Residual (y_true - y_pred)",
    ylabel: str = "Count",
    bins: int = 50,
):
    """
    Vẽ histogram cho residuals (y_true - y_pred).
    """
    res = np.asarray(residuals, dtype=float)

    plt.figure(figsize=(7, 4))
    plt.hist(res, bins=bins, edgecolor="black")
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.show()
