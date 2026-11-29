"""Shared plotting helpers for exploratory ECG data analysis."""

from itertools import combinations
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.axes import Axes
from matplotlib.figure import Figure


def plot_eda_heatmap(
    values: pd.DataFrame,
    *,
    ax: Axes,
    annotations: Any = None,
    mask: Any = None,
    cmap: str = "Blues",
    vmin: float | None = 0,
    vmax: float | None = 100,
    center: float | None = None,
    square: bool = False,
    colorbar_label: str = "",
    annotation_size: float | None = None,
) -> Axes:
    """Draw a labeled EDA heatmap from a (rows, columns) pandas DataFrame."""
    colorbar = {"label": colorbar_label} if colorbar_label else None
    annotation_options = {"size": annotation_size} if annotation_size is not None else None
    plot_values = values.apply(pd.to_numeric, errors="raise").astype(float)
    sns.heatmap(
        plot_values,
        annot=annotations if annotations is not None else True,
        mask=mask,
        fmt="" if annotations is not None else ".2g",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        center=center,
        square=square,
        cbar_kws=colorbar,
        annot_kws=annotation_options,
        ax=ax,
    )
    return ax


def binary_cooccurrence_table(labels: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return pair counts and row-conditional percentages for an (N records, K binary labels) table."""
    counts = labels.astype("int64").T.dot(labels.astype("int64"))
    row_sizes = labels.sum().astype(float)
    percentages = counts.div(row_sizes.where(row_sizes.gt(0)), axis="index").mul(100).fillna(0)
    return counts, percentages


def plot_grouped_superclass_heatmap(
    records: pd.DataFrame,
    group_values: pd.Series,
    categories: list[str],
    superclasses: tuple[str, ...] | list[str],
    *,
    group_label: str,
    figsize: tuple[float, float],
) -> Figure:
    """Plot superclass prevalence by categorical group for a (records, fields) table."""
    group_column = "_eda_group"
    grouped_records = records.assign(
        **{group_column: pd.Categorical(group_values, categories=categories, ordered=True)}
    )
    grouped = grouped_records.groupby(group_column, observed=True)
    group_sizes = grouped.size().reindex(categories, fill_value=0)
    counts = grouped[list(superclasses)].sum().reindex(categories, fill_value=0).astype(int)
    percentages = counts.div(group_sizes.where(group_sizes.gt(0)), axis=0).fillna(0) * 100
    annotations = percentages.apply(lambda column: column.map(lambda value: f"{value:.1f}%"))
    figure, axis = plt.subplots(figsize=figsize)
    plot_eda_heatmap(
        percentages, ax=axis, annotations=annotations,
        colorbar_label="ECGs in group with superclass (%)",
    )
    axis.set_title(f"Superclass labels by {group_label.lower()}")
    axis.set_xlabel("Superclass")
    axis.set_ylabel(group_label)
    axis.tick_params(axis="x", rotation=0)
    figure.tight_layout()
    return figure


def plot_feature_superclass_heatmap(
    records: pd.DataFrame,
    feature: str,
    superclasses: tuple[str, ...] | list[str],
    *,
    feature_label: str,
    missing_label: str = "Missing",
    figsize: tuple[float, float] = (10, 6),
) -> Figure:
    """Plot superclass percentages and ECG counts by a categorical feature in a (N, columns) table."""
    groups = records[feature].astype("string").fillna(missing_label)
    sizes = groups.value_counts().sort_values(ascending=False)
    counts = (
        records.groupby(groups, sort=False)[list(superclasses)]
        .sum()
        .reindex(sizes.index)
        .astype(int)
    )
    percentages = counts.div(sizes, axis="index").mul(100).fillna(0).astype(float)
    annotations = pd.DataFrame(index=percentages.index, columns=percentages.columns, dtype=object)
    for group in percentages.index:
        for superclass in percentages.columns:
            annotations.loc[group, superclass] = (
                f"{percentages.loc[group, superclass]:.1f}%\n(n={counts.loc[group, superclass]:,})"
            )
    figure_size = (
        max(figsize[0], len(percentages) * 1.4),
        max(figsize[1], len(superclasses) * 1.4),
    )
    figure, axis = plt.subplots(figsize=figure_size)
    plot_eda_heatmap(
        percentages.T, ax=axis, annotations=annotations.T,
        colorbar_label=f"ECGs in {feature_label.lower()} group with superclass (%)",
        square=True,
        annotation_size=8 if len(percentages) > 7 else 9.5,
    )
    axis.set_title(f"Conditional superclass distribution by {feature_label.lower()} (%)")
    axis.set_xlabel(feature_label)
    axis.set_ylabel("Superclass")
    axis.tick_params(axis="x", rotation=30 if len(percentages) > 4 else 0)
    figure.tight_layout()
    return figure


def plot_missingness_percentages(
    missing_percentages: pd.Series,
    *,
    title: str,
    figsize: tuple[float, float] = (8, 4),
) -> Figure:
    """Plot missing-value percentages for named fields in a (fields,) pandas Series."""
    values = pd.to_numeric(missing_percentages, errors="raise").sort_values()
    figure, axis = plt.subplots(figsize=figsize)
    bars = axis.barh(values.index.astype(str), values.to_numpy(dtype=float), color="steelblue")
    axis.bar_label(bars, fmt="%.1f%%", padding=3)
    axis.set_xlim(0, 100)
    axis.set_xlabel("Missing values (%)")
    axis.set_ylabel("Field")
    axis.set_title(title)
    axis.grid(axis="x", linestyle="--", alpha=0.3)
    figure.tight_layout()
    return figure


def plot_count_bars(
    counts: pd.Series,
    *,
    title: str,
    x_label: str,
    y_label: str,
    figsize: tuple[float, float] = (8, 4),
) -> Figure:
    """Plot counts for named categories from a (categories,) pandas Series."""
    values = pd.to_numeric(counts, errors="raise")
    figure, axis = plt.subplots(figsize=figsize)
    bars = axis.bar(values.index.astype(str), values.to_numpy(dtype=float), color="steelblue")
    axis.bar_label(bars, fmt="%.0f", padding=3)
    axis.set_title(title)
    axis.set_xlabel(x_label)
    axis.set_ylabel(y_label)
    axis.grid(axis="y", linestyle="--", alpha=0.3)
    figure.tight_layout()
    return figure


def plot_superclass_combinations(
    master: pd.DataFrame, superclasses: tuple[str, ...] | list[str]
) -> Figure:
    """Plot counts and membership for the non-empty superclass combinations in a master table."""
    labels = master[list(superclasses)].astype(int)
    labels = labels.loc[labels.sum(axis=1).gt(0)]
    combinations_table = labels.value_counts().reset_index(name="ECG records")
    combinations_table = combinations_table.sort_values("ECG records", ascending=False, ignore_index=True)
    x_values = np.arange(len(combinations_table))
    figure, (count_axis, membership_axis) = plt.subplots(
        2, 1, sharex=True, figsize=(14, 7), gridspec_kw={"height_ratios": [3, 1.3]}
    )
    bars = count_axis.bar(x_values, combinations_table["ECG records"], color="steelblue")
    count_axis.bar_label(bars, fontsize=8, rotation=90, padding=3)
    count_axis.set_ylim(0, combinations_table["ECG records"].max() * 1.15)
    count_axis.set_ylabel("ECG records")
    count_axis.set_title("Superclass combinations per ECG")
    count_axis.spines[["top", "right"]].set_visible(False)
    for position, row in combinations_table.iterrows():
        active = [index for index, name in enumerate(superclasses) if row[name] == 1]
        membership_axis.scatter(
            [position] * len(superclasses), range(len(superclasses)), s=60, color="lightgray"
        )
        membership_axis.scatter([position] * len(active), active, s=60, color="black", zorder=3)
        membership_axis.plot([position] * len(active), active, color="black", zorder=2)
    totals = labels.sum()
    membership_axis.set_yticks(
        range(len(superclasses)), [f"{name} (n={totals[name]})" for name in superclasses]
    )
    membership_axis.set_xticks([])
    membership_axis.invert_yaxis()
    membership_axis.spines[:].set_visible(False)
    figure.tight_layout()
    return figure


def higher_order_cooccurrence_lift(
    master: pd.DataFrame,
    superclasses: tuple[str, ...] | list[str],
    *,
    rng: np.random.Generator,
    sample_count: int,
    prior_count: float = 0.5,
) -> pd.DataFrame:
    """Estimate posterior lift for each superclass combination of order three or higher."""
    labels = master[list(superclasses)].to_numpy(dtype=int)
    n_classes = len(superclasses)
    patterns = (np.arange(2**n_classes)[:, None] >> np.arange(n_classes)) & 1
    counts = np.bincount(labels @ (1 << np.arange(n_classes)), minlength=2**n_classes)
    posterior = rng.dirichlet(counts + prior_count, size=sample_count)
    marginals = posterior @ patterns
    rows = []
    for order in range(3, n_classes + 1):
        for combination in combinations(range(n_classes), order):
            indexes = list(combination)
            has_all = patterns[:, indexes].all(axis=1)
            lift = posterior[:, has_all].sum(axis=1) / marginals[:, indexes].prod(axis=1)
            lower, median, upper = np.quantile(lift, [0.025, 0.5, 0.975])
            rows.append(
                {
                    "combo": " + ".join(superclasses[index] for index in indexes),
                    "n": int(counts[has_all].sum()),
                    "lift": median,
                    "lo": lower,
                    "hi": upper,
                    "P(lift>1)": (lift > 1).mean(),
                }
            )
    return pd.DataFrame(rows).sort_values("lift", ignore_index=True)


def plot_cooccurrence_lift(results: pd.DataFrame) -> Figure:
    """Plot posterior lift estimates and 95% credible intervals from a results table."""
    plotted = results.loc[results["n"].gt(0)]
    y_values = np.arange(len(plotted))
    figure, axis = plt.subplots(figsize=(9, 6))
    axis.errorbar(
        plotted["lift"], y_values,
        xerr=[plotted["lift"] - plotted["lo"], plotted["hi"] - plotted["lift"]],
        fmt="o", capsize=3,
    )
    axis.axvline(1, color="red", linestyle="--")
    axis.set_xscale("log")
    tick_labels = [f"{name} (n={count})" for name, count in zip(plotted["combo"], plotted["n"], strict=True)]
    axis.set_yticks(y_values, tick_labels)
    axis.set_xlabel("Lift (95% CrI), log scale")
    axis.set_title("Higher-order co-occurrence vs independence")
    figure.tight_layout()
    return figure


def plot_subclass_counts(
    master: pd.DataFrame,
    summaries: dict[str, pd.DataFrame],
    subclasses_by_super: dict[str, list[str]],
    superclasses: tuple[str, ...] | list[str],
) -> list[Figure]:
    """Plot subclass ECG counts and within-superclass percentages for each superclass."""
    figures = []
    for superclass in superclasses:
        subclasses = subclasses_by_super.get(superclass, [])
        if not subclasses:
            continue
        superclass_count = int(master[superclass].sum())
        summary = summaries[superclass].sort_values("ECG records", ascending=False)
        figure, axis = plt.subplots(figsize=(max(7.5, len(subclasses) * 1.2), 4.5))
        bars = axis.bar(
            summary["Subclass"], summary["ECG records"], color="steelblue", edgecolor="black", linewidth=0.6
        )
        for bar in bars:
            count = bar.get_height()
            percent = count / superclass_count * 100 if superclass_count else 0
            axis.annotate(
                f"{int(count):,}\n({percent:.1f}%)",
                xy=(bar.get_x() + bar.get_width() / 2, count), xytext=(0, 3),
                textcoords="offset points", ha="center", va="bottom", fontsize=8.5,
            )
        axis.set_title(
            f"ECG records by {superclass} diagnostic subclass (Total {superclass}: {superclass_count:,})",
            fontsize=12, pad=12,
        )
        axis.set_xlabel("Diagnostic subclass", fontsize=10)
        axis.set_ylabel("ECG records", fontsize=10)
        axis.grid(axis="y", linestyle="--", alpha=0.3)
        axis.set_ylim(0, summary["ECG records"].max() * 1.18)
        axis.tick_params(axis="x", rotation=0 if len(subclasses) <= 5 else 30)
        figure.tight_layout()
        figures.append(figure)
    return figures


def plot_subclass_cooccurrence(
    master: pd.DataFrame,
    subclass_matrix: pd.DataFrame,
    subclasses_by_super: dict[str, list[str]],
    superclasses: tuple[str, ...] | list[str],
) -> list[Figure]:
    """Plot within-superclass conditional subclass co-occurrence matrices."""
    figures = []
    for superclass in superclasses:
        subclasses = subclasses_by_super.get(superclass, [])
        if len(subclasses) < 2:
            continue
        mask = master[superclass].eq(1)
        subclass_labels = subclass_matrix.loc[mask, subclasses].astype("int64")
        counts, percentages = binary_cooccurrence_table(subclass_labels)
        annotations = np.empty((len(subclasses), len(subclasses)), dtype=object)
        for row_index, row_name in enumerate(subclasses):
            for column_index, column_name in enumerate(subclasses):
                annotations[row_index, column_index] = (
                    f"{percentages.loc[row_name, column_name]:.1f}%\n({counts.loc[row_name, column_name]:,})"
                )
        dimension = max(6.5, len(subclasses) * 1.15)
        figure, axis = plt.subplots(figsize=(dimension + 0.5, dimension))
        plot_eda_heatmap(
            percentages, ax=axis, annotations=annotations, square=True,
            colorbar_label="ECGs with column subclass among row subclass (%)",
            annotation_size=8 if len(subclasses) > 6 else 9.5,
        )
        axis.set_title(f"Conditional subclass co-occurrence in {superclass} (%)", fontsize=12, pad=12)
        axis.set_xlabel("Co-occurring subclass", fontsize=10)
        axis.set_ylabel("Reference subclass", fontsize=10)
        axis.tick_params(axis="x", rotation=30 if len(subclasses) > 4 else 0)
        figure.tight_layout()
        figures.append(figure)
    return figures
