"""Shared EDA helpers for a table with a binary label (0 = benign, 1 = malicious)."""

import matplotlib.pyplot as plt
import polars as pl
import polars.selectors as cs
import seaborn as sns

CLASS_NAMES = {0: "Benign", 1: "Malicious"}
PALETTE = {"Benign": "tab:blue", "Malicious": "tab:red"}


def set_style(): 
    sns.set_theme(style="whitegrid")


def overview(df, label="label", ignore=()):
    """Size, missing values, duplicates and class counts of a table."""
    features = df.drop([c for c in ignore if c in df.columns])
    return pl.DataFrame(
        {
            "rows": df.height,
            "columns": df.width,
            "missing cells": sum(df.null_count().row(0)),
            "duplicate rows": features.height - features.unique().height,
            "constant columns": sum(df[c].n_unique() <= 1 for c in df.columns),
            "benign": (df[label] == 0).sum(),
            "malicious": (df[label] == 1).sum(),
        }
    )


def top_features(df, label="label", n=10, min_unique=1):
    """The n features most correlated with the label."""
    corr = df.select(cs.numeric()).to_pandas().corr()[label].drop(label).dropna()
    names = corr.abs().sort_values(ascending=False).index
    return [c for c in names if df[c].n_unique() > min_unique][:n]


def stats(df, label="label", n=8):
    """Descriptive statistics of the top n features."""
    features = top_features(df, label, n)
    data = df.select(features + [label]).to_pandas()
    table = data[features].describe().T[["mean", "std", "min", "50%", "max"]]
    table = table.rename(columns={"50%": "median"})
    medians = data.groupby(label)[features].median().T
    table["median benign"] = medians[0]
    table["median malicious"] = medians[1]
    return table.round(2)


def clean(df, label="label", drop=(), max_missing=0.3):
    """Clean one table. Returns the clean table and a report of what was removed."""
    report = {"rows before": df.height}

    df = df.drop([c for c in drop if c in df.columns])

    sparse = [c for c in df.columns if df[c].null_count() / df.height > max_missing]
    df = df.drop(sparse)
    report["sparse columns"] = len(sparse)

    constant = [c for c in df.columns if c != label and df[c].n_unique() <= 1]
    df = df.drop(constant)
    report["constant columns"] = len(constant)

    rows = df.height
    df = df.with_columns(
        pl.when(cs.float().is_infinite()).then(None).otherwise(cs.float()).name.keep()
    )
    df = df.drop_nulls()
    report["rows with missing"] = rows - df.height

    rows = df.height
    df = df.unique(maintain_order=True)
    report["duplicate rows"] = rows - df.height

    rows = df.height
    features = [c for c in df.columns if c != label]
    df = df.filter(pl.col(label).n_unique().over(features) == 1)
    report["conflicting labels"] = rows - df.height

    report["rows after"] = df.height
    return df, report


def plot_class_balance(dfs, label="label", title="Class balance"):
    """Benign and malicious rows in each table of a dictionary."""
    rows = []
    for name, df in dfs.items():
        for value, class_name in CLASS_NAMES.items():
            rows.append(
                {"table": name, "class": class_name, "rows": (df[label] == value).sum()}
            )
    fig, ax = plt.subplots(figsize=(7, 3.6))
    sns.barplot(
        pl.DataFrame(rows).to_pandas(), x="table", y="rows", hue="class",
        palette=PALETTE, ax=ax,
    )
    for bars in ax.containers:
        ax.bar_label(bars, fmt="{:,.0f}", fontsize=8)
    ax.set(title=title, xlabel="", ylabel="Rows")
    ax.legend(title="", loc="upper left", bbox_to_anchor=(1, 1))
    plt.show()


def plot_distributions(df, label="label", n=6):
    """Distribution by class of the top n features."""
    features = top_features(df, label, n, min_unique=10)
    fig, axes = plt.subplots(2, 3, figsize=(12, 6))
    for ax, feature in zip(axes.ravel(), features):
        data = df.select(
            pl.col(feature).clip(lower_bound=0).log1p().alias("value"),
            pl.col(label).replace_strict(CLASS_NAMES).alias("class"),
        ).to_pandas()
        sns.histplot(
            data, x="value", hue="class", hue_order=list(PALETTE), palette=PALETTE,
            bins=30, stat="percent", common_norm=False, element="step", ax=ax,
        )
        ax.set(title=feature, xlabel="log(1 + value)", ylabel="% of class")
        ax.get_legend().set_title("")
    plt.tight_layout()
    plt.show()


def plot_corr_heatmap(df, label="label", n=10, title="Correlation of the top features"):
    """Correlation matrix of the top n features and the label."""
    columns = top_features(df, label, n) + [label]
    corr = df.select(columns).to_pandas().corr()
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(corr, cmap="vlag", vmin=-1, vmax=1, square=True, ax=ax)
    ax.set_title(title)
    plt.show()
