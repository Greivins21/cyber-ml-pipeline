"""Shared modeling helpers: split, prepare, train and compare models."""

import inspect

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import seaborn as sns
from sklearn import metrics
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src import eda


def split(df, label="label", seed=42):
    """Split into train (70%), validation (15%) and test (15%)."""
    train, rest = train_test_split(
        df, test_size=0.30, stratify=df[label], random_state=seed
    )
    validation, test = train_test_split(
        rest, test_size=0.50, stratify=rest[label], random_state=seed
    )
    return train, validation, test


def correlated_columns(train, label="label", limit=0.95):
    """Columns that are almost a copy of an earlier column."""
    corr = train.drop(label).to_pandas().corr().abs()
    correlated = []
    for i, column in enumerate(corr.columns):
        if (corr[column].iloc[:i] > limit).any():
            correlated.append(column)
    return correlated


def features_and_label(df, label="label"):
    """Features as a pandas table and the label as an array."""
    return df.drop(label).to_pandas(), df[label].to_numpy()


def make_models(seed=42):
    """Six models, each with scaling in front."""
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=seed),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=seed),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=seed),
        "XGBoost": XGBClassifier(n_estimators=300, random_state=seed),
        "SVM": CalibratedClassifierCV(SVC(random_state=seed), ensemble=False),
        "Neural Network": MLPClassifier(
            hidden_layer_sizes=(64, 32), max_iter=500, random_state=seed
        ),
    }
    for name, model in models.items():
        models[name] = make_pipeline(StandardScaler(), model)
    return models


def train_models(models, X_train, y_train):
    """Train every model on the train part."""
    for model in models.values():
        model.fit(X_train, y_train)
    return models


def tune_xgboost(X_train, y_train, seed=42, n_iter=12, n_jobs=1):
    """Tune XGBoost with stratified cross-validation on recall."""
    model = make_pipeline(
        StandardScaler(),
        XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=seed,
            n_jobs=n_jobs,
        ),
    )
    param_grid = {
        "xgbclassifier__n_estimators": [200, 300, 400],
        "xgbclassifier__learning_rate": [0.03, 0.05, 0.1],
        "xgbclassifier__max_depth": [3, 4, 5, 6],
        "xgbclassifier__min_child_weight": [1, 3, 5],
        "xgbclassifier__subsample": [0.8, 1.0],
        "xgbclassifier__colsample_bytree": [0.8, 1.0],
    }
    search = RandomizedSearchCV(
        model,
        param_distributions=param_grid,
        n_iter=n_iter,
        scoring="recall",
        cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=seed),
        n_jobs=1,
        random_state=seed,
        refit=True,
        return_train_score=True,
    )
    search.fit(X_train, y_train)
    return search


def tune_random_forest(X_train, y_train, seed=42, n_iter=10, n_jobs=1):
    """Tune Random Forest with stratified cross-validation on recall."""
    model = make_pipeline(
        StandardScaler(),
        RandomForestClassifier(random_state=seed, n_jobs=n_jobs),
    )
    param_grid = {
        "randomforestclassifier__n_estimators": [200, 300, 400],
        "randomforestclassifier__max_depth": [None, 8, 12, 16],
        "randomforestclassifier__min_samples_split": [2, 5, 10],
        "randomforestclassifier__min_samples_leaf": [1, 2, 4],
        "randomforestclassifier__max_features": ["sqrt", 0.8],
    }
    search = RandomizedSearchCV(
        model,
        param_distributions=param_grid,
        n_iter=n_iter,
        scoring="recall",
        cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=seed),
        n_jobs=1,
        random_state=seed,
        refit=True,
        return_train_score=True,
    )
    search.fit(X_train, y_train)
    return search


def _classification_metrics(y, predicted, probability):
    """Core binary classification metrics for one prediction set."""
    return {
        "accuracy": metrics.accuracy_score(y, predicted),
        "precision": metrics.precision_score(y, predicted, zero_division=0),
        "recall": metrics.recall_score(y, predicted, zero_division=0),
        "f1": metrics.f1_score(y, predicted, zero_division=0),
        "auc": metrics.roc_auc_score(y, probability),
    }


def score_models(models, X, y):
    """Metrics of every model on one part of the data."""
    rows = []
    for name, model in models.items():
        predicted = model.predict(X)
        probability = model.predict_proba(X)[:, 1]
        rows.append({"model": name, **_classification_metrics(y, predicted, probability)})
    return pl.DataFrame(rows)


def score_with_threshold(model, X, y, threshold=0.5):
    """Score one tuned model using a chosen malicious-page alert threshold."""
    probability = model.predict_proba(X)[:, 1]
    predicted = (probability >= threshold).astype(int)
    return _classification_metrics(y, predicted, probability)


def experiment_thresholds(model, X, y, thresholds=None):
    """Evaluate a fitted model across multiple classification thresholds."""
    if thresholds is None:
        thresholds = np.round(np.linspace(0.1, 0.9, 17), 2)

    probability = model.predict_proba(X)[:, 1]
    rows = []
    for threshold in thresholds:
        predicted = (probability >= threshold).astype(int)
        rows.append(
            {
                "threshold": float(threshold),
                "predicted_positive_pct": float(predicted.mean() * 100),
                **_classification_metrics(y, predicted, probability),
            }
        )
    return pl.DataFrame(rows)


def evaluate_test_models(models, X_test, y_test, thresholds=None):
    """Evaluate fitted models on the held-out test set with optional per-model thresholds."""
    thresholds = thresholds or {}
    rows = []
    for name, model in models.items():
        threshold = float(thresholds.get(name, 0.5))
        rows.append(
            {
                "model": name,
                "threshold": threshold,
                **score_with_threshold(model, X_test, y_test, threshold=threshold),
            }
        )
    return pl.DataFrame(rows).sort("f1", descending=True)


def malware_classification_profile(model, X_test, y_test, threshold=0.5, features=None):
    """Break down test flows by outcome (TP, FN, TN, FP) and summarize key feature medians."""
    predictions = test_predictions(model, X_test, y_test, threshold=threshold).with_columns(
        pl.when((pl.col("actual") == 1) & (pl.col("predicted") == 1))
        .then(pl.lit("True positive"))
        .when((pl.col("actual") == 1) & (pl.col("predicted") == 0))
        .then(pl.lit("False negative"))
        .when((pl.col("actual") == 0) & (pl.col("predicted") == 0))
        .then(pl.lit("True negative"))
        .otherwise(pl.lit("False positive"))
        .alias("outcome")
    )

    selected = [f for f in (features or []) if f in predictions.columns]
    aggs = [
        pl.len().alias("count"),
        (pl.len() / predictions.height * 100).round(2).alias("pct_of_test"),
        pl.col("malicious_probability").mean().round(4).alias("mean_malicious_probability"),
    ] + [pl.col(col).median().round(2).alias(f"median_{col}") for col in selected]

    summary = predictions.group_by("outcome").agg(aggs).sort("count", descending=True)
    return predictions, summary


def test_predictions(model, X, y, threshold=0.5):
    """Create labeled test predictions and error-type columns."""
    probability = model.predict_proba(X)[:, 1]
    predicted = (probability >= threshold).astype(int)

    analysis = X.copy()
    analysis["actual"] = y
    analysis["predicted"] = predicted
    analysis["malicious_probability"] = probability
    analysis["error_type"] = np.select(
        [
            (np.asarray(y) == 0) & (predicted == 1),
            (np.asarray(y) == 1) & (predicted == 0),
        ],
        ["False positive", "False negative"],
        default="Correct",
    )
    return pl.from_pandas(analysis)


def test_error_summary(predictions):
    """Summarize test outcomes and confidence for each error type."""
    return (
        predictions.group_by("error_type")
        .agg(
            pl.len().alias("count"),
            pl.col("malicious_probability").mean().alias("mean_malicious_probability"),
        )
        .sort("count", descending=True)
    )


def plot_test_confusion(model, X, y, threshold=0.5):
    """Plot the test confusion matrix using the tuned alert threshold."""
    probability = model.predict_proba(X)[:, 1]
    predicted = (probability >= threshold).astype(int)
    fig, ax = plt.subplots(figsize=(6, 5))
    metrics.ConfusionMatrixDisplay.from_predictions(
        y,
        predicted,
        display_labels=["Benign", "Malicious"],
        cmap="Blues",
        colorbar=False,
        ax=ax,
    )
    ax.set_title("Test Confusion Matrix")
    ax.grid(False)
    fig.tight_layout()
    return ax


def select_alert_threshold(model, X, y, min_recall=0.90):
    """Select the highest-precision threshold that achieves minimum recall."""
    precision, recall, thresholds = metrics.precision_recall_curve(y, model.predict_proba(X)[:, 1])
    recall = recall[:-1]
    precision = precision[:-1]
    eligible = np.flatnonzero(recall >= min_recall)
    if not len(eligible):
        threshold = float(thresholds[np.argmax(recall)])
        return threshold, float(precision[np.argmax(recall)])
    best = eligible[np.argmax(precision[eligible])]
    return float(thresholds[best]), float(precision[best])


def tuning_results(search):
    """Cross-validation results ordered by mean recall."""
    columns = [
        "mean_test_score",
        "std_test_score",
        "mean_train_score",
        "rank_test_score",
    ]
    return pl.DataFrame(search.cv_results_).select(
        [column for column in columns if column in search.cv_results_]
        + [column for column in search.cv_results_ if column.startswith("param_")]
    ).sort("rank_test_score")


def rank_features(X_train, y_train, seed=42):
    """Features ordered by their importance in a Random Forest."""
    forest = RandomForestClassifier(n_estimators=300, random_state=seed)
    forest.fit(X_train, y_train)
    ranking = pl.DataFrame(
        {"feature": X_train.columns, "importance": forest.feature_importances_}
    )
    return ranking.sort("importance", descending=True)


def plot_scaling(train, features):
    """A few features before and after scaling."""
    before = train.select(features).to_pandas()
    after = StandardScaler().set_output(transform="pandas").fit_transform(before)
    titles = ["Before scaling", "After scaling"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
    for ax, data, title in zip(axes, [before, after], titles):
        sns.boxplot(data, showfliers=False, color="teal", ax=ax)
        ax.set(title=title, ylabel="Value")
    plt.tight_layout()
    plt.show()


def plot_importance(ranking, n=15):
    """Bar chart of the n most important features."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.barplot(
        ranking.head(n).to_pandas(), x="importance", y="feature",
        color="teal", ax=ax,
    )
    ax.set(title="Most important features", xlabel="Importance", ylabel="")
    plt.show()


def plot_scores(scores, title="Model scores on the validation set"):
    """Bar chart of every metric for every model."""
    data = scores.unpivot(index="model", variable_name="metric", value_name="score")
    fig, ax = plt.subplots(figsize=(9, 3.8))
    sns.barplot(
        data.to_pandas(), x="metric", y="score", hue="model",
        palette="tab10", ax=ax,
    )
    ax.set(title=title, xlabel="", ylabel="Score", ylim=(0.5, 1))
    ax.legend(title="", loc="upper left", bbox_to_anchor=(1, 1))
    plt.show()


def plot_alert_threshold(model, X, y, threshold, title="Validation precision-recall tradeoff"):
    """Precision-recall curve with the selected alert threshold."""
    precision, recall, thresholds = metrics.precision_recall_curve(
        y, model.predict_proba(X)[:, 1]
    )
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(recall, precision, color="tab:blue", linewidth=2)
    matching = np.searchsorted(thresholds, threshold)
    matching = min(matching, len(recall) - 1)
    ax.scatter(recall[matching], precision[matching], s=70, color="tab:red", zorder=3)
    ax.axvline(recall[matching], color="tab:red", linestyle="--", linewidth=1)
    ax.set(title=title, xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1))
    ax.grid(True)
    plt.show()


def plot_threshold_tradeoff(threshold_df, title="Validation metrics by classification threshold"):
    """Plot precision, recall, F1 and accuracy across classification thresholds."""
    data = threshold_df.select(["threshold", "precision", "recall", "f1", "accuracy"]).unpivot(
        index="threshold", variable_name="metric", value_name="score"
    )
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.lineplot(data.to_pandas(), x="threshold", y="score", hue="metric", marker="o", ax=ax)
    ax.set(title=title, xlabel="Threshold", ylabel="Score", xlim=(0, 1), ylim=(0, 1.02))
    ax.grid(True)
    plt.tight_layout()
    plt.show()



def plot_confusion(models, X, y):
    """One confusion matrix per model."""
    fig, axes = plt.subplots(2, 3, figsize=(11, 7))
    for ax, (name, model) in zip(axes.ravel(), models.items()):
        metrics.ConfusionMatrixDisplay.from_estimator(
            model, X, y, display_labels=list(eda.CLASS_NAMES.values()),
            cmap="Blues", colorbar=False, ax=ax,
        )
        ax.set_title(name)
        ax.grid(False)
    plt.tight_layout()
    plt.show()
