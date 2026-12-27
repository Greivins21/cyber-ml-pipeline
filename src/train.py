"""Train the final model for one domain: python -m src.train phishing"""

import argparse
from pathlib import Path

import mlflow
from mlflow.exceptions import MlflowException
import polars as pl

from src import eda, modeling

DATA_FOLDER = Path(__file__).resolve().parent.parent / "data"

MODEL_TYPES_SAFE_TO_LOAD = [
    "xgboost.core.Booster",
    "xgboost.sklearn.XGBClassifier",
    "sklearn.tree._tree.Tree",
]


def load_phishing_pages():
    return pl.read_csv(
        DATA_FOLDER / "trap4phish/HTML_All_Features.csv", infer_schema_length=None
    )


def load_malware_flows():
    flow_files = sorted((DATA_FOLDER / "aagm2017").rglob("*.csv"))
    if not flow_files:
        raise FileNotFoundError(f"No CSV files in {DATA_FOLDER / 'aagm2017'}")

    all_flows = pl.concat(
        pl.read_csv(file, infer_schema_length=10000).rename(str.strip)
        for file in flow_files
    )
    is_benign = pl.col("calss").str.strip_chars().str.to_lowercase() == "benign"
    return all_flows.with_columns((~is_benign).cast(pl.Int8).alias("label"))


DOMAINS = {
    "phishing": {
        "load_data": load_phishing_pages,
        "columns_that_reveal_label": ["file_path"],
        "tune_model": modeling.tune_xgboost,
        "tuning_rounds": 8,
        "registered_name": "phishing-xgb",
    },
    "malware": {
        "load_data": load_malware_flows,
        "columns_that_reveal_label": ["calss"],
        "tune_model": modeling.tune_random_forest,
        "tuning_rounds": 10,
        "registered_name": "android-rf",
    },
}


def train(domain, min_recall=0.90, tuning_rounds=None):
    settings = DOMAINS[domain]
    rounds = tuning_rounds or settings["tuning_rounds"]

    clean_data, _ = eda.clean(
        settings["load_data"](), drop=settings["columns_that_reveal_label"]
    )
    train_part, validation_part, test_part = modeling.split(clean_data)
    near_copies = modeling.correlated_columns(train_part)

    X_train, y_train = modeling.features_and_label(train_part.drop(near_copies))
    X_validation, y_validation = modeling.features_and_label(validation_part.drop(near_copies))
    X_test, y_test = modeling.features_and_label(test_part.drop(near_copies))

    search = settings["tune_model"](X_train, y_train, n_iter=rounds, n_jobs=-1)
    best_model = search.best_estimator_
    alert_threshold, _ = modeling.select_alert_threshold(
        best_model, X_validation, y_validation, min_recall
    )

    return {
        "model": best_model,
        "model_parameters": search.best_params_,
        "alert_threshold": alert_threshold,
        "example_input": X_train.head(5),
        "validation_scores": modeling.score_with_threshold(
            best_model, X_validation, y_validation, alert_threshold
        ),
        "test_scores": modeling.score_with_threshold(
            best_model, X_test, y_test, alert_threshold
        ),
    }


def save_to_mlflow(domain, result):
    mlflow.set_experiment(domain)
    with mlflow.start_run():
        mlflow.log_params(result["model_parameters"])
        mlflow.log_metric("alert_threshold", result["alert_threshold"])
        for part in ("validation", "test"):
            for score_name, score in result[f"{part}_scores"].items():
                mlflow.log_metric(f"{part}_{score_name}", score)

        saved_model = mlflow.sklearn.log_model(
            result["model"],
            name="model",
            registered_model_name=DOMAINS[domain]["registered_name"],
            input_example=result["example_input"],
            metadata={"alert_threshold": result["alert_threshold"]},
            skops_trusted_types=MODEL_TYPES_SAFE_TO_LOAD,
        )

    choose_best_model(
        DOMAINS[domain]["registered_name"],
        saved_model.registered_model_version,
        result["validation_scores"]["precision"],
    )


def choose_best_model(registered_name, new_version, new_precision):
    registry = mlflow.MlflowClient()
    try:
        current_best = registry.get_model_version_by_alias(registered_name, "best")
        current_best_run = registry.get_run(current_best.run_id)
        current_best_precision = current_best_run.data.metrics["validation_precision"]
    except MlflowException:
        current_best_precision = 0

    if new_precision >= current_best_precision:
        registry.set_registered_model_alias(registered_name, "best", new_version)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("domain", choices=list(DOMAINS))
    parser.add_argument("--rounds", type=int, default=None)
    args = parser.parse_args()
    save_to_mlflow(args.domain, train(args.domain, tuning_rounds=args.rounds))
