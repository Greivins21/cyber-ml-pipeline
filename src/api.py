"""Score one page or flow with the best model: uvicorn src.api:app"""

import math

import mlflow
import pandas as pd
from fastapi import FastAPI, HTTPException
from mlflow.exceptions import MlflowException

from src.train import DOMAINS

INTELLIGENCE = {
    "phishing": {
        "mitre_attack": ["T1566.001", "T1566.002", "T1027"],
        "action_high": "quarantine_email",
        "action_medium": "analyst_review",
        "limitations": "static HTML features only; vulnerable to tag-padding evasion",
    },
    "malware": {
        "mitre_attack": ["T1437", "T1646"],
        "action_high": "isolate_device_mdm",
        "action_medium": "monitor_and_correlate",
        "limitations": "binary detection only; 2015-2016 training captures without app IDs",
    },
}

app = FastAPI()
best_models = {}

for domain, settings in DOMAINS.items():
    address = f"models:/{settings['registered_name']}@best"
    try:
        model = mlflow.sklearn.load_model(address)
        best_models[domain] = model, mlflow.models.get_model_info(address)
    except MlflowException:
        continue


def _confidence(domain: str, probability: float, alert: bool) -> str:
    if not alert:
        return "low"
    if domain == "phishing" and probability >= 0.50:
        return "high"
    return "medium"


@app.get("/health")
def health():
    return {"status": "ok", "loaded_domains": sorted(best_models)}


@app.post("/score/{domain}")
def score(domain: str, features: dict[str, float]):
    if domain not in best_models:
        raise HTTPException(404, f"No best model is loaded for '{domain}'")
    model, details = best_models[domain]
    feature_names = details.signature.inputs.input_names()
    alert_threshold = details.metadata["alert_threshold"]

    missing_features = sorted(set(feature_names) - set(features))
    if missing_features:
        raise HTTPException(422, f"Missing features: {missing_features}")

    invalid_features = sorted(k for k, v in features.items() if not math.isfinite(v))
    if invalid_features:
        raise HTTPException(422, f"Non-finite features: {invalid_features}")

    one_row = pd.DataFrame([features])[feature_names]
    malicious_probability = float(model.predict_proba(one_row)[0, 1])
    alert = malicious_probability >= alert_threshold
    confidence = _confidence(domain, malicious_probability, alert)
    intel = INTELLIGENCE[domain]
    action = intel[f"action_{confidence}"] if alert else "allow"

    return {
        "domain": domain,
        "score": malicious_probability,
        "threshold": alert_threshold,
        "alert": alert,
        "confidence": confidence,
        "mitre_attack": intel["mitre_attack"] if alert else [],
        "recommended_action": action,
        "limitations": intel["limitations"],
    }
