"""
Explainability & Feature Importance Utilities.
"""

from typing import Dict, List, Any, Optional
import numpy as np

_EXPLAINER_CACHE: Dict[int, Any] = {}


def get_feature_importance_ranking(model, feature_names: List[str]) -> List[Dict[str, Any]]:
    """
    Extracts sorted feature importance dictionary from a fitted tree model.
    """
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
        sorted_indices = np.argsort(importances)[::-1]
        ranking = []
        for idx in sorted_indices:
            ranking.append({
                "feature": feature_names[idx],
                "importance": float(round(importances[idx], 4))
            })
        return ranking
    return []


def explain_prediction_heuristic(data: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Generates rule-based factor contributions for quick interpretability.
    """
    factors = []

    # Positive risk drivers (increase churn)
    if data.get("Contract") == "Month-to-month":
        factors.append({"factor": "Month-to-month Contract", "direction": "RISK", "weight": "+35%"})
    if data.get("InternetService") == "Fiber optic":
        factors.append({"factor": "Fiber Optic Line (High bill sensitivity)", "direction": "RISK", "weight": "+15%"})
    if data.get("PaymentMethod") == "Electronic check":
        factors.append({"factor": "Electronic Check (Manual Payment)", "direction": "RISK", "weight": "+10%"})
    if float(data.get("tenure", 12)) <= 6:
        factors.append({"factor": "Early Tenure (< 6 months)", "direction": "RISK", "weight": "+15%"})

    # Protective drivers (decrease churn)
    if data.get("Contract") in ["One year", "Two year"]:
        factors.append({"factor": f"{data.get('Contract')} Term Commitment", "direction": "PROTECTIVE", "weight": "-40%"})
    if data.get("TechSupport") == "Yes":
        factors.append({"factor": "Active Tech Support Add-on", "direction": "PROTECTIVE", "weight": "-15%"})
    if data.get("OnlineSecurity") == "Yes":
        factors.append({"factor": "Subscribed Online Security", "direction": "PROTECTIVE", "weight": "-12%"})
    if float(data.get("tenure", 12)) >= 36:
        factors.append({"factor": "High Tenure (> 3 years loyalty)", "direction": "PROTECTIVE", "weight": "-25%"})

    return factors


def _plain_feature_label(feature: str, value: Any, data: Dict[str, Any]) -> str:
    """Converts a model feature name and value into a plain label for non-technical readers."""
    is_on = bool(float(value) >= 0.5) if isinstance(value, (int, float, np.number, bool)) else bool(value)

    if feature == "tenure":
        months = int(round(float(value)))
        return f"Short time with company ({months} months)" if months <= 12 else f"Time with company ({months} months)"
    if feature == "MonthlyCharges":
        return f"Monthly bill (${float(value):.2f})"
    if feature == "TotalCharges":
        return f"Total billed so far (${float(value):,.2f})"
    if feature == "Contract_Two year":
        if is_on:
            return "Has a two-year contract"
        return "Month-to-month plan (no two-year contract)" if data.get("Contract") == "Month-to-month" else "No two-year contract"
    if feature == "Contract_One year":
        return "Has a one-year contract" if is_on else "No one-year contract"
    if feature == "InternetService_Fiber optic":
        return "Uses fiber optic internet" if is_on else "Does not use fiber optic internet"
    if feature == "InternetService_No":
        return "Phone-only plan (no internet)" if is_on else "Has internet service"
    if feature == "PaymentMethod_Electronic check":
        return "Pays by electronic check" if is_on else "Does not pay by electronic check"
    if feature == "PaymentMethod_Credit card (automatic)":
        return "Pays by automatic credit card" if is_on else "No automatic credit card payment"
    if feature == "PaymentMethod_Mailed check":
        return "Pays by mailed check" if is_on else "Does not pay by mailed check"

    binary_labels = {
        "gender_Male": ("Male customer", "Female customer"),
        "SeniorCitizen_1": ("Senior citizen account", "Non-senior account"),
        "Partner_Yes": ("Has a partner on account", "No partner on account"),
        "Dependents_Yes": ("Has dependents", "No dependents"),
        "PhoneService_Yes": ("Has phone service", "No phone service"),
        "MultipleLines_No phone service": ("No phone service", "Has phone service"),
        "MultipleLines_Yes": ("Has multiple phone lines", "Single phone line"),
        "OnlineSecurity_Yes": ("Has online security add-on", "No online security add-on"),
        "OnlineBackup_Yes": ("Has online backup add-on", "No online backup add-on"),
        "DeviceProtection_Yes": ("Has device protection add-on", "No device protection add-on"),
        "TechSupport_Yes": ("Has tech support add-on", "No tech support add-on"),
        "StreamingTV_Yes": ("Has streaming TV add-on", "No streaming TV add-on"),
        "StreamingMovies_Yes": ("Has streaming movies add-on", "No streaming movies add-on"),
        "PaperlessBilling_Yes": ("Uses paperless billing", "Uses paper billing"),
    }
    if feature in binary_labels:
        yes_label, no_label = binary_labels[feature]
        return yes_label if is_on else no_label

    if feature.endswith("_No internet service"):
        service_name = feature.replace("_No internet service", "")
        return f"No internet service ({service_name})" if is_on else f"Internet add-on eligible ({service_name})"

    return f"{feature} ({value})"


def _get_shap_contributions(model, X_df) -> Optional[np.ndarray]:
    """Computes single-row SHAP values if shap is available, returning None otherwise."""
    if model is None or X_df is None:
        return None
    try:
        import shap
        model_id = id(model)
        if model_id not in _EXPLAINER_CACHE:
            _EXPLAINER_CACHE[model_id] = shap.TreeExplainer(model)
        explainer = _EXPLAINER_CACHE[model_id]
        shap_exp = explainer(X_df)
        vals = np.asarray(shap_exp.values)
        if vals.ndim == 3:
            vals = vals[:, :, 1]
        return vals[0]
    except Exception:
        return None


def _rule_based_split(data: Dict[str, Any], top_n: int) -> Dict[str, Any]:
    """Fallback plain-language reasons split into pushing_up and pushing_down."""
    up: List[Dict[str, Any]] = []
    down: List[Dict[str, Any]] = []

    tenure = float(data.get("tenure", 12))
    monthly = float(data.get("MonthlyCharges", 70.0))
    contract = data.get("Contract", "Month-to-month")
    internet = data.get("InternetService", "Fiber optic")
    payment = data.get("PaymentMethod", "Electronic check")

    if contract == "Month-to-month":
        up.append({"label": "Month-to-month contract (can cancel anytime)", "impact": 0.35, "impact_text": "+0.35"})
    elif contract == "Two year":
        down.append({"label": "Has a two-year contract", "impact": -0.40, "impact_text": "-0.40"})
    elif contract == "One year":
        down.append({"label": "Has a one-year contract", "impact": -0.22, "impact_text": "-0.22"})

    if tenure <= 6:
        up.append({"label": f"New customer ({int(round(tenure))} months with company)", "impact": 0.25, "impact_text": "+0.25"})
    elif tenure <= 12:
        up.append({"label": f"Short tenure ({int(round(tenure))} months with company)", "impact": 0.14, "impact_text": "+0.14"})
    elif tenure >= 36:
        down.append({"label": f"Long-term customer ({int(round(tenure))} months)", "impact": -0.32, "impact_text": "-0.32"})
    else:
        down.append({"label": f"Established customer ({int(round(tenure))} months)", "impact": -0.14, "impact_text": "-0.14"})

    if internet == "Fiber optic":
        up.append({"label": "Uses fiber optic internet", "impact": 0.20, "impact_text": "+0.20"})
    elif internet == "No":
        down.append({"label": "Phone-only plan (no internet)", "impact": -0.15, "impact_text": "-0.15"})
    elif internet == "DSL":
        down.append({"label": "Uses DSL internet", "impact": -0.08, "impact_text": "-0.08"})

    if monthly >= 80.0:
        up.append({"label": f"High monthly bill (${monthly:.2f})", "impact": 0.15, "impact_text": "+0.15"})
    elif monthly <= 45.0:
        down.append({"label": f"Low monthly bill (${monthly:.2f})", "impact": -0.10, "impact_text": "-0.10"})

    if payment == "Electronic check":
        up.append({"label": "Pays by electronic check", "impact": 0.14, "impact_text": "+0.14"})
    elif "automatic" in str(payment):
        down.append({"label": "Uses automatic payment", "impact": -0.14, "impact_text": "-0.14"})

    if internet != "No":
        if data.get("TechSupport") == "Yes":
            down.append({"label": "Has tech support add-on", "impact": -0.15, "impact_text": "-0.15"})
        else:
            up.append({"label": "No tech support add-on", "impact": 0.10, "impact_text": "+0.10"})

        if data.get("OnlineSecurity") == "Yes":
            down.append({"label": "Has online security add-on", "impact": -0.12, "impact_text": "-0.12"})
        else:
            up.append({"label": "No online security add-on", "impact": 0.08, "impact_text": "+0.08"})

    up.sort(key=lambda item: item["impact"], reverse=True)
    down.sort(key=lambda item: abs(item["impact"]), reverse=True)
    return {"source": "rules", "pushing_up": up[:top_n], "pushing_down": down[:top_n]}


def explain_prediction_reasons(
    data: Dict[str, Any],
    model: Any = None,
    X_df: Any = None,
    top_n: int = 4,
) -> Dict[str, Any]:
    """
    Returns top reasons for one customer prediction split into:
    - pushing_up: reasons increasing churn risk
    - pushing_down: reasons lowering churn risk
    Uses SHAP values when the model and shap library are available,
    otherwise falls back to plain-language rules.
    """
    shap_vals = _get_shap_contributions(model, X_df)
    if shap_vals is None or X_df is None:
        return _rule_based_split(data, top_n=top_n)

    up: List[Dict[str, Any]] = []
    down: List[Dict[str, Any]] = []
    row = X_df.iloc[0]

    for col, raw_val in zip(X_df.columns, shap_vals):
        val = float(raw_val)
        if abs(val) < 0.005:
            continue
        label = _plain_feature_label(col, row[col], data)
        entry = {
            "label": label,
            "impact": round(val, 3),
            "impact_text": f"{val:+.2f}",
        }
        if val > 0:
            up.append(entry)
        else:
            down.append(entry)

    up.sort(key=lambda item: item["impact"], reverse=True)
    down.sort(key=lambda item: abs(item["impact"]), reverse=True)
    return {
        "source": "shap",
        "pushing_up": up[:top_n],
        "pushing_down": down[:top_n],
    }

