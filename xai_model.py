# xai_model.py

import numpy as np
import pandas as pd

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

import shap


def load_dataset(test_size=0.2, random_state=42):
    """
    Load the breast cancer dataset and split into train/test.
    """
    data_bunch = load_breast_cancer(as_frame=True)
    X = data_bunch.data
    y = pd.Series(data_bunch.target, name="target")

    feature_names = list(data_bunch.feature_names)
    target_names = list(data_bunch.target_names)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "feature_names": feature_names,
        "target_names": target_names,
    }


def _to_2d_shap(shap_values):
    """
    Utility: convert SHAP output to shape (n_samples, n_features),
    averaging over any extra output dimensions if needed.
    """
    arr = np.array(shap_values)
    # For classification, SHAP can return (n_samples, n_features, n_outputs)
    # or similar; repeatedly average over the last axis until 2D.
    while arr.ndim > 2:
        arr = arr.mean(axis=-1)
    return arr  # (n_samples, n_features)


def train_xai_model(
    max_depth=4,
    test_size=0.2,
    random_state=42,
):
    """
    Train a small Decision Tree and compute global SHAP importance.
    """
    data = load_dataset(test_size=test_size, random_state=random_state)

    model = DecisionTreeClassifier(
        max_depth=max_depth,
        random_state=random_state,
    )
    model.fit(data["X_train"], data["y_train"])

    # Basic performance
    y_pred = model.predict(data["X_test"])
    acc = accuracy_score(data["y_test"], y_pred)

    # SHAP explainer (Tree/Model-agnostic wrapper)
    explainer = shap.Explainer(model, data["X_train"])
    shap_values_train = explainer(data["X_train"]).values
    shap_2d = _to_2d_shap(shap_values_train)   # (n_samples, n_features)

    # Global importance: mean absolute SHAP value per feature
    mean_abs_shap = np.abs(shap_2d).mean(axis=0)  # (n_features,)

    feature_names = np.asarray(data["feature_names"])
    mean_abs_shap = np.asarray(mean_abs_shap).reshape(-1)

    # Align lengths (defensive)
    n = min(len(feature_names), len(mean_abs_shap))
    feature_names = feature_names[:n]
    mean_abs_shap = mean_abs_shap[:n]

    global_importance = pd.DataFrame(
        {
            "feature": feature_names,
            "mean_abs_shap": mean_abs_shap,
        }
    ).sort_values("mean_abs_shap", ascending=False)

    return {
        "model": model,
        "explainer": explainer,
        "data": data,
        "accuracy": acc,
        "global_importance": global_importance,
    }


def explain_single_instance(explainer, model, X_row, target_names):
    """
    Local explanation: prediction + per-feature SHAP values for one row.
    """
    # Ensure X_row is a single-row DataFrame
    if isinstance(X_row, pd.Series):
        X_row = X_row.to_frame().T

    # SHAP values for this instance
    shap_raw = explainer(X_row).values          # e.g. (1, n_features, n_outputs)
    shap_2d = _to_2d_shap(shap_raw)             # (1, n_features)
    shap_vec = shap_2d[0].reshape(-1)           # (n_features,)

    # Model prediction and probabilities
    proba = model.predict_proba(X_row)[0]
    pred_idx = int(np.argmax(proba))
    pred_label = target_names[pred_idx]

    # Build contribution table with 1D arrays of same length
    contrib = pd.DataFrame(
        {
            "feature": X_row.columns.to_numpy(),
            "feature_value": X_row.iloc[0].to_numpy(),
            "shap_value": shap_vec,
        }
    )
    contrib["abs_shap"] = contrib["shap_value"].abs()
    contrib = contrib.sort_values("abs_shap", ascending=False)

    return {
        "pred_class_index": pred_idx,
        "pred_class_label": pred_label,
        "pred_proba": proba,
        "contrib": contrib,
    }
