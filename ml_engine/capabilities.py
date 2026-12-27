"""
ProvAI AutoML — Single Authoritative Backend Algorithm Capability Registry.

Frontend algorithm selectors and MCP recommendation validators derive availability
strictly from installed libraries and genuinely implemented/tested execution paths.
"""

from __future__ import annotations

from importlib import import_module
from importlib.metadata import PackageNotFoundError, version as pkg_version
from typing import Any


def _pkg_status(pkg: str, import_name: str | None = None) -> tuple[bool, str | None, str]:
    target = import_name or pkg
    try:
        import_module(target)
        try:
            ver = pkg_version(pkg)
        except PackageNotFoundError:
            ver = "installed"
        return True, ver, ""
    except Exception as exc:
        return False, None, f"{pkg} unavailable: {exc}"


def build_capability_registry() -> dict[str, Any]:
    sk_ok, sk_ver, sk_err = _pkg_status("scikit-learn", "sklearn.ensemble")
    sk_lin_ok, _, sk_lin_err = _pkg_status("scikit-learn", "sklearn.linear_model")
    sk_cl_ok, _, sk_cl_err = _pkg_status("scikit-learn", "sklearn.cluster")
    xgb_ok, xgb_ver, xgb_err = _pkg_status("xgboost")
    lgb_ok, lgb_ver, lgb_err = _pkg_status("lightgbm")
    cat_ok, cat_ver, cat_err = _pkg_status("catboost")
    opt_ok, opt_ver, opt_err = _pkg_status("optuna")
    shap_ok, shap_ver, shap_err = _pkg_status("shap")
    mlflow_ok, mlflow_ver, mlflow_err = _pkg_status("mlflow")

    def _entry(
        algo_id: str,
        name: str,
        problem_types: list[str],
        library: str,
        available: bool,
        lib_version: str | None,
        reason: str = "",
        *,
        proba: bool = False,
        explainability: list[str] | None = None,
        incremental: bool = False,
        warm_start: bool = False,
        serving: bool = True,
        validation_strategies: list[str] | None = None,
    ) -> dict[str, Any]:
        return {
            "id": algo_id,
            "name": name,
            "problem_types": problem_types,
            "required_library": library,
            "library_version": lib_version,
            "available": available,
            "unavailability_reason": "" if available else (reason or f"{library} is not available in this runtime."),
            "supports_predict_proba": proba,
            "explainability": explainability or ["permutation"],
            "supports_incremental_training": incremental,
            "supports_warm_start": warm_start,
            "supports_external_memory": False,
            "supports_model_serving": serving and available,
            "supported_validation_strategies": validation_strategies or (
                ["kfold", "group_kfold", "timeseries_split", "repeated_kfold"]
                if "regression" in problem_types
                else ["stratified_kfold", "group_kfold", "timeseries_split"]
                if "classification" in problem_types
                else ["none"]
            ),
        }

    algorithms: list[dict[str, Any]] = [
        # --- Regression ---
        _entry("linear_regression", "Linear Regression", ["regression"], "scikit-learn", sk_lin_ok, sk_ver, sk_lin_err, explainability=["coefficient", "permutation", "shap"]),
        _entry("ridge", "Ridge Regression", ["regression"], "scikit-learn", sk_lin_ok, sk_ver, sk_lin_err, explainability=["coefficient", "permutation", "shap"]),
        _entry("lasso", "Lasso", ["regression"], "scikit-learn", sk_lin_ok, sk_ver, sk_lin_err, explainability=["coefficient", "permutation", "shap"]),
        _entry("elastic_net", "Elastic Net", ["regression"], "scikit-learn", sk_lin_ok, sk_ver, sk_lin_err, explainability=["coefficient", "permutation", "shap"]),
        _entry("decision_tree", "Decision Tree Regressor", ["regression"], "scikit-learn", sk_ok, sk_ver, sk_err, explainability=["native", "permutation", "shap"]),
        _entry("random_forest", "Random Forest Regressor", ["regression"], "scikit-learn", sk_ok, sk_ver, sk_err, warm_start=True, explainability=["native", "permutation", "shap"]),
        _entry("gradient_boosting", "Gradient Boosting Regressor", ["regression"], "scikit-learn", sk_ok, sk_ver, sk_err, warm_start=True, explainability=["native", "permutation", "shap"]),
        _entry("sgd_regressor", "SGD Regressor (Incremental)", ["regression"], "scikit-learn", sk_lin_ok, sk_ver, sk_lin_err, incremental=True, warm_start=True, explainability=["coefficient", "permutation"]),
        _entry("xgboost_reg", "XGBoost Regressor", ["regression"], "xgboost", xgb_ok, xgb_ver, xgb_err or "Optional dependency not installed.", explainability=["native", "permutation", "shap"]),
        _entry("lightgbm_reg", "LightGBM Regressor", ["regression"], "lightgbm", lgb_ok, lgb_ver, lgb_err or "Optional dependency not installed.", explainability=["native", "permutation", "shap"]),
        _entry("catboost_reg", "CatBoost Regressor", ["regression"], "catboost", cat_ok, cat_ver, cat_err or "Optional dependency not installed.", explainability=["native", "permutation", "shap"]),
        # --- Classification ---
        _entry("logistic_regression", "Logistic Regression", ["classification"], "scikit-learn", sk_lin_ok, sk_ver, sk_lin_err, proba=True, explainability=["coefficient", "permutation", "shap"]),
        _entry("decision_tree", "Decision Tree Classifier", ["classification"], "scikit-learn", sk_ok, sk_ver, sk_err, proba=True, explainability=["native", "permutation", "shap"]),
        _entry("random_forest", "Random Forest Classifier", ["classification"], "scikit-learn", sk_ok, sk_ver, sk_err, proba=True, warm_start=True, explainability=["native", "permutation", "shap"]),
        _entry("gradient_boosting", "Gradient Boosting Classifier", ["classification"], "scikit-learn", sk_ok, sk_ver, sk_err, proba=True, warm_start=True, explainability=["native", "permutation", "shap"]),
        _entry("knn", "K-Nearest Neighbors", ["classification"], "scikit-learn", sk_ok, sk_ver, sk_err, proba=True, explainability=["permutation"]),
        _entry("svm", "Support Vector Classifier", ["classification"], "scikit-learn", sk_ok, sk_ver, sk_err, proba=True, explainability=["permutation"]),
        _entry("naive_bayes", "Gaussian Naive Bayes", ["classification"], "scikit-learn", sk_ok, sk_ver, sk_err, proba=True, explainability=["permutation"]),
        # --- Clustering (unsupervised) ---
        _entry("kmeans", "K-Means", ["clustering"], "scikit-learn", sk_cl_ok, sk_ver, sk_cl_err, explainability=[], serving=True),
        _entry("minibatch_kmeans", "MiniBatch K-Means", ["clustering"], "scikit-learn", sk_cl_ok, sk_ver, sk_cl_err, incremental=True, explainability=[], serving=True),
        _entry("dbscan", "DBSCAN", ["clustering"], "scikit-learn", sk_cl_ok, sk_ver, sk_cl_err, explainability=[], serving=False),
        _entry("agglomerative", "Agglomerative Clustering", ["clustering"], "scikit-learn", sk_cl_ok, sk_ver, sk_cl_err, explainability=[], serving=False),
        _entry("gmm", "Gaussian Mixture Model", ["clustering"], "scikit-learn", sk_cl_ok, sk_ver, sk_cl_err, explainability=[], serving=True),
        # --- Anomaly Detection ---
        _entry("isolation_forest", "Isolation Forest", ["anomaly_detection"], "scikit-learn", sk_ok, sk_ver, sk_err, explainability=[], serving=True),
        _entry("lof", "Local Outlier Factor", ["anomaly_detection"], "scikit-learn", sk_ok, sk_ver, sk_err, explainability=[], serving=False),
        _entry("one_class_svm", "One-Class SVM", ["anomaly_detection"], "scikit-learn", sk_ok, sk_ver, sk_err, explainability=[], serving=True),
        # --- Association Rules ---
        _entry("apriori", "Apriori Rule Mining", ["association_rules"], "numpy/pandas", True, "builtin", explainability=[], serving=False),
        # --- Forecasting (chronological lag-based ML) ---
        _entry("naive_last", "Naive Last-Value Baseline", ["forecasting"], "numpy/pandas", True, "builtin", explainability=[], serving=True, validation_strategies=["timeseries_split"]),
        _entry("ridge_lag", "Ridge (Lag Features)", ["forecasting"], "scikit-learn", sk_lin_ok, sk_ver, sk_lin_err, explainability=[], serving=True, validation_strategies=["timeseries_split"]),
        _entry("random_forest_lag", "Random Forest (Lag Features)", ["forecasting"], "scikit-learn", sk_ok, sk_ver, sk_err, explainability=[], serving=True, validation_strategies=["timeseries_split"]),
        _entry("gradient_boosting_lag", "Gradient Boosting (Lag Features)", ["forecasting"], "scikit-learn", sk_ok, sk_ver, sk_err, explainability=[], serving=True, validation_strategies=["timeseries_split"]),
        # --- Recommendation (collaborative filtering & SVD) ---
        _entry("popularity_baseline", "Popularity Baseline", ["recommendation"], "numpy/pandas", True, "builtin", explainability=[], serving=True, validation_strategies=["per_user_holdout"]),
        _entry("item_knn_cosine", "Item-Based Cosine CF", ["recommendation"], "numpy/pandas", True, "builtin", explainability=[], serving=True, validation_strategies=["per_user_holdout"]),
        _entry("svd_matrix_factorization", "SVD Matrix Factorization", ["recommendation"], "numpy/pandas", True, "builtin", explainability=[], serving=True, validation_strategies=["per_user_holdout"]),
    ]

    categories = {
        "regression": {"available": sk_lin_ok and sk_ok, "serving_supported": True, "optuna_supported": opt_ok, "optimization_metrics": ["r2", "rmse", "mae", "mape"], "reason": "" if sk_ok else sk_err},
        "classification": {"available": sk_lin_ok and sk_ok, "serving_supported": True, "optuna_supported": opt_ok, "optimization_metrics": ["f1_weighted"], "reason": "" if sk_ok else sk_err},
        "clustering": {"available": sk_cl_ok, "serving_supported": sk_cl_ok, "optuna_supported": opt_ok and sk_cl_ok, "optimization_metrics": ["silhouette"], "reason": "MLflow PyFunc serving supported for inductive clusterers (kmeans, minibatch_kmeans, gmm); dbscan/agglomerative are transductive." if sk_cl_ok else sk_cl_err},
        "anomaly_detection": {"available": sk_ok, "serving_supported": sk_ok, "optuna_supported": opt_ok and sk_ok, "optimization_metrics": ["f1", "pr_auc", "unsupervised_score_margin"], "reason": "MLflow PyFunc serving supported for isolation_forest & one_class_svm; lof is transductive. f1/pr_auc require binary label_column." if sk_ok else sk_err},
        "association_rules": {"available": True, "serving_supported": False, "optuna_supported": False, "optimization_metrics": [], "reason": "Analytical market-basket rule mining (non-predictive)."},
        "forecasting": {"available": sk_lin_ok and sk_ok, "serving_supported": sk_lin_ok and sk_ok, "optuna_supported": opt_ok and sk_ok, "optimization_metrics": ["rmse", "mae", "smape"], "reason": "MLflow PyFunc REST serving supported for all lag-based forecasters (returns multi-step forecast per input row)." if sk_ok else sk_err},
        "recommendation": {"available": True, "serving_supported": True, "optuna_supported": opt_ok, "optimization_metrics": ["ndcg_at_k", "recall_at_k"], "reason": "MLflow PyFunc REST serving supported (returns Top-K recommendations with cold-start popularity fallback)."},
    }

    return {
        "libraries": {
            "scikit_learn": {"available": sk_ok, "version": sk_ver, "error": sk_err},
            "optuna": {"available": opt_ok, "version": opt_ver, "error": opt_err},
            "shap": {"available": shap_ok, "version": shap_ver, "error": shap_err},
            "mlflow": {"available": mlflow_ok, "version": mlflow_ver, "error": mlflow_err},
            "xgboost": {"available": xgb_ok, "version": xgb_ver, "error": xgb_err},
            "lightgbm": {"available": lgb_ok, "version": lgb_ver, "error": lgb_err},
            "catboost": {"available": cat_ok, "version": cat_ver, "error": cat_err},
        },
        "categories": categories,
        "algorithms": algorithms,
        "serving_scope": "local_subprocess",
        "unsupported_controls": [
            "horizontal_replicas",
            "kubernetes_autoscaling",
            "gpu_training",
            "external_memory_out_of_core_trees",
        ],
    }
