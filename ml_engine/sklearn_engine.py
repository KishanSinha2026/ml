"""
ProvAI AutoML — Genuine scikit-learn Pipeline Engine (multi-problem).

Supports:
  - Classification (binary & multiclass): LogisticRegression, DecisionTree, RandomForest,
    GradientBoosting, KNN, SVC, GaussianNB, DummyClassifier
  - Clustering: KMeans, MiniBatchKMeans, DBSCAN, AgglomerativeClustering, GaussianMixture
  - Anomaly Detection: IsolationForest, LocalOutlierFactor, OneClassSVM

Guarantees:
  - Zero holdout data stored inside serving model artifacts.
  - Preprocessing fitted strictly inside sklearn Pipeline / ColumnTransformer (zero leakage).
  - Genuine category-specific evaluation metrics (never regression metrics on classification/clustering).
  - Optional MLflow pyfunc logging with real ModelSignature + input_example.
"""

from __future__ import annotations

from contextlib import nullcontext
import hashlib
import threading
import time
from pathlib import Path
from typing import Any, Callable

import mlflow
import numpy as np
import pandas as pd
import sklearn
try:
    from sklearn.compose import ColumnTransformer
    from sklearn.dummy import DummyClassifier, DummyRegressor
    from sklearn.ensemble import (
        GradientBoostingClassifier,
        GradientBoostingRegressor,
        HistGradientBoostingRegressor,
        IsolationForest,
        RandomForestClassifier,
        RandomForestRegressor,
    )
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, LogisticRegression, Ridge, SGDRegressor
    from sklearn.metrics import (
        accuracy_score,
        average_precision_score,
        balanced_accuracy_score,
        calinski_harabasz_score,
        confusion_matrix,
        davies_bouldin_score,
        f1_score,
        log_loss,
        matthews_corrcoef,
        precision_score,
        recall_score,
        roc_auc_score,
        silhouette_score,
    )
    from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
    from sklearn.naive_bayes import GaussianNB
    from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor, LocalOutlierFactor
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import MaxAbsScaler, MinMaxScaler, OneHotEncoder, OrdinalEncoder, RobustScaler, StandardScaler
    from sklearn.svm import OneClassSVM, SVC, SVR
    from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
    SKLEARN_ERROR = ""
except (ImportError, OSError) as exc:
    SKLEARN_ERROR = str(exc)


def require_sklearn():
    if SKLEARN_ERROR:
        raise RuntimeError(f"Scikit-learn unavailable: {SKLEARN_ERROR}")


SUPPORTED_CLASSIFIERS = {
    "logistic_regression": "Logistic Regression",
    "decision_tree": "Decision Tree Classifier",
    "random_forest": "Random Forest Classifier",
    "gradient_boosting": "Gradient Boosting Classifier",
    "knn": "KNN Classifier",
    "svm": "Support Vector Classifier",
    "naive_bayes": "Gaussian Naive Bayes",
}

SUPPORTED_CLUSTERERS = {
    "kmeans": "K-Means",
    "minibatch_kmeans": "MiniBatch K-Means",
    "dbscan": "DBSCAN",
    "agglomerative": "Agglomerative Clustering",
    "gmm": "Gaussian Mixture Model",
}

SUPPORTED_ANOMALY_MODELS = {
    "isolation_forest": "Isolation Forest",
    "lof": "Local Outlier Factor",
    "one_class_svm": "One-Class SVM",
}

SUPPORTED_SKLEARN_REGRESSORS = {
    "linear_regression": "Linear Regression",
    "ridge": "Ridge Regression",
    "lasso": "Lasso",
    "elastic_net": "Elastic Net",
    "decision_tree": "Decision Tree Regressor",
    "random_forest": "Random Forest Regressor",
    "gradient_boosting": "Gradient Boosting Regressor",
    "hist_gradient_boosting": "HistGradientBoosting Regressor",
    "knn": "KNN Regressor",
    "svr": "Support Vector Regressor",
    "sgd_regressor": "SGD Regressor (Incremental)",
}


def get_library_versions() -> dict[str, str]:
    return {
        "scikit-learn": sklearn.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "mlflow": mlflow.__version__,
    }


def _make_scaler(name: str):
    if name == "minmax":
        return MinMaxScaler()
    if name == "robust":
        return RobustScaler()
    if name == "maxabs":
        return MaxAbsScaler()
    if name == "none":
        return "passthrough"
    return StandardScaler()


def build_column_transformer(
    num_cols: list[str],
    cat_cols: list[str],
    num_imputation: str = "median",
    cat_imputation: str = "most_frequent",
    scaling: str = "standard",
    encoding: str = "onehot",
) -> ColumnTransformer:
    transformers = []
    if num_cols:
        imp_strategy = num_imputation if num_imputation in ("mean", "median", "constant", "most_frequent") else "median"
        num_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy=imp_strategy, fill_value=0.0 if imp_strategy == "constant" else None)),
            ("scaler", _make_scaler(scaling)),
        ])
        transformers.append(("num", num_pipe, num_cols))
    if cat_cols:
        cat_imp = "constant" if cat_imputation == "constant" else "most_frequent"
        enc = (
            OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
            if encoding == "ordinal"
            else OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        )
        cat_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy=cat_imp, fill_value="Unknown")),
            ("encoder", enc),
        ])
        transformers.append(("cat", cat_pipe, cat_cols))
    return ColumnTransformer(transformers=transformers, remainder="drop")


def build_sklearn_regressor(algo_id: str, params: dict[str, Any] | None = None, seed: int = 42):
    require_sklearn()
    p = params or {}
    if algo_id == "linear_regression":
        return LinearRegression()
    if algo_id == "ridge":
        return Ridge(alpha=max(1e-4, float(p.get("alpha", 1.0))))
    if algo_id == "lasso":
        return Lasso(alpha=max(1e-4, float(p.get("alpha", 0.1))), max_iter=2000, random_state=seed)
    if algo_id == "elastic_net":
        return ElasticNet(alpha=max(1e-4, float(p.get("alpha", 0.1))), l1_ratio=float(p.get("l1_ratio", 0.5)), max_iter=2000, random_state=seed)
    if algo_id == "decision_tree":
        return DecisionTreeRegressor(max_depth=int(p.get("max_depth", 6)), min_samples_leaf=int(p.get("min_samples_leaf", 3)), ccp_alpha=max(0.0, float(p.get("ccp_alpha", 0.0))), random_state=seed)
    if algo_id == "random_forest":
        return RandomForestRegressor(n_estimators=int(p.get("n_estimators", 60)), max_depth=int(p.get("max_depth", 8)), min_samples_leaf=int(p.get("min_samples_leaf", 2)), n_jobs=-1, random_state=seed)
    if algo_id == "gradient_boosting":
        return GradientBoostingRegressor(n_estimators=int(p.get("n_estimators", 60)), learning_rate=float(p.get("learning_rate", 0.08)), max_depth=int(p.get("max_depth", 4)), min_samples_leaf=int(p.get("min_samples_leaf", 3)), subsample=float(p.get("subsample", 0.85)), random_state=seed)
    if algo_id == "hist_gradient_boosting":
        return HistGradientBoostingRegressor(max_iter=int(p.get("n_estimators", 80)), max_depth=int(p.get("max_depth", 6)), min_samples_leaf=int(p.get("min_samples_leaf", 10)), random_state=seed)
    if algo_id == "knn":
        return KNeighborsRegressor(n_neighbors=max(1, int(p.get("n_neighbors", 5))))
    if algo_id == "svr":
        return SVR(C=float(p.get("C", 1.0)))
    if algo_id == "sgd_regressor":
        return SGDRegressor(alpha=max(1e-6, float(p.get("alpha", 0.0001))), max_iter=1000, random_state=seed)
    if algo_id == "mean_baseline":
        return DummyRegressor(strategy="mean")
    raise ValueError(f"Unsupported regression algorithm: {algo_id}")


def train_classification_suite(
    df: pd.DataFrame,
    target_column: str,
    selected_columns: list[str] | None = None,
    excluded_columns: list[str] | None = None,
    algorithms: list[str] | None = None,
    cv_folds: int = 5,
    test_size: float = 0.2,
    random_seed: int = 42,
    mlflow_tracking_uri: str | None = None,
    mlflow_experiment_name: str = "provai_classification",
    feature_engineering=None, prep_configs=None, cancelled=None, progress=None,
    artifact_dir: Path | None = None,
    validation_strategy: str = "stratified_kfold",
    group_column: str = "",
    time_column: str = "",
    n_repeats: int = 2,
    val_size: float | None = None,
    shuffle_split: bool = True,
    optuna_enabled: bool = False,
    optuna_trials: int = 6,
    source_namespace: str = "",
    imbalance_method: str = "none",
) -> dict[str, Any]:
    require_sklearn()
    t0 = time.perf_counter()
    imb_mode = str(imbalance_method or "none").lower()
    if imb_mode not in ("none", "class_weight", "oversample", "undersample"):
        raise ValueError(
            f"Unsupported imbalance_method '{imbalance_method}'. Supported: none, class_weight, oversample, undersample."
        )
    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not found.")
    # Compute stable observation identities BEFORE column projection, dropna, deduplication, or sorting!
    from .trainer import compute_observation_keys
    raw_obs_keys_full = compute_observation_keys(df, source_prefix=source_namespace or mlflow_experiment_name)

    work = df.copy()
    work.index = pd.RangeIndex(len(work))
    if selected_columns:
        keep = [c for c in selected_columns if c in work.columns]
        if target_column not in keep:
            keep.append(target_column)
        work = work[keep]
    work = work.dropna(subset=[target_column]).drop_duplicates()
    obs_keys_all = [raw_obs_keys_full[int(i)] for i in work.index]
    work = work.reset_index(drop=True)
    excluded = set(excluded_columns or []) | {target_column}
    feature_cols = [c for c in work.columns if c not in excluded]
    if not feature_cols:
        raise ValueError("No feature columns left after exclusions.")
    vc = work[target_column].value_counts()
    if len(vc) < 2:
        raise ValueError("Classification requires at least 2 distinct target classes.")
    if int(vc.min()) < 2:
        raise ValueError("Every class must have at least 2 samples for stratified splitting.")

    num_cols = [c for c in feature_cols if pd.api.types.is_numeric_dtype(work[c])]
    cat_cols = [c for c in feature_cols if c not in num_cols]
    strategy = str(validation_strategy or "stratified_kfold").lower()
    allowed_strategies = ("kfold", "stratified_kfold", "group_kfold", "repeated_kfold", "timeseries_split")
    if strategy not in allowed_strategies:
        raise ValueError(f"Unsupported validation_strategy '{strategy}'. Supported: {', '.join(allowed_strategies)}")
    if strategy == "group_kfold" and (not group_column or group_column not in work.columns):
        raise ValueError("group_kfold requires an explicit valid group_column present in the dataset.")
    if strategy == "timeseries_split":
        if not time_column or time_column not in work.columns:
            raise ValueError("timeseries_split requires an explicit valid time_column present in the dataset.")
        parsed_t = pd.to_datetime(work[time_column], errors="coerce")
        if parsed_t.isna().any():
            raise ValueError(f"time_column '{time_column}' contains unparseable datetime values.")
        order_idx = parsed_t.argsort(kind="mergesort").to_numpy()
        work = work.iloc[order_idx].reset_index(drop=True)
        obs_keys_all = [obs_keys_all[int(i)] for i in order_idx]
        shuffle_split = False

    # Keep group/time columns out of model features if not explicitly needed
    feature_cols = [c for c in feature_cols if c in work.columns]
    X = work[feature_cols]
    y = work[target_column]
    is_binary = len(vc) == 2

    # Strict 3-way split (chronological for timeseries_split; stratified otherwise):
    #   - X_train: model fitting & CV
    #   - X_val: candidate comparison, diagnostics, confusion matrix & explainability
    #   - X_holdout: LOCKED final holdout — NEVER accessed during candidate evaluation!
    from sklearn.model_selection import GroupShuffleSplit
    eff_val_size = float(val_size) if val_size is not None else min(0.35, max(0.15, 0.2 / max(0.2, 1.0 - test_size)))
    if strategy == "timeseries_split":
        n_tot = len(work)
        n_hold = max(2, int(round(n_tot * test_size)))
        n_val = max(2, int(round(n_tot * eff_val_size)))
        if n_tot - n_hold - n_val < 6:
            raise ValueError("Dataset too small for independent chronological train/validation/holdout splits.")
        train_end = n_tot - n_hold - n_val
        val_end = n_tot - n_hold
        X_train, y_train = X.iloc[:train_end], y.iloc[:train_end]
        X_val, y_val = X.iloc[train_end:val_end], y.iloc[train_end:val_end]
        X_holdout, y_holdout = X.iloc[val_end:], y.iloc[val_end:]
        groups_train = None
    elif strategy == "group_kfold":
        groups_all = work[group_column].to_numpy()
        if len(np.unique(groups_all)) < 3:
            raise ValueError(f"group_kfold requires at least 3 distinct groups in '{group_column}' for disjoint train/val/holdout.")
        gss_hold = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_seed)
        dev_i, hold_i = next(gss_hold.split(X, y, groups_all))
        X_dev, y_dev = X.iloc[dev_i], y.iloc[dev_i]
        X_holdout, y_holdout = X.iloc[hold_i], y.iloc[hold_i]
        g_dev = groups_all[dev_i]
        if len(np.unique(g_dev)) < 2:
            raise ValueError("group_kfold dev split has < 2 distinct groups.")
        val_ratio = min(0.45, max(0.1, eff_val_size / max(0.2, 1.0 - test_size)))
        gss_val = GroupShuffleSplit(n_splits=1, test_size=val_ratio, random_state=random_seed + 17)
        tr_i, va_i = next(gss_val.split(X_dev, y_dev, g_dev))
        X_train, y_train = X_dev.iloc[tr_i], y_dev.iloc[tr_i]
        X_val, y_val = X_dev.iloc[va_i], y_dev.iloc[va_i]
        groups_train = g_dev[tr_i]
        g_tr_s, g_va_s, g_ho_s = set(groups_train), set(g_dev[va_i]), set(groups_all[hold_i])
        if (g_tr_s & g_va_s) or (g_tr_s & g_ho_s) or (g_va_s & g_ho_s):
            raise RuntimeError("Group isolation invariant violated in classification split.")
    else:
        X_dev, X_holdout, y_dev, y_holdout = train_test_split(
            X, y, test_size=test_size, stratify=y if shuffle_split else None,
            shuffle=shuffle_split, random_state=random_seed if shuffle_split else None,
        )
        if len(X_dev) < 20 or int(y_dev.value_counts().min()) < 2:
            raise ValueError(
                "Dataset cannot form valid independent stratified train, validation, and holdout partitions "
                f"(dev_rows={len(X_dev)}, min_class_count={int(y_dev.value_counts().min())})."
            )
        val_ratio = eff_val_size / max(0.2, 1.0 - test_size)
        val_ratio = min(0.45, max(0.1, val_ratio))
        X_train, X_val, y_train, y_val = train_test_split(
            X_dev, y_dev, test_size=val_ratio, stratify=y_dev if shuffle_split else None,
            shuffle=shuffle_split, random_state=(random_seed + 17) if shuffle_split else None,
        )
        groups_train = None
    if len(X_train) < 4 or len(X_val) < 2 or int(y_train.value_counts().min()) < 2:
        raise ValueError(
            "Split left insufficient rows or minority-class samples for independent train/validation evaluation."
        )
    X_exp_bg, X_exp_val, y_exp_val = X_train, X_val, y_val

    # Persist restricted holdout evaluation artifact & training-partition drift reference separately from serving artifacts
    eval_holdout_path = ""
    train_ref_path = ""
    if artifact_dir is not None:
        import pickle
        art_dir = Path(artifact_dir)
        eval_dir = art_dir / "eval"
        ref_dir = art_dir / "reference"
        eval_dir.mkdir(parents=True, exist_ok=True)
        ref_dir.mkdir(parents=True, exist_ok=True)
        if strategy == "timeseries_split":
            holdout_obs_keys = obs_keys_all[val_end:]
        elif strategy == "group_kfold":
            holdout_obs_keys = [obs_keys_all[int(i)] for i in hold_i]
        else:
            # Align with exact holdout rows from train_test_split index
            holdout_obs_keys = [obs_keys_all[int(i)] for i in X_holdout.index]
        ehp = eval_dir / "holdout.pkl"
        with open(ehp, "wb") as f:
            pickle.dump({
                "holdout_df": X_holdout.reset_index(drop=True),
                "holdout_y": np.asarray(y_holdout),
                "observation_keys": holdout_obs_keys,
                "problem_type": "classification",
                "target_column": target_column,
            }, f)
        eval_holdout_path = str(ehp)
        trp = ref_dir / "train_ref.csv.gz"
        X_train[feature_cols].to_csv(trp, index=False, compression="gzip")
        train_ref_path = str(trp)
    requested = algorithms or ["logistic_regression", "decision_tree", "random_forest", "gradient_boosting"]
    unsupported = [a for a in requested if a not in SUPPORTED_CLASSIFIERS]
    if unsupported:
        raise ValueError(f"Unsupported classification algorithm(s): {unsupported}. Supported: {list(SUPPORTED_CLASSIFIERS.keys())}")

    from sklearn.model_selection import GroupKFold, KFold, RepeatedKFold, TimeSeriesSplit
    eff_folds = max(2, min(cv_folds, int(y_train.value_counts().min())))
    if strategy == "group_kfold":
        n_groups = int(len(np.unique(groups_train)))
        if n_groups < eff_folds:
            raise ValueError(f"group_kfold requires at least {eff_folds} distinct groups in '{group_column}' (found {n_groups}).")
        skf = GroupKFold(n_splits=eff_folds)
    elif strategy == "timeseries_split":
        skf = TimeSeriesSplit(n_splits=eff_folds)
    elif strategy == "repeated_kfold":
        skf = RepeatedKFold(n_splits=eff_folds, n_repeats=max(2, min(5, int(n_repeats or 2))), random_state=random_seed)
    elif strategy == "kfold":
        skf = KFold(n_splits=eff_folds, shuffle=shuffle_split, random_state=random_seed if shuffle_split else None)
    else:
        skf = StratifiedKFold(n_splits=eff_folds, shuffle=shuffle_split, random_state=random_seed if shuffle_split else None)

    def make_clf(aid: str, params: dict[str, Any] | None = None):
        p = params or {}
        cw = "balanced" if imb_mode == "class_weight" else None
        if aid == "logistic_regression":
            return LogisticRegression(C=float(p.get("C", 1.0)), max_iter=500, class_weight=cw)
        if aid == "decision_tree":
            return DecisionTreeClassifier(max_depth=int(p.get("max_depth", 6)), min_samples_leaf=int(p.get("min_samples_leaf", 2)), class_weight=cw, random_state=random_seed)
        if aid == "random_forest":
            return RandomForestClassifier(n_estimators=int(p.get("n_estimators", 60)), max_depth=int(p.get("max_depth", 8)), min_samples_leaf=int(p.get("min_samples_leaf", 1)), class_weight=cw, random_state=random_seed)
        if aid == "gradient_boosting":
            return GradientBoostingClassifier(n_estimators=int(p.get("n_estimators", 60)), max_depth=int(p.get("max_depth", 4)), learning_rate=float(p.get("learning_rate", 0.1)), random_state=random_seed)
        if aid == "knn":
            return KNeighborsClassifier(n_neighbors=int(p.get("n_neighbors", 5)))
        if aid == "svm":
            return SVC(C=float(p.get("C", 1.0)), probability=True, class_weight=cw, random_state=random_seed)
        if aid == "naive_bayes":
            return GaussianNB()
        return DummyClassifier(strategy="most_frequent")

    def _resample_fold(X_f: pd.DataFrame, y_f: pd.Series, seed: int) -> tuple[pd.DataFrame, pd.Series]:
        if imb_mode not in ("oversample", "undersample"):
            return X_f, y_f
        rng = np.random.default_rng(seed)
        classes, counts = np.unique(y_f.to_numpy(), return_counts=True)
        if len(classes) < 2:
            return X_f, y_f
        target_n = int(counts.max()) if imb_mode == "oversample" else int(counts.min())
        picked: list[int] = []
        y_arr = y_f.to_numpy()
        for cls in classes:
            idxs = np.where(y_arr == cls)[0]
            replace = len(idxs) < target_n
            picked.extend(rng.choice(idxs, size=target_n, replace=replace).tolist())
        rng.shuffle(picked)
        return X_f.iloc[picked].reset_index(drop=True), y_f.iloc[picked].reset_index(drop=True)

    def _cv_f1_scores(aid: str, params: dict[str, Any]) -> np.ndarray:
        scores: list[float] = []
        split_iter = skf.split(X_train, y_train, groups_train if strategy == "group_kfold" else None)
        for fi, (tr_idx, va_idx) in enumerate(split_iter):
            X_tr_f, y_tr_f = _resample_fold(X_train.iloc[tr_idx], y_train.iloc[tr_idx], random_seed + fi)
            f_pipe = Pipeline([
                ("prep", FittedFeatures(num_cols, cat_cols, prep_configs or {}, settings)),
                ("model", make_clf(aid, params)),
            ])
            f_pipe.fit(X_tr_f, y_tr_f)
            preds_f = f_pipe.predict(X_train.iloc[va_idx])
            scores.append(float(f1_score(y_train.iloc[va_idx], preds_f, average="weighted", zero_division=0)))
        return np.asarray(scores, dtype=float)

    plan = [(a, False) for a in requested] + [("dummy_baseline", True)]
    results = []
    exp_id = ""
    if mlflow_tracking_uri:
        mlflow.set_tracking_uri(mlflow_tracking_uri)
        exp = mlflow.get_experiment_by_name(mlflow_experiment_name)
        exp_id = mlflow.create_experiment(mlflow_experiment_name) if exp is None else exp.experiment_id
        mlflow.set_experiment(experiment_id=exp_id)

    from .feature_engineering import FittedFeatures
    settings = {**(feature_engineering or {}), "problem_type": "classification",
                "target": target_column, "seed": random_seed}
    for aid, is_base in plan:
        if cancelled is not None and cancelled.is_set():
            from .trainer import TrainingCancelledError
            raise TrainingCancelledError("Classification cancelled")
        if progress:
            progress("Classification", 10 + 80 * len(results) // len(plan), aid)
        mt0 = time.perf_counter()
        best_params: dict[str, Any] = {}
        optuna_history: list[dict[str, Any]] = []
        optuna_error: str | None = None
        if optuna_enabled and not is_base and int(optuna_trials) >= 2:
            import optuna
            optuna.logging.set_verbosity(optuna.logging.WARNING)
            study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=random_seed))

            def _clf_obj(trial):
                if cancelled is not None and cancelled.is_set():
                    from .trainer import TrainingCancelledError
                    raise TrainingCancelledError("Classification cancelled during Optuna tuning")
                tp: dict[str, Any] = {}
                if aid == "logistic_regression":
                    tp["C"] = trial.suggest_float("C", 0.05, 10.0, log=True)
                elif aid == "decision_tree":
                    tp["max_depth"] = trial.suggest_int("max_depth", 2, 12)
                    tp["min_samples_leaf"] = trial.suggest_int("min_samples_leaf", 1, 10)
                elif aid == "random_forest":
                    tp["n_estimators"] = trial.suggest_int("n_estimators", 25, 100, step=15)
                    tp["max_depth"] = trial.suggest_int("max_depth", 3, 12)
                elif aid == "gradient_boosting":
                    tp["n_estimators"] = trial.suggest_int("n_estimators", 25, 100, step=15)
                    tp["max_depth"] = trial.suggest_int("max_depth", 2, 6)
                    tp["learning_rate"] = trial.suggest_float("learning_rate", 0.03, 0.2, log=True)
                elif aid == "knn":
                    tp["n_neighbors"] = trial.suggest_int("n_neighbors", 3, min(15, max(3, len(X_train) // 4)))
                elif aid == "svm":
                    tp["C"] = trial.suggest_float("C", 0.1, 10.0, log=True)
                else:
                    return 0.0
                sc = float(np.mean(_cv_f1_scores(aid, tp)))
                optuna_history.append({"number": trial.number, "params": tp, "score": round(sc, 4), "metric": "f1_weighted"})
                return sc

            if aid != "naive_bayes":
                try:
                    study.optimize(_clf_obj, n_trials=int(optuna_trials))
                    best_params = dict(study.best_params or {})
                except Exception as exc:
                    optuna_error = str(exc)
                    raise RuntimeError(f"Optuna tuning failed for '{aid}': {exc}") from exc

        pipe = Pipeline([
            ("prep", FittedFeatures(num_cols, cat_cols, prep_configs or {}, settings)),
            ("model", make_clf(aid, best_params)),
        ])
        cv_scores = _cv_f1_scores(aid, best_params)
        X_fit_final, y_fit_final = _resample_fold(X_train, y_train, random_seed)
        pipe.fit(X_fit_final, y_fit_final)
        # STRICT: evaluate candidates ONLY on X_val (X_holdout remains LOCKED!)
        y_pred = pipe.predict(X_val)
        y_prob = pipe.predict_proba(X_val) if hasattr(pipe, "predict_proba") else None

        avg = "weighted"
        metrics: dict[str, Any] = {
            "accuracy": round(float(accuracy_score(y_val, y_pred)), 4),
            "balanced_accuracy": round(float(balanced_accuracy_score(y_val, y_pred)), 4),
            "precision": round(float(precision_score(y_val, y_pred, average=avg, zero_division=0)), 4),
            "recall": round(float(recall_score(y_val, y_pred, average=avg, zero_division=0)), 4),
            "f1": round(float(f1_score(y_val, y_pred, average=avg, zero_division=0)), 4),
            "mcc": round(float(matthews_corrcoef(y_val, y_pred)), 4),
            "cv_f1_mean": round(float(np.mean(cv_scores)), 4),
            "cv_f1_std": round(float(np.std(cv_scores)), 4),
            "evaluation_partition": "validation",
        }
        if y_prob is not None:
            try:
                metrics["log_loss"] = round(float(log_loss(y_val, y_prob)), 4)
            except Exception:
                metrics["log_loss"] = None
            try:
                if is_binary:
                    metrics["roc_auc"] = round(float(roc_auc_score(y_val, y_prob[:, 1])), 4)
                    pos_label = pipe.classes_[1]
                    metrics["pr_auc"] = round(float(average_precision_score((y_val == pos_label).astype(int), y_prob[:, 1])), 4)
                else:
                    metrics["roc_auc"] = round(float(roc_auc_score(y_val, y_prob, multi_class="ovr")), 4)
                    metrics["pr_auc"] = None
            except Exception:
                metrics["roc_auc"] = None
                metrics["pr_auc"] = None
        cm = confusion_matrix(y_val, y_pred).tolist()
        # Genuine explainability computed strictly on validation slice X_exp_val (NEVER X_test!)
        explain_report = None
        if not is_base:
            from .explainability import compute_full_explainability
            explain_report = compute_full_explainability(
                estimator=pipe.named_steps["model"],
                preprocessor=pipe.named_steps["prep"],
                df_train_bg=X_exp_bg,
                df_val=X_exp_val,
                y_val=np.asarray(y_exp_val),
                original_features=feature_cols,
                problem_type="classification",
                n_repeats=3,
                max_background_samples=100,
                max_eval_samples=min(200, len(X_exp_val)),
                max_perm_samples=min(1000, len(X_exp_val)),
                max_local_samples=15,
                random_seed=random_seed + 999,
            )
        run_id = model_uri = None
        cand_artifact_path = ""
        if artifact_dir is not None:
            import pickle
            cand_file = Path(artifact_dir) / f"clf_{aid}.pkl"
            with open(cand_file, "wb") as f:
                pickle.dump({
                    "model": pipe.named_steps["model"],
                    "preprocessor": pipe.named_steps["prep"],
                    "feature_columns": feature_cols,
                    "target_column": target_column,
                    "problem_type": "classification",
                    "classes": pipe.classes_.tolist(),
                }, f)
            cand_artifact_path = str(cand_file)
        if mlflow_tracking_uri:
            with mlflow.start_run(experiment_id=exp_id, run_name=aid, nested=True, log_system_metrics=False) as child:
                run_id = child.info.run_id
                numeric_metrics = {
                    k: float(v)
                    for k, v in metrics.items()
                    if isinstance(v, (int, float)) and not isinstance(v, bool)
                }
                mlflow.log_metrics(numeric_metrics)
                mlflow.log_param("evaluation_partition", str(metrics.get("evaluation_partition", "validation")))
                if best_params:
                    mlflow.log_params({f"hp_{k}": v for k, v in best_params.items()})
                if optuna_history:
                    mlflow.log_param("optuna_trials", len(optuna_history))
                    mlflow.log_dict(optuna_history, "diagnostics/optuna_trials.json")
                mlflow.log_dict({"matrix": cm, "classes": pipe.classes_.tolist()}, "evaluation/confusion.json")
                mlflow.log_dict(settings, "features/configuration.json")
                if train_ref_path:
                    mlflow.log_artifact(train_ref_path, artifact_path="reference")
                if explain_report:
                    mlflow.log_dict(explain_report, "diagnostics/explainability.json")
                    if explain_report["methods"].get("shap", {}).get("status") == "available":
                        mlflow.log_dict(explain_report["methods"]["shap"], "diagnostics/shap.json")
                mlflow.log_dict({"predictions": pipe.predict(X_train).tolist(), "split": "training"},
                                "reference_predictions.json")
                model_uri = log_mlflow_pyfunc_model({
                    "model": pipe.named_steps["model"], "preprocessor": pipe.named_steps["prep"],
                    "feature_columns": feature_cols, "target_column": target_column,
                }, X_train.head(3).reset_index(drop=True))
        results.append({
            "algorithmId": aid,
            "runId": run_id, "pyfuncUri": model_uri,
            "artifactPath": cand_artifact_path,
            "trainReferencePath": train_ref_path,
            "hyperparameters": best_params,
            "optunaTrials": optuna_history,
            "explainability": explain_report,
            "featureImportances": explain_report["feature_importances"] if explain_report else [],
            "name": "Majority Class Baseline" if is_base else SUPPORTED_CLASSIFIERS[aid],
            "isBaseline": is_base,
            "metrics": metrics,
            "confusion_matrix": cm,
            "classes": pipe.classes_.tolist(),
            "durationMs": max(1, round((time.perf_counter() - mt0) * 1000)),
        })

    results.sort(key=lambda r: (1 if r["isBaseline"] else 0, -r["metrics"]["cv_f1_mean"]))
    for i, r in enumerate(results):
        r["rank"] = i + 1
    return {
        "problem_type": "classification",
        "is_binary": is_binary,
        "engine": "scikit-learn",
        "library_versions": get_library_versions(),
        "experiment_id": str(exp_id),
        "feature_columns": feature_cols,
        "validation_strategy": strategy,
        "cv_folds": eff_folds,
        "train_rows": int(len(X_train)),
        "val_rows": int(len(X_val)),
        "holdout_rows": int(len(X_holdout)),
        "evaluation_partition": "validation",
        "holdout_locked": True,
        "artifact_dir": str(artifact_dir) if artifact_dir is not None else "",
        "eval_holdout_path": eval_holdout_path,
        "train_reference_path": train_ref_path,
        "duration_ms": max(1, round((time.perf_counter() - t0) * 1000)),
        "models": results,
    }


def train_clustering_suite(
    df: pd.DataFrame,
    selected_columns: list[str] | None = None,
    excluded_columns: list[str] | None = None,
    algorithms: list[str] | None = None,
    n_clusters: int = 3,
    random_seed: int = 42,
    optuna_enabled: bool = False,
    optuna_trials: int = 6,
    prep_configs: dict[str, Any] | None = None,
    feature_engineering: dict[str, Any] | None = None,
    mlflow_tracking_uri: str | None = None,
    mlflow_experiment_name: str = "provai_clustering",
    artifact_dir: Path | None = None,
    cancel_event: threading.Event | None = None,
    progress_cb: Callable[[str, int, str], None] | None = None,
) -> dict[str, Any]:
    require_sklearn()

    def _check_cancel():
        if cancel_event is not None and cancel_event.is_set():
            from .trainer import TrainingCancelledError
            raise TrainingCancelledError("Clustering training cancelled by user.")

    t0 = time.perf_counter()
    try:
        from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans, MiniBatchKMeans
        from sklearn.mixture import GaussianMixture
    except ImportError as exc:
        raise RuntimeError(f"scikit-learn clustering modules unavailable in this OS environment: {exc}") from exc
    excluded = set(excluded_columns or [])
    feature_cols = [c for c in (selected_columns or list(df.columns)) if c in df.columns and c not in excluded]
    if not feature_cols:
        raise ValueError("No feature columns available for clustering.")
    num_cols = [c for c in feature_cols if pd.api.types.is_numeric_dtype(df[c])]
    cat_cols = [c for c in feature_cols if c not in num_cols]
    if prep_configs or feature_engineering:
        from .feature_engineering import FittedFeatures
        fe_settings = {**(feature_engineering or {}), "problem_type": "clustering", "seed": random_seed}
        preprocessor = FittedFeatures(num_cols, cat_cols, prep_configs or {}, fe_settings)
        X = preprocessor.fit_transform(df[feature_cols], None)
    else:
        preprocessor = build_column_transformer(num_cols, cat_cols)
        X = preprocessor.fit_transform(df[feature_cols])
    if len(X) < max(6, n_clusters + 2):
        raise ValueError("Dataset too small for clustering.")

    art_dir = Path(artifact_dir) if artifact_dir is not None else Path("data/artifacts") / f"cl_{int(time.time() * 1000)}"
    ref_dir = art_dir / "reference"
    ref_dir.mkdir(parents=True, exist_ok=True)
    train_ref_path = str(ref_dir / "train_ref.csv.gz")
    df[feature_cols].to_csv(train_ref_path, index=False, compression="gzip")

    requested = algorithms or ["kmeans", "minibatch_kmeans", "gmm", "agglomerative", "dbscan"]
    unsupported = [a for a in requested if a not in SUPPORTED_CLUSTERERS]
    if unsupported:
        raise ValueError(f"Unsupported clustering algorithm(s): {unsupported}.")

    def _fit_cluster(aid: str, p: dict[str, Any]):
        k_val = int(p.get("n_clusters", n_clusters))
        if aid == "kmeans":
            model = KMeans(n_clusters=k_val, random_state=random_seed, n_init="auto")
            return True, model, model.fit_predict(X)
        if aid == "minibatch_kmeans":
            model = MiniBatchKMeans(n_clusters=k_val, random_state=random_seed, n_init="auto")
            return True, model, model.fit_predict(X)
        if aid == "gmm":
            cov = str(p.get("covariance_type", "full"))
            model = GaussianMixture(n_components=k_val, covariance_type=cov, random_state=random_seed)
            return True, model, model.fit_predict(X)
        if aid == "agglomerative":
            linkage = str(p.get("linkage", "ward"))
            model = AgglomerativeClustering(n_clusters=k_val, linkage=linkage)
            return False, model, model.fit_predict(X)
        eps = float(p.get("eps", 0.8))
        min_samples = int(p.get("min_samples", 5))
        model = DBSCAN(eps=eps, min_samples=min_samples)
        return False, model, model.fit_predict(X)

    def _calc_sil(labels_arr: np.ndarray) -> float | None:
        uniq_nn = [l for l in set(labels_arr.tolist()) if l != -1]
        if len(uniq_nn) < 2:
            return None
        mask = labels_arr != -1
        if np.sum(mask) <= len(uniq_nn):
            return None
        return float(silhouette_score(X[mask], labels_arr[mask]))

    exp_id = ""
    if mlflow_tracking_uri:
        mlflow.set_tracking_uri(mlflow_tracking_uri)
        exp = mlflow.get_experiment_by_name(mlflow_experiment_name)
        exp_id = mlflow.create_experiment(mlflow_experiment_name) if exp is None else exp.experiment_id
        mlflow.set_experiment(experiment_id=exp_id)

    max_k = max(2, min(10, len(X) // 3))
    parent_run_id = ""
    run_context = (
        mlflow.start_run(experiment_id=exp_id, run_name=f"cluster_{len(feature_cols)}f", log_system_metrics=False)
        if mlflow_tracking_uri
        else nullcontext()
    )
    results = []
    with run_context as active_parent:
        if active_parent is not None:
            parent_run_id = active_parent.info.run_id
            mlflow.log_params({
                "n_clusters": int(n_clusters), "rows": int(len(X)),
                "feature_count": len(feature_cols), "optimization_metric": "silhouette",
                "optuna_enabled": bool(optuna_enabled),
            })

        sample_in = df[feature_cols].head(3).reset_index(drop=True)
        for idx_a, aid in enumerate(requested):
            _check_cancel()
            if progress_cb:
                progress_cb("Clustering", 10 + int((idx_a / max(1, len(requested))) * 80), f"Fitting {SUPPORTED_CLUSTERERS[aid]}")
            mt0 = time.perf_counter()
            best_params: dict[str, Any] = {}
            optuna_history: list[dict[str, Any]] = []
            if optuna_enabled and int(optuna_trials) >= 2:
                import optuna
                optuna.logging.set_verbosity(optuna.logging.WARNING)
                study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=random_seed))

                def _cl_obj(trial):
                    _check_cancel()
                    tp: dict[str, Any] = {}
                    if aid in ("kmeans", "minibatch_kmeans"):
                        tp["n_clusters"] = trial.suggest_int("n_clusters", 2, max_k)
                    elif aid == "gmm":
                        tp["n_clusters"] = trial.suggest_int("n_clusters", 2, max_k)
                        tp["covariance_type"] = trial.suggest_categorical("covariance_type", ["full", "tied", "diag", "spherical"])
                    elif aid == "agglomerative":
                        tp["n_clusters"] = trial.suggest_int("n_clusters", 2, max_k)
                        tp["linkage"] = trial.suggest_categorical("linkage", ["ward", "complete", "average"])
                    else:
                        tp["eps"] = trial.suggest_float("eps", 0.2, 2.5)
                        tp["min_samples"] = trial.suggest_int("min_samples", 3, max(3, min(12, len(X) // 10)))
                    try:
                        _, _, lbls = _fit_cluster(aid, tp)
                        s_val = _calc_sil(lbls)
                        sc = -1.0 if s_val is None else s_val
                    except Exception:
                        sc = -1.0
                    optuna_history.append({"number": trial.number, "params": tp, "score": round(float(sc), 4), "metric": "silhouette"})
                    return sc

                if aid in ("kmeans", "minibatch_kmeans", "gmm", "agglomerative"):
                    base_k = max(2, min(int(n_clusters), max_k))
                    study.enqueue_trial({"n_clusters": base_k})
                study.optimize(_cl_obj, n_trials=int(optuna_trials))
                if study.best_value > -1.0:
                    best_params = dict(study.best_params or {})

            supports_predict, fitted_model, labels = _fit_cluster(aid, best_params)

            uniq = set(labels.tolist())
            non_noise = [l for l in uniq if l != -1]
            noise_pct = round(float(np.mean(labels == -1) * 100.0), 2)
            dist = {str(k): int(np.sum(labels == k)) for k in sorted(uniq)}
            sil = db_idx = ch = None
            if len(non_noise) >= 2 and len(X) > len(non_noise):
                mask = labels != -1
                if np.sum(mask) > len(non_noise):
                    sil = round(float(silhouette_score(X[mask], labels[mask])), 4)
                    db_idx = round(float(davies_bouldin_score(X[mask], labels[mask])), 4)
                    ch = round(float(calinski_harabasz_score(X[mask], labels[mask])), 2)

            run_id = ""
            pyfunc_uri = None
            pyfunc_status = "not_logged" if not mlflow_tracking_uri else (
                "not_applicable_transductive" if not supports_predict else "logged"
            )
            if mlflow_tracking_uri:
                with mlflow.start_run(experiment_id=exp_id, run_name=aid, nested=True, log_system_metrics=False) as ch_run:
                    run_id = ch_run.info.run_id
                    num_m = {
                        k: float(v)
                        for k, v in {
                            "clusters_found": len(non_noise),
                            "noise_pct": noise_pct,
                            "silhouette": sil,
                            "davies_bouldin": db_idx,
                            "calinski_harabasz": ch,
                        }.items()
                        if v is not None
                    }
                    mlflow.log_metrics(num_m)
                    mlflow.log_params({
                        "supports_unseen_predict": supports_predict,
                        "pyfunc_status": pyfunc_status,
                        **{f"hp_{k}": v for k, v in best_params.items()},
                    })
                    if optuna_history:
                        mlflow.log_dict(optuna_history, "diagnostics/optuna_trials.json")
                    mlflow.log_dict(dist, "evaluation/cluster_distribution.json")
                    mlflow.log_artifact(train_ref_path, artifact_path="reference")
                    if supports_predict:
                        pyfunc_uri = log_mlflow_pyfunc_model({
                            "model": fitted_model,
                            "preprocessor": preprocessor,
                            "feature_columns": feature_cols,
                            "algorithm_id": aid,
                        }, sample_in)
                        pyfunc_status = "logged"

            results.append({
                "algorithmId": aid,
                "name": SUPPORTED_CLUSTERERS[aid],
                "supports_unseen_predict": supports_predict,
                "runId": run_id,
                "pyfuncUri": pyfunc_uri,
                "pyfuncStatus": pyfunc_status,
                "trainReferencePath": train_ref_path,
                "clusters_found": len(non_noise),
                "noise_pct": noise_pct,
                "silhouette": sil,
                "davies_bouldin": db_idx,
                "calinski_harabasz": ch,
                "cluster_distribution": dist,
                "hyperparameters": best_params,
                "optunaTrials": optuna_history,
                "optimization_metric": "silhouette",
                "durationMs": max(1, round((time.perf_counter() - mt0) * 1000)),
            })
        results.sort(key=lambda r: (r["silhouette"] if r["silhouette"] is not None else -999), reverse=True)

    return {
        "problem_type": "clustering",
        "engine": "scikit-learn",
        "library_versions": get_library_versions(),
        "experiment_id": str(exp_id),
        "parent_run_id": parent_run_id,
        "mlflow_enabled": bool(mlflow_tracking_uri),
        "feature_columns": feature_cols,
        "rows": int(len(X)),
        "optimization_metric": "silhouette",
        "optuna_enabled": bool(optuna_enabled),
        "artifact_dir": str(art_dir),
        "train_reference_path": train_ref_path,
        "duration_ms": max(1, round((time.perf_counter() - t0) * 1000)),
        "models": results,
    }


def train_anomaly_suite(
    df: pd.DataFrame,
    selected_columns: list[str] | None = None,
    excluded_columns: list[str] | None = None,
    algorithms: list[str] | None = None,
    contamination: float = 0.05,
    random_seed: int = 42,
    optuna_enabled: bool = False,
    optuna_trials: int = 6,
    label_column: str | None = None,
    optimization_metric: str | None = None,
    prep_configs: dict[str, Any] | None = None,
    feature_engineering: dict[str, Any] | None = None,
    mlflow_tracking_uri: str | None = None,
    mlflow_experiment_name: str = "provai_anomaly",
    artifact_dir: Path | None = None,
    cancel_event: threading.Event | None = None,
    progress_cb: Callable[[str, int, str], None] | None = None,
) -> dict[str, Any]:
    require_sklearn()

    def _check_cancel():
        if cancel_event is not None and cancel_event.is_set():
            from .trainer import TrainingCancelledError
            raise TrainingCancelledError("Anomaly detection training cancelled by user.")

    t0 = time.perf_counter()
    excluded = set(excluded_columns or [])
    if label_column:
        excluded.add(label_column)
    feature_cols = [c for c in (selected_columns or list(df.columns)) if c in df.columns and c not in excluded]
    if not feature_cols:
        raise ValueError("No feature columns available for anomaly detection.")
    num_cols = [c for c in feature_cols if pd.api.types.is_numeric_dtype(df[c])]
    cat_cols = [c for c in feature_cols if c not in num_cols]

    def _make_preprocessor():
        if prep_configs or feature_engineering:
            from .feature_engineering import FittedFeatures
            fe_settings = {**(feature_engineering or {}), "problem_type": "anomaly_detection", "seed": random_seed}
            return FittedFeatures(num_cols, cat_cols, prep_configs or {}, fe_settings), True
        return build_column_transformer(num_cols, cat_cols), False

    y_true: np.ndarray | None = None
    if label_column:
        if label_column not in df.columns:
            raise ValueError(f"Anomaly label column '{label_column}' not found.")
        raw_y = df[label_column]
        if pd.api.types.is_numeric_dtype(raw_y):
            vals = set(pd.Series(raw_y).dropna().unique().tolist())
            if vals.issubset({0, 1}):
                y_true = (raw_y.fillna(0).to_numpy(dtype=float) == 1).astype(int)
            elif vals.issubset({-1, 1}):
                y_true = (raw_y.fillna(1).to_numpy(dtype=float) == -1).astype(int)
            else:
                raise ValueError("Numeric label_column must contain binary labels ({0,1} where 1=anomaly, or {-1,1} where -1=anomaly).")
        else:
            norm = raw_y.astype(str).str.strip().str.lower()
            pos_tokens = {"1", "-1", "true", "yes", "anomaly", "outlier", "fraud", "abnormal"}
            y_true = norm.isin(pos_tokens).astype(int).to_numpy()
        if len(set(y_true.tolist())) < 2:
            raise ValueError("Ground-truth label_column must contain both normal and anomaly classes.")

    if y_true is not None:
        eff_metric = optimization_metric if optimization_metric in ("f1", "pr_auc") else "f1"
        objective_note = f"Supervised ground-truth evaluation using '{label_column}' ({eff_metric}) with separate fit/tune/eval partitions."
    else:
        if optimization_metric in ("f1", "pr_auc"):
            raise ValueError("Metric 'f1' or 'pr_auc' requires a ground-truth binary label_column.")
        eff_metric = "unsupervised_score_margin"
        objective_note = (
            "No ground-truth label_column supplied: optimizing standardized outlier separation margin "
            "(p95(score) - median(score)) / std(score) rather than fabricating F1/PR-AUC."
        )

    requested = algorithms or ["isolation_forest", "lof", "one_class_svm"]
    unsupported = [a for a in requested if a not in SUPPORTED_ANOMALY_MODELS]
    if unsupported:
        raise ValueError(f"Unsupported anomaly algorithm(s): {unsupported}.")

    # Separate fit / tune / eval partitions for labeled inductive anomaly training so
    # preprocessing, Optuna tuning, and final candidate evaluation NEVER share rows.
    preprocessor, is_fitted_fe = _make_preprocessor()
    full_prep, full_is_fe = _make_preprocessor()
    X = full_prep.fit_transform(df[feature_cols], None) if full_is_fe else full_prep.fit_transform(df[feature_cols])

    eval_split_active = False
    tune_split_active = False
    idx_fit = np.arange(len(df))
    idx_tune = np.arange(len(df))
    idx_ev = np.arange(len(df))
    if y_true is not None:
        min_cls = min(int(np.sum(y_true == 0)), int(np.sum(y_true == 1)))
        if len(df) >= 30 and min_cls >= 3:
            idx_dev, idx_ev = train_test_split(
                np.arange(len(df)), test_size=0.2, stratify=y_true, random_state=random_seed
            )
            min_dev_cls = min(int(np.sum(y_true[idx_dev] == 0)), int(np.sum(y_true[idx_dev] == 1)))
            if min_dev_cls >= 2 and len(idx_dev) >= 16:
                idx_fit, idx_tune = train_test_split(
                    idx_dev, test_size=0.25, stratify=y_true[idx_dev], random_state=random_seed + 17
                )
                eval_split_active = True
                tune_split_active = True
        if eval_split_active and tune_split_active:
            if is_fitted_fe:
                preprocessor.fit(df[feature_cols].iloc[idx_fit], None)
            else:
                preprocessor.fit(df[feature_cols].iloc[idx_fit])
            X_fit = preprocessor.transform(df[feature_cols].iloc[idx_fit])
            X_tune = preprocessor.transform(df[feature_cols].iloc[idx_tune])
            X_ev = preprocessor.transform(df[feature_cols].iloc[idx_ev])
            y_tune_a = y_true[idx_tune]
            y_ev_a = y_true[idx_ev]
        else:
            X_fit = X_tune = X_ev = X
            y_tune_a = y_ev_a = y_true
            objective_note = (
                f"Labeled dataset too small for independent 3-way fit/tune/eval split (rows={len(df)}, min_class={min_cls}); "
                "metrics are explicitly marked non-independent."
            )
    else:
        X_fit = X_tune = X_ev = X
        y_tune_a = y_ev_a = None

    art_dir = Path(artifact_dir) if artifact_dir is not None else Path("data/artifacts") / f"an_{int(time.time() * 1000)}"
    ref_dir = art_dir / "reference"
    ref_dir.mkdir(parents=True, exist_ok=True)
    train_ref_path = str(ref_dir / "train_ref.csv.gz")
    df[feature_cols].iloc[idx_fit].to_csv(train_ref_path, index=False, compression="gzip")

    def _fit_anom(aid: str, p: dict[str, Any], eval_target: str = "fit"):
        cont = float(p.get("contamination", contamination))
        if aid == "lof":
            n_nb = max(2, min(int(p.get("n_neighbors", 20)), len(X) - 1))
            model = LocalOutlierFactor(n_neighbors=n_nb, contamination=cont)
            preds = model.fit_predict(X)
            scores = -model.negative_outlier_factor_
            return False, model, preds, np.asarray(scores, dtype=float)
        X_src = X_fit if eval_split_active else X
        if eval_target == "tune" and tune_split_active:
            X_out = X_tune
        elif eval_target == "eval" and eval_split_active:
            X_out = X_ev
        else:
            X_out = X_src
        if aid == "isolation_forest":
            model = IsolationForest(
                contamination=cont,
                n_estimators=int(p.get("n_estimators", 100)),
                random_state=random_seed,
            )
            model.fit(X_src)
            preds = model.predict(X_out)
            scores = -model.decision_function(X_out)
            return True, model, preds, np.asarray(scores, dtype=float)
        nu_val = max(0.01, min(0.5, float(p.get("nu", cont))))
        gamma_val = p.get("gamma", "scale")
        model = OneClassSVM(nu=nu_val, gamma=gamma_val)
        model.fit(X_src)
        preds = model.predict(X_out)
        scores = -model.decision_function(X_out)
        return True, model, preds, np.asarray(scores, dtype=float)

    def _score_anom(preds: np.ndarray, scores: np.ndarray, y_ref: np.ndarray | None = None) -> tuple[float, dict[str, float | None]]:
        if y_ref is not None:
            y_pred_bin = (preds == -1).astype(int)
            f1_v = float(f1_score(y_ref, y_pred_bin, zero_division=0))
            pr_v = float(average_precision_score(y_ref, scores))
            prec_v = float(precision_score(y_ref, y_pred_bin, zero_division=0))
            rec_v = float(recall_score(y_ref, y_pred_bin, zero_division=0))
            extra: dict[str, float | None] = {
                "f1": round(f1_v, 4),
                "pr_auc": round(pr_v, 4),
                "precision": round(prec_v, 4),
                "recall": round(rec_v, 4),
            }
            return (pr_v if eff_metric == "pr_auc" else f1_v), extra
        std_s = float(np.std(scores))
        margin = float((np.percentile(scores, 95) - np.median(scores)) / std_s) if std_s > 1e-12 else 0.0
        return margin, {"unsupervised_score_margin": round(margin, 4)}

    def _log_anomaly_pyfunc(fitted_model, sample_in: pd.DataFrame, aid: str, prep_obj) -> str:
        from mlflow.models.signature import infer_signature

        class _AnomalyPyfunc(mlflow.pyfunc.PythonModel):
            def __init__(self, prep, model_obj, feats, algo_id):
                self._prep = prep
                self._model = model_obj
                self._features = list(feats)
                self._algo_id = algo_id

            def predict(self, context, model_input: pd.DataFrame, params=None):
                missing = [c for c in self._features if c not in model_input.columns]
                if missing:
                    raise ValueError(f"Missing required input feature(s): {', '.join(missing)}")
                Xt = self._prep.transform(model_input[self._features])
                pr = self._model.predict(Xt)
                sc = -self._model.decision_function(Xt)
                return pd.DataFrame({
                    "prediction": np.asarray(pr, dtype=int),
                    "anomaly_score": np.asarray(sc, dtype=float),
                })

        wrapper = _AnomalyPyfunc(prep_obj, fitted_model, feature_cols, aid)
        sample_out = wrapper.predict(None, sample_in)
        sig = infer_signature(sample_in, sample_out)
        info = mlflow.pyfunc.log_model(
            name="pyfunc_model",
            python_model=wrapper,
            signature=sig,
            input_example=sample_in,
        )
        loaded = mlflow.pyfunc.load_model(info.model_uri)
        _ = loaded.predict(sample_in)
        return info.model_uri

    exp_id = ""
    if mlflow_tracking_uri:
        mlflow.set_tracking_uri(mlflow_tracking_uri)
        exp = mlflow.get_experiment_by_name(mlflow_experiment_name)
        exp_id = mlflow.create_experiment(mlflow_experiment_name) if exp is None else exp.experiment_id
        mlflow.set_experiment(experiment_id=exp_id)

    parent_run_id = ""
    run_context = (
        mlflow.start_run(experiment_id=exp_id, run_name=f"anomaly_{len(feature_cols)}f", log_system_metrics=False)
        if mlflow_tracking_uri
        else nullcontext()
    )
    results = []
    with run_context as active_parent:
        if active_parent is not None:
            parent_run_id = active_parent.info.run_id
            mlflow.log_params({
                "contamination": float(contamination),
                "labeled_evaluation": y_true is not None,
                "label_column": label_column or "",
                "independent_split": bool(eval_split_active and tune_split_active),
                "optimization_metric": eff_metric,
                "optuna_enabled": bool(optuna_enabled),
            })

        sample_in = df[feature_cols].head(3).reset_index(drop=True)
        for idx_a, aid in enumerate(requested):
            _check_cancel()
            if progress_cb:
                progress_cb("Anomaly Detection", 10 + int((idx_a / max(1, len(requested))) * 80), f"Fitting {SUPPORTED_ANOMALY_MODELS[aid]}")
            mt0 = time.perf_counter()
            best_params: dict[str, Any] = {}
            optuna_history: list[dict[str, Any]] = []
            if optuna_enabled and int(optuna_trials) >= 2:
                import optuna
                optuna.logging.set_verbosity(optuna.logging.WARNING)
                study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=random_seed))

                def _an_obj(trial):
                    _check_cancel()
                    tp: dict[str, Any] = {}
                    if aid == "isolation_forest":
                        tp["contamination"] = trial.suggest_float("contamination", 0.01, 0.25)
                        tp["n_estimators"] = trial.suggest_int("n_estimators", 50, 200, step=25)
                    elif aid == "lof":
                        tp["n_neighbors"] = trial.suggest_int("n_neighbors", 5, max(6, min(35, len(X) // 3)))
                        tp["contamination"] = trial.suggest_float("contamination", 0.01, 0.25)
                    else:
                        tp["nu"] = trial.suggest_float("nu", 0.01, 0.35)
                        tp["gamma"] = trial.suggest_categorical("gamma", ["scale", "auto"])
                    # Score inductive models strictly on X_tune / y_tune (never on X_fit!)
                    use_tune = bool(tune_split_active and aid != "lof")
                    _, _, p_arr, s_arr = _fit_anom(aid, tp, eval_target="tune" if use_tune else "fit")
                    y_ref_tune = None if y_true is None else (y_tune_a if use_tune else y_true)
                    if y_ref_tune is not None and len(p_arr) != len(y_ref_tune):
                        raise ValueError(f"Anomaly Optuna length mismatch for '{aid}': preds={len(p_arr)} vs labels={len(y_ref_tune)}.")
                    sc, _ = _score_anom(p_arr, s_arr, y_ref_tune)
                    optuna_history.append({"number": trial.number, "params": tp, "score": round(float(sc), 4), "metric": eff_metric})
                    return sc

                study.optimize(_an_obj, n_trials=int(optuna_trials))
                best_params = dict(study.best_params or {})

            use_ho = bool(eval_split_active and aid != "lof")
            supports_predict, fitted_model, preds, scores = _fit_anom(aid, best_params, eval_target="eval" if use_ho else "fit")
            eval_y_ref = (y_ev_a if use_ho else y_true) if y_true is not None else None
            if eval_y_ref is not None and len(preds) != len(eval_y_ref):
                raise ValueError(f"Anomaly evaluation length mismatch for '{aid}': preds={len(preds)} vs labels={len(eval_y_ref)}.")
            obj_score, eval_metrics = _score_anom(preds, scores, eval_y_ref)
            if y_true is not None and not eval_split_active:
                eval_scope = "insufficient_for_independent_eval"
            elif use_ho:
                eval_scope = "independent_holdout"
            elif aid == "lof":
                eval_scope = "in_sample_transductive"
            else:
                eval_scope = "unsupervised_in_sample"
            ranking_comparable = (not eval_split_active) or (aid != "lof")
            if y_true is not None and not eval_split_active:
                ranking_comparable = False
            n_anom = int(np.sum(preds == -1))

            # Genuine fitting score distribution metadata for monitoring reference
            fit_scores = scores if not use_ho else -fitted_model.decision_function(X_fit)
            score_ref_stats = {
                "score_mean": round(float(np.mean(fit_scores)), 4),
                "score_std": round(float(np.std(fit_scores)), 4),
                "score_p95": round(float(np.percentile(fit_scores, 95)), 4),
                "evaluation_scope": eval_scope,
            }

            run_id = ""
            pyfunc_uri = None
            pyfunc_status = "not_logged" if not mlflow_tracking_uri else (
                "not_applicable_transductive" if not supports_predict else "logged"
            )
            active_prep = preprocessor if eval_split_active else full_prep
            if mlflow_tracking_uri:
                with mlflow.start_run(experiment_id=exp_id, run_name=aid, nested=True, log_system_metrics=False) as ch_run:
                    run_id = ch_run.info.run_id
                    mlflow.log_metrics({
                        "anomalies_detected": float(n_anom),
                        "anomaly_rate_pct": float(round((n_anom / max(1, len(preds))) * 100.0, 2)),
                        "score_mean": float(round(float(np.mean(scores)), 4)),
                        "score_p95": float(round(float(np.percentile(scores, 95)), 4)),
                        "objective_score": float(round(float(obj_score), 4)),
                        **{k: float(v) for k, v in eval_metrics.items() if isinstance(v, (int, float)) and not isinstance(v, bool)},
                    })
                    mlflow.log_params({
                        "supports_unseen_predict": supports_predict,
                        "pyfunc_status": pyfunc_status,
                        "evaluation_scope": eval_scope,
                        "optimization_metric": eff_metric,
                        **{f"hp_{k}": v for k, v in best_params.items()},
                    })
                    if optuna_history:
                        mlflow.log_dict(optuna_history, "diagnostics/optuna_trials.json")
                    mlflow.log_dict(score_ref_stats, "reference/score_distribution.json")
                    mlflow.log_artifact(train_ref_path, artifact_path="reference")
                    if supports_predict:
                        pyfunc_uri = _log_anomaly_pyfunc(fitted_model, sample_in, aid, active_prep)
                        pyfunc_status = "logged"

            entry: dict[str, Any] = {
                "algorithmId": aid,
                "name": SUPPORTED_ANOMALY_MODELS[aid],
                "supports_unseen_predict": supports_predict,
                "runId": run_id,
                "pyfuncUri": pyfunc_uri,
                "pyfuncStatus": pyfunc_status,
                "trainReferencePath": train_ref_path,
                "score_reference": score_ref_stats,
                "anomalies_detected": n_anom,
                "anomaly_rate_pct": round((n_anom / max(1, len(preds))) * 100.0, 2),
                "score_mean": round(float(np.mean(scores)), 4),
                "score_p95": round(float(np.percentile(scores, 95)), 4),
                "objective_score": round(float(obj_score), 4),
                "optimization_metric": eff_metric,
                "evaluation_scope": eval_scope,
                "ranking_comparable": ranking_comparable,
                "labeled_evaluation": y_true is not None,
                "metrics": eval_metrics,
                "hyperparameters": best_params,
                "optunaTrials": optuna_history,
                "durationMs": max(1, round((time.perf_counter() - mt0) * 1000)),
            }
            results.append(entry)
        results.sort(key=lambda r: (1 if r.get("ranking_comparable", True) else 0, r["objective_score"]), reverse=True)

    return {
        "problem_type": "anomaly_detection",
        "engine": "scikit-learn",
        "library_versions": get_library_versions(),
        "experiment_id": str(exp_id),
        "parent_run_id": parent_run_id,
        "mlflow_enabled": bool(mlflow_tracking_uri),
        "feature_columns": feature_cols,
        "rows": int(len(X)),
        "contamination": contamination,
        "labeled_evaluation": y_true is not None,
        "independent_split": bool(eval_split_active and tune_split_active),
        "label_column": label_column,
        "optimization_metric": eff_metric,
        "optimization_objective_note": objective_note,
        "optuna_enabled": bool(optuna_enabled),
        "artifact_dir": str(art_dir),
        "train_reference_path": train_ref_path,
        "duration_ms": max(1, round((time.perf_counter() - t0) * 1000)),
        "models": results,
    }


def log_mlflow_pyfunc_model(
    model_bundle: dict[str, Any],
    input_example: pd.DataFrame,
    artifact_path: str = "pyfunc_model",
) -> str | None:
    """
    Logs a genuine MLflow pyfunc model wrapping the fitted preprocessor + estimator
    (no holdout data included!) with inferred ModelSignature & input_example.
    """
    from mlflow.models.signature import infer_signature

    class _ProvAIPyfuncWrapper(mlflow.pyfunc.PythonModel):
        def __init__(self, bundle: dict[str, Any]):
            self._prep = bundle["preprocessor"]
            self._model = bundle["model"]
            self._features = list(bundle["feature_columns"])

        def predict(self, context, model_input: pd.DataFrame, params=None):
            missing = [c for c in self._features if c not in model_input.columns]
            if missing:
                raise ValueError(f"Missing required input feature(s): {', '.join(missing)}")
            X = self._prep.transform(model_input[self._features])
            labels = self._model.predict(X)
            if hasattr(self._model, "predict_proba"):
                probabilities = self._model.predict_proba(X)
                return pd.DataFrame({"label": labels, **{
                    f"probability_{label}": probabilities[:, i]
                    for i, label in enumerate(self._model.classes_)
                }})
            return labels

    # Explicitly strip any holdout keys if caller passed them
    clean_bundle = {
        "preprocessor": model_bundle["preprocessor"],
        "model": model_bundle["model"],
        "feature_columns": list(model_bundle["feature_columns"]),
        "target_column": model_bundle.get("target_column", ""),
        "algorithm_id": model_bundle.get("algorithm_id", ""),
    }
    wrapper = _ProvAIPyfuncWrapper(clean_bundle)
    sample_pred = wrapper.predict(None, input_example)
    sig = infer_signature(input_example, sample_pred)
    info = mlflow.pyfunc.log_model(
        name=artifact_path,
        python_model=wrapper,
        signature=sig,
        input_example=input_example,
    )
    loaded = mlflow.pyfunc.load_model(info.model_uri)
    check = loaded.predict(input_example)
    if loaded.metadata.get_input_schema() != sig.inputs or loaded.metadata.get_output_schema() != sig.outputs:
        raise ValueError("MLflow signature changed on reload")
    if isinstance(sample_pred, pd.DataFrame):
        pd.testing.assert_frame_equal(check, sample_pred, check_exact=False)
    elif np.issubdtype(np.asarray(sample_pred).dtype, np.number):
        np.testing.assert_allclose(check, sample_pred, rtol=1e-6, atol=1e-8)
    else:
        np.testing.assert_array_equal(check, sample_pred)
    return info.model_uri


def compute_sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()
