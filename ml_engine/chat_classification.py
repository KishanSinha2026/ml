"""Classification candidates for the automatic Chat workflow."""
from pathlib import Path

import mlflow
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import train_test_split

from .trainer import _FoldPreprocessor, save_artifact, TrainingCancelledError


def train_classifiers(df, req, directory, tracking_uri, progress, cancelled):
    target = req.target_column
    data = df.dropna(subset=[target]).drop_duplicates()
    features = [c for c in data if c != target and c not in req.excluded_columns]
    counts = data[target].value_counts()
    if not features or len(counts) < 2 or counts.min() < 5 or len(data) < 20:
        raise ValueError("Classification needs features, 20 distinct rows and at least five examples per class.")
    progress("Split", 12, "Stratifying training, validation and locked test rows")
    dev, test = train_test_split(data, test_size=0.2, stratify=data[target], random_state=req.random_seed)
    train, val = train_test_split(dev, test_size=0.25, stratify=dev[target], random_state=req.random_seed)
    numeric = train[features].select_dtypes(include="number").columns.tolist()
    prep = _FoldPreprocessor(numeric, [c for c in features if c not in numeric], req.prep_configs).fit(train)
    x, xv = prep.transform(train), prep.transform(val)

    registry = {
        "logistic_regression": ("Logistic regression", LogisticRegression(max_iter=500, class_weight="balanced")),
        "random_forest": ("Random forest", RandomForestClassifier(n_estimators=80, max_depth=req.tree_max_depth,
                                                                   class_weight="balanced", random_state=req.random_seed)),
        "gradient_boosting": ("Gradient boosting", GradientBoostingClassifier(n_estimators=80, max_depth=max(2, min(6, req.tree_max_depth)),
                                                                              random_state=req.random_seed)),
    }
    requested = [a for a in (req.algorithms or []) if a in registry]
    candidates = [registry[a] for a in requested] if requested else [registry["logistic_regression"], registry["random_forest"]]

    scores = []
    mlflow.set_tracking_uri(tracking_uri)
    experiment = mlflow.set_experiment("provai_classification_" + req.table_name)
    out_dir = Path(directory)
    with mlflow.start_run(experiment_id=experiment.experiment_id, run_name=req.run_label) as run:
        for i, (name, model) in enumerate(candidates):
            if cancelled.is_set():
                raise TrainingCancelledError("Cancelled")
            progress("Training", 25 + i * int(60 / max(1, len(candidates))), name)
            model.fit(x, train[target])
            score = float(balanced_accuracy_score(val[target], model.predict(xv)))
            scores.append(score)
            mlflow.log_metric(f"val_balanced_acc_{i}_{name.lower().replace(' ', '_')}", score)
            progress("Validation", 35 + i * int(60 / max(1, len(candidates))), f"{name}: balanced accuracy {score:.2%}")
        if cancelled.is_set():
            raise TrainingCancelledError("Cancelled")
        name, best = candidates[scores.index(max(scores))]
        test_pred = best.predict(prep.transform(test))
        accuracy = float(accuracy_score(test[target], test_pred))
        f1 = float(f1_score(test[target], test_pred, average="weighted"))

        # Strict holdout separation: NEVER store holdout_df/holdout_y inside serving artifact!
        path = save_artifact(
            dict(
                preprocessor=prep,
                model=best,
                feature_columns=features,
                target_column=target,
                problem_type="classification",
            ),
            out_dir / "best.pkl",
        )
        save_artifact(
            dict(holdout_df=test[features], holdout_y=test[target].to_numpy()),
            out_dir / "eval" / "holdout.pkl",
        )
        mlflow.log_params({"target": target, "winner": name, "engine": "scikit-learn", "candidates": ",".join(n for n, _ in candidates)})
        mlflow.log_metrics({"test_accuracy": accuracy, "test_f1_weighted": f1})
        mlflow.log_artifact(path, artifact_path="model")
        progress("Completed", 100, f"{name} won. Test accuracy: {accuracy:.2%}, F1: {f1:.3f}")
        return {
            "classification": {
                "winner": name,
                "accuracy": accuracy,
                "f1": f1,
                "engine": "scikit-learn",
                "run_id": run.info.run_id,
                "validation": {n: v for (n, _), v in zip(candidates, scores)},
                "artifact": path,
            }
        }
