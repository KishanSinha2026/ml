"""Classification candidates for the automatic Chat workflow."""
import mlflow
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score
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
    candidates = [
        ("Logistic regression", LogisticRegression(max_iter=500, class_weight="balanced")),
        ("Random forest", RandomForestClassifier(n_estimators=80, max_depth=req.tree_max_depth,
                                                 class_weight="balanced", random_state=req.random_seed)),
    ]
    scores = []
    mlflow.set_tracking_uri(tracking_uri)
    experiment = mlflow.set_experiment("provai_classification_" + req.table_name)
    with mlflow.start_run(experiment_id=experiment.experiment_id, run_name=req.run_label) as run:
        for i, (name, model) in enumerate(candidates):
            if cancelled.is_set():
                raise TrainingCancelledError("Cancelled")
            progress("Training", 25 + i * 35, name)
            model.fit(x, train[target])
            score = float(balanced_accuracy_score(val[target], model.predict(xv)))
            scores.append(score)
            mlflow.log_metric("validation_balanced_accuracy_" + str(i), score)
            progress("Validation", 45 + i * 35, f"{name}: balanced accuracy {score:.2%}")
        if cancelled.is_set():
            raise TrainingCancelledError("Cancelled")
        name, best = candidates[scores.index(max(scores))]
        accuracy = float(accuracy_score(test[target], best.predict(prep.transform(test))))
        path = save_artifact(dict(preprocessor=prep, model=best, feature_columns=features,
                                  target_column=target, problem_type="classification",
                                  holdout_df=test[features], holdout_y=test[target].to_numpy()), directory / "best.pkl")
        mlflow.log_params({"target": target, "winner": name})
        mlflow.log_metric("test_accuracy", accuracy)
        mlflow.log_artifact(path, artifact_path="model")
        progress("Completed", 100, f"{name} won. Test accuracy: {accuracy:.2%}")
        return {"classification": {"winner": name, "accuracy": accuracy, "run_id": run.info.run_id,
                                    "validation": {n: v for (n, _), v in zip(candidates, scores)},
                                    "artifact": path}}

