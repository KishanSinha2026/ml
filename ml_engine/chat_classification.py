"""Classification candidates for the automatic Chat workflow."""
import mlflow

from .sklearn_engine import train_classification_suite


def train_classifiers(df, req, directory, tracking_uri, progress, cancelled):
    """Use the same stratified candidate pipeline for Chat and API training."""
    mlflow.set_tracking_uri(tracking_uri)
    experiment = mlflow.set_experiment("provai_classification_" + req.table_name)
    with mlflow.start_run(experiment_id=experiment.experiment_id, run_name=req.run_label,
                          log_system_metrics=False) as parent:
        results = train_classification_suite(
            df, req.target_column, req.selected_columns, req.excluded_columns,
            req.algorithms, req.cv_folds, req.test_size, req.random_seed,
            tracking_uri, experiment.name, req.feature_engineering, req.prep_configs,
            cancelled, progress, artifact_dir=directory,
            validation_strategy=getattr(req, "validation_strategy", "stratified_kfold"),
            group_column=getattr(req, "group_column", ""),
            time_column=getattr(req, "time_column", ""),
            n_repeats=getattr(req, "n_repeats", 2),
            val_size=getattr(req, "val_size", None),
            shuffle_split=getattr(req, "shuffle_split", True),
            optuna_enabled=getattr(req, "optuna_enabled", False),
            optuna_trials=getattr(req, "optuna_trials", 6),
            source_namespace=f"{getattr(req, 'connection_id', '')}:{getattr(req, 'schema_name', 'main') or 'main'}:{getattr(req, 'table_name', '')}",
            imbalance_method=getattr(req, "imbalance_method", "none"),
        )
        winner = results["models"][0]
        results.update(parent_run_id=parent.info.run_id, mlflow_enabled=True, classification={
            "winner": winner["name"], "engine": results["engine"], "run_id": winner["runId"],
            "accuracy": winner["metrics"]["accuracy"], "f1": winner["metrics"]["f1"],
            "validation": {m["name"]: m["metrics"]["cv_f1_mean"] for m in results["models"]},
        })
        mlflow.log_params({"winner": winner["name"], "target": req.target_column})
        return results
