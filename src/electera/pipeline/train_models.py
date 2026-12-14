"""
Pipeline 2: Model Training and Evaluation
=========================================
This module handles model training, evaluation, and comparison for the election modeling project.
"""

import os
import re
import shutil
import tempfile
from datetime import datetime

import mlflow
import mlflow.sklearn
import pandas as pd
from loguru import logger
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

from electera.components.data_processing.data_loader import DataLoader, DataUtils
from assets.delta_pred_features import CHAMPION_FEATURES_EXTENDED
from electera.components.modelling.tabular_foundation_model import (
    FoundationTabularModel,
)
from electera.components.modelling.benchmark_models import BenchmarkModels

from electera.components.modelling.boosting.boosting import BoostingModel
from electera.components.modelling.data_split_pl import get_Xy_pl
from electera.components.modelling.evaluation import ModelEvaluator
from electera.components.modelling.meta_booster import (
    MetaBooster,
    # MetaBoosterMultipleElections,
)
from electera.components.utils.config import TrainModelsConfig
from electera.components.utils.read_config import ConfigReader


class ElectionModelTrainer:
    """Class to handle model training and evaluation pipeline"""

    def __init__(self):
        self.config = ConfigReader._read_config(
            "../config/train_models.json", TrainModelsConfig
        )
        self.models = {}
        self.results = {}
        self.predictions = {}
        self.model_data = {}
        self.input_examples = {}

    def _find_saved_model(
        self, model_name: str, model_dir_path: str = "output/models/"
    ):
        fs = DataUtils._create_fs() if DataUtils._detect_s3(model_dir_path) else None
        for ext in [".joblib", ".pkl"]:
            cand = (
                f"{model_dir_path.rstrip('/')}/{model_name}{ext}"
                if DataUtils._detect_s3(model_dir_path)
                else os.path.join(model_dir_path, f"{model_name}{ext}")
            )
            if DataUtils._exists(cand, fs=fs):
                return cand
        return None

    def data_processing(
        self, data, var, feature_groups=["rank", "inscrits", "type", "geo"]
    ):
        logger.info("Preparing data splits...")
        container_names = (
            "X_train",
            "X_val",
            "X_test",
            "y_train",
            "y_val",
            "y_test",
            "y_prev",
            "meta_train",
            "meta_val",
            "meta_test",
        )
        self.feature_names = {}

        # Same as backtesting
        values = get_Xy_pl(
            data,
            vote_variable=f"pvote{var}",
            year=2022,
            election_type="presidentiel",
            predict_delta=self.config.predict_delta,
            predict_perc=self.config.predict_perc,
            selected_groups=[],
            selected_features=CHAMPION_FEATURES_EXTENDED,
            split_method_way="random",
        )
        for name, value in zip(container_names, values):
            setattr(self, name, value)

        self.feature_names = self.X_train.columns.tolist()
        logger.info(
            f"Data prepared: Train {self.X_train.shape}, Test {self.X_test.shape}"
        )

    def compare_models(self):
        logger.info("Comparing models...")
        model_names = []
        mse_scores = []
        mae_scores = []
        r2_scores = []

        for model_name, results in self.results.items():
            model_names.append(model_name)
            mse_scores.append(results["mse"])
            mae_scores.append(results["mae"])
            r2_scores.append(results["r2"])

        comparison_df = pd.DataFrame(
            {
                "Model": model_names,
                "MSE": mse_scores,
                "MAE": mae_scores,
                "R²": r2_scores,
            }
        )
        config = getattr(self, "config", None)
        dataset_path = getattr(config, "dataset_path", "") if config else ""
        if not DataUtils._detect_s3(dataset_path):
            os.makedirs("data", exist_ok=True)
            comparison_df.to_csv("data/comp_table.csv")
        return comparison_df

    def save_results(self, experiment_name=None):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        if experiment_name is None:
            experiment_name = f"pipeline_train_models_{timestamp}"

        mlflow.set_experiment(experiment_name)
        logger.info(f"Starting MLflow experiment: {experiment_name}")

        for model_name, model in self.models.items():
            with mlflow.start_run(run_name=f"{model_name}_{timestamp}"):
                if hasattr(self, "config") and self.config is not None:
                    for key, value in self.config.model_dump().items():
                        mlflow.log_param(f"config_{key}", str(value)[:500])

                self._log_model_to_mlflow(model_name, model)
                mlflow.log_param("timestamp", timestamp)
                mlflow.log_param("model_name", model_name)
                mlflow.set_tag("experiment_type", "model_training")
                mlflow.set_tag("framework", "xgboost_nested_cv")

    def _log_model_to_mlflow(self, model_name: str, model) -> None:
        model_name_safe = re.sub(r"[:\s]", "_", model_name)
        model_results = self.results.get(model_name, {})
        model_preds = self.predictions.get(model_name, {})

        mlflow.sklearn.log_model(
            model,
            name=model_name_safe,
            registered_model_name=model_name_safe,
        )

        for metric_name, metric_value in model_results.items():
            if metric_name == "predictions":
                continue
            if isinstance(metric_value, (int, float)):
                mlflow.log_metric(f"{metric_name}_{model_name}", float(metric_value))

        artifacts_dir = tempfile.mkdtemp()
        pred_path = os.path.join(artifacts_dir, "predictions.csv")
        model_preds.to_csv(pred_path)
        mlflow.log_artifact(pred_path, artifact_path=f"{model_name_safe}/artifacts")
        shutil.rmtree(artifacts_dir, ignore_errors=True)


def run():
    trainer = ElectionModelTrainer()
    data = DataLoader.load_dataset(trainer.config.dataset_path, engine="polars")

    is_s3 = DataUtils._detect_s3(trainer.config.dataset_path)
    if is_s3:
        s3_base = (
            trainer.config.dataset_path.split("derived/")[0]
            if "derived/" in trainer.config.dataset_path
            else trainer.config.dataset_path.rsplit("/", 1)[0] + "/"
        )
        model_dir_path = f"{s3_base}output/models/"
    else:
        model_dir_path = "output/models/"
        os.makedirs(model_dir_path, exist_ok=True)

    def _save_model_file(m, m_name):
        fpath = (
            f"{model_dir_path}{m_name}.joblib"
            if is_s3
            else os.path.join(model_dir_path, f"{m_name}.joblib")
        )
        DataLoader.dump_joblib(m, fpath, compress="lzma")

    use_gpu = getattr(trainer.config, "use_gpu", False)

    for var in trainer.config.vote_variable:
        for feature_groups in [
            ["champion_features"],
        ]:
            feature_groups_str = "_".join(feature_groups)
            logger.info(f"Running for variable: {var} | features: {feature_groups_str}")

            # A random split on all election/communes pairs
            trainer.data_processing(data, var, feature_groups)

            # 1. Trivial Model 1
            if "trivial_1" in trainer.config.models:
                model_name = f"trivial_1_{var}_{feature_groups_str}"
                saved_path = trainer._find_saved_model(model_name, model_dir_path)
                if saved_path:
                    model = DataLoader.load_joblib(saved_path)
                    trainer.models[model_name] = model
                    y_1 = trainer.y_prev.fillna(trainer.y_prev.mean())
                else:
                    bm = BenchmarkModels()
                    y_1 = bm.train_trivial_1(trainer.y_prev, trainer.y_test)
                    model = bm.get_model()
                    trainer.models[model_name] = model
                    _save_model_file(model, model_name)

                trainer.results[model_name] = ModelEvaluator.evaluate(
                    trainer.y_test, y_1, model_name, extended=True
                )
                trainer.predictions[model_name] = pd.concat(
                    [trainer.y_test, y_1], axis=1
                )

            # 2. Tabular foundation models
            if "foundation_model" in trainer.config.models:
                model_name = f"foundation_model_{var}_{feature_groups_str}"
                saved_path = trainer._find_saved_model(model_name, model_dir_path)
                if saved_path:
                    model = DataLoader.load_joblib(saved_path)
                    trainer.models[model_name] = model
                    preds = model.infer(trainer.X_test)
                else:
                    model = FoundationTabularModel()
                    model.train(
                        trainer.X_train,
                        trainer.y_train,
                    )
                    preds = model.infer(trainer.X_test)
                    model = model.get_model()
                    trainer.models[model_name] = model
                    _save_model_file(model, model_name)

                trainer.results[model_name] = ModelEvaluator.evaluate(
                    trainer.y_test, preds, model_name, extended=True
                )
                trainer.predictions[model_name] = pd.concat(
                    [trainer.y_test, pd.Series(preds)], axis=1
                )

            # 2. Linear Regression
            if "linear_reg" in trainer.config.models:
                model_name = f"linear_regression_{var}_{feature_groups_str}"
                saved_path = trainer._find_saved_model(model_name, model_dir_path)
                if saved_path:
                    model = DataLoader.load_joblib(saved_path)
                    trainer.models[model_name] = model
                    y_3 = model.infer(trainer.X_test)
                else:
                    bm = BenchmarkModels()
                    y_3 = bm.train_linear_model(
                        trainer.X_train,
                        trainer.y_train,
                        trainer.X_test,
                        linear_model=LinearRegression,
                    )
                    model = bm.get_model()
                    trainer.models[model_name] = model
                    _save_model_file(model, model_name)

                trainer.results[model_name] = ModelEvaluator.evaluate(
                    trainer.y_test, y_3, model_name, extended=True
                )
                trainer.predictions[model_name] = pd.concat(
                    [trainer.y_test, pd.Series(y_3.ravel())], axis=1
                )

            # 3. Boosting via Nested Cross-Validation & Optuna
            if "boosting" in trainer.config.models:
                std_model_name = f"xgboost_nested_cv_{var}_{feature_groups_str}"
                saved_path = trainer._find_saved_model(std_model_name, model_dir_path)

                if saved_path:
                    logger.info(
                        f"Model '{std_model_name}' already exists. Skipping computation."
                    )
                    model = DataLoader.load_joblib(saved_path)
                    trainer.models[std_model_name] = model
                    preds = model.infer(trainer.X_test)
                else:
                    logger.info(
                        f"Running Nested CV and Optuna optimization for {std_model_name}..."
                    )
                    model = BoostingModel()
                    model.train(
                        trainer.X_train, trainer.y_train, trainer.X_val, trainer.y_val
                    )
                    trainer.models[std_model_name] = model
                    _save_model_file(model, std_model_name)
                    preds = model.infer(trainer.X_test)

                trainer.results[std_model_name] = ModelEvaluator.evaluate(
                    trainer.y_test, preds, std_model_name, extended=True
                )
                trainer.predictions[std_model_name] = pd.concat(
                    [trainer.y_test, pd.Series(preds, index=trainer.y_test.index)],
                    axis=1,
                )

            # 4. Meta Boosting
            if "meta_boosting" in trainer.config.models:
                model_name = f"meta_booster_{var}_{feature_groups_str}"
                saved_path = trainer._find_saved_model(model_name, model_dir_path)
                if saved_path:
                    meta_booster = DataLoader.load_joblib(saved_path)
                    trainer.models[model_name] = meta_booster
                    y_pred = meta_booster.predict(trainer.X_test)
                else:
                    meta_booster = MetaBooster(
                        method="xgboost",
                        objective_metric=mean_squared_error,
                        weighting="log",
                        n_splits_outer=10,
                        n_splits_inner=10,
                        n_trials=10,
                        use_gpu=use_gpu,
                    )
                    meta_booster.train(
                        trainer.X_train, trainer.y_train, use_feature_selection=False
                    )
                    trainer.models[model_name] = meta_booster
                    _save_model_file(meta_booster, model_name)
                    y_pred = meta_booster.infer(trainer.X_test)

                trainer.results[model_name] = ModelEvaluator.evaluate(
                    trainer.y_test, y_pred, model_name, extended=True
                )
                trainer.predictions[model_name] = pd.concat(
                    [trainer.y_test, pd.Series(y_pred)], axis=1
                )

        comparison_df = trainer.compare_models()
        logger.success("\nModel Comparison:")
        logger.info(comparison_df.to_string(index=False))

        if trainer.config.use_MLFlow:
            trainer.save_results()

    return trainer


if __name__ == "__main__":
    trainer = run()
