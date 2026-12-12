from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import (
    StratifiedGroupKFold,
    RandomizedSearchCV,
)
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from xgboost import XGBClassifier

from experiments.cv.base_cv import BaseCVExperiment
from alz_prog_net.eval import evaluate_model


@dataclass
class TraditionalMLExperiment(BaseCVExperiment):

    # One model configuration per experiment instance.
    model_config: dict = field(default_factory=dict)

    # ---------------------------------------------------------
    # Initialization
    # ---------------------------------------------------------

    def __post_init__(self):

        super().__post_init__()

        if not self.model_config:
            raise ValueError("model_config must be provided.")

        required = {
            "name",
            "model_type",
            "search",
            "preprocessing",
            "model_params",
        }

        missing = required - self.model_config.keys()

        if missing:
            raise ValueError(
                f"Missing model configuration keys: {missing}"
            )

        if self.model_config["model_type"] not in {
            "lr", "rf", "xgb"
        }:
            raise ValueError(
                f"Unsupported model type: "
                f"{self.model_config['model_type']}"
            )

        self.model_dir.mkdir(parents=True, exist_ok=True)

    @property
    def name(self):
        return self.model_config["name"]

    # ---------------------------------------------------------
    # Outer CV
    # ---------------------------------------------------------

    def get_cv_splitter(self):

        return StratifiedGroupKFold(
            n_splits=self.n_splits,
            shuffle=True,
            random_state=self.random_state,
        )

    # ---------------------------------------------------------
    # Preprocessing
    # ---------------------------------------------------------

    def preprocess_fold(
        self,
        X_train_raw,
        X_val_raw,
        fold,
        fit: bool = True,
    ):
        """
        Do not fit or load standalone preprocessing here.

        Preprocessing is embedded inside each horizon's saved
        sklearn Pipeline and is applied automatically during
        fit() and predict_proba().
        """

        return X_train_raw, X_val_raw

    def build_preprocessing_pipeline(self):

        preprocessing_config = self.model_config[
            "preprocessing"
        ]

        steps = [
            (
                "imputer",
                SimpleImputer(
                    strategy=preprocessing_config["imputer"]
                ),
            )
        ]

        # LR is sensitive to feature scaling.
        # Tree-based models do not require scaling.
        if self.model_config["model_type"] == "lr":

            scaling = preprocessing_config["scaling"]

            if scaling == "min-max":
                scaler = MinMaxScaler()

            elif scaling == "standard":
                scaler = StandardScaler()

            else:
                raise ValueError(
                    f"Unknown scaling method: {scaling}"
                )

            steps.append(("scaler", scaler))

        return Pipeline(steps)

    # ---------------------------------------------------------
    # Target preparation
    # ---------------------------------------------------------

    def prepare_targets(
        self,
        y_train_raw,
        y_val_raw,
    ):
        """
        Expected final target shape:

            (samples, horizons, classes)

        Targets are one-hot encoded.
        """

        y_train = {
            "predictions": np.stack(y_train_raw[:, 0])
        }

        y_val = {
            "predictions": np.stack(y_val_raw[:, 0])
        }

        return y_train, y_val

    # ---------------------------------------------------------
    # Estimator construction
    # ---------------------------------------------------------

    def build_estimator(self, n_classes):

        model_type = self.model_config["model_type"]

        if model_type == "lr":

            return LogisticRegression(
                max_iter=3000,
                random_state=self.random_state,
            )

        elif model_type == "rf":

            return RandomForestClassifier(
                random_state=self.random_state,

                # Avoid nested parallelism with RandomizedSearchCV.
                n_jobs=1,
            )

        elif model_type == "xgb":

            return XGBClassifier(
                objective="multi:softprob",
                num_class=n_classes,
                eval_metric="mlogloss",
                random_state=self.random_state,
                n_jobs=1,
                verbosity=0,
            )

        raise ValueError(
            f"Unknown model type: {model_type}"
        )

    # ---------------------------------------------------------
    # Complete sklearn pipeline
    # ---------------------------------------------------------

    def build_pipeline(self, n_classes):

        return Pipeline([
            (
                "preprocessing",
                self.build_preprocessing_pipeline(),
            ),
            (
                "classifier",
                self.build_estimator(n_classes),
            ),
        ])

    # ---------------------------------------------------------
    # Hyperparameter distributions
    # ---------------------------------------------------------

    def get_param_distributions(self):

        return {
            f"classifier__{key}": values

            for key, values in
            self.model_config["model_params"].items()
        }

    # ---------------------------------------------------------
    # Inner CV
    # ---------------------------------------------------------

    def get_inner_splits(
        self,
        X_train,
        y_train,
        groups_train,
    ):

        search_config = self.model_config["search"]

        splitter = StratifiedGroupKFold(
            n_splits=search_config["n_splits"],
            shuffle=True,
            random_state=search_config["random_state"],
        )

        # Precompute splits for the current horizon.
        # RandomizedSearchCV receives these fixed splits.
        return list(
            splitter.split(
                X_train,
                y_train,
                groups_train,
            )
        )

    # ---------------------------------------------------------
    # Hyperparameter search
    # ---------------------------------------------------------

    def run_random_search(
        self,
        X_train,
        y_train,
        groups_train,
        n_classes,
        horizon_name,
    ):

        search_config = self.model_config["search"]

        pipeline = self.build_pipeline(n_classes)

        inner_splits = self.get_inner_splits(
            X_train,
            y_train,
            groups_train,
        )

        search = RandomizedSearchCV(
            estimator=pipeline,

            param_distributions=self.get_param_distributions(),

            n_iter=search_config["n_iter"],

            scoring=search_config["scoring"],

            cv=inner_splits,

            random_state=search_config["random_state"],

            n_jobs=search_config["n_jobs"],

            refit=search_config["refit"],

            verbose=0,

            return_train_score=True,

            error_score="raise",
        )

        search.fit(
            X_train,
            y_train,
        )

        if search.best_estimator_ is None:
            raise RuntimeError(
                f"No fitted estimator for {horizon_name}"
            )

        return search

    # ---------------------------------------------------------
    # Save model
    # ---------------------------------------------------------

    def save_model(
        self,
        model,
        fold,
        horizon_name,
    ):

        model_path = self._get_model_path(fold, horizon_name)

        joblib.dump(model, model_path)

        return model_path

    # ---------------------------------------------------------
    # Save preprocessing
    # ---------------------------------------------------------

    def save_preprocessing(
        self,
        model,
        fold,
        horizon_name,
    ):

        preprocessing = model.named_steps[
            "preprocessing"
        ]

        self.save_preprocessing_pipeline(
            preprocessing,
            fold,
            suffix=horizon_name,
        )

    # ---------------------------------------------------------
    # Training
    # ---------------------------------------------------------

    def train_fold(
        self,
        X_train,
        y_train,
        X_val,
        y_val,
        fold,
        groups_train,
    ):

        y_train_all = y_train["predictions"]

        n_samples, n_horizons, n_classes = (
            y_train_all.shape
        )

        horizon_configs = self.config["horizons"]

        if len(horizon_configs) != n_horizons:
            raise ValueError(
                "Configured horizons do not match "
                "the target horizon dimension."
            )

        models = {}

        training_info = {
            "model_type": self.model_config["model_type"],
            "model_name": self.name,
            "model_search": {},
        }

        # One independent classifier per horizon.
        for horizon_name, horizon_idx in (
            horizon_configs.items()
        ):

            print(
                f"\n{self.name.upper()} | "
                f"Fold {fold + 1} | {horizon_name}"
            )

            # ---------------------------------------------
            # 1. Extract horizon-specific labels
            # ---------------------------------------------

            y_horizon = np.argmax(
                y_train_all[:, horizon_idx, :],
                axis=1,
            )

            # ---------------------------------------------
            # 2. Verify classes
            # ---------------------------------------------

            unique_classes = np.unique(y_horizon)

            if not np.array_equal(
                unique_classes,
                np.arange(n_classes),
            ):
                raise ValueError(
                    f"{horizon_name}: Training fold does not "
                    f"contain all {n_classes} classes. "
                    f"Found: {unique_classes}"
                )

            # ---------------------------------------------
            # 3. RandomizedSearchCV
            # ---------------------------------------------

            search = self.run_random_search(
                X_train=X_train,
                y_train=y_horizon,
                groups_train=groups_train,
                n_classes=n_classes,
                horizon_name=horizon_name,
            )

            best_model = search.best_estimator_

            models[horizon_name] = best_model

            # ---------------------------------------------
            # 4. Save fitted preprocessing pipeline
            # ---------------------------------------------

            self.save_preprocessing(
                best_model,
                fold,
                horizon_name,
            )

            # ---------------------------------------------
            # 5. Save fitted model
            # ---------------------------------------------

            model_path = self.save_model(
                best_model,
                fold,
                horizon_name,
            )

            # ---------------------------------------------
            # 6. Store search metadata
            # ---------------------------------------------

            training_info["model_search"][
                horizon_name
            ] = {

                "best_params": search.best_params_,

                "best_cv_score": float(
                    search.best_score_
                ),

                "best_index": int(
                    search.best_index_
                ),

                "n_candidates": len(
                    search.cv_results_["params"]
                ),

                "model_path": str(model_path),

            }

            print(
                f"Best inner CV score: "
                f"{search.best_score_:.4f}"
            )

            print(
                f"Best parameters: {search.best_params_}"
            )

        return models, training_info

    # ---------------------------------------------------------
    # Prediction
    # ---------------------------------------------------------

    def predict_fold(
        self,
        models,
        X_val,
        y_val,
        fold,
    ):
        """
        Returns:
            predictions:
                (samples, horizons, classes)

        Each model returns class probabilities.
        """

        n_samples = len(X_val)

        n_classes = y_val["predictions"].shape[-1]

        horizon_configs = self.config["horizons"]

        predictions = np.zeros(
            (
                n_samples,
                len(horizon_configs),
                n_classes,
            ),
            dtype=np.float32,
        )

        for horizon_name, horizon_idx in (
            horizon_configs.items()
        ):

            model = models[horizon_name]

            probabilities = model.predict_proba(X_val)

            classes = model.named_steps[
                "classifier"
            ].classes_

            # Align probability columns with the original
            # one-hot target class ordering.
            aligned_probabilities = np.zeros(
                (n_samples, n_classes),
                dtype=np.float32,
            )

            aligned_probabilities[:, classes.astype(int)] = (
                probabilities
            )

            predictions[:, horizon_idx, :] = (
                aligned_probabilities
            )

        return {
            "predictions": predictions
        }

    # ---------------------------------------------------------
    # Evaluation
    # ---------------------------------------------------------

    def evaluate_fold(
        self,
        y_val,
        y_pred,
        metadata_val
    ):

        return evaluate_model(
            y_val["predictions"],
            y_pred["predictions"],
            metadata_val
        )

    # ---------------------------------------------------------
    # Load model
    # ---------------------------------------------------------

    def _get_model_path(self, fold: int, horizon_name: str) -> Path:
        return (
            self.model_dir
            / f"{self.name}_{horizon_name}_fold_{fold}.joblib"
        )

    def load_fold_model(self, fold: int):

        horizon_configs = self.config["horizons"]
        models = {}
        loaded_paths = {}

        for horizon_name in horizon_configs.keys():
            model_path = self._get_model_path(fold, horizon_name)

            if not model_path.exists():
                raise FileNotFoundError(
                    f"Saved model not found for {horizon_name} "
                    f"(fold {fold}) at: {model_path}"
                )

            models[horizon_name] = joblib.load(model_path)
            loaded_paths[horizon_name] = str(model_path)
            print(f"Loaded model: {model_path}")

        load_info = {
            "model_type": self.model_config["model_type"],
            "model_name": self.name,
            "loaded_models": loaded_paths,
        }

        return models, load_info