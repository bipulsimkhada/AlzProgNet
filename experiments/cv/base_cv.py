from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import gc
import json
import joblib
import numpy as np
import pandas as pd
import keras

from pandas import DataFrame
from sklearn.model_selection import (
    StratifiedGroupKFold,
    GroupShuffleSplit,
)
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.pipeline import Pipeline

from alz_prog_net.model import AlzProgNet
from alz_prog_net.loss import LongitudinalTransitionLoss
from alz_prog_net.metrics import grouped_categorical_accuracy
from alz_prog_net.eval import evaluate_model

from utils import compute_time_class_weights, split_modalities
from experiments.configs.base import RANDOM_STATE

@dataclass
class BaseCVExperiment(ABC):

    X: pd.DataFrame
    y: np.ndarray
    y_stable: np.ndarray
    groups: np.ndarray
    config: dict
    metadata: DataFrame

    output_dir: Path = Path("results")

    n_splits: int = 10
    random_state: int = RANDOM_STATE

    # ---------------------------------------------------------
    # Initialization
    # ---------------------------------------------------------

    def __post_init__(self):

        self.groups = np.asarray(self.groups)
        self.y_stable = np.asarray(self.y_stable)
        self.y = np.asarray(self.y)

        assert len(self.X) == len(self.y)
        assert len(self.X) == len(self.y_stable)
        assert len(self.X) == len(self.groups)

    @property
    def name(self):
        return self.config["name"]

    @property
    def model_dir(self):
        return Path("models") / self.name

    @property
    def results_dir(self):
        return self.output_dir / "cv" / self.name

    # ---------------------------------------------------------
    # Train / Test split
    # ---------------------------------------------------------

    def split_train_test(self, test_size=0.2):

        splitter = GroupShuffleSplit(
            n_splits=1,
            test_size=test_size,
            random_state=self.random_state,
        )

        train_idx, test_idx = next(
            splitter.split(self.X, self.y_stable, self.groups)
        )

        return {
            "X_train": self.X.iloc[train_idx],
            "X_test": self.X.iloc[test_idx],

            "y_train": self.y[train_idx],
            "y_test": self.y[test_idx],

            "y_stable_train": self.y_stable[train_idx],
            "y_stable_test": self.y_stable[test_idx],

            "groups_train": self.groups[train_idx],
            "groups_test": self.groups[test_idx],

            "metadata_train": self.metadata.iloc[train_idx],
            "metadata_test": self.metadata.iloc[test_idx],
        }

    # ---------------------------------------------------------
    # Cross-validation strategy
    # ---------------------------------------------------------

    @abstractmethod
    def get_cv_splitter(self):
        """
        Each experiment defines its own CV splitter.
        """
        pass

    # ---------------------------------------------------------
    # Preprocessing
    # ---------------------------------------------------------

    def build_preprocessing_pipeline(self):

        model_config = self.config["model"]

        scaler = (
            MinMaxScaler()
            if model_config["scaling"] == "min-max"
            else StandardScaler()
        )

        return Pipeline([
            (
                "imputer",
                SimpleImputer(
                    strategy=model_config["imputer"]
                ),
            ),
            ("scaler", scaler),
        ])

    def save_preprocessing_pipeline(
        self,
        pipeline,
        fold,
        suffix=None,
    ):

        pipeline_dir = (
            Path("results")
            / "cv"
            / "preprocessing"
            / self.name
        )

        pipeline_dir.mkdir(parents=True, exist_ok=True)

        filename = f"fold_{fold}"

        if suffix:
            filename += f"_{suffix}"

        pipeline_path = (
            pipeline_dir / f"{filename}_pipeline.joblib"
        )

        joblib.dump(pipeline, pipeline_path)

        print(f"Saved preprocessing pipeline: {pipeline_path}")

    def preprocess_fold(self, X_train_raw, X_val_raw, fold):

        pipeline = self.build_preprocessing_pipeline()

        # Fit ONLY on training fold
        X_train_scaled = pipeline.fit_transform(X_train_raw)

        # Apply training-fitted transformations
        X_val_scaled = pipeline.transform(X_val_raw)

        # Save the fitted pipeline
        self.save_preprocessing_pipeline(pipeline, fold)

        return X_train_scaled, X_val_scaled

    # ---------------------------------------------------------
    # Model-specific operations
    # ---------------------------------------------------------

    @abstractmethod
    def prepare_targets(self, y_train_raw, y_val_raw):
        """
        Convert targets into the format required by the model.
        """
        pass

    @abstractmethod
    def train_fold(
        self,
        X_train,
        y_train,
        X_val,
        y_val,
        fold,
        groups_train,
    ):
        """
        Build and train the model for one fold.

        Returns:
            model, training_info
        """
        pass

    @abstractmethod
    def predict_fold(self, model, X_val, y_val, fold):
        """
        Model-specific prediction logic.
        """
        pass

    @abstractmethod
    def evaluate_fold(self, y_val, y_pred):
        """
        Model-specific evaluation logic.
        """
        pass

    # ---------------------------------------------------------
    # Serialization
    # ---------------------------------------------------------

    @staticmethod
    def json_default(obj):

        if isinstance(obj, np.ndarray):
            return obj.tolist()

        if isinstance(obj, np.generic):
            return obj.item()

        if isinstance(obj, Path):
            return str(obj)

        raise TypeError(
            f"Object of type {type(obj)} is not JSON serializable"
        )

    def save_results(self, results, fold):

        self.results_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        result_path = (
            self.results_dir / f"result_{fold}.json"
        )

        with open(result_path, "w") as f:
            json.dump(
                results,
                f,
                indent=2,
                default=self.json_default,
            )

    # ---------------------------------------------------------
    # Main CV execution
    # ---------------------------------------------------------

    def run_cv(self):

        self.model_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        splitter = self.get_cv_splitter()

        all_results = []

        for fold, (train_idx, val_idx) in enumerate(
            splitter.split(
                self.X,
                self.y_stable,
                self.groups,
            )
        ):

            print(
                f"\n===== Fold {fold + 1}/{self.n_splits} ====="
            )

            # ---------------------------------------------
            # 1. Split data
            # ---------------------------------------------

            X_train_raw = self.X.iloc[train_idx]
            X_val_raw = self.X.iloc[val_idx]

            y_train_raw = self.y[train_idx]
            y_val_raw = self.y[val_idx]

            metadata_train = self.metadata.iloc[train_idx],
            metadata_val =  self.metadata.iloc[val_idx],

            # ---------------------------------------------
            # 2. Preprocessing
            # ---------------------------------------------

            X_train_scaled, X_val_scaled = (
                self.preprocess_fold(
                    X_train_raw,
                    X_val_raw,
                    fold,
                )
            )

            # ---------------------------------------------
            # 3. Prepare model-specific targets
            # ---------------------------------------------

            y_train, y_val = self.prepare_targets(
                y_train_raw,
                y_val_raw,
            )

            # ---------------------------------------------
            # 4. Train
            # ---------------------------------------------

            model, training_info = self.train_fold(
                X_train_scaled,
                y_train,
                X_val_scaled,
                y_val,
                fold,
                self.groups[train_idx],
            )

            # ---------------------------------------------
            # 5. Prediction
            # ---------------------------------------------

            y_pred = self.predict_fold(
                model,
                X_val_scaled,
                y_val,
                fold,
            )

            # ---------------------------------------------
            # 6. Evaluation
            # ---------------------------------------------

            results = self.evaluate_fold(
                y_val,
                y_pred,
            )

            # ---------------------------------------------
            # 7. Metadata
            # ---------------------------------------------

            results = {
                **results,

                "fold": fold,
                "n_splits": self.n_splits,
                "random_state": self.random_state,

                "n_train": len(train_idx),
                "n_val": len(val_idx),

                "config": self.config,
                **training_info,
            }

            # ---------------------------------------------
            # 8. Save results
            # ---------------------------------------------

            self.save_results(results, fold)

            all_results.append(results)

            print(f"Completed fold {fold + 1}")

            # ---------------------------------------------
            # 9. Cleanup
            # ---------------------------------------------

            del model
            del y_pred
            del X_train_scaled, X_val_scaled

            keras.backend.clear_session()
            gc.collect()

        return all_results