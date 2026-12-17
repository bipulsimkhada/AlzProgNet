from abc import ABC, abstractmethod
from dataclasses import dataclass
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

    @property
    def preprocessing_dir(self):
        return self.output_dir / "cv" / "preprocessing" / self.name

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
        """Each experiment defines its own CV splitter."""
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
                SimpleImputer(strategy=model_config["imputer"]),
            ),
            ("scaler", scaler),
        ])

    def _get_pipeline_path(self, fold: int, suffix: str | None = None) -> Path:
        filename = f"fold_{fold}"
        if suffix:
            filename += f"_{suffix}"
        return self.preprocessing_dir / f"{filename}_pipeline.joblib"

    def save_preprocessing_pipeline(
        self,
        pipeline,
        fold: int,
        suffix: str | None = None,
    ):
        self.preprocessing_dir.mkdir(parents=True, exist_ok=True)
        pipeline_path = self._get_pipeline_path(fold, suffix)
        joblib.dump(pipeline, pipeline_path)
        print(f"Saved preprocessing pipeline: {pipeline_path}")

    def load_preprocessing_pipeline(
        self,
        fold: int,
        suffix: str | None = None,
    ):
        pipeline_path = self._get_pipeline_path(fold, suffix)
        if not pipeline_path.exists():
            print(
                f"Saved preprocessing pipeline not found at {pipeline_path}; "
                "fitting a new one."
            )
            return None

        print(f"Loaded preprocessing pipeline: {pipeline_path}")
        return joblib.load(pipeline_path)

    def preprocess_fold(
        self,
        X_train_raw,
        X_val_raw,
        fold: int,
        fit: bool = True,
        save_on_fallback: bool = True,
    ):
        pipeline = None if fit else self.load_preprocessing_pipeline(fold)

        if pipeline is None:
            pipeline = self.build_preprocessing_pipeline()
            X_train_scaled = pipeline.fit_transform(X_train_raw)
            X_val_scaled = pipeline.transform(X_val_raw)

            if fit or save_on_fallback:
                self.save_preprocessing_pipeline(pipeline, fold)
        else:
            X_train_scaled = pipeline.transform(X_train_raw)
            X_val_scaled = pipeline.transform(X_val_raw)

        return X_train_scaled, X_val_scaled

    # ---------------------------------------------------------
    # Model-specific operations
    # ---------------------------------------------------------

    @abstractmethod
    def prepare_targets(self, y_train_raw, y_val_raw):
        """Convert targets into the format required by the model."""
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
    def load_fold_model(self, fold: int) -> tuple[Any, dict]:
        """
        Load a pre-trained model for the given fold from self.model_dir.

        Returns:
            model, info_dict (e.g. {"loaded_from": str(path)} or {})
        """
        pass

    @abstractmethod
    def predict_fold(self, model, X_val, y_val, fold):
        """Model-specific prediction logic."""
        pass

    @abstractmethod
    def evaluate_fold(self, y_val, y_pred, metadata_val):
        """Model-specific evaluation logic."""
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

    def save_results(self, results: dict, fold: int, suffix: str | None = None):
        self.results_dir.mkdir(parents=True, exist_ok=True)
        filename = f"result_{fold}_{suffix}.json" if suffix else f"result_{fold}.json"
        result_path = self.results_dir / filename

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

    def run_cv(
        self,
        train: bool = True,
        save_suffix: str | None = None,
    ):
        """
        Execute cross-validation.

        Args:
            train: If True, fits preprocessing, trains models, and saves results.
                   If False, loads saved preprocessing pipelines and models,
                   runs inference/evaluation, and saves results.
            save_suffix: Optional suffix for result JSON filenames (e.g., "eval")
                         to avoid overwriting original training results.
        """
        if train:
            self.model_dir.mkdir(parents=True, exist_ok=True)

        splitter = self.get_cv_splitter()
        all_results = []

        mode_label = "Training + Eval" if train else "Eval Only (Loaded Models)"

        for fold, (train_idx, val_idx) in enumerate(
            splitter.split(
                self.X,
                self.y_stable,
                self.groups,
            )
        ):
            print(
                f"\n===== Fold {fold + 1}/{self.n_splits} [{mode_label}] ====="
            )

            # ---------------------------------------------
            # 1. Split data
            # ---------------------------------------------
            X_train_raw = self.X.iloc[train_idx]
            X_val_raw = self.X.iloc[val_idx]

            y_train_raw = self.y[train_idx]
            y_val_raw = self.y[val_idx]

            metadata_train = self.metadata.iloc[train_idx]
            metadata_val = self.metadata.iloc[val_idx]

            # ---------------------------------------------
            # 2. Preprocessing
            # ---------------------------------------------
            X_train_scaled, X_val_scaled = self.preprocess_fold(
                X_train_raw,
                X_val_raw,
                fold,
                fit=train,
            )

            # ---------------------------------------------
            # 3. Prepare model-specific targets
            # ---------------------------------------------
            y_train, y_val = self.prepare_targets(
                y_train_raw,
                y_val_raw,
            )

            # ---------------------------------------------
            # 4. Train or Load Model
            # ---------------------------------------------
            if train:
                model, run_info = self.train_fold(
                    X_train_scaled,
                    y_train,
                    X_val_scaled,
                    y_val,
                    fold,
                    self.groups[train_idx],
                )
            else:
                model, run_info = self.load_fold_model(fold)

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
                metadata_val
            )

            # ---------------------------------------------
            # 7. Metadata
            # ---------------------------------------------
            results = {
                **results,
                "fold": fold,
                "mode": "train" if train else "eval_only",
                "n_splits": self.n_splits,
                "random_state": self.random_state,
                "n_train": len(train_idx),
                "n_val": len(val_idx),
                "config": self.config,
                **run_info,
            }

            # ---------------------------------------------
            # 8. Save results
            # ---------------------------------------------
            self.save_results(results, fold, suffix=save_suffix)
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

    def evaluate_cv(self, save_suffix: str | None = None):
        """Convenience alias for running CV evaluation on pre-trained models."""
        return self.run_cv(train=False, save_suffix=save_suffix)

    # ---------------------------------------------------------
    # Dataset & Split Statistics
    # ---------------------------------------------------------

    @staticmethod
    def compute_subset_stats(
        groups: np.ndarray,
        y_stable: np.ndarray | None = None,
        dx_df: pd.DataFrame | None = None,
        dx_cols: tuple[str, ...] = ("DX", "DX6", "DX12", "DX24"),
    ) -> dict:
        """
        Compute observation, stability, DX_status, and RID statistics
        for a single data subset.
        """
        groups_series = pd.Series(groups)
        rid_counts = groups_series.value_counts()

        stats = {
            "total_observations": int(len(groups_series)),
            "unique_rid": int(groups_series.nunique()),
            "mean_obs": float(rid_counts.mean()) if len(rid_counts) else 0.0,
            "median_obs": float(rid_counts.median()) if len(rid_counts) else 0.0,
            "min_obs": int(rid_counts.min()) if len(rid_counts) else 0,
            "max_obs": int(rid_counts.max()) if len(rid_counts) else 0,
        }

        has_dx_cols = dx_df is not None and all(c in dx_df.columns for c in dx_cols)

        if has_dx_cols:
            dx_clean = dx_df[list(dx_cols)].replace("AD", "Dementia")

            status = np.where(
                dx_clean.nunique(axis=1) == 1,
                "stable",
                "converter",
            )
            status_counts = pd.Series(status).value_counts().to_dict()
            stats["stable"] = int(status_counts.get("stable", 0))
            stats["converter"] = int(status_counts.get("converter", 0))

            def _label_dx_change(row):
                initial = row[dx_cols[0]]
                changed = any(
                    pd.notna(row[col]) and row[col] != initial
                    for col in dx_cols[1:]
                )
                return f"{initial}_c" if changed else str(initial)

            dx_status = dx_clean.apply(_label_dx_change, axis=1)
            stats["dx_status"] = {
                str(k): int(v)
                for k, v in dx_status.value_counts().sort_index().items()
            }
        elif y_stable is not None:
            y_stable_arr = np.asarray(y_stable)
            stable_count = int(np.sum(y_stable_arr == 1))
            stats["stable"] = stable_count
            stats["converter"] = int(len(y_stable_arr) - stable_count)
            stats["dx_status"] = {}
        else:
            stats["stable"] = None
            stats["converter"] = None
            stats["dx_status"] = {}

        return stats

    @staticmethod
    def print_dataset_stats(summary: dict) -> None:
        """Pretty-print overall, test, and per-fold statistics."""
        def _print_block(title: str, s: dict):
            print(f"\n--- {title} ---")
            print(
                f"Total obs: {s['total_observations']} | "
                f"Stable: {s['stable']} | Converter: {s['converter']}"
            )
            print(
                f"Unique RIDs: {s['unique_rid']} | "
                f"Obs/RID -> mean: {s['mean_obs']:.2f}, "
                f"median: {s['median_obs']:.2f}, "
                f"min: {s['min_obs']}, max: {s['max_obs']}"
            )
            if s.get("dx_status"):
                dx_str = ", ".join(
                    f"{k}: {v}" for k, v in s["dx_status"].items()
                )
                print(f"DX_status: {dx_str}")

        _print_block("OVERALL DATASET", summary["overall"])
        _print_block("TRAIN POOL (ALL CV FOLDS)", summary["train_pool"])
        if summary.get("test") is not None:
            _print_block("TEST SET", summary["test"])

        for fold_info in summary["folds"]:
            fold_num = fold_info["fold"] + 1
            _print_block(f"FOLD {fold_num} - TRAIN", fold_info["train"])
            _print_block(f"FOLD {fold_num} - VAL", fold_info["val"])

    @classmethod
    def compute_dataset_stats(
        cls,
        X_train: pd.DataFrame,
        y_stable_train: np.ndarray,
        groups_train: np.ndarray,
        dx_df_train: pd.DataFrame | None = None,
        y_stable_test: np.ndarray | None = None,
        groups_test: np.ndarray | None = None,
        dx_df_test: pd.DataFrame | None = None,
        n_splits: int = 10,
        random_state: int = RANDOM_STATE,
        splitter=None,
        save_path: Path | None = Path("results") / "dataset_stats.json",
    ) -> dict:
        """
        Compute RID, stable/converter, and DX_status stats for overall,
        train pool, each CV fold (train/val), and test set.
        """
        if splitter is None:
            splitter = StratifiedGroupKFold(
                n_splits=n_splits,
                shuffle=True,
                random_state=random_state,
            )

        # Combine train + test for overall stats if test set is provided
        if groups_test is not None:
            all_groups = np.concatenate([groups_train, groups_test])
            all_y_stable = (
                np.concatenate([y_stable_train, y_stable_test])
                if y_stable_test is not None
                else None
            )
            all_dx_df = (
                pd.concat([dx_df_train, dx_df_test], axis=0)
                if dx_df_train is not None and dx_df_test is not None
                else None
            )
            test_stats = cls.compute_subset_stats(
                groups=groups_test,
                y_stable=y_stable_test,
                dx_df=dx_df_test,
            )
        else:
            all_groups = groups_train
            all_y_stable = y_stable_train
            all_dx_df = dx_df_train
            test_stats = None

        overall_stats = cls.compute_subset_stats(
            groups=all_groups,
            y_stable=all_y_stable,
            dx_df=all_dx_df,
        )

        train_pool_stats = cls.compute_subset_stats(
            groups=groups_train,
            y_stable=y_stable_train,
            dx_df=dx_df_train,
        )

        folds_stats = []
        for fold, (tr_idx, val_idx) in enumerate(
            splitter.split(X_train, y_stable_train, groups_train)
        ):
            tr_dx = dx_df_train.iloc[tr_idx] if dx_df_train is not None else None
            val_dx = dx_df_train.iloc[val_idx] if dx_df_train is not None else None

            folds_stats.append({
                "fold": fold,
                "train": cls.compute_subset_stats(
                    groups=groups_train[tr_idx],
                    y_stable=y_stable_train[tr_idx],
                    dx_df=tr_dx,
                ),
                "val": cls.compute_subset_stats(
                    groups=groups_train[val_idx],
                    y_stable=y_stable_train[val_idx],
                    dx_df=val_dx,
                ),
            })

        summary = {
            "n_splits": n_splits,
            "random_state": random_state,
            "overall": overall_stats,
            "train_pool": train_pool_stats,
            "test": test_stats,
            "folds": folds_stats,
        }

        cls.print_dataset_stats(summary)

        if save_path is not None:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            with open(save_path, "w") as f:
                json.dump(summary, f, indent=2, default=cls.json_default)
            print(f"\nSaved dataset stats to: {save_path}")

        return summary

    def summarize_splits(
        self,
        dx_df_train: pd.DataFrame | None = None,
        y_stable_test: np.ndarray | None = None,
        groups_test: np.ndarray | None = None,
        dx_df_test: pd.DataFrame | None = None,
        save_path: Path | None = None,
    ) -> dict:
        """Instance-level wrapper using this experiment's own CV splitter."""
        return self.compute_dataset_stats(
            X_train=self.X,
            y_stable_train=self.y_stable,
            groups_train=self.groups,
            dx_df_train=dx_df_train if dx_df_train is not None else self.metadata,
            y_stable_test=y_stable_test,
            groups_test=groups_test,
            dx_df_test=dx_df_test,
            n_splits=self.n_splits,
            random_state=self.random_state,
            splitter=self.get_cv_splitter(),
            save_path=save_path or (self.results_dir / "dataset_stats.json"),
        )