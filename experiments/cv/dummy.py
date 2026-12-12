from dataclasses import dataclass

import numpy as np

from sklearn.model_selection import StratifiedGroupKFold

from experiments.cv.base_cv import BaseCVExperiment
from alz_prog_net.eval import evaluate_model


@dataclass
class DummyExperiment(BaseCVExperiment):

    # ---------------------------------------------------------
    # CV strategy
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
        # Dummy baselines do not use input features.
        # Therefore, no preprocessing is necessary.
        return X_train_raw, X_val_raw

    # ---------------------------------------------------------
    # Target preparation
    # ---------------------------------------------------------

    def prepare_targets(self, y_train_raw, y_val_raw):

        y_train = {
            "predictions": np.stack(y_train_raw[:, 0])
        }

        y_val = {
            "predictions": np.stack(y_val_raw[:, 0])
        }

        return y_train, y_val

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

        # No model training required.
        return None, {
            "baseline_strategy": self.config["baseline"]["strategy"]
        }

    # ---------------------------------------------------------
    # Prediction
    # ---------------------------------------------------------

    def predict_fold(self, model, X_val, y_val, fold):

        strategy = self.config["baseline"]["strategy"]

        y_true = y_val["predictions"]

        n_samples, n_timepoints, n_classes = y_true.shape

        # ---------------------------------------------
        # 1. Diagnostic persistence
        # ---------------------------------------------

        if strategy == "persistence":

            # Extract baseline T0 diagnosis
            t0_predictions = y_true[:, 0, :]

            # Repeat T0 diagnosis across all time points
            y_pred = np.repeat(
                t0_predictions[:, np.newaxis, :],
                repeats=n_timepoints,
                axis=1,
            )

        # ---------------------------------------------
        # 2. Random prediction
        # ---------------------------------------------

        elif strategy == "random":

            rng = np.random.default_rng(
                self.config["baseline"]["random_state"]
                + fold
            )

            # Random categorical predictions
            random_classes = rng.integers(
                low=0,
                high=n_classes,
                size=(n_samples, n_timepoints),
            )

            # Convert to one-hot predictions
            y_pred = np.eye(n_classes)[random_classes]

        else:

            raise ValueError(
                f"Unknown dummy strategy: {strategy}"
            )

        return {
            "predictions": y_pred
        }

    # ---------------------------------------------------------
    # Evaluation
    # ---------------------------------------------------------

    def evaluate_fold(self, y_val, y_pred, metadata_val):

        return evaluate_model(
            y_val["predictions"],
            y_pred["predictions"],
            metadata_val
        )

    # ---------------------------------------------------------
    # Model Loading
    # ---------------------------------------------------------

    def load_fold_model(self, fold: int):
        # Dummy baselines have no saved model artifacts;
        # predictions are computed deterministically in predict_fold.
        return None, {
            "baseline_strategy": self.config["baseline"]["strategy"]
        }