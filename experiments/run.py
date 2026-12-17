import argparse
import multiprocessing as mp
import os
import traceback

from pathlib import Path
from experiments.cv.base_cv import BaseCVExperiment

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from dataset.dataset import create_dataset, createOutputLabels

from experiments.configs.base import RANDOM_STATE
from experiments.configs.dummy import DUMMY_CONFIGS
from experiments.configs.traditional_ml import TRADITIONAL_ML_CONFIGS
from experiments.configs.alzprognet import ALZPROGNET_CONFIGS
from experiments.configs.evaluate import EVALUATION_CONFIG

from experiments.evaluation.ensemble_evaluator import EnsembleEvaluator


# ---------------------------------------------------------------------
# Process worker
# ---------------------------------------------------------------------

def _run_experiment_worker(
    experiment_class,
    kwargs: dict,
    train: bool = True,
    save_suffix: str | None = None,
):
    """
    Worker function for multiprocessing.

    Must remain at module level for multiprocessing spawn compatibility.
    """
    try:
        experiment = experiment_class(**kwargs)
        experiment.run_cv(train=train, save_suffix=save_suffix)
        mode_str = "training + eval" if train else "eval-only"
        print(f"worker: cv ({mode_str}) returned successfully")
    except Exception:
        traceback.print_exc()
        raise


def _run_evaluation_worker(
    config: dict,
    eval_kwargs: dict,
) -> None:
    """
    Worker function for multiprocessing ensemble evaluation.

    Must remain at module level for multiprocessing spawn compatibility.
    """
    try:
        ExperimentRunner.configure_environment()
        evaluator = EnsembleEvaluator(config=config)
        evaluator.evaluate(**eval_kwargs)
        print("worker: evaluation returned successfully")
    except Exception:
        traceback.print_exc()
        raise


# ---------------------------------------------------------------------
# Experiment runner
# ---------------------------------------------------------------------

class ExperimentRunner:

    EXPERIMENT_TYPES = (
        "alzprognet",
        "traditional_ml",
        "dummy",
        "evaluate",
        "stats",
    )

    MODES = (
        "train",
        "eval",
    )

    def __init__(
        self,
        experiment_type: str,
        mode: str = "train",
        save_suffix: str | None = None,
        n_splits: int = 10,
        random_state: int = RANDOM_STATE,
    ):
        if mode not in self.MODES:
            raise ValueError(
                f"Unsupported mode '{mode}'. Expected one of {self.MODES}."
            )

        self.experiment_type = experiment_type
        self.mode = mode
        self.save_suffix = save_suffix
        self.n_splits = n_splits
        self.random_state = random_state

        self.X = None
        self.y = None
        self.y_stable = None
        self.groups = None
        self.metadata = None

        self.target_tensors = None

        self.train_idx = None
        self.test_idx = None

        self.X_train = None
        self.y_train = None
        self.y_stable_train = None
        self.groups_train = None
        self.metadata_train = None

        self.X_test = None
        self.y_test = None
        self.y_stable_test = None
        self.metadata_test = None

    @property
    def is_training(self) -> bool:
        return self.mode == "train"

    # -----------------------------------------------------------------
    # Initialization
    # -----------------------------------------------------------------

    @staticmethod
    def configure_environment():
        # Set before importing TensorFlow/Keras.
        os.environ["KERAS_BACKEND"] = "tensorflow"

        import tensorflow as tf

        devices = tf.config.list_physical_devices("GPU")

        print(f"Num GPUs Available: {len(devices)}")
        print(devices)

        for device in devices:
            tf.config.experimental.set_memory_growth(device, True)

    def load_dataset(self):
        print("\n" + "=" * 80)
        print("CREATING DATASET")
        print("=" * 80)

        self.X, self.y, self.groups, self.metadata = create_dataset()

        self.target_tensors = createOutputLabels(self.y)
        self.y_stable = self.y["stable"].to_numpy()

        print(f"Total samples: {len(self.X)}")
        print(f"Feature count: {self.X.shape[1]}")

    # -----------------------------------------------------------------
    # Train / test split
    # -----------------------------------------------------------------

    def create_train_test_split(self):
        print("\n" + "=" * 80)
        print("CREATING TRAIN / TEST SPLIT")
        print("=" * 80)

        splitter = StratifiedGroupKFold(
            n_splits=self.n_splits,
            shuffle=True,
            random_state=self.random_state,
        )

        self.train_idx, self.test_idx = next(
            splitter.split(
                self.X,
                self.y_stable,
                self.groups,
            )
        )

        self.X_train = self.X.iloc[self.train_idx]
        self.y_train = self.target_tensors[self.train_idx]
        self.y_stable_train = self.y_stable[self.train_idx]
        self.groups_train = self.groups[self.train_idx]
        self.metadata_train = self.metadata.iloc[self.train_idx]

        self.X_test = self.X.iloc[self.test_idx]
        self.y_test = self.target_tensors[self.test_idx]
        self.y_stable_test = self.y_stable[self.test_idx]
        self.metadata_test = self.metadata.iloc[self.test_idx]

        print(f"Train samples: {len(self.train_idx)}")
        print(f"Test samples:  {len(self.test_idx)}")

    # -----------------------------------------------------------------
    # Experiment configuration
    # -----------------------------------------------------------------

    def get_experiment_configs(self):
        config_map = {
            "alzprognet": ALZPROGNET_CONFIGS,
            "traditional_ml": TRADITIONAL_ML_CONFIGS,
            "dummy": DUMMY_CONFIGS,
        }

        if self.experiment_type not in config_map:
            return []

        return config_map[self.experiment_type]

    def get_experiment_class(self):
        """
        Return the experiment implementation for the selected type.
        Imports are lazy to avoid loading TensorFlow unnecessarily.
        """
        if self.experiment_type == "alzprognet":
            from experiments.cv.alzprognet import (
                AlzProgNetExperiment,
            )
            return AlzProgNetExperiment

        if self.experiment_type == "traditional_ml":
            from experiments.cv.traditional_ml import (
                TraditionalMLExperiment,
            )
            return TraditionalMLExperiment

        if self.experiment_type == "dummy":
            from experiments.cv.dummy import (
                DummyExperiment,
            )
            return DummyExperiment

        raise ValueError(
            f"No experiment class registered for "
            f"'{self.experiment_type}'"
        )

    def build_experiment_kwargs(self, config):
        """
        Adapt each configuration to its experiment class.

        Keep the shared dataset arguments consistent across experiments.
        """
        common = {
            "X": self.X_train,
            "y": self.y_train,
            "y_stable": self.y_stable_train,
            "groups": self.groups_train,
            "n_splits": 10,
            "random_state": self.random_state,
            "metadata": self.metadata_train,
        }

        if self.experiment_type == "traditional_ml":
            return {
                **common,
                "config": {
                    "horizons": {
                        "T0": 0,
                        "T6": 1,
                        "T12": 2,
                        "T24": 3,
                    }
                },
                "model_config": config,
            }

        # AlzProgNet and DummyExperiment receive their own
        # model-specific configuration.
        return {
            **common,
            "config": config,
        }

    # -----------------------------------------------------------------
    # Run cross-validation experiments
    # -----------------------------------------------------------------

    def run_configurations(self):
        configs = self.get_experiment_configs()
        experiment_class = self.get_experiment_class()

        if not configs:
            raise ValueError(
                f"No configurations found for "
                f"'{self.experiment_type}'"
            )

        action_label = (
            "TRAINING + EVALUATING"
            if self.is_training
            else "EVALUATING SAVED MODELS FOR"
        )

        print("\n" + "=" * 80)
        print(f"{action_label} {self.experiment_type.upper()} EXPERIMENTS")
        print(f"Configurations: {len(configs)} | Mode: {self.mode}")
        print("=" * 80)

        for i, config in enumerate(configs, start=1):
            config_name = config["name"]

            print("\n" + "-" * 80)
            print(
                f"Configuration {i}/{len(configs)}: "
                f"{config_name} [{self.mode}]"
            )
            print("-" * 80)

            kwargs = self.build_experiment_kwargs(config)

            process = mp.Process(
                target=_run_experiment_worker,
                args=(
                    experiment_class,
                    kwargs,
                    self.is_training,
                    self.save_suffix,
                ),
                name=f"{self.experiment_type}-{self.mode}-{config_name}",
            )

            process.start()

            print(
                f"Started process PID={process.pid} "
                f"for {config_name} (mode={self.mode})"
            )

            # Run one configuration at a time.
            process.join()

            if process.exitcode != 0:
                raise RuntimeError(
                    f"Experiment '{config_name}' ({self.mode}) failed "
                    f"with exit code {process.exitcode}"
                )

            print(
                f"SUCCESS: {config_name} [{self.mode}] "
                f"(PID={process.pid})"
            )

    # -----------------------------------------------------------------
    # Evaluate trained ensemble
    # -----------------------------------------------------------------

    def run_evaluation(self):
        config = EVALUATION_CONFIG
        config_name = config["name"]

        print("\n" + "=" * 80)
        print(f"EVALUATING ENSEMBLE: {config_name}")
        print("=" * 80)

        eval_kwargs = {
            "X_test": self.X_test,
            "y_test": self.y_test,
            "y_stable": self.y_stable_test,
            "metadata_test": self.metadata_test,
            "groups_test": self.groups[self.test_idx],
            "X_train": self.X_train,
            "y_train": self.y_train,
            "y_stable_train": self.y_stable_train,
            "groups_train": self.groups_train,
            "random_state": self.random_state,
        }

        process = mp.Process(
            target=_run_evaluation_worker,
            args=(config, eval_kwargs),
            name=f"eval-{config_name}",
        )

        process.start()
        print(f"Started evaluation process PID={process.pid} for {config_name}")
        process.join()

        if process.exitcode != 0:
            raise RuntimeError(
                f"Evaluation '{config_name}' failed "
                f"with exit code {process.exitcode}"
            )

        print(f"SUCCESS: {config_name} (PID={process.pid})")

    # -----------------------------------------------------------------
    # Dataset & fold statistics
    # -----------------------------------------------------------------

    def run_stats(self):
        print("\n" + "=" * 80)
        print("COMPUTING DATASET & FOLD STATISTICS")
        print("=" * 80)

        dx_cols = ("DX", "DX6", "DX12", "DX24")

        # Locate which DataFrame holds the DX columns (self.y vs self.metadata)
        if all(c in self.y.columns for c in dx_cols):
            dx_source = self.y
        elif all(c in self.metadata.columns for c in dx_cols):
            dx_source = self.metadata
        else:
            dx_source = None
            print(
                f"Warning: {dx_cols} not found in y or metadata; "
                "falling back to y_stable for stable/converter counts."
            )

        dx_df_train = dx_source.iloc[self.train_idx] if dx_source is not None else None
        dx_df_test = dx_source.iloc[self.test_idx] if dx_source is not None else None

        filename = (
            f"dataset_stats_{self.save_suffix}.json"
            if self.save_suffix
            else "dataset_stats.json"
        )

        BaseCVExperiment.compute_dataset_stats(
            X_train=self.X_train,
            y_stable_train=self.y_stable_train,
            groups_train=self.groups_train,
            dx_df_train=dx_df_train,
            y_stable_test=self.y_stable_test,
            groups_test=self.groups[self.test_idx],
            dx_df_test=dx_df_test,
            n_splits=self.n_splits,
            random_state=self.random_state,
            save_path=Path("results") / filename,
        )

    # -----------------------------------------------------------------
    # Main dispatcher
    # -----------------------------------------------------------------

    def run(self):
        self.load_dataset()
        self.create_train_test_split()

        if self.experiment_type in {
            "alzprognet",
            "traditional_ml",
            "dummy",
        }:
            self.run_configurations()

        elif self.experiment_type == "evaluate":
            self.run_evaluation()

        elif self.experiment_type == "stats":
            self.run_stats()

        else:
            raise ValueError(
                f"Unsupported experiment type: "
                f"{self.experiment_type}"
            )

        print("\n" + "=" * 80)
        print("EXPERIMENT COMPLETED")
        print("=" * 80)


# ---------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Run machine learning experiments."
    )

    parser.add_argument(
        "-t",
        "--type",
        dest="experiment_type",
        required=True,
        choices=ExperimentRunner.EXPERIMENT_TYPES,
        help="Experiment type to run.",
    )

    parser.add_argument(
        "-m",
        "--mode",
        dest="mode",
        default="train",
        choices=ExperimentRunner.MODES,
        help=(
            "Execution mode for CV experiments: "
            "'train' fits and evaluates models (default); "
            "'eval' loads existing saved models and runs evaluation only."
        ),
    )

    parser.add_argument(
        "--save-suffix",
        dest="save_suffix",
        default=None,
        help=(
            "Optional suffix for saved result files "
            "(e.g., 'eval' -> result_0_eval.json)."
        ),
    )

    parser.add_argument(
        "--n-splits",
        type=int,
        default=10,
        help="Number of folds used for the train/test split.",
    )

    parser.add_argument(
        "--random-state",
        type=int,
        default=RANDOM_STATE,
        help="Random seed.",
    )

    args = parser.parse_args()

    # Configure multiprocessing once, in the parent process.
    mp.set_start_method("spawn", force=True)

    runner = ExperimentRunner(
        experiment_type=args.experiment_type,
        mode=args.mode,
        save_suffix=args.save_suffix,
        n_splits=args.n_splits,
        random_state=args.random_state,
    )

    # Only initialize TensorFlow for experiments that need it.
    if args.experiment_type == "alzprognet":
        runner.configure_environment()

    runner.run()


if __name__ == "__main__":
    main()