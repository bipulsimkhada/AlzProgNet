from dataclasses import dataclass

import numpy as np
import keras

from sklearn.model_selection import (
    StratifiedGroupKFold,
    GroupShuffleSplit,
)

from alz_prog_net.model import AlzProgNet
from alz_prog_net.loss import LongitudinalTransitionLoss
from alz_prog_net.metrics import grouped_categorical_accuracy
from alz_prog_net.eval import evaluate_model
from experiments.cv.base_cv import BaseCVExperiment

from utils import compute_time_class_weights, split_modalities

@dataclass
class AlzProgNetExperiment(BaseCVExperiment):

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
    # Model construction
    # ---------------------------------------------------------

    def build_model(self):

        model_config = self.config["model"]

        return AlzProgNet(
            num_modalities=len(self.config["modalities"]),

            modalities_hidden_dims=[32, 256],
            modality_output_dim=128,

            latent_dim=512,

            num_transformer_layers=model_config[
                "num_transformer_layers"
            ],

            num_heads=4,
            ff_dim=512,
            pooling_hidden_dim=32,

            modality_dropout=0.1,
            decoder_type=model_config.get("decoder_type", "progression"),
            progression_hidden_dims=(256, 128, 16),

            time_points=(0, 6, 12, 24),

            temporal_levels=model_config.get(
                "temporal_levels", (True, True, False)
            ),
            time_dim=16,
            n_time_frequencies=4,

            use_time=model_config.get("use_time", True),
            use_gate=model_config.get("use_gate", True),

            use_residual=model_config.get("use_residual", True),
            use_interaction=model_config.get("use_interaction", True),

            initial_residual_scale=model_config.get("initial_residual_scale", 0.25),
            delta_dropout=0.05,

            horizon_dropout_rate=model_config.get(
                "horizon_dropout_rate", 0.0
            ),
            horizon_use_layer_norm=model_config.get(
                "horizon_use_layer_norm", True
            ),
            share_output_head=model_config.get(
                "share_output_head", True
            ),

            output_dim=3,
        )
    # ---------------------------------------------------------
    # Loss
    # ---------------------------------------------------------

    def build_loss(self, y_train):

        loss_config = self.config["loss"]

        class_weights = compute_time_class_weights(
            y_train["predictions"]
        )

        if loss_config.get("unweighted", False):  # or e.g. not loss_config.get("use_class_weights", True)
            _, num_times, num_classes = y_train["predictions"].shape
            class_weights = np.ones((num_times, num_classes), dtype=np.float32)
        else:
            class_weights = compute_time_class_weights(
                y_train["predictions"]
            )

        loss_fn = LongitudinalTransitionLoss(
            class_weights=class_weights,

            transition_loss_weight=loss_config[
                "transition_loss_weight"
            ],

            transition_loss=loss_config[
                "transition_loss"
            ],

            huber_delta=loss_config["huber_delta"],

            from_logits=False,

            stable_transition_weight=loss_config[
                "stable_transition_weight"
            ],

            converter_transition_weight=loss_config[
                "converter_transition_weight"
            ],

            converter_sample_weight=loss_config[
                "converter_sample_weight"
            ],

            stable_time_weights=loss_config[
                "stable_time_weights"
            ],

            converter_time_weights=loss_config[
                "converter_time_weights"
            ],
        )

        return loss_fn, class_weights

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
        groups_train
    ):

        model_config = self.config["model"]

        # Split modalities
        X_train = split_modalities(
            X_train,
            self.config["modalities"],
        )

        X_val = split_modalities(
            X_val,
            self.config["modalities"],
        )

        # Build model and loss
        model = self.build_model()

        loss_fn, class_weights = self.build_loss(y_train)

        optimizer = keras.optimizers.AdamW()

        model.compile(
            optimizer=optimizer,

            loss={
                "predictions": loss_fn,
            },

            loss_weights={
                "predictions": 1.0,
            },

            metrics={
                "predictions": [
                    grouped_categorical_accuracy
                ],
            },
        )

        # Checkpoint
        model_path = (
            self.model_dir / f"model_{fold}.keras"
        )

        callbacks = [

            keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=15,
                restore_best_weights=True,
                verbose=0,
            ),

            keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.9,
                patience=10,
                min_lr=1e-6,
                verbose=0,
            ),

            keras.callbacks.ModelCheckpoint(
                filepath=str(model_path),
                monitor="val_loss",
                save_best_only=True,
                verbose=0,
            ),
        ]

        # Fit
        history = model.fit(
            X_train,
            y_train,

            validation_data=(
                X_val,
                y_val,
            ),

            epochs=250,
            batch_size=model_config["batch_size"],
            verbose=0,
            callbacks=callbacks,
        )

        history_dict = history.history

        # Best epoch
        val_losses = history_dict["val_loss"]

        best_epoch_idx = int(
            np.argmin(val_losses)
        )

        best_epoch = best_epoch_idx + 1

        best_val_loss = float(
            val_losses[best_epoch_idx]
        )

        epochs_trained = len(history.epoch)

        # Explicitly load best checkpoint
        if model_path.exists():
            model, _ = self.load_fold_model(fold)

        # Training metadata
        training_info = {

            "best_epoch": best_epoch,

            "epochs_trained": epochs_trained,

            "best_val_loss": best_val_loss,

            "history": {
                metric: [
                    float(v) for v in values
                ]

                for metric, values in history_dict.items()
            },

            "class_weights": np.asarray(
                class_weights
            ).tolist(),
        }

        return model, training_info

    # ---------------------------------------------------------
    # Prediction
    # ---------------------------------------------------------

    def predict_fold(self, model, X_val, y_val, fold):

        X_val = split_modalities(
            X_val,
            self.config["modalities"],
        )

        y_pred = model.predict(
            X_val,
            verbose=0,
        )

        return y_pred

    # ---------------------------------------------------------
    # Evaluation
    # ---------------------------------------------------------

    def evaluate_fold(self, y_val, y_pred, metadata_val):

        results = evaluate_model(
            y_val["predictions"],
            y_pred["predictions"],
            metadata_val

        )

        return results

    # ---------------------------------------------------------
    # Model Loading
    # ---------------------------------------------------------

    def load_fold_model(self, fold: int):

        model_path = self.model_dir / f"model_{fold}.keras"

        if not model_path.exists():
            raise FileNotFoundError(
                f"Saved model checkpoint not found at: {model_path}"
            )

        model = keras.models.load_model(
            model_path,
            custom_objects={
                "AlzProgNet": AlzProgNet,
                "LongitudinalTransitionLoss": LongitudinalTransitionLoss,
                "grouped_categorical_accuracy": grouped_categorical_accuracy,
            },
        )

        print(f"Loaded model checkpoint: {model_path}")

        return model, {"loaded_from": str(model_path)}