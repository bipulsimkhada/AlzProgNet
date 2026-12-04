import keras
from keras import layers, ops

from alz_prog_net.components.encoder import ModalityEncoder
from alz_prog_net.components.transformer import TransformerBlock, AttentionPooling
from alz_prog_net.components.progression import (
    DiseaseProgressionDecoder,
    HorizonSpecificDecoder,
    SwiGLU,
)
from alz_prog_net.components.trajectory import TrajectoryPrediction


@keras.saving.register_keras_serializable(
    package="AlzProgNet"
)
class AlzProgNet(keras.Model):

    def __init__(
        self,
        num_modalities,
        modalities_hidden_dims=(16, 128),
        modality_output_dim=64,
        latent_dim=256,
        num_transformer_layers=4,
        num_heads=2,
        ff_dim=512,
        pooling_hidden_dim=32,
        modality_dropout=0.1,
        attention_dropout=0.0,
        residual_dropout=0.05,
        decoder_type="progression",
        progression_hidden_dims=(128, 64, 32),
        time_points=(0, 6, 12, 24),
        temporal_levels=(True, True, False),
        time_dim=16,
        n_time_frequencies=4,
        use_time=True,
        use_gate=True,
        use_residual=True,
        use_interaction=True,
        initial_residual_scale=0.1,
        delta_dropout=0.05,
        horizon_dropout_rate=0.0,
        horizon_use_layer_norm=True,
        share_output_head=True,
        output_dim=3,
        **kwargs
    ):
        super().__init__(**kwargs)

        if decoder_type not in ("progression", "horizon_specific"):
            raise ValueError(
                f"Unknown decoder_type '{decoder_type}'. "
                "Expected 'progression' or 'horizon_specific'."
            )

        # Store ALL constructor arguments
        self.num_modalities = num_modalities
        self.modalities_hidden_dims = tuple(modalities_hidden_dims)
        self.modality_output_dim = modality_output_dim
        self.latent_dim = latent_dim
        self.num_transformer_layers = num_transformer_layers
        self.num_heads = num_heads
        self.ff_dim = ff_dim
        self.pooling_hidden_dim = pooling_hidden_dim
        self.modality_dropout = modality_dropout
        self.attention_dropout = attention_dropout
        self.residual_dropout = residual_dropout

        self.decoder_type = decoder_type
        self.progression_hidden_dims = tuple(progression_hidden_dims)
        self.time_points = tuple(time_points)
        self.temporal_levels = tuple(temporal_levels)
        self.time_dim = time_dim
        self.n_time_frequencies = n_time_frequencies
        self.use_time = use_time
        self.use_gate = use_gate
        self.use_residual = use_residual
        self.use_interaction = use_interaction
        self.delta_dropout = delta_dropout
        self.initial_residual_scale = initial_residual_scale

        self.horizon_dropout_rate = horizon_dropout_rate
        self.horizon_use_layer_norm = horizon_use_layer_norm
        self.share_output_head = share_output_head
        self.output_dim = output_dim

        # --------------------------------------------------
        # Modality encoders
        # --------------------------------------------------

        self.modality_encoders = [
            ModalityEncoder(
                hidden_units=self.modalities_hidden_dims,
                output_dim=self.modality_output_dim,
                dropout_rate=self.modality_dropout,
                modality_name=f"modality_encoder_{i}"
            )
            for i in range(self.num_modalities)
        ]

        # --------------------------------------------------
        # Transformer blocks
        # --------------------------------------------------

        self.transformer_blocks = [
            TransformerBlock(
                dim=self.modality_output_dim,
                num_heads=self.num_heads,
                ff_dim=self.ff_dim,
                attention_dropout=self.attention_dropout,
                residual_dropout=self.residual_dropout,
                name=f"transformer_{i}"
            )
            for i in range(self.num_transformer_layers)
        ]

        self.attention_pooling = AttentionPooling(
            dim=self.modality_output_dim,
            hidden_dim=self.pooling_hidden_dim,
            dropout_rate=self.modality_dropout,
            name="attention_pooling"
        )
        self.latent_norm = layers.LayerNormalization(name="latent_norm")

        # --------------------------------------------------
        # Latent projection
        # --------------------------------------------------

        self.latent_projection = SwiGLU(
            output_dim=self.latent_dim
        )

        # --------------------------------------------------
        # Decoder selection (default: DiseaseProgressionDecoder)
        # --------------------------------------------------

        if self.decoder_type == "progression":
            self.disease_progression = DiseaseProgressionDecoder(
                hidden_dims=self.progression_hidden_dims,
                time_points=self.time_points,
                output_dim=self.output_dim,
                time_dim=self.time_dim,
                n_time_frequencies=self.n_time_frequencies,
                temporal_levels=self.temporal_levels,
                use_time=self.use_time,
                use_gate=self.use_gate,
                use_residual=self.use_residual,
                use_interaction=self.use_interaction,
                delta_dropout=self.delta_dropout,
                initial_residual_scale=self.initial_residual_scale,
                name="disease_progression"
            )
        else:
            self.disease_progression = HorizonSpecificDecoder(
                hidden_dims=self.progression_hidden_dims,
                time_points=self.time_points,
                output_dim=self.output_dim,
                dropout_rate=self.horizon_dropout_rate,
                use_layer_norm=self.horizon_use_layer_norm,
                share_output_head=self.share_output_head,
                name="disease_progression"
            )

    def call(
        self,
        inputs,
        training=None,
        return_details=False
    ):
        modality_embeddings = []

        for encoder, modality_input in zip(
            self.modality_encoders,
            inputs
        ):
            embedding = encoder(
                modality_input,
                training=training
            )
            modality_embeddings.append(embedding)

        x = ops.concatenate(
            modality_embeddings,
            axis=1
        )

        for transformer in self.transformer_blocks:
            x = transformer(
                x,
                training=training
            )

        x, attention_weights = self.attention_pooling(
            x,
            training=training,
            return_attention=True
        )
        x = self.latent_norm(x)

        latent = self.latent_projection(x)

        decoder_output = self.disease_progression(
            latent,
            training=training,
            return_details=return_details
        )

        if return_details:
            return {
                "predictions": decoder_output["predictions"],
                "attention_weights": attention_weights,
                "hidden_states": decoder_output.get("hidden_states"),
                "residual_scales": decoder_output.get("residual_scales"),
                "gates": decoder_output.get("gates"),
                "delta_magnitudes": decoder_output.get("delta_magnitudes"),
            }

        return {
            "predictions": decoder_output,
        }

    # ======================================================
    # Keras serialization
    # ======================================================

    def get_config(self):
        config = super().get_config()

        config.update({
            "num_modalities": self.num_modalities,
            "modalities_hidden_dims": self.modalities_hidden_dims,
            "modality_output_dim": self.modality_output_dim,
            "latent_dim": self.latent_dim,
            "num_transformer_layers": self.num_transformer_layers,
            "num_heads": self.num_heads,
            "ff_dim": self.ff_dim,
            "pooling_hidden_dim": self.pooling_hidden_dim,
            "modality_dropout": self.modality_dropout,
            "attention_dropout": self.attention_dropout,
            "residual_dropout": self.residual_dropout,
            "decoder_type": self.decoder_type,
            "progression_hidden_dims": self.progression_hidden_dims,
            "time_points": self.time_points,
            "temporal_levels": self.temporal_levels,
            "time_dim": self.time_dim,
            "n_time_frequencies": self.n_time_frequencies,
            "use_time": self.use_time,
            "use_gate": self.use_gate,
            "use_interaction": self.use_interaction,
            "use_residual": self.use_residual,
            "initial_residual_scale": self.initial_residual_scale,
            "delta_dropout": self.delta_dropout,
            "horizon_dropout_rate": self.horizon_dropout_rate,
            "horizon_use_layer_norm": self.horizon_use_layer_norm,
            "share_output_head": self.share_output_head,
            "output_dim": self.output_dim,
        })

        return config