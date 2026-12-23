import keras
import math
from keras import layers, ops

@keras.saving.register_keras_serializable(
    package="DiseaseProgression"
)
class SwiGLU(layers.Layer):
    def __init__(
        self,
        output_dim,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.output_dim = output_dim

        self.value_projection = layers.Dense(
            output_dim,
            name="value_projection"
        )

        self.gate_projection = layers.Dense(
            output_dim,
            name="gate_projection"
        )

    def call(self, inputs):
        value = self.value_projection(inputs)
        gate = ops.silu(
            self.gate_projection(inputs)
        )

        return value * gate

    def get_config(self):
        config = super().get_config()

        config.update({
            "output_dim": self.output_dim
        })

        return config

@keras.saving.register_keras_serializable(
    package="DiseaseProgression"
)
class FourierTimeEncoder(keras.layers.Layer):
    def __init__(
        self,
        time_dim=16,
        n_frequencies=4,
        **kwargs
    ):
        super().__init__(**kwargs)

        self.time_dim = time_dim
        self.n_frequencies = n_frequencies

        self.projection = layers.Dense(
            time_dim,
            activation="silu",
            name="time_projection"
        )

    def call(
        self,
        inputs
    ):
        t, dt = inputs
        frequencies = ops.power(
            ops.cast(2.0, t.dtype),
            ops.arange(
                self.n_frequencies,
                dtype=t.dtype
            )
        )

        t_angles = (
            ops.cast(
                2.0 * math.pi,
                t.dtype
            )
            * t
            * frequencies
        )

        dt_angles = (
            ops.cast(
                2.0 * math.pi,
                t.dtype
            )
            * dt
            * frequencies
        )

        time_features = ops.concatenate(
            [   
                t,
                ops.sin(t_angles),
                ops.cos(t_angles),
                dt,
                ops.sin(dt_angles),
                ops.cos(dt_angles),
            ],
            axis=-1
        )

        return self.projection(time_features)

    def get_config(self):
        config = super().get_config()

        config.update({
            "time_dim": self.time_dim,
            "n_frequencies": self.n_frequencies
        })

        return config


@keras.saving.register_keras_serializable(
    package="DiseaseProgression"
)
class InitialReduction(layers.Layer):
    def __init__(
        self,
        output_dim,
        use_layer_norm=True,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.output_dim = output_dim
        self.use_layer_norm = use_layer_norm

        if use_layer_norm:
            self.norm = layers.LayerNormalization(
                name = "pre-norm"
            )

        self.swiglu = SwiGLU(
            output_dim,
            name="swiglu"
        )

    def call(self, inputs):
        x = inputs

        if self.use_layer_norm:
            x = self.norm(x)

        return self.swiglu(x)

    def get_config(self):
        config = super().get_config()
        config.update({
            "output_dim": self.output_dim,
            "use_layer_norm": self.use_layer_norm
        })

        return config


@keras.saving.register_keras_serializable(
    package="DiseaseProgression"
)
class TemporalProgressionBlock(layers.Layer):
    def __init__(
        self,
        state_dim,
        use_time=True,
        use_gate=True,
        use_residual=True,
        use_interaction=True,
        delta_dropout=0.0,
        initial_residual_scale=0.1,
        **kwargs
    ):
        super().__init__(**kwargs)

        self.state_dim = state_dim

        self.use_time = use_time
        self.use_gate = use_gate
        self.use_residual = use_residual

        self.use_interaction = use_interaction


        self.initial_residual_scale = (
            initial_residual_scale
        )

        self.delta_dropout_rate = delta_dropout

        self.residual_scale_logit = None

        self.previous_state_norm = layers.LayerNormalization(
            name="previous_state_norm"
        )

        self.context_projection = SwiGLU(self.state_dim, name="context_projection")
        self.context_norm = layers.LayerNormalization(name="context_norm")

        self.delta_norm = layers.LayerNormalization(name="delta_norm")
        self.delta_fusion = layers.Dense(
            state_dim * 2,
            name="input_projection"
        )
        self.delta_dropout = layers.Dropout(self.delta_dropout_rate, name="delta_dropout")
        self.delta_direction_network = SwiGLU(self.state_dim, name="delta_direction")

        self.delta_magnitude_network = layers.Dense(1, activation="softplus", name="delta_magnitude")

        if self.use_gate:

            self.gate_network = layers.Dense(
                state_dim,
                activation="sigmoid",
                name="temporal_gate"
            )

    def build(self, input_shape):
        # convert desired initial scale to sigmoid logit
        if self.initial_residual_scale is not None:
            initial_logit = math.log(
                float(self.initial_residual_scale)
                / (1.0 - self.initial_residual_scale)
            )
            self.residual_scale_logit = self.add_weight(
                name="residual_scale",
                shape=(),
                initializer=keras.initializers.Constant(
                    initial_logit
                ),
                trainable=True
            )

        super().build(input_shape)

    def call(
        self,
        inputs,
        training=None,
    ):
        if self.use_time:
            
            (
                current_input,
                previous_state,
                time_embedding,
            ) = inputs


        else:

            (
                current_input,
                previous_state
            ) = inputs

            time_embedding = None

        #previous disease state
        previous_features = (
            self.previous_state_norm(previous_state)
        )

        # patient context
        context = self.context_projection(current_input)
        context = self.context_norm(context)

        feature_difference = context - previous_features

        if self.use_interaction:
            feature_interaction = context * previous_features
        else:
            feature_interaction = None

        delta_inputs = [
            previous_features,
            context,
            feature_difference,
        ]

        if self.use_interaction:
            delta_inputs.append(feature_interaction)

        if self.use_time:
            delta_inputs.append(
                time_embedding
            )

        delta_input = ops.concatenate(delta_inputs, axis=-1)

        delta_features = self.delta_norm(delta_input)
        delta_features = self.delta_fusion(delta_features)

        delta_features = self.delta_dropout(delta_features, training=training)

        delta_direction = self.delta_direction_network(delta_features)
        direction_norm = ops.sqrt(
            ops.sum(
                ops.square(delta_direction),
                axis=-1,
                keepdims=True
            ) + 1e-8
        )

        delta_direction = delta_direction / direction_norm

        delta_magnitude = self.delta_magnitude_network(delta_features)

        delta = delta_direction * delta_magnitude

        #temporal gate
        if self.use_gate:
            gate_inputs = [
                previous_features,
                context,
                feature_difference,
                delta_direction
            ]

            if self.use_interaction:
                gate_inputs.append(feature_interaction)

            if self.use_time:
                gate_inputs.append(time_embedding)


            gate_input = ops.concatenate(
                gate_inputs,
                axis=-1
            )

            gate = self.gate_network(gate_input)

        else:
            gate = ops.ones_like(
                delta
            )

        if self.initial_residual_scale is not None:
            residual_scale = ops.sigmoid(self.residual_scale_logit)
            update = residual_scale * gate * delta
        else:
            residual_scale = None
            update = gate * delta
        # residual progression
        if self.use_residual:
            state = previous_state + update
        else:
            state = update

        return {
            "state": state,
            "delta_magnitude": delta_magnitude,
            "residual_scale": residual_scale,
            "gate": gate,
        }


    def get_config(self):
        config = super().get_config()

        config.update({
            "state_dim": self.state_dim,
            "use_time": self.use_time,
            "use_gate": self.use_gate,
            "use_residual": self.use_residual,
            "use_interaction": self.use_interaction,
            "initial_residual_scale": self.initial_residual_scale,
            "delta_dropout": self.delta_dropout_rate
        })

        return config


@keras.saving.register_keras_serializable(
    package="DiseaseProgression"
)
class DiseaseProgressionDecoder(keras.layers.Layer):
    def __init__(
        self,
        hidden_dims=(128, 64, 32),
        time_points=(0, 6, 12, 24),
        output_dim=3,
        time_dim=16,
        n_time_frequencies=4,
        temporal_levels=None,
        use_time=True,
        use_gate=True,
        use_residual=True,
        use_interaction=True,
        delta_dropout=0.5,
        initial_residual_scale=0.1,
        **kwargs
    ):
        super().__init__(**kwargs)

        self.hidden_dims = hidden_dims
        self.time_points = time_points

        self.output_dim = output_dim
        self.time_dim = time_dim

        self.n_time_frequencies = n_time_frequencies

        self.use_gate = use_gate
        self.use_time = use_time
        self.use_residual = use_residual
        self.use_interaction = use_interaction

        self.initial_residual_scale = initial_residual_scale
        self.delta_dropout = float(delta_dropout)

        if len(self.hidden_dims) == 0:
            raise ValueError("hidden_dims cannot be empty.")

        if len(self.time_points) == 0:
            raise ValueError("time_points cannot be empty.")

        if self.time_points[0] != 0:
            raise ValueError("first timepoint must be baseline 0.")

        if temporal_levels is None:
            temporal_levels = (True,) * len(self.hidden_dims)

        self.temporal_levels = tuple(temporal_levels)

        self.max_time = float(max(self.time_points))

        if self.use_time:
            self.time_encoder = FourierTimeEncoder(
                time_dim=time_dim,
                n_frequencies=n_time_frequencies,
                name="time_encoder"
            )
        else:
            self.time_encoder = None

        self.initial_layers = []

        #initial layers for T0
        for level, hidden_dim in enumerate(self.hidden_dims):
            layer = InitialReduction(
                output_dim=hidden_dim,
                name=f"initial_level_{level}_dim_{hidden_dim}"
            )

            self.initial_layers.append(layer)

        # temporal blocks
        self.temporal_blocks = []

        for level, hidden_dim in enumerate(self.hidden_dims):
            if self.temporal_levels[level]:
                temporal_block = TemporalProgressionBlock(
                    state_dim=hidden_dim,
                    use_time=use_time,
                    use_gate=use_gate,
                    use_residual=use_residual,
                    use_interaction=use_interaction,
                    delta_dropout=delta_dropout,
                    initial_residual_scale=initial_residual_scale,
                    name = f"temporal_level_{level}_dim_{hidden_dim}"
                )

            else:
                temporal_block = None

            self.temporal_blocks.append(temporal_block)

        # output head
        self.output_head = layers.Dense(
            output_dim,
            activation="softmax",
            name ="output_head"
        )

    def _get_time_embedding(
        self,
        reference_tensor,
        current_time,
        previous_time
    ):
        if not self.use_time:
            return None

        batch_size = ops.shape(
            reference_tensor
        )[0]

        dtype = reference_tensor.dtype

        normalized_t = float(current_time) / self.max_time
        normalized_dt = float(current_time - previous_time) / self.max_time

        t = ops.ones(
            (batch_size, 1),
            dtype=dtype
        ) * normalized_t

        dt = ops.ones(
            (batch_size, 1),
            dtype=dtype
        ) * normalized_dt

        return self.time_encoder(
            (t, dt)
        )

    def call(
        self,
        inputs,
        training=None,
        return_details=False
    ):
            
        z = inputs

        baseline_states = []
        x = z

        # baseline T0
        for layer in self.initial_layers:
            x = layer(x)

            baseline_states.append(x)

        previous_states = list(baseline_states)

        baseline_prediction = self.output_head(baseline_states[-1])

        predictions = [baseline_prediction]

        #store for analysis
        hidden_history = [
            [state] for state in baseline_states
        ]
        residual_scale_history = [
            [] for _ in self.hidden_dims
        ]
        gate_history = [
            [] for _ in self.hidden_dims
        ]
        delta_magnitude_history = [
            [] for _ in self.hidden_dims
        ]

        for time_index in range(1, len(self.time_points)):
            previous_time = self.time_points[time_index -1]
            current_time = self.time_points[time_index]

            #time encoding
            time_embedding = self._get_time_embedding(
                reference_tensor=z,
                current_time=current_time,
                previous_time=previous_time
            )

            current_states = []
            vertical_input = z

            for level in range(len(self.hidden_dims)):
                previous_state = previous_states[level]
                temporal_block = self.temporal_blocks[level]

                if temporal_block is not None:
                    if self.use_time:
                        block_input = (
                            vertical_input,
                            previous_state,
                            time_embedding,
                        )
                    else:
                        block_input = (
                            vertical_input,
                            previous_state,
                        )

                    result = temporal_block(block_input, training=training)

                    current_state = result["state"]

                    residual_scale_history[level].append(result["residual_scale"])
                    gate_history[level].append(result["gate"])
                    delta_magnitude_history[level].append(result["delta_magnitude"])

                else:
                    current_state = self.initial_layers[level](vertical_input)

                current_states.append(current_state)
                hidden_history[level].append(current_state)

                vertical_input = current_state

            prediction = self.output_head(current_states[-1])
            predictions.append(prediction)

            previous_states = current_states

        predictions = ops.stack(predictions, axis=1)

        if not return_details:
            return predictions

        return {
            "predictions": predictions,
            "hidden_states": hidden_history,
            "residual_scales": residual_scale_history,
            "gates": gate_history,
            "delta_magnitudes": delta_magnitude_history
        }

    def get_config(self):
        config = super().get_config()
        config.update({
            "hidden_dims": self.hidden_dims,
            "time_points": self.time_points,
            "output_dim": self.output_dim,
            "time_dim": self.time_dim,
            "n_time_frequencies": self.n_time_frequencies,
            "temporal_levels": self.temporal_levels,
            "use_time": self.use_time,
            "use_gate": self.use_gate,
            "use_residual": self.use_residual,
            "use_interaction": self.use_interaction,
            "delta_dropout": self.delta_dropout,
            "initial_residual_scale": self.initial_residual_scale
        })

        return config

@keras.saving.register_keras_serializable(package="DiseaseProgression")
class HorizonSpecificDecoder(keras.layers.Layer):
    """
    Horizon-specific ablation baseline matching DiseaseProgressionDecoder's
    Pre-LayerNorm + SwiGLU representation blocks without temporal state recurrence
    or explicit time embeddings.
    """
    def __init__(
        self,
        hidden_dims=(128, 64, 32),
        time_points=(0, 6, 12, 24),
        output_dim=3,
        dropout_rate=0.0,
        use_layer_norm=True,
        share_output_head=True,
        **kwargs
    ):
        super().__init__(**kwargs)

        if len(hidden_dims) == 0:
            raise ValueError("hidden_dims cannot be empty.")
        if len(time_points) == 0:
            raise ValueError("time_points cannot be empty.")
        if time_points[0] != 0:
            raise ValueError("first timepoint must be baseline 0.")
        if not 0.0 <= dropout_rate < 1.0:
            raise ValueError("dropout_rate must be in [0, 1).")

        self.hidden_dims = tuple(hidden_dims)
        self.time_points = tuple(time_points)
        self.output_dim = output_dim
        self.dropout_rate = float(dropout_rate)
        self.use_layer_norm = use_layer_norm
        self.share_output_head = share_output_head

        # Independent Pre-Norm + SwiGLU stacks per time horizon
        self.horizon_branches = []
        for t in self.time_points:
            branch_layers = []
            for level, hidden_dim in enumerate(self.hidden_dims):
                branch_layers.append(
                    InitialReduction(
                        output_dim=hidden_dim,
                        use_layer_norm=self.use_layer_norm,
                        name=f"horizon_t{t}_level_{level}_dim_{hidden_dim}"
                    )
                )
                if self.dropout_rate > 0.0:
                    branch_layers.append(
                        layers.Dropout(
                            self.dropout_rate,
                            name=f"horizon_t{t}_dropout_{level}"
                        )
                    )
            self.horizon_branches.append(branch_layers)

        # Shared vs. per-horizon classification head
        if self.share_output_head:
            self.output_head = layers.Dense(
                self.output_dim,
                activation="softmax",
                name="output_head"
            )
            self.output_heads = None
        else:
            self.output_head = None
            self.output_heads = [
                layers.Dense(
                    self.output_dim,
                    activation="softmax",
                    name=f"output_head_t{t}"
                )
                for t in self.time_points
            ]

    def call(self, inputs, training=None, return_details=False):
        z = inputs
        predictions = []
        # Match DiseaseProgressionDecoder shape: [level][time_index]
        hidden_history = [[] for _ in self.hidden_dims]

        for time_idx, branch_layers in enumerate(self.horizon_branches):
            x = z
            level_idx = 0

            for layer in branch_layers:
                if isinstance(layer, layers.Dropout):
                    x = layer(x, training=training)
                else:
                    x = layer(x)
                    hidden_history[level_idx].append(x)
                    level_idx += 1

            head = (
                self.output_head
                if self.share_output_head
                else self.output_heads[time_idx]
            )
            predictions.append(head(x))

        predictions = ops.stack(predictions, axis=1)

        if not return_details:
            return predictions

        return {
            "predictions": predictions,
            "hidden_states": hidden_history,
        }

    def get_config(self):
        config = super().get_config()
        config.update({
            "hidden_dims": self.hidden_dims,
            "time_points": self.time_points,
            "output_dim": self.output_dim,
            "dropout_rate": self.dropout_rate,
            "use_layer_norm": self.use_layer_norm,
            "share_output_head": self.share_output_head,
        })
        return config
        




    


    