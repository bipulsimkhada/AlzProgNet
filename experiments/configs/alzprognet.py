MODALITIES = {
    "mri": (6, slice(None, 6)),
    "pet": (2, slice(6, 8)),
    "cog": (11, slice(8, 19)),
    "csf": (3, slice(19, 22)),
    "rf":  (4, slice(22, 26)),
}

ALZPROGNET_CONFIGS = [
    # {
    #     "name": "proposed_median_min-max",
    #     "modalities": ("mri", "pet", "cog", "csf", "rf"),
    #     "model": {
    #         "imputer": "median",
    #         "scaling": "min-max",
    #         "batch_size": 32,
    #         "temporal_levels": (True, True, False),
    #         "num_transformer_layers": 3,
    #         "use_time": True,
    #         "use_gate": True,
    #         "use_interaction": True,
    #     },
    #     "loss": {
    #         "transition_loss_weight": 4, #s1_loss_7
    #         "transition_loss": "mse",
    #         "stable_transition_weight": 1.5,
    #         "converter_transition_weight": 2.0,
    #         "converter_sample_weight": 3, #s2_loss_5
    #         "huber_delta": 1.0,
    #         "stable_time_weights": [1.0, 1.0, 1.0, 1.0],
    #         "converter_time_weights": [1.0, 1.0, 1.0, 1.0],
    #     }
    # },
    # {
    #     "name": "proposed_with_mean_standarization_base_loss",
    #     "modalities": ("mri", "pet", "cog", "csf", "rf"),
    #     "model": {
    #         "imputer": "mean",
    #         "scaling": "standarization",
    #         "batch_size": 32,
    #         "temporal_levels": (True, True, False),
    #         "num_transformer_layers": 3,
    #         "use_time": True,
    #         "use_gate": True,
    #         "use_interaction": True,
    #     },
    #     "loss": {
    #         "transition_loss_weight": 1,
    #         "transition_loss": "mse",
    #         "stable_transition_weight": 1,
    #         "converter_transition_weight": 1,
    #         "converter_sample_weight": 1,
    #         "huber_delta": 1.0,
    #         "stable_time_weights": [1.0, 1.0, 1.0, 1.0],
    #         "converter_time_weights": [1.0, 1.0, 1.0, 1.0],
    #     }
    # },
    # {
    #     "name": "proposed_with_base_and_transition_loss_weight",
    #     "modalities": ("mri", "pet", "cog", "csf", "rf"),
    #     "model": {
    #         "imputer": "mean",
    #         "scaling": "standarization",
    #         "batch_size": 32,
    #         "temporal_levels": (True, True, False),
    #         "num_transformer_layers": 3,
    #         "use_time": True,
    #         "use_gate": True,
    #         "use_interaction": True,
    #     },
    #     "loss": {
    #         "transition_loss_weight": 4,
    #         "transition_loss": "mse",
    #         "stable_transition_weight": 1,
    #         "converter_transition_weight": 1,
    #         "converter_sample_weight": 1,
    #         "huber_delta": 1.0,
    #         "stable_time_weights": [1.0, 1.0, 1.0, 1.0],
    #         "converter_time_weights": [1.0, 1.0, 1.0, 1.0],
    #     }
    # },
    # {
    #     "name": "proposed_with_base_and_converter_sample_weight",
    #     "modalities": ("mri", "pet", "cog", "csf", "rf"),
    #     "model": {
    #         "imputer": "mean",
    #         "scaling": "standarization",
    #         "batch_size": 32,
    #         "temporal_levels": (True, True, False),
    #         "num_transformer_layers": 3,
    #         "use_time": True,
    #         "use_gate": True,
    #         "use_interaction": True,
    #     },
    #     "loss": {
    #         "transition_loss_weight": 1,
    #         "transition_loss": "mse",
    #         "stable_transition_weight": 1,
    #         "converter_transition_weight": 1,
    #         "converter_sample_weight": 3,
    #         "huber_delta": 1.0,
    #         "stable_time_weights": [1.0, 1.0, 1.0, 1.0],
    #         "converter_time_weights": [1.0, 1.0, 1.0, 1.0],
    #     }
    # },
    # {
    #     "name": "proposed_with_base_and_transition_weight",
    #     "modalities": ("mri", "pet", "cog", "csf", "rf"),
    #     "model": {
    #         "imputer": "mean",
    #         "scaling": "standarization",
    #         "batch_size": 32,
    #         "temporal_levels": (True, True, False),
    #         "num_transformer_layers": 3,
    #         "use_time": True,
    #         "use_gate": True,
    #         "use_interaction": True,
    #     },
    #     "loss": {
    #         "transition_loss_weight": 1,
    #         "transition_loss": "mse",
    #         "stable_transition_weight": 1.5,
    #         "converter_transition_weight": 2,
    #         "converter_sample_weight": 1,
    #         "huber_delta": 1.0,
    #         "stable_time_weights": [1.0, 1.0, 1.0, 1.0],
    #         "converter_time_weights": [1.0, 1.0, 1.0, 1.0],
    #     }
    # },
    # {
    #     "name": "proposed_with_mean_min-max",
    #     "modalities": ("mri", "pet", "cog", "csf", "rf"),
    #     "model": {
    #         "imputer": "mean",
    #         "scaling": "min-max",
    #         "batch_size": 32,
    #         "temporal_levels": (True, True, False),
    #         "num_transformer_layers": 3,
    #         "use_time": True,
    #         "use_gate": True,
    #         "use_interaction": True,
    #     },
    #     "loss": {
    #         "transition_loss_weight": 4, #s1_loss_7
    #         "transition_loss": "mse",
    #         "stable_transition_weight": 1.5,
    #         "converter_transition_weight": 2.0,
    #         "converter_sample_weight": 3, #s2_loss_5
    #         "huber_delta": 1.0,
    #         "stable_time_weights": [1.0, 1.0, 1.0, 1.0],
    #         "converter_time_weights": [1.0, 1.0, 1.0, 1.0],
    #     }
    # },
    # {
    #     "name": "proposed_with_mean_standarization",
    #     "modalities": ("mri", "pet", "cog", "csf", "rf"),
    #     "model": {
    #         "imputer": "mean",
    #         "scaling": "standarization",
    #         "batch_size": 32,
    #         "temporal_levels": (True, True, False),
    #         "num_transformer_layers": 3,
    #         "use_time": True,
    #         "use_gate": True,
    #         "use_interaction": True,
    #         "return_details": True,
    #     },
    #     "loss": {
    #         "transition_loss_weight": 4, #s1_loss_7
    #         "transition_loss": "mse",
    #         "stable_transition_weight": 1.5,
    #         "converter_transition_weight": 2.0,
    #         "converter_sample_weight": 3, #s2_loss_5
    #         "huber_delta": 1.0,
    #         "stable_time_weights": [1.0, 1.0, 1.0, 1.0],
    #         "converter_time_weights": [1.0, 1.0, 1.0, 1.0],
    #     }
    # },
    # {
    #         "name": "proposed_with_median_standarization",
    #         "modalities": ("mri", "pet", "cog", "csf", "rf"),
    #         "model": {
    #             "imputer": "median",
    #             "scaling": "standarization",
    #             "batch_size": 32,
    #             "temporal_levels": (True, True, False),
    #             "num_transformer_layers": 3,
    #             "use_time": True,
    #             "use_gate": True,
    #             "use_interaction": True,
    #         },
    #         "loss": {
    #             "transition_loss_weight": 4, #s1_loss_7
    #             "transition_loss": "mse",
    #             "stable_transition_weight": 1.5,
    #             "converter_transition_weight": 2.0,
    #             "converter_sample_weight": 3, #s2_loss_5
    #             "huber_delta": 1.0,
    #             "stable_time_weights": [1.0, 1.0, 1.0, 1.0],
    #             "converter_time_weights": [1.0, 1.0, 1.0, 1.0],
    #         }
    #     },
    # {
    #     "name": "proposed_with_mean_standarization_wo_transformer",
    #     "modalities": ("mri", "pet", "cog", "csf", "rf"),
    #     "model": {
    #         "imputer": "mean",
    #         "scaling": "standarization",
    #         "batch_size": 32,
    #         "temporal_levels": (True, True, False),
    #         "num_transformer_layers": 0,
    #         "use_time": True,
    #         "use_gate": True,
    #         "use_interaction": True,
    #     },
    #     "loss": {
    #         "transition_loss_weight": 4, #s1_loss_7
    #         "transition_loss": "mse",
    #         "stable_transition_weight": 1.5,
    #         "converter_transition_weight": 2.0,
    #         "converter_sample_weight": 3, #s2_loss_5
    #         "huber_delta": 1.0,
    #         "stable_time_weights": [1.0, 1.0, 1.0, 1.0],
    #         "converter_time_weights": [1.0, 1.0, 1.0, 1.0],
    #     }
    # },
    # {
    #     "name": "proposed_with_mean_standarization_wo_temporal",
    #     "modalities": ("mri", "pet", "cog", "csf", "rf"),
    #     "model": {
    #         "imputer": "mean",
    #         "scaling": "standarization",
    #         "batch_size": 32,
    #         "temporal_levels": (False, False, False),
    #         "num_transformer_layers": 3,
    #         "use_time": True,
    #         "use_gate": True,
    #         "use_interaction": True,
    #     },
    #     "loss": {
    #         "transition_loss_weight": 4, #s1_loss_7
    #         "transition_loss": "mse",
    #         "stable_transition_weight": 1.5,
    #         "converter_transition_weight": 2.0,
    #         "converter_sample_weight": 3, #s2_loss_5
    #         "huber_delta": 1.0,
    #         "stable_time_weights": [1.0, 1.0, 1.0, 1.0],
    #         "converter_time_weights": [1.0, 1.0, 1.0, 1.0],
    #     }
    # },
    # {
    #     "name": "proposed_with_mean_standarization_wo_time",
    #     "modalities": ("mri", "pet", "cog", "csf", "rf"),
    #     "model": {
    #         "imputer": "mean",
    #         "scaling": "standarization",
    #         "batch_size": 32,
    #         "temporal_levels": (True, True, False),
    #         "num_transformer_layers": 3,
    #         "use_time": False,
    #         "use_gate": True,
    #         "use_interaction": True,
    #     },
    #     "loss": {
    #         "transition_loss_weight": 4, #s1_loss_7
    #         "transition_loss": "mse",
    #         "stable_transition_weight": 1.5,
    #         "converter_transition_weight": 2.0,
    #         "converter_sample_weight": 3, #s2_loss_5
    #         "huber_delta": 1.0,
    #         "stable_time_weights": [1.0, 1.0, 1.0, 1.0],
    #         "converter_time_weights": [1.0, 1.0, 1.0, 1.0],
    #     }
    # },
    # {
    #     "name": "proposed_with_mean_standarization_base_model",
    #     "modalities": ("mri", "pet", "cog", "csf", "rf"),
    #     "model": {
    #         "imputer": "mean",
    #         "scaling": "standarization",
    #         "batch_size": 32,
    #         "temporal_levels": (False, False, False),
    #         "num_transformer_layers": 0,
    #         "use_time": False,
    #         "use_gate": False,
    #         "use_interaction": False,
    #     },
    #     "loss": {
    #         "transition_loss_weight": 4, #s1_loss_7
    #         "transition_loss": "mse",
    #         "stable_transition_weight": 1.5,
    #         "converter_transition_weight": 2.0,
    #         "converter_sample_weight": 3, #s2_loss_5
    #         "huber_delta": 1.0,
    #         "stable_time_weights": [1.0, 1.0, 1.0, 1.0],
    #         "converter_time_weights": [1.0, 1.0, 1.0, 1.0],
    #     }
    # },
    # {
    #     "name": "proposed_with_mean_standarization_wo_mri",
    #     "modalities": ("pet", "cog", "csf", "rf"),
    #     "model": {
    #         "imputer": "mean",
    #         "scaling": "standarization",
    #         "batch_size": 32,
    #         "temporal_levels": (True, True, False),
    #         "num_transformer_layers": 3,
    #         "use_time": True,
    #         "use_gate": True,
    #         "use_interaction": True,
    #     },
    #     "loss": {
    #         "transition_loss_weight": 4, #s1_loss_7
    #         "transition_loss": "mse",
    #         "stable_transition_weight": 1.5,
    #         "converter_transition_weight": 2.0,
    #         "converter_sample_weight": 3, #s2_loss_5
    #         "huber_delta": 1.0,
    #         "stable_time_weights": [1.0, 1.0, 1.0, 1.0],
    #         "converter_time_weights": [1.0, 1.0, 1.0, 1.0],
    #     }
    # },
    # {
    #     "name": "proposed_with_mean_standarization_wo_pet",
    #     "modalities": ("mri", "cog", "csf", "rf"),
    #     "model": {
    #         "imputer": "mean",
    #         "scaling": "standarization",
    #         "batch_size": 32,
    #         "temporal_levels": (True, True, False),
    #         "num_transformer_layers": 3,
    #         "use_time": True,
    #         "use_gate": True,
    #         "use_interaction": True,
    #     },
    #     "loss": {
    #         "transition_loss_weight": 4, #s1_loss_7
    #         "transition_loss": "mse",
    #         "stable_transition_weight": 1.5,
    #         "converter_transition_weight": 2.0,
    #         "converter_sample_weight": 3, #s2_loss_5
    #         "huber_delta": 1.0,
    #         "stable_time_weights": [1.0, 1.0, 1.0, 1.0],
    #         "converter_time_weights": [1.0, 1.0, 1.0, 1.0],
    #     }
    # },
    # {
    #     "name": "proposed_with_mean_standarization_wo_cog",
    #     "modalities": ("mri", "pet", "csf", "rf"),
    #     "model": {
    #         "imputer": "mean",
    #         "scaling": "standarization",
    #         "batch_size": 32,
    #         "temporal_levels": (True, True, False),
    #         "num_transformer_layers": 3,
    #         "use_time": True,
    #         "use_gate": True,
    #         "use_interaction": True,
    #     },
    #     "loss": {
    #         "transition_loss_weight": 4, #s1_loss_7
    #         "transition_loss": "mse",
    #         "stable_transition_weight": 1.5,
    #         "converter_transition_weight": 2.0,
    #         "converter_sample_weight": 3, #s2_loss_5
    #         "huber_delta": 1.0,
    #         "stable_time_weights": [1.0, 1.0, 1.0, 1.0],
    #         "converter_time_weights": [1.0, 1.0, 1.0, 1.0],
    #     }
    # },
    # {
    #     "name": "proposed_with_mean_standarization_wo_csf",
    #     "modalities": ("mri", "pet", "cog", "rf"),
    #     "model": {
    #         "imputer": "mean",
    #         "scaling": "standarization",
    #         "batch_size": 32,
    #         "temporal_levels": (True, True, False),
    #         "num_transformer_layers": 3,
    #         "use_time": True,
    #         "use_gate": True,
    #         "use_interaction": True,
    #     },
    #     "loss": {
    #         "transition_loss_weight": 4, #s1_loss_7
    #         "transition_loss": "mse",
    #         "stable_transition_weight": 1.5,
    #         "converter_transition_weight": 2.0,
    #         "converter_sample_weight": 3, #s2_loss_5
    #         "huber_delta": 1.0,
    #         "stable_time_weights": [1.0, 1.0, 1.0, 1.0],
    #         "converter_time_weights": [1.0, 1.0, 1.0, 1.0],
    #     }
    # },
    # {
    #     "name": "proposed_with_mean_standarization_wo_rf",
    #     "modalities": ("mri", "pet", "cog", "csf"),
    #     "model": {
    #         "imputer": "mean",
    #         "scaling": "standarization",
    #         "batch_size": 32,
    #         "temporal_levels": (True, True, False),
    #         "num_transformer_layers": 3,
    #         "use_time": True,
    #         "use_gate": True,
    #         "use_interaction": True,
    #     },
    #     "loss": {
    #         "transition_loss_weight": 4, #s1_loss_7
    #         "transition_loss": "mse",
    #         "stable_transition_weight": 1.5,
    #         "converter_transition_weight": 2.0,
    #         "converter_sample_weight": 3, #s2_loss_5
    #         "huber_delta": 1.0,
    #         "stable_time_weights": [1.0, 1.0, 1.0, 1.0],
    #         "converter_time_weights": [1.0, 1.0, 1.0, 1.0],
    #     }
    # },
    # # new configs for reviewers response
    # {
    #     "name": "proposed_with_mean_standarization_cog",
    #     "modalities": ("cog",),
    #     "model": {
    #         "imputer": "mean",
    #         "scaling": "standarization",
    #         "batch_size": 32,
    #         "temporal_levels": (True, True, False),
    #         "num_transformer_layers": 3,
    #         "use_time": True,
    #         "use_gate": True,
    #         "use_interaction": True,
    #     },
    #     "loss": {
    #         "transition_loss_weight": 4, #s1_loss_7
    #         "transition_loss": "mse",
    #         "stable_transition_weight": 1.5,
    #         "converter_transition_weight": 2.0,
    #         "converter_sample_weight": 3, #s2_loss_5
    #         "huber_delta": 1.0,
    #         "stable_time_weights": [1.0, 1.0, 1.0, 1.0],
    #         "converter_time_weights": [1.0, 1.0, 1.0, 1.0],
    #     }
    # },
    # {
    #     "name": "proposed_with_mean_standarization_cog_rf",
    #     "modalities": ("cog", "rf"),
    #     "model": {
    #         "imputer": "mean",
    #         "scaling": "standarization",
    #         "batch_size": 32,
    #         "temporal_levels": (True, True, False),
    #         "num_transformer_layers": 3,
    #         "use_time": True,
    #         "use_gate": True,
    #         "use_interaction": True,
    #     },
    #     "loss": {
    #         "transition_loss_weight": 4, #s1_loss_7
    #         "transition_loss": "mse",
    #         "stable_transition_weight": 1.5,
    #         "converter_transition_weight": 2.0,
    #         "converter_sample_weight": 3, #s2_loss_5
    #         "huber_delta": 1.0,
    #         "stable_time_weights": [1.0, 1.0, 1.0, 1.0],
    #         "converter_time_weights": [1.0, 1.0, 1.0, 1.0],
    #     }
    # },
    # {
    #     "name": "horizon_specific_shared_head_mean_standarization",
    #     "modalities": ("mri", "pet", "cog", "csf", "rf"),
    #     "model": {
    #         "imputer": "mean",
    #         "scaling": "standarization",
    #         "batch_size": 32,
    #         "num_transformer_layers": 3,
    #         "decoder_type": "horizon_specific",
    #         "horizon_dropout_rate": 0.0,
    #         "horizon_use_layer_norm": True,
    #         "share_output_head": True,
    #         "return_details": True,
    #     },
    #     "loss": {
    #         "transition_loss_weight": 4,
    #         "transition_loss": "mse",
    #         "stable_transition_weight": 1.5,
    #         "converter_transition_weight": 2.0,
    #         "converter_sample_weight": 3,
    #         "huber_delta": 1.0,
    #         "stable_time_weights": [1.0, 1.0, 1.0, 1.0],
    #         "converter_time_weights": [1.0, 1.0, 1.0, 1.0],
    #     },
    # },
    # {
    #     "name": "horizon_specific_independent_heads_mean_standarization",
    #     "modalities": ("mri", "pet", "cog", "csf", "rf"),
    #     "model": {
    #         "imputer": "mean",
    #         "scaling": "standarization",
    #         "batch_size": 32,
    #         "num_transformer_layers": 3,
    #         "decoder_type": "horizon_specific",
    #         "horizon_dropout_rate": 0.0,
    #         "horizon_use_layer_norm": True,
    #         "share_output_head": False,
    #         "return_details": True,
    #     },
    #     "loss": {
    #         "transition_loss_weight": 4,
    #         "transition_loss": "mse",
    #         "stable_transition_weight": 1.5,
    #         "converter_transition_weight": 2.0,
    #         "converter_sample_weight": 3,
    #         "huber_delta": 1.0,
    #         "stable_time_weights": [1.0, 1.0, 1.0, 1.0],
    #         "converter_time_weights": [1.0, 1.0, 1.0, 1.0],
    #     },
    # },
    # {
    #     "name": "horizon_specific_independent_heads_dropout005_mean_standarization",
    #     "modalities": ("mri", "pet", "cog", "csf", "rf"),
    #     "model": {
    #         "imputer": "mean",
    #         "scaling": "standarization",
    #         "batch_size": 32,
    #         "num_transformer_layers": 3,
    #         "decoder_type": "horizon_specific",
    #         "horizon_dropout_rate": 0.05,
    #         "horizon_use_layer_norm": True,
    #         "share_output_head": False,
    #         "return_details": True,
    #     },
    #     "loss": {
    #         "transition_loss_weight": 4,
    #         "transition_loss": "mse",
    #         "stable_transition_weight": 1.5,
    #         "converter_transition_weight": 2.0,
    #         "converter_sample_weight": 3,
    #         "huber_delta": 1.0,
    #         "stable_time_weights": [1.0, 1.0, 1.0, 1.0],
    #         "converter_time_weights": [1.0, 1.0, 1.0, 1.0],
    #     },
    # },
    # {
    #     "name": "proposed_with_mean_standarization_unweighted_cce_loss",
    #     "modalities": ("mri", "pet", "cog", "csf", "rf"),
    #     "model": {
    #         "imputer": "mean",
    #         "scaling": "standarization",
    #         "batch_size": 32,
    #         "temporal_levels": (True, True, False),
    #         "num_transformer_layers": 3,
    #         "use_time": True,
    #         "use_gate": True,
    #         "use_interaction": True,
    #         "return_details": True,
    #     },
    #     "loss": {
    #         "unweighted": True,
    #         "transition_loss_weight": 0.0,
    #         "transition_loss": "mse",
    #         "stable_transition_weight": 1.0,
    #         "converter_transition_weight": 1.0,
    #         "converter_sample_weight": 1.0,
    #         "huber_delta": 1.0,
    #         "stable_time_weights": [1.0, 1.0, 1.0, 1.0],
    #         "converter_time_weights": [1.0, 1.0, 1.0, 1.0]
    #     }
    # },
    # {
    #     "name": "proposed_with_mean_standarization_weighted_cce_loss",
    #     "modalities": ("mri", "pet", "cog", "csf", "rf"),
    #     "model": {
    #         "imputer": "mean",
    #         "scaling": "standarization",
    #         "batch_size": 32,
    #         "temporal_levels": (True, True, False),
    #         "num_transformer_layers": 3,
    #         "use_time": True,
    #         "use_gate": True,
    #         "use_interaction": True,
    #         "return_details": True,
    #     },
    #     "loss": {
    #         "unweighted": False,
    #         "transition_loss_weight": 0.0,
    #         "transition_loss": "mse",
    #         "stable_transition_weight": 1.0,
    #         "converter_transition_weight": 1.0,
    #         "converter_sample_weight": 1.0,
    #         "huber_delta": 1.0,
    #         "stable_time_weights": [1.0, 1.0, 1.0, 1.0],
    #         "converter_time_weights": [1.0, 1.0, 1.0, 1.0]
    #     }
    # },

    {
        "name": "proposed_with_mean_standarization_non_recurrent",
        "modalities": ("mri", "pet", "cog", "csf", "rf"),
        "model": {
            "imputer": "mean",
            "scaling": "standarization",
            "batch_size": 32,
            "temporal_levels": (True, True, False),
            "num_transformer_layers": 3,
            "use_time": True,
            "use_gate": False,
            "use_interaction": True,
            "return_details": True,
            "use_residual": False,
            "initial_residual_scale": None,
        },
        "loss": {
            "transition_loss_weight": 4, #s1_loss_7
            "transition_loss": "mse",
            "stable_transition_weight": 1.5,
            "converter_transition_weight": 2.0,
            "converter_sample_weight": 3, #s2_loss_5
            "huber_delta": 1.0,
            "stable_time_weights": [1.0, 1.0, 1.0, 1.0],
            "converter_time_weights": [1.0, 1.0, 1.0, 1.0],
        }
    },
    
]