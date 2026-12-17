EVALUATION_CONFIG = {
    "name": "ensemble_proposed_with_mean_standarization",
    "model_path": "models/proposed_with_mean_standarization",
    "modalities": ("mri", "pet", "cog", "csf", "rf"),
    "preprocessing_path": "results/cv/mean_standarization_pipeline",
    "results_dir": "results",
    "n_folds": 10,
    "horizons": ("T0", "T6", "T12", "T24"),
    # Calibration settings (runs both uncalibrated & calibrated when True)
    "run_calibration": True,
    "calibration_mode": "horizon",   # "horizon" (T0..T24) or "scalar"
    "calibration_scope": "shared",   # "shared" (OOF pooled) or "per_model"
    "temp_bounds": (0.05, 10.0),
    "n_calibration_bins": 10,
    # Participant-level cluster bootstrap settings
    "n_bootstrap": 1000,
    "ci_level": 0.95,
    "bootstrap_seed": 42,
    # Outputs
    "save_trajectory_figures": True,
    #adpg_figures
    "paper_figure_cols": 4,
    "paper_figures": [
        {
            "name": "stable",
            "samples": [
                (272, "m0"),
                (4028, "m24"),
                (403, "m12"),
                (1280, "m120"),
                (307, "m0"),
                (4185, "m12"),
                (1140, "m12"),
                (1122, "m84"),
                (400, "m24"),
                (1001, "m6"),
                (91, "m24"),
                (4894, "m0")
            ],
        },
        {
            "name": "converter",
            "samples": [
                (1169, "m36"),
                (558, "m24"),
                (442, "m6"),
                (549, "m12"),
                (695, "m0"),
                (442, "m0"),
                (126, "m12"),
                (1121, "m0"),
            ],
        },
        {
            "name": "converter_trajectory",
            "samples": [
                (4030, "m0"),
                (4030, "m12"),
                (4030, "m36"),
                (4030, "m48"),
                (915, "m0"),
                (915, "m6"),
                (915, "m12"),
                (915, "m24"),
                (545, "m12"),
                (545, "m24"),
                (545, "m48"),
                (545, "m72"),
            ],
        },
        {
            "name": "misclassification",
            "samples": [
                (112, "m0"),
                (416, "m132"),
                (2073, "m24"),
                (899, "m12"),
                (2077, "m12"),
                (4506, "m0"),
                (925, "m48"),
                (5123, "m6"),
            ],
        },
    ],
}