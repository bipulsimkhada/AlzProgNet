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
}