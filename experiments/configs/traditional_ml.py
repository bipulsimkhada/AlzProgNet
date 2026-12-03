from experiments.configs.base import RANDOM_STATE

COMMON_SEARCH_CONFIG = {
    "n_iter": 30,
    "scoring": "f1_macro",
    "n_splits": 5,
    "random_state": RANDOM_STATE,
    "n_jobs": 20,
    "refit": True,
}

COMMON_PREPROCESSING_CONFIG = {
    "imputer": "mean",
    "scaling": "standard",
}


LR_CONFIG = {
    "name": "lr",
    "model_type": "lr",

    "search": COMMON_SEARCH_CONFIG.copy(),

    "preprocessing": COMMON_PREPROCESSING_CONFIG.copy(),

    "model_params": {
        "C": [0.001, 0.01, 0.1, 1, 10, 100],
        "solver": ["lbfgs"],
        "class_weight": ["balanced"],
    },
}


RF_CONFIG = {
    "name": "rf",
    "model_type": "rf",

    "search": COMMON_SEARCH_CONFIG.copy(),

    "preprocessing": COMMON_PREPROCESSING_CONFIG.copy(),

    "model_params": {
        "n_estimators": [200, 400, 600, 800],
        "max_depth": [None, 5, 10, 15, 20],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
        "max_features": ["sqrt", "log2", None],
        "class_weight": ["balanced", "balanced_subsample"],
    },
}


XGB_CONFIG = {
    "name": "xgb",
    "model_type": "xgb",

    "search": COMMON_SEARCH_CONFIG.copy(),

    "preprocessing": COMMON_PREPROCESSING_CONFIG.copy(),

    "model_params": {
        "n_estimators": [200, 400, 600, 800],
        "max_depth": [2, 3, 4, 5, 6],
        "learning_rate": [0.01, 0.03, 0.05, 0.1],
        "subsample": [0.7, 0.8, 0.9, 1.0],
        "colsample_bytree": [0.7, 0.8, 0.9, 1.0],
        "min_child_weight": [1, 3, 5, 7],
        "reg_alpha": [0, 0.01, 0.1, 1],
        "reg_lambda": [0.1, 1, 5, 10],
    },
}


TRADITIONAL_ML_CONFIGS = [
    LR_CONFIG,
    RF_CONFIG,
    XGB_CONFIG,
]