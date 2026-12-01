from experiments.configs.base import RANDOM_STATE
DUMMY_CONFIGS = [
    {
        "name": "dummy_persistence",

        "baseline": {
            "strategy": "persistence",  # persistence | random
            "random_state": RANDOM_STATE,
        },
    },
    {
        "name": "dummy_random",

        "baseline": {
            "strategy": "random",
            "random_state": RANDOM_STATE,
        },
    }
]