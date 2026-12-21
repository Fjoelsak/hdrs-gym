"""HDRS-Gym: remanufacturing flow shop scheduling environment.

Importing this package registers the environment with Gymnasium as
``HDRS-v0``. A scenario config is required::

    import gymnasium as gym
    import HDRSEnv
    from HDRSEnv.config import load_config

    env = gym.make("HDRS-v0", config=load_config("smartphone_medium_load"))
"""

from gymnasium.envs.registration import register, registry

if "HDRS-v0" not in registry:
    register(
        id="HDRS-v0",
        entry_point="HDRSEnv.manufactoring_env:TTAEnvironment",
    )
