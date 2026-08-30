import pytest
import numpy as np

from HDRSEnv.manufactoring_env import TTAEnvironment
from agents.RandomAgent import RandomAgent
from agents.GreedyFIFOAgent import GreedyFIFOAgent


@pytest.fixture
def integration_config():
    return {
        'arrival_rate': 0.5,      # Lambda in source paper
        'max_jobs': 5,
        'quality_mu': 0,          # SD_MU in source paper
        'quality_std': 1,         # SD_STD in source paper
        'disassembly_mu': 5,      # DT_MU in source paper
        'disassembly_std': 1,     # DT_STD in source paper
        'insp_slope': 10,         # a in source paper
        'insp_inflection': 0.2,   # b in source paper
        'insp_time_min': 5,       # t_min in source paper
        'insp_time_max': 20,      # t_max in source paper
        'alpha': 1.0,
        'action_window': 5,
        'failure_prob': 0.0,      # no failures — deterministic episode length
        'repair_time_mu': 10.0,
        'repair_time_sig': 1.0,
        'TIME_STEP': 1.0,
        'MAX_TIME': 2000,
        'plant_config_file': 'tests/dummy_plant.json',
    }


def _run_episode(env, agent):
    obs, info = env.reset()
    done = False
    rewards = []
    masks_valid = []
    while not done:
        mask = info["action_mask"]
        action = agent.select_action(obs)
        if action is None:
            action = env.action_space.n - 1  # NOOP fallback
        masks_valid.append(bool(mask[action]))
        obs, reward, terminated, truncated, info = env.step(action)
        rewards.append(reward)
        done = terminated or truncated
    return rewards, masks_valid


def test_full_episode_random_agent(integration_config):
    env = TTAEnvironment(integration_config, seed=0)
    agent = RandomAgent(env)
    rewards, _ = _run_episode(env, agent)

    assert env.time > 0
    assert len(rewards) > 0
    assert len(env.job_manager.get_finished_jobs()) <= integration_config['max_jobs']
    for r in rewards:
        assert isinstance(r, float)


def test_full_episode_greedy_agent(integration_config):
    env = TTAEnvironment(integration_config, seed=0)
    agent = GreedyFIFOAgent(env)
    rewards, _ = _run_episode(env, agent)

    assert env.time > 0
    assert len(rewards) > 0
    assert len(env.job_manager.get_finished_jobs()) <= integration_config['max_jobs']
    for r in rewards:
        assert isinstance(r, float)


def test_episode_terminates_on_max_time(integration_config):
    cfg = {**integration_config, 'MAX_TIME': 10, 'max_jobs': 10_000}
    env = TTAEnvironment(cfg, seed=1)
    agent = RandomAgent(env)
    _run_episode(env, agent)

    assert env.time >= cfg['MAX_TIME']


def test_action_mask_always_valid(integration_config):
    cfg = {**integration_config, 'MAX_TIME': 100}
    env = TTAEnvironment(cfg, seed=2)
    agent = RandomAgent(env)

    obs, info = env.reset()
    done = False
    steps = 0
    while not done and steps < 50:
        mask = info["action_mask"]
        assert mask.any(), "Action mask must always have at least one valid action (NOOP)"

        action = agent.select_action(obs)
        if action is None:
            action = env.action_space.n - 1
        assert mask[action], "Selected action must be marked valid in the mask"

        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        steps += 1
