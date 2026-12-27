"""Tests for the SRPT, SetupAwareSRPT and IteratedGreedy baselines and the
Gymnasium registration, run on the smartphone case-study plant."""

import gymnasium as gym
import numpy as np
import pytest

import HDRSEnv  # noqa: F401  (registers HDRS-v0)
from HDRSEnv.config import load_config
from HDRSEnv.manufacturing_env import TTAEnvironment
from HDRSEnv.agents.IteratedGreedyAgent import IteratedGreedyAgent
from HDRSEnv.agents.SetupAwareSRPTAgent import SetupAwareSRPTAgent
from HDRSEnv.agents.SRPTAgent import SRPTAgent


@pytest.fixture
def short_config():
    """Smartphone plant, cut to 300 minutes to keep tests fast. Arrivals are
    set far above capacity so that the agents have jobs to choose from."""
    cfg = load_config("smartphone_medium_load")
    cfg["MAX_TIME"] = 300
    cfg["arrival_rate"] = 0.2
    return cfg


def _rollout(env, agent, seed=0):
    """Run one episode; return the chosen actions and whether each was valid."""
    obs, info = env.reset(seed=seed)
    actions, valid = [], []
    done = False
    while not done:
        action = agent.select_action(obs)
        if action is None:
            action = env.action_space.n - 1  # NOOP
        valid.append(bool(info["action_mask"][action]))
        actions.append(action)
        obs, _, terminated, truncated, info = env.step(action)
        done = terminated or truncated
    return actions, valid


@pytest.mark.parametrize("agent_cls", [SRPTAgent, SetupAwareSRPTAgent, IteratedGreedyAgent])
def test_agent_only_takes_valid_actions(short_config, agent_cls):
    env = TTAEnvironment(short_config, seed=0)
    actions, valid = _rollout(env, agent_cls(env))
    assert len(actions) > 0
    assert all(valid)
    assert len(env.job_manager.get_finished_jobs()) > 0


@pytest.mark.parametrize("agent_cls", [SRPTAgent, SetupAwareSRPTAgent, IteratedGreedyAgent])
def test_agent_never_idles_with_a_real_action_available(short_config, agent_cls):
    """None of the three rules chooses NOOP while a job can be assigned."""
    env = TTAEnvironment(short_config, seed=0)
    agent = agent_cls(env)
    obs, info = env.reset(seed=0)
    noop = env.action_space.n - 1
    for _ in range(200):
        real = [a for a in env.get_available_actions() if a[0] != "NOOP"]
        action = agent.select_action(obs)
        if real:
            assert action is not None and action != noop
        obs, _, terminated, truncated, info = env.step(noop if action is None else action)
        if terminated or truncated:
            break


def test_srpt_picks_minimum_remaining_processing_time(short_config):
    """SRPT's choice has the smallest remaining work over all valid actions."""
    env = TTAEnvironment(short_config, seed=0)
    agent = SRPTAgent(env)
    obs, _ = env.reset(seed=0)
    jm, n_stages = env.job_manager, env.machine_manager.number_of_stages
    checked = 0
    for _ in range(200):
        real = [a for a in env.get_available_actions() if a[0] != "NOOP"]
        action = agent.select_action(obs)
        if len(real) > 1:
            def remaining(a):
                stage_id = int(a[0][1:]) - 1
                job = jm.get_queue(a[0])[a[1]]
                return sum(jm.get_stage_time_estimate(job, s) for s in range(stage_id, n_stages))
            chosen = env.get_action_lookup()[action]
            assert remaining(chosen) == pytest.approx(min(remaining(a) for a in real))
            checked += 1
        obs, _, terminated, truncated, _ = env.step(env.action_space.n - 1 if action is None else action)
        if terminated or truncated:
            break
    assert checked > 0


def test_iterated_greedy_is_deterministic_for_a_fixed_rng(short_config):
    """IG is deterministic given its RNG stream: same seed, same decisions."""
    runs = []
    for _ in range(2):
        env = TTAEnvironment(short_config, seed=0)
        agent = IteratedGreedyAgent(env, rng=np.random.default_rng(123))
        actions, _ = _rollout(env, agent, seed=0)
        runs.append((actions, len(env.job_manager.get_finished_jobs())))
    assert runs[0] == runs[1]


def test_iterated_greedy_with_horizon_one_equals_setup_aware_srpt(short_config):
    """At horizon 1 the IG search cannot improve on its greedy seed, so it
    makes the same decision as SetupAwareSRPT in every state."""
    env = TTAEnvironment(short_config, seed=0)
    sa = SetupAwareSRPTAgent(env)
    ig = IteratedGreedyAgent(env, horizon=1)
    obs, _ = env.reset(seed=0)
    compared = 0
    for _ in range(300):
        a_sa = sa.select_action(obs)
        assert ig.select_action(obs) == a_sa
        compared += 1
        obs, _, terminated, truncated, _ = env.step(env.action_space.n - 1 if a_sa is None else a_sa)
        if terminated or truncated:
            break
    assert compared > 0


def test_iterated_greedy_sequence_cost_rejects_duplicate_jobs(short_config):
    env = TTAEnvironment(short_config, seed=0)
    agent = IteratedGreedyAgent(env)
    env.reset(seed=0)
    for _ in range(100):
        real = [a for a in env.get_available_actions() if a[0] != "NOOP"]
        if real:
            assert agent._sequence_cost([real[0], real[0]]) == np.inf
            assert np.isfinite(agent._sequence_cost([real[0]]))
            return
        env.step(env.action_space.n - 1)
    pytest.skip("no assignable job within 100 steps")


def test_gymnasium_registration(short_config):
    env = gym.make("HDRS-v0", config=short_config)
    obs, info = env.reset(seed=0)
    assert env.observation_space.contains(obs)
    assert "action_mask" in info
    obs, reward, terminated, truncated, info = env.step(env.action_space.n - 1)
    assert isinstance(reward, float)
    env.close()
