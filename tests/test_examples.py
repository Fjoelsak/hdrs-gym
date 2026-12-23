"""Tests for loading a user-defined scenario by path and for render()."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from HDRSEnv.config import load_config  # noqa: E402
from HDRSEnv.manufactoring_env import TTAEnvironment  # noqa: E402
from HDRSEnv.agents.GreedyFIFOAgent import GreedyFIFOAgent  # noqa: E402

SCENARIO = Path(__file__).resolve().parent.parent / "examples" / "powertools" / "scenario_powertools.json"


def test_load_config_by_path_resolves_plant_next_to_scenario():
    cfg = load_config(SCENARIO)
    assert Path(cfg["plant_config_file"]) == SCENARIO.parent / "plant_powertools.json"
    assert not any(k.startswith("_") for k in cfg)


def test_load_config_by_name_still_works():
    cfg = load_config("smartphone_medium_load")
    assert Path(cfg["plant_config_file"]).is_file()


def test_random_agent_is_reproducible_with_seed():
    from HDRSEnv.agents.RandomAgent import RandomAgent

    def run(seed):
        cfg = load_config(SCENARIO)
        cfg["MAX_TIME"] = 200
        env = TTAEnvironment(cfg, seed=0)
        obs, _ = env.reset(seed=0)
        agent = RandomAgent(env, seed=seed)
        actions, done = [], False
        while not done:
            a = agent.select_action(obs)
            actions.append(a)
            obs, _, terminated, truncated, _ = env.step(a)
            done = terminated or truncated
        return actions

    assert run(7) == run(7)


def test_render_returns_figure_without_showing():
    cfg = load_config(SCENARIO)
    cfg["MAX_TIME"] = 120
    env = TTAEnvironment(cfg, seed=0)
    obs, _ = env.reset(seed=0)
    agent = GreedyFIFOAgent(env)
    done = False
    while not done:
        obs, _, terminated, truncated, _ = env.step(agent.select_action(obs))
        done = terminated or truncated
    fig = env.render()
    assert isinstance(fig, plt.Figure)
    assert len(fig.axes[0].patches) > 0  # at least one bar was drawn
    plt.close(fig)
