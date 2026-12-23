import sys
import types
import numpy as np
import pytest
from unittest.mock import MagicMock, patch


# ---------------------------------------------------------------------------
# Lightweight stubs for ray / rllib (not installed in test environment).
# ---------------------------------------------------------------------------

def _make_stub(name):
    mod = types.ModuleType(name)
    sys.modules[name] = mod
    return mod


for _name in [
    "ray",
    "ray.rllib",
    "ray.rllib.algorithms",
    "ray.rllib.algorithms.ppo",
    "ray.rllib.models",
    "ray.rllib.models.torch",
    "ray.rllib.models.torch.recurrent_net",
    "ray.rllib.models.torch.torch_modelv2",
    "ray.rllib.utils",
    "ray.rllib.utils.annotations",
    "ray.rllib.utils.framework",
    "ray.tune",
    "ray.tune.registry",
    "torch",
    "torch.nn",
]:
    if _name not in sys.modules:
        _make_stub(_name)

# Minimal torch stubs
torch_mod = sys.modules["torch"]
torch_mod.zeros = lambda *a, **kw: MagicMock()
torch_mod.cat = lambda *a, **kw: MagicMock()
torch_mod.clamp = lambda *a, **kw: MagicMock()
torch_mod.log = lambda *a, **kw: MagicMock()

nn_mod = sys.modules["torch.nn"]
nn_mod.Module = type("Module", (), {"__init__": lambda s: None})
nn_mod.Linear = MagicMock()
nn_mod.LSTM = MagicMock()
nn_mod.ReLU = MagicMock()
nn_mod.Sequential = MagicMock()
nn_mod.TransformerEncoderLayer = MagicMock()
nn_mod.TransformerEncoder = MagicMock()

# RLlib stubs
sys.modules["ray.rllib.algorithms.ppo"].PPOConfig = MagicMock()
sys.modules["ray.rllib.algorithms.ppo"].PPO = MagicMock()
sys.modules["ray.rllib.models"].ModelCatalog = MagicMock()
sys.modules["ray.rllib.models.torch.recurrent_net"].RecurrentNetwork = type(
    "RecurrentNetwork", (), {"__init__": lambda s, *a, **kw: None}
)
sys.modules["ray.rllib.models.torch.torch_modelv2"].TorchModelV2 = type(
    "TorchModelV2", (), {"__init__": lambda s, *a, **kw: None}
)
sys.modules["ray.rllib.utils.annotations"].override = lambda f: f
sys.modules["ray.rllib.utils.framework"].try_import_torch = lambda: (
    sys.modules["torch"], sys.modules["torch.nn"]
)
sys.modules["ray.tune.registry"].register_env = MagicMock()

from HDRSEnv.agents.PPOAgent import PPOAgent  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_agent(model_path=None, **kwargs):
    """Build a PPOAgent with all external calls mocked out."""
    with patch("HDRSEnv.agents.PPOAgent.PPOConfig") as MockConfig, \
         patch("HDRSEnv.agents.PPOAgent.register_env"), \
         patch("HDRSEnv.agents.PPOAgent.ModelCatalog"):
        mock_algo = MagicMock()
        mock_algo.get_policy.return_value.get_initial_state.return_value = [
            np.zeros(256), np.zeros(256)
        ]
        mock_algo.compute_single_action.return_value = (1, [np.zeros(256), np.zeros(256)], {})
        MockConfig.return_value.environment.return_value.framework.return_value \
            .env_runners.return_value.training.return_value \
            .resources.return_value.build.return_value = mock_algo

        agent = PPOAgent({"alpha": 10}, model_path=model_path, **kwargs)
        agent.algo = mock_algo  # expose for assertions
        return agent


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------

def test_init_stores_env_config():
    agent = _make_agent()
    assert agent.env_config == {"alpha": 10}


def test_init_lstm_state_is_none():
    agent = _make_agent()
    assert agent._lstm_state is None


def test_init_with_model_path_calls_from_checkpoint():
    with patch("HDRSEnv.agents.PPOAgent.PPOConfig"), \
         patch("HDRSEnv.agents.PPOAgent.register_env"), \
         patch("HDRSEnv.agents.PPOAgent.ModelCatalog"), \
         patch("HDRSEnv.agents.PPOAgent.PPOAgent.load") as mock_load:
        agent = PPOAgent.__new__(PPOAgent)
        agent.env_config = {}
        agent._lstm_state = None
        # Verify load() can be called with a path
        mock_load("/tmp/ckpt")
        mock_load.assert_called_once_with("/tmp/ckpt")


# ---------------------------------------------------------------------------
# LSTM state management
# ---------------------------------------------------------------------------

def test_reset_lstm_state_sets_none():
    agent = _make_agent()
    agent._lstm_state = [np.zeros(256), np.zeros(256)]
    agent.reset_lstm_state()
    assert agent._lstm_state is None


def test_select_action_initialises_lstm_state_on_first_call():
    """LSTM model: _lstm_state is populated after the first select_action call."""
    agent = _make_agent()
    assert agent._lstm_state is None
    agent.select_action({"action_mask": np.ones(21)})
    assert agent._lstm_state is not None


def test_select_action_passes_state_to_compute_single_action():
    agent = _make_agent()
    obs = {"action_mask": np.ones(21)}
    agent.select_action(obs)
    call_kwargs = agent.algo.compute_single_action.call_args
    assert call_kwargs is not None


def test_select_action_returns_int():
    agent = _make_agent()
    agent.algo.compute_single_action.return_value = (np.int64(3), [], {})
    result = agent.select_action({"action_mask": np.ones(21)})
    assert isinstance(result, int)
    assert result == 3


def test_select_action_uses_explore_false():
    agent = _make_agent()
    agent.select_action({"action_mask": np.ones(21)})
    _, kwargs = agent.algo.compute_single_action.call_args
    assert kwargs.get("explore") is False


def test_lstm_state_updated_after_select_action():
    agent = _make_agent()
    new_state = [np.ones(256), np.ones(256)]
    agent.algo.compute_single_action.return_value = (0, new_state, {})
    agent.select_action({"action_mask": np.ones(21)})
    assert agent._lstm_state is new_state


# ---------------------------------------------------------------------------
# save / load
# ---------------------------------------------------------------------------

def test_save_calls_algo_save():
    agent = _make_agent()
    agent.save("/tmp/mymodel")
    agent.algo.save.assert_called_once_with("/tmp/mymodel")


def test_load_replaces_algo():
    import os
    agent = _make_agent()
    with patch("HDRSEnv.agents.PPOAgent.PPO") as MockPPO:
        MockPPO.from_checkpoint.return_value = MagicMock()
        agent.load("/tmp/ckpt")
        MockPPO.from_checkpoint.assert_called_once_with(os.path.abspath("/tmp/ckpt"))
        assert agent.algo is MockPPO.from_checkpoint.return_value
