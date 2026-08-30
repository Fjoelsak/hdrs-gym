"""
Custom RLlib model: LSTM policy + hard action masking from obs["action_mask"].

Uses the TorchModelV2 / RecurrentNetwork API (marked @OldAPIStack in RLlib 2.x
but stable and sufficient for research use). The new RLModule API requires
significantly more boilerplate without added benefit for this use case.

Architecture
------------
Observation dict keys (excluding "action_mask"):
    queue              (n_stages, window, F)  — flattened → FC input
    machine_rem_time   (n_stages, machines)   — flattened → FC input
    machine_last_product (optional)           — flattened → FC input
    global             (4,)                   — appended to FC input

Flow:
    flat_obs → FC(256, relu) → FC(256, relu) → LSTM(256) → pi_head / vf_head
    pi_head logits are masked: invalid actions get -1e10 before softmax.

Preprocessing note
------------------
RLlib's DictFlatteningPreprocessor may convert the Dict obs space to a flat
Box before passing it to the model. When this happens:
  - obs_space is a Box (not a Dict) in __init__
  - input_dict["obs"] in forward() is a 2-D tensor (B, total_flat_size)
The preprocessing sorts Dict keys alphabetically; "action_mask" (starts with
'a') always comes first. The model handles both the raw-Dict and flat-tensor
cases transparently so it works regardless of the preprocessor setting.
"""

import numpy as np
import torch
import torch.nn as nn

from ray.rllib.models.torch.recurrent_net import RecurrentNetwork
from ray.rllib.models.torch.torch_modelv2 import TorchModelV2
from ray.rllib.utils.annotations import override
from ray.rllib.utils.framework import try_import_torch

torch, nn = try_import_torch()


class ActionMaskLSTMModel(RecurrentNetwork, nn.Module):
    """LSTM policy with hard action masking read from obs["action_mask"].

    Parameters (from model_config["custom_model_config"])
    -------------------------------------------------------
    fcnet_hiddens : list[int]  — FC hidden layer sizes before LSTM (default [256, 256])
    lstm_cell_size : int       — LSTM hidden state size (default 256)
    """

    def __init__(self, obs_space, action_space, num_outputs, model_config, name, **kwargs):
        nn.Module.__init__(self)
        super().__init__(obs_space, action_space, num_outputs, model_config, name)

        custom_cfg = model_config.get("custom_model_config", {})
        fc_hiddens = custom_cfg.get("fcnet_hiddens", [256, 256])
        lstm_size = custom_cfg.get("lstm_cell_size", 256)

        # Determine flat feature size (everything except action_mask).
        # Two cases:
        #   (a) Dict obs space (original or via original_space): sum all sub-space
        #       shapes except "action_mask".
        #   (b) Flat Box: RLlib flattened the Dict alphabetically; "action_mask"
        #       (size = num_outputs) is first, features fill the remainder.
        space = getattr(obs_space, "original_space", obs_space)
        if hasattr(space, "spaces"):
            flat_size = sum(
                int(np.prod(sub.shape))
                for k, sub in space.spaces.items()
                if k != "action_mask"
            )
        else:
            # Flat Box: total size minus action_mask size.
            flat_size = int(np.prod(obs_space.shape)) - num_outputs

        # FC trunk before LSTM
        layers = []
        in_size = flat_size
        for h in fc_hiddens:
            layers += [nn.Linear(in_size, h), nn.ReLU()]
            in_size = h
        self.fc_trunk = nn.Sequential(*layers)

        # Shared LSTM
        self.lstm = nn.LSTM(in_size, lstm_size, batch_first=True)
        self.lstm_size = lstm_size

        # Output heads
        self.pi_head = nn.Linear(lstm_size, num_outputs)
        self.vf_head = nn.Linear(lstm_size, 1)

        self._last_value = None

    # ------------------------------------------------------------------
    # RecurrentNetwork interface
    # ------------------------------------------------------------------

    @override(RecurrentNetwork)
    def get_initial_state(self):
        """Return zero LSTM cell and hidden state."""
        return [
            torch.zeros(self.lstm_size),
            torch.zeros(self.lstm_size),
        ]

    @override(RecurrentNetwork)
    def forward_rnn(self, inputs, state, seq_lens):
        """
        Parameters
        ----------
        inputs : Tensor (B, T, flat_feature_size)
            Flattened feature observations (action_mask already extracted).
        state : list[Tensor]
            [h_n (B, lstm_size), c_n (B, lstm_size)]
        seq_lens : Tensor
            Sequence lengths for each batch entry.

        Returns
        -------
        logits : Tensor (B, T, num_outputs)
            Raw (unmasked) action logits.
        new_state : list[Tensor]
        """
        fc_out = self.fc_trunk(inputs)          # (B, T, fc_hidden)

        h = state[0].unsqueeze(0)               # (1, B, lstm_size)
        c = state[1].unsqueeze(0)
        lstm_out, (h_n, c_n) = self.lstm(fc_out, (h, c))

        logits = self.pi_head(lstm_out)         # (B, T, num_outputs)
        self._last_value = self.vf_head(lstm_out).squeeze(-1)  # (B, T)

        return logits, [h_n.squeeze(0), c_n.squeeze(0)]

    @override(TorchModelV2)
    def forward(self, input_dict, state, seq_lens):
        """Called by RLlib. Extracts action_mask, builds flat feature tensor,
        delegates to forward_rnn, then applies the mask to logits.

        Handles both raw Dict obs (when preprocessing is disabled) and flat
        preprocessed tensor obs (when DictFlatteningPreprocessor is active).

        Shape convention
        ----------------
        Training : obs is (B*T, ...), state is [(B, H), (B, H)], seq_lens is (B,)
        Inference : obs is (1, ...), state is [(1, H), (1, H)], seq_lens is (1,)
        """
        obs = input_dict["obs"]

        if isinstance(obs, dict):
            # Raw Dict: preprocessing was bypassed.
            # action_mask shape: (B*T, num_outputs) — 1.0 = valid, 0.0 = invalid
            action_mask = obs["action_mask"].float()

            # Concatenate all feature sub-spaces in alphabetical key order
            # (consistent with what DictFlatteningPreprocessor would produce).
            parts = []
            for key in sorted(obs.keys()):
                if key != "action_mask":
                    t = obs[key]
                    parts.append(t.reshape(t.shape[0], -1).float())
            flat = torch.cat(parts, dim=-1)           # (B*T, flat_size)
        else:
            # Flat preprocessed tensor: [action_mask | features] (alphabetical).
            # "action_mask" (prefix 'a') sorts before all feature keys.
            n_actions = self.num_outputs
            action_mask = obs[:, :n_actions].float()  # (B*T, num_outputs)
            flat = obs[:, n_actions:].float()          # (B*T, flat_size)

        # Reshape (B*T, flat_size) → (B, T, flat_size) for the LSTM.
        # B comes from the state (number of sequences); T is inferred.
        B = state[0].shape[0]
        total_steps = flat.shape[0]
        T = max(total_steps // B, 1)
        flat = flat.reshape(B, T, -1)                 # (B, T, flat_size)

        logits, new_state = self.forward_rnn(flat, state, seq_lens)
        # logits: (B, T, num_outputs) → flatten to (B*T, num_outputs) for RLlib loss
        logits = logits.reshape(B * T, -1)

        # Mask invalid actions: set logit to -1e10 so softmax ≈ 0
        inf_mask = torch.clamp(torch.log(action_mask), min=-1e10)
        return logits + inf_mask, new_state

    @override(TorchModelV2)
    def value_function(self):
        """Return the value estimate from the last forward pass.

        Returns a flat (B*T,) tensor matching the flattened logits from forward().
        """
        assert self._last_value is not None, "forward() must be called before value_function()"
        return self._last_value.reshape(-1)           # (B*T,)
