"""
Custom RLlib model: Transformer-Attention policy + hard action masking.

Uses the TorchModelV2 API (old API stack). Unlike the LSTM model, this is
NOT a recurrent model — no hidden state is carried between steps. The current
observation already contains the full scheduling context (queue snapshot,
machine states, global features), so temporal memory is not required.

Architecture
------------
The queue observation (n_stages × action_window × n_features) is treated as
a sequence of tokens and processed by a Transformer encoder. The resulting
context is pooled and concatenated with flattened machine and global features,
then passed through an FC trunk to produce policy logits and a value estimate.

Flow:
    queue tokens  → linear projection → TransformerEncoder → mean-pool
    machine + global features         → linear projection
    concat(queue_ctx, machine_ctx)    → FC(relu) → pi_head / vf_head
    pi_head logits masked: invalid actions get -1e10 before softmax.

Preprocessing note
------------------
Same dual-mode handling as ActionMaskLSTMModel: works with both raw Dict obs
(when DictFlatteningPreprocessor is bypassed) and flat Box obs (preprocessed).
When preprocessed, keys are sorted alphabetically — "action_mask" ('a') comes
first, so obs[:, :num_outputs] is the mask and obs[:, num_outputs:] are features.
"""

import math

import numpy as np
import torch
import torch.nn as nn

from ray.rllib.models.torch.torch_modelv2 import TorchModelV2
from ray.rllib.utils.annotations import override
from ray.rllib.utils.framework import try_import_torch

torch, nn = try_import_torch()


class ActionMaskAttentionModel(TorchModelV2, nn.Module):
    """Transformer-encoder policy with hard action masking.

    Parameters (from model_config["custom_model_config"])
    -------------------------------------------------------
    d_model       : int        — attention embedding dimension (default 128)
    n_heads       : int        — number of attention heads (default 4)
    n_attn_layers : int        — number of TransformerEncoder layers (default 1)
    fcnet_hiddens : list[int]  — post-attention FC hidden sizes (default [256])
    n_stages      : int        — number of scheduling stages (default 4)
    action_window : int        — queue action window size (default 10)
    n_queue_features : int     — features per queue slot (default 6)
    """

    def __init__(self, obs_space, action_space, num_outputs, model_config, name, **kwargs):
        nn.Module.__init__(self)
        TorchModelV2.__init__(self, obs_space, action_space, num_outputs, model_config, name)

        custom_cfg = model_config.get("custom_model_config", {})
        d_model       = custom_cfg.get("d_model", 128)
        n_heads       = custom_cfg.get("n_heads", 4)
        n_attn_layers = custom_cfg.get("n_attn_layers", 1)
        fc_hiddens    = custom_cfg.get("fcnet_hiddens", [256])

        # Queue shape — read from obs space when available, else use defaults.
        space = getattr(obs_space, "original_space", obs_space)
        if hasattr(space, "spaces") and "queue" in space.spaces:
            q_shape = space.spaces["queue"].shape       # (n_stages, window, n_feat)
            n_stages      = q_shape[0]
            action_window = q_shape[1]
            n_queue_feat  = q_shape[2]
        else:
            n_stages      = custom_cfg.get("n_stages", 4)
            action_window = custom_cfg.get("action_window", 10)
            n_queue_feat  = custom_cfg.get("n_queue_features", 6)

        self.n_stages      = n_stages
        self.action_window = action_window
        self.n_queue_feat  = n_queue_feat
        self.queue_flat    = n_stages * action_window * n_queue_feat

        # Size of non-queue, non-mask features (machine_rem_time,
        # machine_last_product, global, …).
        if hasattr(space, "spaces"):
            non_queue_size = sum(
                int(np.prod(sub.shape))
                for k, sub in space.spaces.items()
                if k not in ("action_mask", "queue")
            )
        else:
            # Flat Box: subtract action_mask and queue from total size.
            total = int(np.prod(obs_space.shape))
            non_queue_size = total - num_outputs - self.queue_flat

        # --- Queue branch: project tokens → Transformer ---
        self.token_proj = nn.Linear(n_queue_feat, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=0.0,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_attn_layers)

        # --- Context branch: non-queue features ---
        self.ctx_proj = nn.Linear(non_queue_size, d_model) if non_queue_size > 0 else None
        combined_size = d_model + (d_model if non_queue_size > 0 else 0)

        # --- Post-attention FC trunk ---
        layers = []
        in_size = combined_size
        for h in fc_hiddens:
            layers += [nn.Linear(in_size, h), nn.ReLU()]
            in_size = h
        self.fc_trunk = nn.Sequential(*layers)

        # --- Output heads ---
        self.pi_head = nn.Linear(in_size, num_outputs)
        self.vf_head = nn.Linear(in_size, 1)

        self._last_value = None

    # ------------------------------------------------------------------
    # TorchModelV2 interface
    # ------------------------------------------------------------------

    @override(TorchModelV2)
    def forward(self, input_dict, state, seq_lens):
        """Compute policy logits and cache value estimate.

        Handles both raw Dict obs and flat preprocessed tensor obs.

        Parameters
        ----------
        input_dict : dict
            Must contain "obs" key.
        state : list
            Empty list (not a recurrent model).
        seq_lens : Tensor
            Unused.

        Returns
        -------
        logits : Tensor (B, num_outputs)
            Masked action logits.
        state : list
            Empty list.
        """
        obs = input_dict["obs"]

        if isinstance(obs, dict):
            action_mask = obs["action_mask"].float()            # (B, num_outputs)

            # Queue tokens — reshape to (B, n_stages*action_window, n_queue_feat)
            queue = obs["queue"].float()                         # (B, S, W, F)
            B = queue.shape[0]
            tokens = queue.reshape(B, self.n_stages * self.action_window, self.n_queue_feat)

            # Non-queue context features — concat in alphabetical key order
            ctx_parts = []
            for key in sorted(obs.keys()):
                if key not in ("action_mask", "queue"):
                    t = obs[key]
                    ctx_parts.append(t.reshape(B, -1).float())
            ctx_flat = torch.cat(ctx_parts, dim=-1) if ctx_parts else None
        else:
            # Flat preprocessed tensor: [action_mask | features] alphabetically.
            # Key order: action_mask, global, machine_last_product,
            #            machine_rem_time, queue  (alphabetical).
            n_actions = self.num_outputs
            action_mask = obs[:, :n_actions].float()
            feat = obs[:, n_actions:].float()                   # (B, rest)
            B = feat.shape[0]

            # Split off queue (last chunk, alphabetically queue > machine*)
            queue_flat = self.queue_flat
            ctx_flat = feat[:, :-queue_flat] if feat.shape[1] > queue_flat else None
            tokens = feat[:, -queue_flat:].reshape(
                B, self.n_stages * self.action_window, self.n_queue_feat
            )

        # --- Queue branch ---
        tokens = self.token_proj(tokens)                        # (B, S*W, d_model)
        attn_out = self.transformer(tokens)                     # (B, S*W, d_model)
        queue_ctx = attn_out.mean(dim=1)                        # (B, d_model)

        # --- Context branch ---
        if self.ctx_proj is not None and ctx_flat is not None:
            ctx = self.ctx_proj(ctx_flat)                       # (B, d_model)
            combined = torch.cat([queue_ctx, ctx], dim=-1)      # (B, 2*d_model)
        else:
            combined = queue_ctx                                 # (B, d_model)

        # --- FC trunk → heads ---
        trunk_out = self.fc_trunk(combined)                     # (B, fc_hidden)
        logits = self.pi_head(trunk_out)                        # (B, num_outputs)
        self._last_value = self.vf_head(trunk_out).squeeze(-1)  # (B,)

        # Mask invalid actions: set logit to -1e10 so softmax ≈ 0
        inf_mask = torch.clamp(torch.log(action_mask), min=-1e10)
        return logits + inf_mask, []

    @override(TorchModelV2)
    def value_function(self):
        """Return the value estimate from the last forward pass."""
        assert self._last_value is not None, "forward() must be called before value_function()"
        return self._last_value                                  # (B,)
