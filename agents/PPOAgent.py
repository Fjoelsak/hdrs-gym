"""
RLlib-based PPO agent for TTAEnvironment.

Supports two model architectures selectable via the ``model_type`` parameter:

* ``"lstm"``      — ActionMaskLSTMModel: FC trunk → LSTM → pi/vf heads.
                    Carries hidden state across time steps within an episode.
                    Better when long-range temporal dependencies matter.

* ``"attention"`` — ActionMaskAttentionModel: queue tokens → Transformer
                    encoder → mean-pool → FC → pi/vf heads.
                    Stateless (no hidden state). Better when the current
                    observation already captures all decision-relevant context,
                    as is typical in job-scheduling environments.

Both models apply hard action masking via obs["action_mask"], setting invalid
action logits to -1e10 before softmax.
"""

import csv
import os
from typing import Optional
import numpy as np

from ray.rllib.algorithms.ppo import PPO, PPOConfig
from ray.rllib.models import ModelCatalog
from ray.tune.registry import register_env

from agents.ActionMaskLSTMModel import ActionMaskLSTMModel
from agents.ActionMaskAttentionModel import ActionMaskAttentionModel

# Register custom models so RLlib can look them up by name.
ModelCatalog.register_custom_model("action_mask_lstm", ActionMaskLSTMModel)
ModelCatalog.register_custom_model("action_mask_attention", ActionMaskAttentionModel)


def _ckpt_path(result) -> str:
    """Extract the checkpoint directory path from an algo.save() return value.

    RLlib 2.x returns a TrainingResult object instead of a plain string.
    """
    if hasattr(result, "checkpoint") and hasattr(result.checkpoint, "path"):
        return str(result.checkpoint.path)
    return str(result)


def _env_creator(env_config):
    from HDRSEnv.manufactoring_env import TTAEnvironment
    return TTAEnvironment(env_config)


register_env("TTAEnv", _env_creator)


class PPOAgent:
    """
    RLlib PPO agent with LSTM and hard action masking for TTAEnvironment.

    Wraps RLlib's PPO algorithm with a custom ActionMaskLSTMModel so that
    the policy simultaneously benefits from temporal memory (LSTM hidden
    state) and hard action masking (invalid actions are suppressed at the
    distribution level, not via penalty).

    The interface mirrors RandomAgent / GreedyFIFOAgent:
        agent = PPOAgent(env_config)
        action = agent.select_action(obs)

    Parameters
    ----------
    env_config : dict
        TTAEnvironment config dict (same as passed to TTAEnvironment()).
    model_path : str or None
        Path to an RLlib checkpoint directory to restore from.
    model_type : str
        ``"lstm"`` (default) or ``"attention"``.
    n_workers : int
        Number of parallel rollout workers (default 4).
    lstm_cell_size : int
        LSTM hidden state size (default 256). Only used when model_type="lstm".
    fcnet_hiddens : list[int]
        FC hidden layers before LSTM / after attention (default [256, 256] for
        lstm, [256] for attention).
    attn_d_model : int
        Attention embedding dimension (default 128). Only used when
        model_type="attention".
    attn_n_heads : int
        Number of attention heads (default 4). Only used when
        model_type="attention".
    attn_n_layers : int
        Number of TransformerEncoder layers (default 1). Only used when
        model_type="attention".
    for_inference : bool
        When True (and model_path is set), stop the restored checkpoint's
        remote rollout workers immediately after loading: select_action()
        only ever calls compute_single_action() against the local policy
        replica, so those workers are pure overhead for evaluation and each
        one is a full Ray actor process competing for CPUs. Must be False
        (the default) when the checkpoint is being restored to continue
        training via train_ppo.py's --restore-from, since train() needs the
        rollout workers to sample from.
    ppo_kwargs : dict
        Additional PPOConfig.training() keyword arguments.
    """

    _DEFAULT_PPO_KWARGS = dict(
        lr=1e-4,
        gamma=0.99,
        lambda_=0.95,           # GAE lambda; 0.95 is PPO standard (0.99 → near-MC variance)
        train_batch_size=65536,   # ~200 episodes/batch for stable gradient estimates
        minibatch_size=1024,      # renamed from sgd_minibatch_size in RLlib 2.x
        num_epochs=6,             # SGD passes per batch; 10 causes policy drift (KL blow-up)
        clip_param=0.2,
        kl_target=0.01,           # early-stop SGD epochs when mean KL exceeds threshold
        entropy_coeff=0.01,
        vf_loss_coeff=0.1,
        grad_clip=0.5,
    )

    def __init__(
        self,
        env_config: dict,
        model_path: Optional[str] = None,
        model_type: str = "lstm",
        n_workers: int = 4,
        lstm_cell_size: int = 256,
        lstm_max_seq_len: int = 20,
        fcnet_hiddens: Optional[list] = None,
        attn_d_model: int = 128,
        attn_n_heads: int = 4,
        attn_n_layers: int = 1,
        for_inference: bool = False,
        **ppo_kwargs,
    ):
        self.env_config = env_config
        self.model_type = model_type

        merged = {**self._DEFAULT_PPO_KWARGS, **ppo_kwargs}

        if model_type == "attention":
            if fcnet_hiddens is None:
                fcnet_hiddens = [256]
            model_cfg = {
                "custom_model": "action_mask_attention",
                "custom_model_config": {
                    "d_model":        attn_d_model,
                    "n_heads":        attn_n_heads,
                    "n_attn_layers":  attn_n_layers,
                    "fcnet_hiddens":  fcnet_hiddens,
                },
                "_disable_preprocessor_api": True,
            }
        else:
            if fcnet_hiddens is None:
                fcnet_hiddens = [256, 256]
            model_cfg = {
                "custom_model": "action_mask_lstm",
                "custom_model_config": {
                    "lstm_cell_size": lstm_cell_size,
                    "fcnet_hiddens":  fcnet_hiddens,
                },
                "_disable_preprocessor_api": True,
                # Truncated BPTT window. Must be long enough to cover the
                # delay between a setup decision and its reward consequence.
                # At S3/S4 a cross-type setup costs 25 min → job completes
                # ~30-60 steps later, so seq_len >= 64 is recommended.
                "max_seq_len": lstm_max_seq_len,
            }

        self._config = (
            PPOConfig()
            # Use the old ModelV2/Policy API stack (required for custom_model + RecurrentNetwork).
            .api_stack(
                enable_rl_module_and_learner=False,
                enable_env_runner_and_connector_v2=False,
            )
            .environment("TTAEnv", env_config=env_config)
            .framework("torch")
            .env_runners(
                num_env_runners=n_workers,
                rollout_fragment_length="auto",
                # Pass Dict obs through to the model without flattening.
                # Without this, RLlib applies DictFlatteningPreprocessor which
                # converts the Dict to a flat Box — breaking action mask extraction.
                preprocessor_pref=None,
                # Large batches (65536 steps) require more time to collect.
                sample_timeout_s=1800,
            )
            .training(model=model_cfg, **merged)
            .resources(num_gpus=int(os.environ.get("RLLIB_NUM_GPUS", "0")))
        )

        if model_path is not None:
            # If obs_features is explicitly set in env_config, re-register the env
            # creator so that from_checkpoint() builds the Policy with the correct
            # obs dim.  Without this, from_checkpoint() uses the stored env_config
            # (which may lack an explicit obs_features key), falling back to the
            # current _DEFAULT_OBS_FEATURES — breaking checkpoints trained before
            # machine_age was added to the default.
            _ckpt_obs_features = env_config.get("obs_features")
            if _ckpt_obs_features is not None:
                _forced = list(_ckpt_obs_features)

                def _creator_with_features(cfg, _f=_forced):
                    from HDRSEnv.manufactoring_env import TTAEnvironment as _TTA
                    return _TTA({**cfg, "obs_features": _f})

                register_env("TTAEnv", _creator_with_features)
            self.algo = PPO.from_checkpoint(os.path.abspath(model_path))
            if for_inference:
                # from_checkpoint() restores the training-time config
                # verbatim, including num_env_runners (e.g. 6 remote rollout
                # workers). select_action() only ever calls
                # compute_single_action() against the local policy replica,
                # entirely outside RLlib's own sampling loop, so those
                # remote workers are pure overhead here -- and each one is a
                # full Ray actor process that competes with any other
                # concurrently running Ray cluster (e.g. a training run in
                # progress) for the same CPUs and object store. Stop them
                # immediately after loading. Only reachable when the caller
                # (evaluation.py) explicitly opts in via for_inference=True;
                # train_ppo.py's --restore-from path leaves this False since
                # train() needs the rollout workers to sample from.
                # env_runner_group is the current (RLlib >=2.10) attribute
                # name; workers is the pre-2.10 name, kept as a fallback in
                # case an older RLlib restores an older checkpoint.
                runner_group = getattr(self.algo, "env_runner_group", None) or getattr(
                    self.algo, "workers", None
                )
                if runner_group is not None:
                    runner_group.stop()
            register_env("TTAEnv", _env_creator)   # restore default creator
        else:
            self.algo = self._config.build()

        # LSTM state maintained across select_action() calls within one episode.
        self._lstm_state = None

    # ------------------------------------------------------------------
    # Core interface
    # ------------------------------------------------------------------

    def reset_lstm_state(self):
        """Reset LSTM hidden state. Call between episodes when reusing an agent."""
        self._lstm_state = None

    def select_action(self, obs, info=None):
        """
        Select an action using the trained RLlib PPO policy.

        Parameters
        ----------
        obs : dict
            Observation from env.step() / env.reset() (includes action_mask).
        info : dict or None
            Unused; accepted for interface compatibility with heuristic agents.

        Returns
        -------
        int
        """
        if self.model_type == "attention":
            result = self.algo.compute_single_action(obs, explore=False)
        else:
            if self._lstm_state is None:
                self._lstm_state = self.algo.get_policy().get_initial_state()
            result = self.algo.compute_single_action(
                obs,
                state=self._lstm_state,
                explore=False,
            )

        # compute_single_action returns either (action, state, info) or just action
        # depending on the RLlib version and whether the model is recurrent.
        if isinstance(result, tuple):
            action = result[0]
            if self.model_type != "attention":
                self._lstm_state = result[1]
        else:
            action = result

        return int(action)

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def train(
        self,
        total_timesteps: int = 1_000_000,
        checkpoint_dir: str = "./logs/",
        checkpoint_freq: int = 10,
        eval_freq: int = 10,
        log_interval: int = 1,
    ):
        """
        Train the PPO model for approximately total_timesteps environment steps.

        Parameters
        ----------
        total_timesteps : int
            Target total environment steps.
        checkpoint_dir : str
            Directory to save checkpoints (subdirectory per iteration).
        checkpoint_freq : int
            Save a checkpoint every this many training iterations.
        eval_freq : int
            Print eval metrics every this many iterations (uses RLlib's
            built-in evaluation if eval workers are configured).
        log_interval : int
            Print training metrics every this many iterations.
        """
        os.makedirs(checkpoint_dir, exist_ok=True)
        iteration = 0
        new_timesteps = 0   # steps collected in THIS run (loop condition)
        # Offset for warm-started runs: RLlib reports cumulative timesteps including
        # any restored checkpoint. We subtract the cumulative count at the start of
        # this run so that --timesteps always means "additional steps from here".
        timesteps_offset = None

        # Per-iteration metrics CSV written alongside checkpoints.
        csv_path = os.path.join(checkpoint_dir, "training_log.csv")
        _CSV_FIELDS = [
            "iteration", "timesteps_total",
            "ep_rew_mean", "ep_rew_min", "ep_rew_max", "ep_len_mean",
            "vf_explained_var", "entropy", "policy_loss", "vf_loss",
            "total_loss", "kl", "cur_lr",
        ]
        csv_file = open(csv_path, "w", newline="")
        csv_writer = csv.DictWriter(csv_file, fieldnames=_CSV_FIELDS, extrasaction="ignore")
        csv_writer.writeheader()

        print(f"\nStarting RLlib PPO training for ~{total_timesteps:,} timesteps …")
        print(f"  Metrics: {csv_path}\n")

        best_reward = float("-inf")
        best_dir = os.path.join(checkpoint_dir, "best")

        while new_timesteps < total_timesteps:
            result = self.algo.train()
            raw_total = result.get("timesteps_total", 0)
            if timesteps_offset is None:
                # First iteration: offset = cumulative count before this iter's steps.
                # raw_total already includes this iter, so offset = raw_total - this_iter.
                # We fall back to raw_total (offset=raw_total, new_timesteps=0 first iter)
                # if the per-iter key is unavailable; loop continues correctly either way.
                steps_this_iter = result.get(
                    "num_env_steps_sampled_this_iter",
                    result.get("timesteps_this_iter",
                    result.get("num_env_steps_sampled", 0)),
                )
                timesteps_offset = raw_total - steps_this_iter
            new_timesteps = raw_total - timesteps_offset
            iteration += 1

            runners = result.get("env_runners", result)
            learner = (result.get("info", {}).get("learner", {})
                       .get("default_policy", {}).get("learner_stats", {}))

            row = {
                "iteration":        iteration,
                "timesteps_total":  raw_total,  # cumulative incl. restored checkpoint
                "ep_rew_mean":      runners.get("episode_reward_mean", float("nan")),
                "ep_rew_min":       runners.get("episode_reward_min",  float("nan")),
                "ep_rew_max":       runners.get("episode_reward_max",  float("nan")),
                "ep_len_mean":      runners.get("episode_len_mean",    float("nan")),
                "vf_explained_var": learner.get("vf_explained_var",   float("nan")),
                "entropy":          learner.get("entropy",             float("nan")),
                "policy_loss":      learner.get("policy_loss",         float("nan")),
                "vf_loss":          learner.get("vf_loss",             float("nan")),
                "total_loss":       learner.get("total_loss",          float("nan")),
                "kl":               learner.get("kl",                  float("nan")),
                "cur_lr":           learner.get("cur_lr",              float("nan")),
            }
            csv_writer.writerow(row)
            csv_file.flush()

            ep_rew = row["ep_rew_mean"]
            is_best = ep_rew == ep_rew and ep_rew > best_reward  # NaN-safe
            if is_best:
                best_reward = ep_rew
                ckpt = self.algo.save(best_dir)
                print(f"  *** New best  ep_rew_mean={best_reward:.2f}  → {best_dir}")

            if iteration % log_interval == 0:
                print(
                    f"  iter={iteration:4d}  steps={raw_total:>10,}"
                    f"  ep_rew_mean={ep_rew:>8.2f}"
                    f"  vf_explained_var={row['vf_explained_var']:>6.3f}"
                    f"  entropy={row['entropy']:>5.3f}"
                )

            if iteration % checkpoint_freq == 0:
                ckpt = self.algo.save(os.path.join(checkpoint_dir, f"ckpt_{iteration}"))
                ckpt_path = _ckpt_path(ckpt)
                print(f"  Checkpoint saved: {ckpt_path}")

        csv_file.close()

        # Final checkpoint
        ckpt = self.algo.save(os.path.join(checkpoint_dir, "final"))
        final_path = _ckpt_path(ckpt)
        print(f"\nTraining complete.")
        print(f"  Final checkpoint : {final_path}")
        print(f"  Best checkpoint  : {best_dir}  (ep_rew_mean={best_reward:.2f})")
        print(f"  Metrics log      : {csv_path}\n")
        return final_path

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str) -> str:
        """Save checkpoint to *path* directory. Returns the checkpoint path."""
        return _ckpt_path(self.algo.save(path))

    def load(self, path: str):
        """Restore from an RLlib checkpoint directory."""
        self.algo = PPO.from_checkpoint(os.path.abspath(path))
        self._lstm_state = None

