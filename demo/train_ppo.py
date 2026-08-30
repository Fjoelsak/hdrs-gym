#!/usr/bin/env python
"""
Train a PPO agent (LSTM or Attention) with hard action masking on TTAEnvironment via RLlib.

Pre-defined configurations are available in configs/ (see _CONFIG_NAMES below
for the full list). Multiple seeds can be trained in one call; each run is
saved independently as an RLlib checkpoint directory.

Usage examples
--------------
# default: medium-load smartphone config, single seed 0, 2M timesteps
python demo/train_ppo.py

# high-load config, 3 seeds
python demo/train_ppo.py --config smartphone_high_load --seeds 0 1 2

# attention model with BC init
python demo/train_ppo.py --model-type attention --bc-checkpoint demo/demos/bc_weights.pt

# custom output directory
python demo/train_ppo.py --out-dir /data/models/hdrs

Output layout
-------------
<out_dir>/
  <config>_<model>_<obs_tag>_<sched_tag>_seed<N>/
    ckpt_<iter>/     <- periodic checkpoints
    final/           <- checkpoint after full training
"""

import argparse
import logging
import os
import sys
import warnings

# Line-buffer stdout/stderr so progress prints appear immediately when this
# script is run in the background with output redirected to a file (e.g.
# `python demo/train_ppo.py ... > log.txt 2>&1 &`), instead of sitting in a
# block buffer until it fills or the process exits. Without this, tailing the
# log file during a long training run can show nothing for the first several
# training iterations even though training is progressing normally.
sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

warnings.filterwarnings("ignore", category=DeprecationWarning)
# Suppress Ray/RLlib deprecation warnings in driver and all worker processes.
os.environ.setdefault("RAY_LOG_LEVEL", "error")
os.environ.setdefault("PYTHONWARNINGS", "ignore::DeprecationWarning")

import ray

logging.getLogger("ray.rllib").setLevel(logging.ERROR)
logging.getLogger("ray").setLevel(logging.ERROR)

_REPO_ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, _REPO_ROOT)

from HDRSEnv.config import load_config
from agents.PPOAgent import PPOAgent


_CONFIG_NAMES = (
    # Smartphone remanufacturing plant at three load levels.
    "smartphone_low_load", "smartphone_medium_load", "smartphone_high_load",
    # Smartphone plant with machine failures: memoryless (Poisson) and two
    # Weibull wear-out severities.
    "smartphone_failures_poisson", "smartphone_failures_weibull",
    "smartphone_failures_weibull_severe",
    # Second use case: automotive starter/alternator remanufacturing, a
    # structurally different plant (5 stages, 2 non-adjacent bottlenecks,
    # 4-category bimodal product mix).
    "automotive_medium_load",
)
CONFIGS = {name: load_config(name) for name in _CONFIG_NAMES}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="Train RLlib PPO on TTAEnvironment",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--config", choices=list(CONFIGS), default="smartphone_medium_load",
        help="Load configuration, see configs/ for the full list.",
    )
    parser.add_argument(
        "--seeds", type=int, nargs="+", default=[0],
        help="One or more random seeds. Each seed produces an independent run.",
    )
    parser.add_argument(
        "--timesteps", type=int, default=2_000_000,
        help="Total training timesteps per run.",
    )
    parser.add_argument(
        "--n-workers", type=int, default=4,
        help="Number of parallel rollout workers.",
    )
    parser.add_argument(
        "--lr", type=float, default=3e-4,
        help="PPO learning rate.",
    )
    parser.add_argument(
        "--train-batch-size", type=int, default=None,
        help="Total steps collected per training iteration. Default: PPOAgent default (65536).",
    )
    parser.add_argument(
        "--entropy-coeff", type=float, default=None,
        help="PPO entropy regularisation coefficient. Default: PPOAgent default (0.01).",
    )
    parser.add_argument(
        "--vf-loss-coeff", type=float, default=None,
        help="Value function loss coefficient. Higher = critic trained more aggressively. Default: PPOAgent default (0.1).",
    )
    parser.add_argument(
        "--max-seq-len", type=int, default=None,
        help="LSTM truncated-BPTT window length. Must exceed the delay between setup decision and reward (~60 steps for S3/S4 cross-type). Default: 64.",
    )
    parser.add_argument(
        "--num-epochs", type=int, default=None,
        help="SGD passes per training batch. More epochs → more policy drift. Default: PPOAgent default (6).",
    )
    parser.add_argument(
        "--kl-target", type=float, default=None,
        help="KL divergence threshold for early stopping SGD epochs. Default: PPOAgent default (0.01).",
    )
    parser.add_argument(
        "--lambda-gae", type=float, default=None,
        help="GAE lambda for advantage estimation. Default: PPOAgent default (0.95). "
             "0.95 = PPO standard; 0.99 = near-Monte-Carlo (high variance).",
    )
    parser.add_argument(
        "--gamma-ppo", type=float, default=0.99,
        help="Discount factor gamma. Must match gamma_pbrs in the config file.",
    )
    parser.add_argument(
        "--model-type", choices=["lstm", "attention"], default="lstm",
        help="Policy model architecture.",
    )
    parser.add_argument(
        "--checkpoint-freq", type=int, default=20,
        help="Save a checkpoint every N training iterations.",
    )
    parser.add_argument(
        "--scheduling-stages", type=int, nargs="+", default=None, metavar="STAGE",
        help="1-indexed stage numbers for the agent to control (e.g. --scheduling-stages 3 4). Default: all stages.",
    )
    parser.add_argument(
        "--obs-features", nargs="+",
        choices=["product_id", "recycle_prob", "wait_time", "est_proc_time",
                 "proc_time_rank", "remaining_pipeline_rank", "remaining_pipeline_time",
                 "same_type", "machine_last_product", "machine_is_failed",
                 "machine_age", "queue_composition", "global"],
        default=None,
        metavar="FEATURE",
        help="Observation feature subset. Default: environment default.",
    )
    parser.add_argument(
        "--restore-from", default=None, metavar="PATH",
        help=(
            "Path to an RLlib checkpoint directory to warm-start from. "
            "Policy weights and critic are restored; training continues with "
            "the current config (e.g. higher setup_coef). Useful for curriculum "
            "learning: train sc=50 first, then restore and train sc=200."
        ),
    )
    parser.add_argument(
        "--setup-coef", type=float, default=None,
        help="Override setup_coef in the config (e.g. 0.0 to disable setup penalty). Default: config value.",
    )
    parser.add_argument(
        "--out-dir", default="demo/logs",
        help="Root output directory for checkpoints.",
    )
    parser.add_argument(
        "--object-store-memory", type=int, default=None, metavar="BYTES",
        help=(
            "Ray object store size in bytes. Ray defaults to ~30%% of system RAM, "
            "which can exceed /dev/shm capacity in memory-constrained Docker "
            "containers (default shm-size is 64MB-2GB) and cause severe "
            "slowdowns as Ray spills to /tmp. Set explicitly when running "
            "multiple training processes in parallel on such a host, e.g. "
            "--object-store-memory 500000000 (500MB) per process so N parallel "
            "runs together stay under the container's /dev/shm size."
        ),
    )
    parser.add_argument(
        "--num-gpus", type=float, default=None, metavar="N",
        help=(
            "GPUs to allocate to the PPO learner (PPOAgent.py reads this via the "
            "RLLIB_NUM_GPUS environment variable; default 0, CPU-only). The "
            "policy here is small (256-unit LSTM), so the environment rollout "
            "collection on the CPU workers is the likely bottleneck, not the "
            "gradient step -- expect a moderate speedup, not a large one. "
            "Fractional values (e.g. 0.25) let multiple parallel training "
            "processes share one GPU; RLlib/Ray handles the fractional "
            "allocation. Requires a CUDA-visible GPU and a torch build with "
            "CUDA support in this environment."
        ),
    )
    return parser.parse_args()


# Abbreviations for obs feature names to keep directory paths short.
_OBS_ABBREV = {
    "product_id":               "pid",
    "recycle_prob":             "rcp",
    "wait_time":                "wt",
    "est_proc_time":            "ept",
    "proc_time_rank":           "ptr",
    "remaining_pipeline_rank":  "rpr",
    "remaining_pipeline_time":  "rpt",
    "same_type":                "st",
    "machine_last_product":     "mlp",
    "machine_is_failed":        "mfail",
    "machine_age":              "mage",
    "queue_composition":        "qco",
    "global":                   "glo",
}


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_one(config: dict, seed: int, args) -> str:
    """Train a single PPO run and return the path to the final checkpoint."""
    if args.obs_features:
        obs_tag = "_".join(_OBS_ABBREV.get(f, f) for f in sorted(args.obs_features))
    else:
        obs_tag = "full"
    sched_tag = (
        "s" + "".join(str(s) for s in sorted(args.scheduling_stages))
        if args.scheduling_stages else "sAll"
    )
    run_name = f"{args.config}_{args.model_type}_{obs_tag}_{sched_tag}_seed{seed}"
    run_dir = os.path.join(args.out_dir, run_name)
    os.makedirs(run_dir, exist_ok=True)

    print(f"\n{'=' * 60}")
    print(f"  Config : {args.config}")
    print(f"  Seed   : {seed}")
    print(f"  Steps  : {args.timesteps:,}")
    print(f"  Workers: {args.n_workers}")
    print(f"  Output : {run_dir}")
    print(f"{'=' * 60}\n")

    run_config = dict(config)
    run_config["seed"] = seed
    if args.obs_features:
        run_config["obs_features"] = args.obs_features
    if args.scheduling_stages is not None:
        run_config["scheduling_stages"] = args.scheduling_stages
    if args.setup_coef is not None:
        run_config["setup_coef"] = args.setup_coef

    extra_ppo = {}
    if args.train_batch_size is not None:
        extra_ppo["train_batch_size"] = args.train_batch_size
    if args.entropy_coeff is not None:
        extra_ppo["entropy_coeff"] = args.entropy_coeff
    if args.vf_loss_coeff is not None:
        extra_ppo["vf_loss_coeff"] = args.vf_loss_coeff
    if args.lambda_gae is not None:
        extra_ppo["lambda_"] = args.lambda_gae
    if args.num_epochs is not None:
        extra_ppo["num_epochs"] = args.num_epochs
    if args.kl_target is not None:
        extra_ppo["kl_target"] = args.kl_target

    agent = PPOAgent(
        env_config=run_config,
        model_path=args.restore_from if args.restore_from is not None else None,
        model_type=args.model_type,
        n_workers=args.n_workers,
        lr=args.lr,
        gamma=args.gamma_ppo,
        lstm_max_seq_len=args.max_seq_len if args.max_seq_len is not None else 64,
        **extra_ppo,
    )

    if args.restore_from is not None:
        print(f"  Restored from   : {args.restore_from}")

    final_path = agent.train(
        total_timesteps=args.timesteps,
        checkpoint_dir=run_dir,
        checkpoint_freq=args.checkpoint_freq,
    )
    return final_path


def main():
    args = parse_args()
    config = CONFIGS[args.config]

    os.environ.setdefault("PYTHONWARNINGS", "ignore::DeprecationWarning")
    if args.num_gpus is not None:
        os.environ["RLLIB_NUM_GPUS"] = str(args.num_gpus)
    ray_init_kwargs = dict(ignore_reinit_error=True, log_to_driver=False)
    if args.object_store_memory is not None:
        ray_init_kwargs["object_store_memory"] = args.object_store_memory
    if args.num_gpus is not None:
        # ray.init(num_gpus=...) declares how many physical GPUs Ray manages in
        # this process's local cluster -- always a whole number of devices,
        # even when this run only claims a fraction of one (RLLIB_NUM_GPUS
        # above controls that fraction). Round up so a single physical GPU is
        # visible whenever any GPU budget, including a fractional one, is requested.
        import math
        ray_init_kwargs["num_gpus"] = max(1, math.ceil(args.num_gpus))
    ray.init(**ray_init_kwargs)

    saved = []
    for seed in args.seeds:
        path = train_one(config, seed, args)
        saved.append(path)

    print("\nAll runs complete.")
    print("Saved checkpoints:")
    for p in saved:
        print(f"  {p}")

    ray.shutdown()


if __name__ == "__main__":
    main()
