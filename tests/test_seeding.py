"""
Tests for reproducibility and common random numbers across schedulers.
"""

import numpy as np

from HDRSEnv.config import load_config
from HDRSEnv.manufactoring_env import TTAEnvironment


def _config():
    cfg = load_config("smartphone_failures_poisson")
    cfg.update(MAX_TIME=400, proc_time_cv=0.2, rework_prob=0.3, inspection_error=0.1)
    return cfg


def _episode(env, policy, seed=None):
    """Play one episode; return all jobs that arrived and the failure log."""
    env.reset(seed=seed)
    arrived = {}
    done = False
    while not done:
        mask = env.get_action_mask()
        _, _, terminated, truncated, _ = env.step(policy(np.flatnonzero(mask)))
        done = terminated or truncated
        jm = env.job_manager
        for job in jm.job_queue + jm.get_finished_jobs():
            arrived[job.id] = job
    jobs = [
        (j.id, j.product_id, j.sd, j.arrival_time,
         None if j.recycle_prob is None else tuple(j.recycle_prob),
         tuple(j.proc_noise), tuple(j.rework_draw))
        for _, j in sorted(arrived.items())
    ]
    failures = [m.failure_periods for m in env.machine_Manager.get_all_machines()]
    return jobs, failures


def _first_valid(valid):
    return int(valid[0])


def _noop(valid):
    return int(valid[-1])


def test_reset_seed_reproduces_episode_regardless_of_history():
    used = TTAEnvironment(_config(), seed=99)
    _episode(used, _first_valid)
    fresh = TTAEnvironment(_config())
    assert _episode(used, _first_valid, seed=3) == _episode(fresh, _first_valid, seed=3)


def test_schedulers_face_identical_jobs_and_failures():
    busy = _episode(TTAEnvironment(_config()), _first_valid, seed=0)
    idle = _episode(TTAEnvironment(_config()), _noop, seed=0)
    assert busy == idle


def test_reset_without_seed_continues_the_stream():
    env = TTAEnvironment(_config(), seed=0)
    assert _episode(env, _noop) != _episode(env, _noop)


def test_config_seed_is_used_and_explicit_seed_wins():
    cfg = {**_config(), "seed": 5}
    assert _episode(TTAEnvironment(cfg), _noop) == _episode(TTAEnvironment(_config(), seed=5), _noop)
    assert _episode(TTAEnvironment(cfg, seed=6), _noop) == _episode(TTAEnvironment(_config(), seed=6), _noop)
