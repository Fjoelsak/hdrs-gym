"""
Tests for the job arrival process.
"""

import numpy as np
import pytest

from HDRSEnv.config import load_config
from HDRSEnv.manufacturing_env import TTAEnvironment


def _arrivals(rate, horizon, max_jobs=10**6, seed=0):
    """Release all arrivals step by step up to ``horizon``; return their times."""
    cfg = load_config("smartphone_medium_load")
    cfg.update(arrival_rate=rate, max_jobs=max_jobs)
    jm = TTAEnvironment(cfg).job_manager
    jm.reset(seed)
    for time in range(1, horizon + 1):
        jm.handle_job_arrivals(float(time))
    jobs = jm.job_queue + jm.get_finished_jobs()
    return np.sort([job.arrival_time for job in jobs])


@pytest.mark.parametrize("rate", [0.2, 3.0])
def test_arrivals_form_a_poisson_process_with_arrival_rate(rate):
    horizon = 20000
    gaps = np.diff(_arrivals(rate, horizon), prepend=0.0)
    assert len(gaps) == pytest.approx(rate * horizon, rel=0.05)
    # Exponential inter-arrival times: mean equals standard deviation.
    assert gaps.mean() == pytest.approx(1.0 / rate, rel=0.05)
    assert gaps.std() == pytest.approx(1.0 / rate, rel=0.05)


def test_arrivals_stop_at_max_jobs():
    assert len(_arrivals(3.0, 100, max_jobs=7)) == 7
