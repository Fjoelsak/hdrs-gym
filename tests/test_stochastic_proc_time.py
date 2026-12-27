"""
Tests for stochastic processing times (proc_time_cv / lognormal sampling).

Verifies that:
- get_stage_time_estimate() always returns the deterministic value
- get_stage_time() with proc_time_cv=0 equals get_stage_time_estimate()
- get_stage_time() with proc_time_cv>0 varies between jobs around the expected value
- The lognormal mean converges to the deterministic value
"""

import json
import numpy as np
import pytest

from HDRSEnv.jobManager import JobManager
from HDRSEnv.job import Job


@pytest.fixture
def plant_data():
    with open("tests/dummy_plant.json") as f:
        return json.load(f)


@pytest.fixture
def base_config():
    return {
        'arrival_rate': 0.1,
        'max_jobs': 100,
        'quality_mu': 0,
        'quality_std': 1,
        'disassembly_mu': 10,
        'disassembly_std': 5,
        'insp_slope': 10,
        'insp_inflection': 0.2,
        'insp_time_min': 10,
        'insp_time_max': 40,
    }


def _make_normal_job(plant_data, product_id=0, seed=42):
    """Create a normal-quality job with recycled components for testing."""
    rng = np.random.default_rng(seed)
    cfg = {}
    raw_cfg = plant_data["product_configs"][str(product_id)]
    cfg["proc_time_new"] = np.array(raw_cfg["proc_time_new"])
    cfg["proc_time_recycled"] = np.array(raw_cfg["proc_time_recycled"])

    N = plant_data["N"]
    job = Job(job_id=0, product_id=product_id, sd=0.0, arrival_time=0.0,
              cfg=cfg, quality_mu=0, quality_std=1)
    job.recycle_prob = rng.binomial(1, 0.75, N).astype(float)
    job.new_part_prob = 1 - job.recycle_prob
    return job


def _sample_stage_times(jm, job, k, n):
    """Realised stage times of ``job`` over ``n`` independent noise draws."""
    samples = []
    for _ in range(n):
        jm.draw_operation_randomness(job)
        samples.append(jm.get_stage_time(job, k))
    return samples


def test_estimate_equals_deterministic(plant_data, base_config):
    """get_stage_time_estimate returns the same value regardless of proc_time_cv."""
    config_det = {**base_config, 'proc_time_cv': 0.0}
    config_stoch = {**base_config, 'proc_time_cv': 0.2}
    jm_det = JobManager(plant_data, config_det, seed=1)
    jm_stoch = JobManager(plant_data, config_stoch, seed=1)

    job = _make_normal_job(plant_data)
    for k in range(plant_data["Q"]):
        assert jm_det.get_stage_time_estimate(job, k) == pytest.approx(
            jm_stoch.get_stage_time_estimate(job, k)
        )


def test_deterministic_when_cv_zero(plant_data, base_config):
    """get_stage_time with cv=0 equals get_stage_time_estimate (no randomness)."""
    config = {**base_config, 'proc_time_cv': 0.0}
    jm = JobManager(plant_data, config, seed=1)
    job = _make_normal_job(plant_data)

    for k in range(plant_data["Q"]):
        sampled = jm.get_stage_time(job, k)
        estimate = jm.get_stage_time_estimate(job, k)
        assert sampled == pytest.approx(estimate)


def test_stochastic_produces_variance(plant_data, base_config):
    """get_stage_time with cv>0 produces different values across noise draws."""
    config = {**base_config, 'proc_time_cv': 0.2}
    jm = JobManager(plant_data, config, seed=1)
    job = _make_normal_job(plant_data)

    stage_k = 0
    samples = _sample_stage_times(jm, job, stage_k, 100)
    assert np.std(samples) > 0, "Stochastic processing times should have non-zero variance"


def test_stochastic_mean_converges(plant_data, base_config):
    """Lognormal mean should converge to the deterministic expected value."""
    config = {**base_config, 'proc_time_cv': 0.15}
    jm = JobManager(plant_data, config, seed=42)
    job = _make_normal_job(plant_data)

    stage_k = 0
    expected = jm.get_stage_time_estimate(job, stage_k)
    # Setup is deterministic, so subtract it for comparison of the base part
    base_expected, setup = jm._base_stage_time(job, stage_k)

    n_samples = 5000
    samples = _sample_stage_times(jm, job, stage_k, n_samples)
    sample_mean_base = np.mean(samples) - setup

    # Allow 5% relative tolerance for convergence
    assert sample_mean_base == pytest.approx(base_expected, rel=0.05), (
        f"Lognormal mean {sample_mean_base:.2f} should be close to "
        f"deterministic {base_expected:.2f}"
    )


def test_stochastic_always_positive(plant_data, base_config):
    """Lognormal distribution guarantees positive processing times."""
    config = {**base_config, 'proc_time_cv': 0.3}
    jm = JobManager(plant_data, config, seed=99)
    job = _make_normal_job(plant_data)

    for k in range(plant_data["Q"]):
        samples = _sample_stage_times(jm, job, k, 200)
        assert all(s > 0 for s in samples), "All processing times must be positive"


def test_remaining_pipeline_uses_estimate(plant_data, base_config):
    """get_remaining_pipeline_time should be deterministic even with proc_time_cv > 0."""
    config = {**base_config, 'proc_time_cv': 0.2}
    jm = JobManager(plant_data, config, seed=1)
    job = _make_normal_job(plant_data)

    values = [jm.get_remaining_pipeline_time(job, 0) for _ in range(50)]
    assert np.std(values) == 0.0, "remaining_pipeline_time should be deterministic"
