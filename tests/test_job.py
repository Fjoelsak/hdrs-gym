import pytest
import numpy as np
from HDRSEnv.job import Job

@pytest.fixture
def sample_cfg():
    return {
        "proc_time_new":      np.array([0.2, 0.3]),
        "proc_time_recycled": np.array([0.4, 0.6]),
        "setup_time":         np.array([1.0, 1.5])
    }

def test_job_initialization(sample_cfg):
    job = Job(job_id=1, product_id=101, sd=1.25, arrival_time=0.0,
              cfg=sample_cfg, quality_mu=1.0, quality_std=0.1)

    assert job.id == 1
    assert job.product_id == 101
    assert job.arrival_time == 0.0
    assert job.stage_index == -1
    assert job.cfg == sample_cfg
    assert job.stages == []
    assert job.high_quality is True
    assert job.scrap_quality is False

def test_quality_flags_high(sample_cfg):
    job = Job(1, 101, sd=1.5, arrival_time=0.0,
              cfg=sample_cfg, quality_mu=1.0, quality_std=0.1)
    assert job.is_high_quality() is True
    assert job.is_scrap_quality() is False

def test_quality_flags_scrap(sample_cfg):
    job = Job(1, 101, sd=0.7, arrival_time=0.0,
              cfg=sample_cfg, quality_mu=1.0, quality_std=0.1)
    assert job.is_high_quality() is False
    assert job.is_scrap_quality() is True

def test_quality_flags_midrange(sample_cfg):
    job = Job(1, 101, sd=1.05, arrival_time=0.0,
              cfg=sample_cfg, quality_mu=1.0, quality_std=0.1)
    assert job.is_high_quality() is False
    assert job.is_scrap_quality() is False

def test_add_stage_and_advance(sample_cfg):
    job = Job(1, 101, sd=1.0, arrival_time=0.0,
              cfg=sample_cfg, quality_mu=1.0, quality_std=0.1)

    assert job.stage_index == -1
    job.advance_stage()
    assert job.stage_index == 0

    job.add_stage("DA", 0.0, 5.0, "DA")
    job.add_stage("S1", 5.0, 3.0, "S1-M1")

    assert len(job.stages) == 2
    assert job.stages[0] == ("DA", 0.0, 5.0, "DA")
    assert job.stages[1][0] == "S1"
    assert job.stages[1][2] == 3.0
