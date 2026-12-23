from types import SimpleNamespace

import numpy as np

from HDRSEnv.jobManager import JobManager


def _stub(log):
    return SimpleNamespace(get_process_log=lambda: log)


def test_lead_time_excludes_unprocessed_jobs():
    # Stage entries are (stage, start_time, duration, ...).
    log = [
        (0, 10.0, 0, np.ones(2), [("S1", 12.0, 5.0, 0), ("Insp", 20.0, 2.0, "Insp")]),  # 12
        (1, 0.0, 0, np.ones(2), [("S1", 1.0, 3.0, 0), ("Insp", 30.0, 2.0, "Insp")]),    # 32
        (2, 5.0, 0, np.ones(2), []),  # high-quality bypass, no processing
    ]
    assert JobManager.calc_avg_lead_time(_stub(log)) == 22.0


def test_lead_time_zero_without_processed_jobs():
    assert JobManager.calc_avg_lead_time(_stub([(0, 1.0, 0, np.ones(2), [])])) == 0.0
