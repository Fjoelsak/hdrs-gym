import pytest
from unittest.mock import MagicMock
from HDRSEnv.agents.SPTAgent import SPTAgent


def _make_job(proc_time):
    """Return a minimal job mock whose get_stage_time_estimate will return proc_time."""
    return MagicMock()


def _make_env(action_lookup, available_actions, queue_map, stage_times):
    """
    Build a minimal mock environment for SPTAgent tests.

    Parameters
    ----------
    action_lookup : list of tuple
        Full ordered list of (stage_label, job_idx) tuples.
    available_actions : list of tuple
        Subset of action_lookup that is currently valid.
    queue_map : dict
        Maps stage_label -> list of job mocks.
    stage_times : dict
        Maps (stage_label, job_idx) -> float processing time returned by get_stage_time_estimate.
    """
    env = MagicMock()
    env.get_action_lookup.return_value = action_lookup
    env.get_available_actions.return_value = available_actions
    env.job_manager.get_queue.side_effect = lambda stage: queue_map.get(stage, [])

    def _get_stage_time_estimate(job, stage_id):
        # Find which (stage, idx) this job belongs to, then look up the time.
        for (sl, ji), t in stage_times.items():
            q = queue_map.get(sl, [])
            if ji < len(q) and q[ji] is job:
                return t
        return 0.0

    env.job_manager.get_stage_time_estimate.side_effect = _get_stage_time_estimate
    return env


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_select_action_returns_none_when_no_actions():
    env = MagicMock()
    env.get_action_lookup.return_value = [("S1", 0), ("NOOP", -1)]
    env.get_available_actions.return_value = []
    agent = SPTAgent(env)
    assert agent.select_action(obs=None) is None


def test_select_action_picks_shortest_job():
    """Agent must prefer the job with the smaller processing time."""
    job_fast = _make_job(5.0)
    job_slow = _make_job(20.0)

    action_lookup = [("S1", 0), ("S1", 1), ("NOOP", -1)]
    available_actions = [("S1", 0), ("S1", 1)]
    queue_map = {"S1": [job_slow, job_fast]}  # job_slow at idx 0, job_fast at idx 1
    stage_times = {("S1", 0): 20.0, ("S1", 1): 5.0}

    env = _make_env(action_lookup, available_actions, queue_map, stage_times)
    agent = SPTAgent(env)

    idx = agent.select_action(obs=None)
    assert action_lookup[idx] == ("S1", 1)  # job_fast


def test_select_action_tie_broken_by_fifo():
    """Equal processing time → earlier job (lower job_idx) wins."""
    job_a = _make_job(10.0)
    job_b = _make_job(10.0)

    action_lookup = [("S1", 0), ("S1", 1), ("NOOP", -1)]
    available_actions = [("S1", 1), ("S1", 0)]  # deliberately reversed
    queue_map = {"S1": [job_a, job_b]}
    stage_times = {("S1", 0): 10.0, ("S1", 1): 10.0}

    env = _make_env(action_lookup, available_actions, queue_map, stage_times)
    agent = SPTAgent(env)

    idx = agent.select_action(obs=None)
    assert action_lookup[idx] == ("S1", 0)  # earlier queue position wins


def test_select_action_noop_only_when_no_real_action():
    """If only NOOP is available it must be returned."""
    action_lookup = [("S1", 0), ("NOOP", -1)]
    available_actions = [("NOOP", -1)]

    env = MagicMock()
    env.get_action_lookup.return_value = action_lookup
    env.get_available_actions.return_value = available_actions
    env.job_manager.get_queue.return_value = []
    agent = SPTAgent(env)

    idx = agent.select_action(obs=None)
    assert action_lookup[idx] == ("NOOP", -1)


def test_select_action_prefers_real_action_over_noop():
    """NOOP must not be chosen when a real action is available."""
    job = _make_job(15.0)

    action_lookup = [("S1", 0), ("NOOP", -1)]
    available_actions = [("NOOP", -1), ("S1", 0)]
    queue_map = {"S1": [job]}
    stage_times = {("S1", 0): 15.0}

    env = _make_env(action_lookup, available_actions, queue_map, stage_times)
    agent = SPTAgent(env)

    idx = agent.select_action(obs=None)
    assert action_lookup[idx] == ("S1", 0)


def test_select_action_multi_stage_picks_global_spt():
    """SPT is global — pick the shortest job across all stages."""
    job_s1 = _make_job(30.0)
    job_s2 = _make_job(8.0)

    action_lookup = [("S1", 0), ("S2", 0), ("NOOP", -1)]
    available_actions = [("S1", 0), ("S2", 0)]
    queue_map = {"S1": [job_s1], "S2": [job_s2]}
    stage_times = {("S1", 0): 30.0, ("S2", 0): 8.0}

    env = _make_env(action_lookup, available_actions, queue_map, stage_times)
    agent = SPTAgent(env)

    idx = agent.select_action(obs=None)
    assert action_lookup[idx] == ("S2", 0)
