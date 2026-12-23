import pytest
from HDRSEnv.agents.GreedyFIFOAgent import GreedyFIFOAgent


class MockEnv:
    def __init__(self, action_lookup, available_actions):
        self._action_lookup = action_lookup
        self._available_actions = available_actions

    def get_action_lookup(self):
        return self._action_lookup

    def get_available_actions(self):
        return self._available_actions


def test_select_action_returns_none_when_no_actions():
    env = MockEnv(
        action_lookup=[('S0', 0), ('S1', 0)],
        available_actions=[]
    )
    agent = GreedyFIFOAgent(env)
    action = agent.select_action(obs=None)
    assert action is None


def test_select_action_returns_first_fifo_action():
    action_lookup = [
        ('S2', 2),
        ('S1', 1),
        ('S1', 0),  # <-- first FIFO action by sorting rules
        ('S2', 0),
    ]
    available_actions = [
        ('S2', 2),
        ('S2', 0),
        ('S1', 0),
        ('S1', 1),
    ]
    env = MockEnv(action_lookup, available_actions)
    agent = GreedyFIFOAgent(env)
    action_idx = agent.select_action(obs=None)

    expected_index = action_lookup.index(('S1', 0))
    assert action_idx == expected_index


def test_select_action_prioritizes_stage_then_job():
    action_lookup = [
        ('S1', 1),
        ('S1', 0),  # lowest job_idx for S1
        ('S2', 0),
    ]
    available_actions = [
        ('S2', 0),
        ('S1', 1),
        ('S1', 0),
    ]
    env = MockEnv(action_lookup, available_actions)
    agent = GreedyFIFOAgent(env)
    action_idx = agent.select_action(obs=None)

    expected_action = ('S1', 0)
    expected_index = action_lookup.index(expected_action)
    assert action_idx == expected_index


def test_select_action_only_jobs_from_stage_2():
    action_lookup = [
        ('S2', 1),
        ('S1', 1),
        ('S1', 0),
        ('S3', 0),
        ('S2', 0),  # lowest job_idx for stage S2
    ]
    available_actions = [
        ('S2', 1),
        ('S3', 0),
        ('S2', 0),
    ]
    env = MockEnv(action_lookup, available_actions)
    agent = GreedyFIFOAgent(env)
    action_idx = agent.select_action(obs=None)

    expected_action = ('S2', 0)
    expected_index = action_lookup.index(expected_action)
    assert action_idx == expected_index


def test_select_action_returns_none_if_no_match_in_lookup():
    action_lookup = [('S0', 0)]
    available_actions = [('S0', 1)]  # not in lookup
    env = MockEnv(action_lookup, available_actions)
    agent = GreedyFIFOAgent(env)
    action_idx = agent.select_action(obs=None)
    assert action_idx is None
