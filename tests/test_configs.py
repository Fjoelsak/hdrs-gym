"""
Tests for the bundled scenario files.
"""

import argparse
from pathlib import Path

import pytest

from HDRSEnv.config import load_config, scenario_arg


@pytest.mark.parametrize("name, factor", [
    ("smartphone_low_load", {"arrival_rate"}),
    ("smartphone_high_load", {"arrival_rate"}),
    ("smartphone_failures_poisson", {"failure_prob"}),
    ("smartphone_failures_weibull", {"weibull_beta", "weibull_eta"}),
    ("smartphone_failures_weibull_severe", {"weibull_beta", "weibull_eta"}),
    ("smartphone_seqreward", {"stage_reward_sequence_horizon"}),
])
def test_smartphone_variants_differ_from_medium_load_only_in_named_factor(name, factor):
    base = load_config("smartphone_medium_load")
    variant = load_config(name)
    assert {k for k in base.keys() | variant.keys() if base.get(k) != variant.get(k)} == factor


@pytest.mark.parametrize("name", [
    "smartphone_low_load", "smartphone_medium_load", "smartphone_high_load",
    "automotive_medium_load",
])
def test_max_jobs_does_not_cut_off_arrivals(name):
    """The job limit lies well above the number of arrivals expected per episode."""
    cfg = load_config(name)
    expected = cfg["arrival_rate"] * cfg["MAX_TIME"]
    assert cfg["max_jobs"] > expected + 5 * expected ** 0.5


@pytest.mark.parametrize("value", [
    "smartphone_medium_load",
    str(Path(__file__).resolve().parent.parent / "examples" / "powertools" / "scenario_powertools.json"),
])
def test_scenario_arg_accepts_names_and_files(value):
    assert scenario_arg(value) == value


def test_scenario_arg_rejects_unknown_scenarios():
    with pytest.raises(argparse.ArgumentTypeError):
        scenario_arg("no_such_scenario")
