"""Tests for the statistics in demo/evaluation.py."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "demo"))

from evaluation import WILCOXON_METRICS, _wilcoxon_tests  # noqa: E402


def test_wilcoxon_covers_every_metric():
    base = [{m: float(i) for m in WILCOXON_METRICS} for i in range(10)]
    ppo = [{m: r[m] + 1.0 + r[m] / 10 for m in r} for r in base]

    rows = _wilcoxon_tests(ppo, {"fifo": base}, "cfg")

    assert [r["metric"] for r in rows] == WILCOXON_METRICS
    assert all(r["significant_alpha05"] for r in rows)
