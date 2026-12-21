import numpy as np
import pandas as pd
import pytest

from cobot.config import load_config
from cobot.data import SENSORS, TEMPERATURES
from cobot.evaluate import (
    alert_metrics,
    block_bootstrap,
    bootstrap_scores,
    interval,
    smooth_alerts,
    threshold_for_alarm_rate,
)
from cobot.experiments import feature_sets


def test_bootstrap_resamples_whole_blocks_and_keep_the_sample_size():
    samples = block_bootstrap(n=100, block=10, resamples=50, seed=0)
    assert all(len(s) == 100 for s in samples)
    for s in samples:
        blocks = s.reshape(-1, 10)
        # Every block is a run of 10 consecutive rows.
        assert (np.diff(blocks, axis=1) == 1).all()


def test_bootstrap_handles_a_final_partial_block():
    samples = block_bootstrap(n=25, block=10, resamples=20, seed=1)
    assert all(s.max() < 25 for s in samples)


def test_bootstrap_scores_skip_resamples_with_a_single_class():
    y = pd.Series([0] * 8 + [1] * 2)
    score = pd.Series(np.linspace(0, 1, 10))
    samples = [np.arange(8), np.arange(10)]  # the first one has no positives
    values = bootstrap_scores(y, score, samples)
    assert np.isnan(values[0]) and not np.isnan(values[1])


def test_interval_ignores_nans_and_covers_the_requested_share():
    low, high = interval(np.array([np.nan, *range(101)]), level=0.9)
    assert (low, high) == (pytest.approx(5.0), pytest.approx(95.0))


def test_smoothing_needs_consecutive_alerts_and_does_not_cross_sessions():
    alerts = pd.Series([True, False, True, True, True, True, False])
    sessions = pd.Series([0, 0, 0, 0, 1, 1, 1])
    # Row 3 follows an alert in its own session. Row 4 starts session 1, so row 3's alert
    # doesn't count for it, but row 5 follows row 4.
    smoothed = smooth_alerts(alerts, sessions, min_consecutive=2)
    assert smoothed.tolist() == [False, False, False, True, False, True, False]


def test_smoothing_with_one_second_changes_nothing():
    alerts = pd.Series([True, False, True])
    assert smooth_alerts(alerts, pd.Series([0, 0, 0]), 1).tolist() == alerts.tolist()


def test_alarm_budget_threshold_is_the_loosest_one_within_budget():
    rng = np.random.default_rng(0)
    y = pd.Series((rng.random(3600) < 0.1).astype(int))
    proba = pd.Series(np.clip(y * 0.3 + rng.random(3600) * 0.7, 0, 1))
    loose = threshold_for_alarm_rate(y, proba, max_false_alarms_per_hour=1000)
    strict = threshold_for_alarm_rate(y, proba, max_false_alarms_per_hour=10)
    assert strict > loose


def test_alert_metrics_match_hand_counts():
    y = pd.Series([0, 0, 1, 1, 0, 0, 1, 0])
    alerts = pd.Series([False, True, True, False, False, False, False, False])
    events = pd.Series([np.nan, np.nan, 3, 3, np.nan, np.nan, 8, np.nan])
    metrics = alert_metrics(y, alerts, events)
    assert metrics["precision"] == 0.5
    assert metrics["recall"] == pytest.approx(1 / 3)
    assert metrics["event_recall"] == 0.5  # event 3 warned, event 8 missed


@pytest.mark.parametrize("name", ["raw", "raw_rolling", "physics_rolling"])
def test_every_ablation_feature_set_only_uses_the_past(name):
    rng = np.random.default_rng(0)
    readings = pd.DataFrame(rng.normal(size=(80, len(SENSORS))), columns=SENSORS)
    readings[TEMPERATURES] += 35
    readings.insert(0, "session_id", [0] * 50 + [1] * 30)
    pipeline = feature_sets(load_config())[name]

    perturbed = readings.copy()
    perturbed.loc[41:, SENSORS] *= 10
    before = pipeline.fit_transform(readings).loc[:40]
    after = pipeline.fit_transform(perturbed).loc[:40]
    pd.testing.assert_frame_equal(before, after)
