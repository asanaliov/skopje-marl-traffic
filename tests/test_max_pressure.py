"""Unit tests for the max-pressure baseline. They never launch SUMO."""

from __future__ import annotations

import pytest

from src.baselines.max_pressure import (
    CONTROLLER_NAME,
    MaxPressureController,
    build_environment_config,
    choose_action,
    phase_movements,
    phase_pressure,
)
from src.environment.actions import TrafficAction

# two green phases: signals 0-1 (lane n) and signal 2 (lane e); 1 and 3 are yellow
PHASE_STATES = ("GGr", "yyr", "rrG", "rry")
LINKS = (
    (("n", "out_s", ":via0"),),
    (("n", "out_w", ":via1"),),
    (("e", "out_w", ":via2"),),
)


def test_phase_movements_maps_each_green_phase_to_its_lanes():
    assert phase_movements(PHASE_STATES, LINKS) == {
        0: {"n": ("out_s", "out_w")},
        2: {"e": ("out_w",)},
    }


def test_permissive_green_counts_as_a_movement():
    assert phase_movements(("gr",), (LINKS[0], LINKS[2])) == {0: {"n": ("out_s",)}}


def test_pressure_is_incoming_minus_mean_outgoing():
    movements = {"n": ("out_s", "out_w"), "e": ("out_w",)}
    incoming = {"n": 10, "e": 4}
    outgoing = {"out_s": 2, "out_w": 6}
    assert phase_pressure(movements, incoming, outgoing) == pytest.approx((10 - 4) + (4 - 6))


def test_full_exit_road_lowers_pressure():
    movements = {"n": ("out_s",)}
    assert phase_pressure(movements, {"n": 8}, {"out_s": 8}) == 0
    assert phase_pressure(movements, {"n": 8}, {"out_s": 0}) == 8


@pytest.mark.parametrize(
    ("current", "pressures", "expected"),
    [
        (0, {0: 5.0, 2: 3.0}, TrafficAction.KEEP),
        (0, {0: 3.0, 2: 5.0}, TrafficAction.NEXT_GREEN),
        (0, {0: 4.0, 2: 4.0}, TrafficAction.KEEP),
        (0, {0: 1.0, 2: 0.0, 4: 2.0}, TrafficAction.NEXT_GREEN),
        (1, {0: 1.0, 2: 9.0}, TrafficAction.KEEP),
    ],
)
def test_choose_action_moves_on_only_for_higher_pressure(current, pressures, expected):
    assert choose_action(current, pressures) is expected


def test_environment_matches_the_learned_controllers():
    config = build_environment_config("medium", 42)
    assert config.decision_interval_seconds == 5.0
    assert config.approach_range_m == 150.0
    assert config.action_policy.minimum_green_seconds == 7.0
    assert config.action_policy.maximum_green_seconds == 60.0


def test_controller_label():
    assert CONTROLLER_NAME == MaxPressureController.controller_name == "max_pressure"
