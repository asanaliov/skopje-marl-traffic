"""Tests for the upstream approach lanes built from the SUMO network."""

from __future__ import annotations

import pytest

from src.config import SKOPJE_INITIAL_NETWORK_FILE
from src.environment.approach_lanes import (
    _read_net,
    build_approach_lanes,
    build_downstream_lanes,
    build_lane_exits,
)
from src.environment.selected_corridor import SELECTED_CORRIDOR

pytest.importorskip("sumolib")


def _controlled_lanes(agent_id: str) -> list[str]:
    tls = _read_net(str(SKOPJE_INITIAL_NETWORK_FILE)).getTLS(
        SELECTED_CORRIDOR.agent_to_traffic_light[agent_id]
    )
    return list(dict.fromkeys(c[0].getID() for c in tls.getConnections()))


def test_zero_range_keeps_the_controlled_lanes_only():
    assert build_approach_lanes(SKOPJE_INITIAL_NETWORK_FILE, _controlled_lanes("A19"), 0) == {}


def test_every_upstream_lane_belongs_to_one_controlled_lane_and_is_cut_at_range():
    net = _read_net(str(SKOPJE_INITIAL_NETWORK_FILE))
    lanes = _controlled_lanes("A20")
    approaches = build_approach_lanes(SKOPJE_INITIAL_NETWORK_FILE, lanes, 150.0)
    assert set(approaches) == set(lanes)
    upstream = [lane for pairs in approaches.values() for lane, _ in pairs]
    assert len(upstream) == len(set(upstream))
    assert not set(upstream) & set(lanes)
    for pairs in approaches.values():
        for lane_id, start in pairs:
            assert 0.0 <= start <= net.getLane(lane_id).getLength()
    assert upstream, "a 150 m range must reach past the short stop-line lanes"


def test_walk_stops_at_other_agents():
    others = [
        tls for agent, tls in SELECTED_CORRIDOR.agent_to_traffic_light.items() if agent != "A19"
    ]
    lanes = _controlled_lanes("A19")
    free = build_approach_lanes(SKOPJE_INITIAL_NETWORK_FILE, lanes, 2000.0)
    stopped = build_approach_lanes(SKOPJE_INITIAL_NETWORK_FILE, lanes, 2000.0, others)
    count = lambda approaches: sum(len(pairs) for pairs in approaches.values())
    assert count(stopped) < count(free)


def test_exit_lanes_start_at_the_lights_outgoing_lanes_and_stay_in_range():
    from src.environment.approach_lanes import build_exit_lanes

    net = _read_net(str(SKOPJE_INITIAL_NETWORK_FILE))
    tls_id = SELECTED_CORRIDOR.agent_to_traffic_light["A20"]
    direct = {c[1].getID() for c in net.getTLS(tls_id).getConnections()}
    exits = dict(build_exit_lanes(SKOPJE_INITIAL_NETWORK_FILE, tls_id, 150.0))
    assert direct <= set(exits)
    assert len(exits) > len(direct), "150 m must reach past the first exit lanes"
    for lane_id, end in exits.items():
        assert end is None or 0.0 <= end <= net.getLane(lane_id).getLength()


def test_lane_exits_follow_each_exit_lane_downstream_to_the_range():
    net = _read_net(str(SKOPJE_INITIAL_NETWORK_FILE))
    tls_id = SELECTED_CORRIDOR.agent_to_traffic_light["A19"]
    exits = build_lane_exits(SKOPJE_INITIAL_NETWORK_FILE, tls_id, 150.0)
    assert set(exits) == set(_controlled_lanes("A19"))
    for groups in exits.values():
        assert groups
        for group in groups:
            reach = sum(
                net.getLane(lane).getLength() if end is None else end for lane, end in group
            )
            assert reach >= net.getLane(group[0][0]).getLength()
    longest = max(len(group) for groups in exits.values() for group in groups)
    assert longest > 1


def test_downstream_lanes_match_the_lane_exit_groups():
    tls_id = SELECTED_CORRIDOR.agent_to_traffic_light["A19"]
    groups = {
        group[0][0]: group
        for lane_groups in build_lane_exits(SKOPJE_INITIAL_NETWORK_FILE, tls_id, 150.0).values()
        for group in lane_groups
    }
    downstream = build_downstream_lanes(SKOPJE_INITIAL_NETWORK_FILE, list(groups), 150.0)
    assert downstream == groups
