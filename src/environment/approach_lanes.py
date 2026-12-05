"""Upstream lanes that extend each controlled lane into a full approach.

Most controlled lanes on the Skopje network are the last few metres before
the stop line (median ~18 m, about three cars), so a queue longer than that is
invisible to the agent. Walking upstream to a fixed range gives the agent the
whole queue, like a detector placed further back.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from functools import lru_cache
from pathlib import Path

import sumolib


@lru_cache(maxsize=4)
def _read_net(net_file: str):
    return sumolib.net.readNet(net_file, withPrograms=True)


def build_approach_lanes(
    net_file: Path,
    controlled_lane_ids: Iterable[str],
    range_m: float,
    stop_traffic_light_ids: Iterable[str] = (),
) -> Mapping[str, tuple[tuple[str, float], ...]]:
    """Map each controlled lane to ``(upstream lane, start position)`` pairs.

    Only vehicles at or past the start position are within ``range_m`` of the
    stop line, so a long upstream lane is cut off at the range.

    The walk crosses unsignalized junctions and other lights but stops at the
    nodes of ``stop_traffic_light_ids`` (the other agents), whose queues belong
    to them. A lane reachable from several controlled lanes is given to the
    closest one, so no vehicle is counted twice.
    """
    if range_m <= 0:
        return {}
    net = _read_net(str(net_file))
    stop_nodes = {
        connection[0].getEdge().getToNode().getID()
        for tls_id in stop_traffic_light_ids
        for connection in net.getTLS(tls_id).getConnections()
    }
    controlled = tuple(dict.fromkeys(controlled_lane_ids))
    claimed: dict[str, tuple[float, str]] = {lane_id: (0.0, lane_id) for lane_id in controlled}
    frontier = []
    for lane_id in controlled:
        lane = net.getLane(lane_id)
        frontier.append((lane.getLength(), lane, lane_id))
    while frontier:
        frontier.sort(key=lambda item: item[0])
        distance, lane, owner = frontier.pop(0)
        if distance >= range_m:
            continue
        if lane.getEdge().getFromNode().getID() in stop_nodes:
            continue
        for upstream in lane.getIncoming():
            upstream_id = upstream.getID()
            if upstream_id.startswith(":") or upstream_id in claimed:
                continue
            claimed[upstream_id] = (distance, owner)
            frontier.append((distance + upstream.getLength(), upstream, owner))
    approaches: dict[str, list[tuple[str, float]]] = {lane_id: [] for lane_id in controlled}
    for lane_id, (distance, owner) in claimed.items():
        if lane_id != owner:
            length = net.getLane(lane_id).getLength()
            approaches[owner].append((lane_id, max(0.0, length - (range_m - distance))))
    return {lane_id: tuple(lanes) for lane_id, lanes in approaches.items()}


def _stop_nodes(net, stop_traffic_light_ids: Iterable[str]) -> set[str]:
    return {
        connection[0].getEdge().getToNode().getID()
        for tls_id in stop_traffic_light_ids
        for connection in net.getTLS(tls_id).getConnections()
    }


def _walk_downstream(
    net, start_lane_ids: Iterable[str], range_m: float, stop_nodes: set[str]
) -> dict[str, float | None]:
    """``lane -> end position`` for lanes up to ``range_m`` past the start lanes."""
    claimed: dict[str, float | None] = {}
    frontier = []
    for lane_id in start_lane_ids:
        lane = net.getLane(lane_id)
        claimed[lane_id] = None if lane.getLength() <= range_m else range_m
        frontier.append((lane.getLength(), lane))
    while frontier:
        frontier.sort(key=lambda item: item[0])
        distance, lane = frontier.pop(0)
        if distance >= range_m or lane.getEdge().getToNode().getID() in stop_nodes:
            continue
        for connection in lane.getOutgoing():
            downstream = connection.getToLane()
            lane_id = downstream.getID()
            if lane_id.startswith(":") or lane_id in claimed:
                continue
            remaining = range_m - distance
            claimed[lane_id] = None if downstream.getLength() <= remaining else remaining
            frontier.append((distance + downstream.getLength(), downstream))
    return claimed


def build_exit_lanes(
    net_file: Path,
    traffic_light_id: str,
    range_m: float,
    stop_traffic_light_ids: Iterable[str] = (),
) -> tuple[tuple[str, float | None], ...]:
    """Lanes a light sends traffic into, up to ``range_m`` downstream.

    Returns ``(lane, end position)`` pairs; only vehicles at or before the end
    position are within range (``None``: the whole lane). Like the approaches,
    the walk crosses unsignalized junctions and stops at other agents.
    """
    net = _read_net(str(net_file))
    exits = dict.fromkeys(c[1].getID() for c in net.getTLS(traffic_light_id).getConnections())
    stop_nodes = _stop_nodes(net, stop_traffic_light_ids)
    return tuple(_walk_downstream(net, exits, range_m, stop_nodes).items())


def build_lane_exits(
    net_file: Path,
    traffic_light_id: str,
    range_m: float,
    stop_traffic_light_ids: Iterable[str] = (),
) -> Mapping[str, tuple[tuple[tuple[str, float | None], ...], ...]]:
    """Per controlled incoming lane, one downstream lane group per exit lane.

    Each group is the exit lane followed ``range_m`` downstream, as in
    `build_exit_lanes`; the immediate exit lanes are often only a few metres
    long, so counting them alone would see almost nothing.
    """
    net = _read_net(str(net_file))
    stop_nodes = _stop_nodes(net, stop_traffic_light_ids)
    exits: dict[str, list[str]] = {}
    for incoming, outgoing, _index in net.getTLS(traffic_light_id).getConnections():
        outs = exits.setdefault(incoming.getID(), [])
        if outgoing.getID() not in outs:
            outs.append(outgoing.getID())
    return {
        lane_id: tuple(
            tuple(_walk_downstream(net, (out,), range_m, stop_nodes).items()) for out in outs
        )
        for lane_id, outs in exits.items()
    }


def build_downstream_lanes(
    net_file: Path,
    lane_ids: Iterable[str],
    range_m: float,
    stop_traffic_light_ids: Iterable[str] = (),
) -> dict[str, tuple[tuple[str, float | None], ...]]:
    """Per lane, that lane followed ``range_m`` downstream, as in `build_lane_exits`."""
    net = _read_net(str(net_file))
    stop_nodes = _stop_nodes(net, stop_traffic_light_ids)
    return {
        lane_id: tuple(_walk_downstream(net, (lane_id,), range_m, stop_nodes).items())
        for lane_id in dict.fromkeys(lane_ids)
    }
