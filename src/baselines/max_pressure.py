"""Max-pressure baseline (controller identifier ``max_pressure``).

Varaiya's max-pressure rule (2013), given the same view and actions as the
learned controllers so that only the decision rule differs: every 5 s each
agent light compares the pressure of its current green phase with its other
green phases and requests ``NEXT_GREEN`` when another phase has more pressure.

The pressure of a phase is, summed over the incoming lanes it gives green,
the vehicles on that lane (within 150 m, as the agents observe it) minus the
mean number of vehicles on the lanes its green movements lead into. A long
queue that can drain into an empty road pushes hard; a queue facing a full
road does not. Vehicles are counted whether moving or stopped, as in PressLight
and the CityFlow max-pressure baseline; counting only stopped vehicles was
1.6 s worse on medium (seeds 42-44), and a 7 s minimum green beat 10-25 s.

The safe action wrapper keeps the phase order, the 7 s minimum and the 60 s
maximum green, exactly as for PPO and DQN. Because the order is fixed, the
controller reaches the highest-pressure phase by stepping through the cycle,
as a cyclic max-pressure controller does.

The lanes right after the stop line are 0-20 m stubs at 7 of the 8 lights, so
by default the outgoing term sees almost nothing. With ``downstream_range_m``
each outgoing lane is followed that far downstream (across unsignalized
junctions, stopping at the next agent), matching the 150 m the incoming side
sees; results are then labelled ``max_pressure_downstream``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from src.config import SKOPJE_INITIAL_NETWORK_FILE
from src.environment.actions import (
    ActionPolicyConfig,
    TrafficAction,
    is_green_phase_state,
)
from src.environment.approach_lanes import build_downstream_lanes
from src.environment.multi_agent_environment import (
    MultiAgentEnvironmentConfig,
    MultiAgentTrafficEnvironment,
)
from src.environment.observations import TrafficObservation
from src.environment.selected_corridor import SELECTED_CORRIDOR

CONTROLLER_NAME = "max_pressure"
DOWNSTREAM_CONTROLLER_NAME = "max_pressure_downstream"
DEFAULT_MINIMUM_GREEN_SECONDS = 7.0

PhaseMovements = Mapping[str, tuple[str, ...]]
"""Incoming lane -> the lanes its green movements lead into."""


def phase_movements(
    phase_states: Sequence[str],
    controlled_links: Sequence[Sequence[Sequence[str]]],
) -> dict[int, PhaseMovements]:
    """Map every green phase index to the movements it gives green.

    ``controlled_links`` is TraCI's ``getControlledLinks``: one list of
    ``(incoming, outgoing, via)`` lanes per signal index of the phase state.
    """
    phases: dict[int, PhaseMovements] = {}
    for index, state in enumerate(phase_states):
        if not is_green_phase_state(state):
            continue
        lanes: dict[str, list[str]] = {}
        for signal, colour in enumerate(state):
            if colour in "Gg" and signal < len(controlled_links):
                for incoming, outgoing, _via in controlled_links[signal]:
                    lanes.setdefault(incoming, []).append(outgoing)
        phases[index] = {lane: tuple(dict.fromkeys(outs)) for lane, outs in lanes.items()}
    return phases


def phase_pressure(
    movements: PhaseMovements,
    incoming: Mapping[str, float],
    outgoing: Mapping[str, float],
) -> float:
    """Sum of (incoming vehicles - mean outgoing vehicles) over the phase's lanes."""
    return sum(
        incoming.get(lane, 0.0)
        - sum(outgoing.get(out, 0.0) for out in outs) / len(outs)
        for lane, outs in movements.items()
    )


def choose_action(current_phase: int, pressures: Mapping[int, float]) -> TrafficAction:
    """Move on when another green phase has more pressure than the current one."""
    if current_phase not in pressures:
        return TrafficAction.KEEP
    others = [pressure for index, pressure in pressures.items() if index != current_phase]
    if others and max(others) > pressures[current_phase]:
        return TrafficAction.NEXT_GREEN
    return TrafficAction.KEEP


def build_environment_config(
    scenario: str,
    seed: int,
    demand_seconds: float = 3600.0,
    cooldown_seconds: float = 600.0,
    minimum_green_seconds: float = DEFAULT_MINIMUM_GREEN_SECONDS,
) -> MultiAgentEnvironmentConfig:
    """The learned controllers' evaluation settings: 5 s decisions, 150 m view, 60 s max green."""
    return MultiAgentEnvironmentConfig(
        scenario=scenario,
        seed=seed,
        agent_ids=SELECTED_CORRIDOR.agent_ids,
        demand_seconds=demand_seconds,
        cooldown_seconds=cooldown_seconds,
        decision_interval_seconds=5.0,
        approach_range_m=150.0,
        action_policy=ActionPolicyConfig(minimum_green_seconds=minimum_green_seconds),
    )


class MaxPressureController:
    """Choose KEEP or NEXT_GREEN for every agent from phase pressures."""

    controller_name: str = CONTROLLER_NAME

    def __init__(
        self, environment: MultiAgentTrafficEnvironment, downstream_range_m: float = 0.0
    ) -> None:
        self.environment = environment
        self.downstream_range_m = downstream_range_m
        if downstream_range_m > 0:
            self.controller_name = DOWNSTREAM_CONTROLLER_NAME
        self._phases: dict[str, dict[int, PhaseMovements]] = {}
        self._downstream: dict[str, dict[str, tuple[tuple[str, float | None], ...]]] = {}

    def reset(self) -> Mapping[str, TrafficObservation]:
        """Restart the episode and read each light's movements per phase."""
        observations = self.environment.reset()
        traci = self.environment._traci
        self._phases = {
            agent_id: phase_movements(
                signal.phase_states,
                traci.trafficlight.getControlledLinks(signal.traffic_light_id),
            )
            for agent_id, signal in self.environment.traffic_signals.items()
        }
        if self.downstream_range_m > 0:
            lights = {
                agent_id: signal.traffic_light_id
                for agent_id, signal in self.environment.traffic_signals.items()
            }
            self._downstream = {
                agent_id: build_downstream_lanes(
                    SKOPJE_INITIAL_NETWORK_FILE,
                    [out for moves in phases.values() for outs in moves.values() for out in outs],
                    self.downstream_range_m,
                    stop_traffic_light_ids=[t for a, t in lights.items() if a != agent_id],
                )
                for agent_id, phases in self._phases.items()
            }
        return observations

    def pressures(self, observation: TrafficObservation) -> dict[int, float]:
        """Pressure of every green phase of one agent."""
        phases = self._phases[observation.agent_id]
        incoming = dict(zip(observation.incoming_lane_ids, observation.vehicle_counts))
        outs = {out for movements in phases.values() for lanes in movements.values() for out in lanes}
        if self._downstream:
            signal = self.environment.traffic_signals[observation.agent_id]
            groups = self._downstream[observation.agent_id]
            outgoing = {out: signal._count_within(groups[out]) for out in outs}
        else:
            lane = self.environment._traci.lane
            outgoing = {out: lane.getLastStepVehicleNumber(out) for out in outs}
        return {
            index: phase_pressure(movements, incoming, outgoing)
            for index, movements in phases.items()
        }

    def actions(
        self, observations: Mapping[str, TrafficObservation]
    ) -> dict[str, TrafficAction]:
        """One action per agent for the next decision interval."""
        return {
            agent_id: choose_action(observation.current_phase_index, self.pressures(observation))
            for agent_id, observation in observations.items()
        }


__all__ = [
    "CONTROLLER_NAME",
    "DOWNSTREAM_CONTROLLER_NAME",
    "MaxPressureController",
    "build_environment_config",
    "choose_action",
    "phase_movements",
    "phase_pressure",
]
