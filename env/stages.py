from __future__ import annotations

from typing import Final, Literal

from config import CONFIG
from env.kinematics import distance
from env.memory import EntityEstimate, EpisodeMemory
from env.world import World

StageName = Literal[
    "search",
    "approach_object",
    "grasp",
    "transport",
    "release",
    "success",
    "failure",
]

TERMINAL_STAGES: Final[frozenset[str]] = frozenset({"success", "failure"})


def determine_next_stage(world: World, memory: EpisodeMemory) -> StageName:
    """Return the next stage"""
    current_stage = world.state.stage

    if is_terminal_stage(current_stage):
        return current_stage
    elif _is_failure(world):
        return "failure"
    elif _is_success(world):
        return "success"
    elif current_stage == "search":
        return "approach_object" if _is_search_complete(memory) else "search"
    elif current_stage == "approach_object":
        if not _is_search_complete(memory):
            return "search"
        if world.robot.holding_object:
            return "transport"
        return "grasp" if _is_ready_to_grasp(world) else "approach_object"
    elif current_stage == "grasp":
        if world.robot.holding_object:
            return "transport"
        if not _is_object_confident(memory):
            return "search"
        return "grasp" if _is_ready_to_grasp(world) else "approach_object"
    elif current_stage == "transport":
        if not world.robot.holding_object:
            return _fallback_after_drop(memory)
        if not _is_green_zone_confident(memory):
            return "search"
        return "release" if _is_ready_to_release(world) else "transport"
    elif current_stage == "release":
        if world.robot.holding_object:
            return "release" if _is_ready_to_release(world) else "transport"
        return "success" if _is_success(world) else _fallback_after_drop(memory)
    else:
        raise ValueError(f"Unsupported stage: {current_stage!r}")


def update_stage(world: World, memory: EpisodeMemory) -> StageName:
    """Update and return the world stage"""
    next_stage = determine_next_stage(world, memory)
    world.state.stage = next_stage
    return next_stage


def is_terminal_stage(stage: str) -> bool:
    """Return whether the stage is terminal."""
    return stage in TERMINAL_STAGES


def _is_search_complete(memory: EpisodeMemory) -> bool:
    """Return whether all required entities are confidently known."""
    return (
        _is_blue_zone_confident(memory)
        and _is_green_zone_confident(memory)
        and _is_object_confident(memory)
    )


def _is_blue_zone_confident(memory: EpisodeMemory) -> bool:
    """Return whether the blue zone estimate is confident."""
    return _is_confident_estimate(memory.state.known_blue_zone)


def _is_green_zone_confident(memory: EpisodeMemory) -> bool:
    """Return whether the green zone estimate is confident."""
    return _is_confident_estimate(memory.state.known_green_zone)


def _is_object_confident(memory: EpisodeMemory) -> bool:
    """Return whether the object estimate is confident."""
    return _is_confident_estimate(memory.state.known_object)


def _is_confident_estimate(estimate: EntityEstimate | None) -> bool:
    """Return whether an estimate clears the memory threshold."""
    if estimate is None:
        return False
    return estimate.confidence >= CONFIG.memory_confidence_threshold


def _is_ready_to_grasp(world: World) -> bool:
    """Return whether the end effector is within grasp range."""
    end_effector_position = world.get_end_effector_position()
    return distance(end_effector_position, world.state.object_position) <= CONFIG.grasp_radius


def _is_ready_to_release(world: World) -> bool:
    """Return whether the end effector is within release range."""
    end_effector_position = world.get_end_effector_position()
    return distance(end_effector_position, world.state.green_zone.center) <= CONFIG.drop_radius


def _is_success(world: World) -> bool:
    """Return whether the object has been placed in the green zone."""
    if world.robot.state.holding_object:
        return False

    return (
        distance(world.state.object_position, world.state.green_zone.center)
        <= world.state.green_zone.radius
    )


def _is_failure(world: World) -> bool:
    """Return whether the episode has exhausted its step budget."""
    return world.state.step_count >= CONFIG.step_budget


def _fallback_after_drop(memory: EpisodeMemory) -> StageName:
    """Choose the next stage after a failed or partial release."""
    return "approach_object" if _is_object_confident(memory) else "search"