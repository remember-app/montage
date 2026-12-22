"""Бюджеты уровней монтажа."""

import dataclasses


@dataclasses.dataclass(frozen=True)
class LevelPolicy:
    name: str
    max_turns: int
    max_tool_calls: int
    max_shots: int
    max_plan_versions: int


# max_shots must match LEVEL_MAX_SHOTS in projects/api/src/services/montage/limits.ts.
LOW = LevelPolicy(
    name="low",
    max_turns=10,
    max_tool_calls=12,
    max_shots=60,
    max_plan_versions=4,
)

MEDIUM = LevelPolicy(
    name="medium",
    max_turns=20,
    max_tool_calls=32,
    max_shots=150,
    max_plan_versions=6,
)

HIGH = LevelPolicy(
    name="high",
    max_turns=40,
    max_tool_calls=80,
    max_shots=400,
    max_plan_versions=10,
)

POLICIES: dict[str, LevelPolicy] = {"low": LOW, "medium": MEDIUM, "high": HIGH}


def get(level: str) -> LevelPolicy:
    policy = POLICIES.get(level)
    if policy is None:
        raise RuntimeError(f"montage level {level!r} is unknown")
    return policy


if __name__ == "__main__":
    levels = [get("low"), get("medium"), get("high")]
    for level in levels:
        assert level.max_turns > 0 and level.max_tool_calls >= level.max_turns
    for lower, higher in zip(levels, levels[1:]):
        for field in (
            "max_turns",
            "max_tool_calls",
            "max_shots",
            "max_plan_versions",
        ):
            assert getattr(higher, field) > getattr(lower, field), field
    try:
        get("ultra")
    except RuntimeError:
        pass
    else:
        raise AssertionError("an unknown level must be refused")
    print("ok")
