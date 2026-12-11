"""Бюджеты и наборы инструментов по уровням монтажа."""

import dataclasses


@dataclasses.dataclass(frozen=True)
class LevelPolicy:
    name: str
    max_turns: int
    max_tool_calls: int
    max_distinct_tracks: int
    max_shots: int
    max_get_shots_batch: int
    max_plan_versions: int
    contact_sheet_shots: int
    inspect_shots: bool
    tools: tuple[str, ...]


LOW = LevelPolicy(
    name="low",
    max_turns=10,
    max_tool_calls=12,
    max_distinct_tracks=3,
    max_shots=60,
    max_get_shots_batch=8,
    max_plan_versions=4,
    contact_sheet_shots=20,
    inspect_shots=False,
    tools=("get_shots", "inspect", "plan_update"),
)

MEDIUM = LevelPolicy(
    name="medium",
    max_turns=20,
    max_tool_calls=32,
    max_distinct_tracks=6,
    max_shots=150,
    max_get_shots_batch=12,
    max_plan_versions=6,
    contact_sheet_shots=40,
    inspect_shots=True,
    tools=("get_shots", "inspect", "plan_update"),
)

HIGH = LevelPolicy(
    name="high",
    max_turns=40,
    max_tool_calls=80,
    max_distinct_tracks=12,
    max_shots=400,
    max_get_shots_batch=24,
    max_plan_versions=10,
    contact_sheet_shots=60,
    inspect_shots=True,
    tools=("get_shots", "inspect", "plan_update"),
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
        assert level.tools == ("get_shots", "inspect", "plan_update")
        assert level.max_turns > 0 and level.max_tool_calls >= level.max_turns
    assert not LOW.inspect_shots and MEDIUM.inspect_shots and HIGH.inspect_shots
    for lower, higher in zip(levels, levels[1:]):
        for field in (
            "max_turns",
            "max_tool_calls",
            "max_distinct_tracks",
            "max_shots",
            "max_get_shots_batch",
            "max_plan_versions",
            "contact_sheet_shots",
        ):
            assert getattr(higher, field) > getattr(lower, field), field
    try:
        get("ultra")
    except RuntimeError:
        pass
    else:
        raise AssertionError("an unknown level must be refused")
    print("ok")
