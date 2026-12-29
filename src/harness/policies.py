"""Бюджеты уровней монтажа: число ходов растёт вместе с объёмом заказа."""

import dataclasses
import math


@dataclasses.dataclass(frozen=True)
class LevelPolicy:
    name: str
    max_turns: int


LOW = LevelPolicy(name="low", max_turns=10)
MEDIUM = LevelPolicy(name="medium", max_turns=20)
HIGH = LevelPolicy(name="high", max_turns=40)

POLICIES: dict[str, LevelPolicy] = {"low": LOW, "medium": MEDIUM, "high": HIGH}

# На каждые столько файлов заказа добавляется один ход сверх базы уровня.
FILES_PER_EXTRA_TURN: dict[str, int] = {"low": 20, "medium": 15, "high": 10}


def get(level: str, files: int = 0) -> LevelPolicy:
    base = POLICIES.get(level)
    if base is None:
        raise RuntimeError(f"montage level {level!r} is unknown")
    extra = math.ceil(max(0, files) / FILES_PER_EXTRA_TURN[level]) if files > 0 else 0
    return dataclasses.replace(base, max_turns=base.max_turns + extra)


if __name__ == "__main__":
    levels = [get(level) for level in ("low", "medium", "high")]
    for level in levels:
        assert level.max_turns > 0
    for lower, higher in zip(levels, levels[1:]):
        assert higher.max_turns > lower.max_turns

    assert get("low", 0).max_turns == 10
    assert get("low", 1).max_turns == 11
    assert get("low", 20).max_turns == 11
    assert get("medium", 500).max_turns == 54
    assert get("high", 180).max_turns == 58
    assert get("high", 500).max_turns == 90
    try:
        get("ultra")
    except RuntimeError:
        pass
    else:
        raise AssertionError("an unknown level must be refused")
    print("ok")
