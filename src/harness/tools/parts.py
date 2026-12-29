"""Сборка списка по частям: дозапись в конец или замена хвоста с позиции."""

FROM = {"type": "integer", "minimum": 0}


def splice(current: list, start, items: list) -> list:
    if start is None:
        return [*current, *items]
    if not isinstance(start, int) or isinstance(start, bool) or start < 0:
        raise ValueError("from must be a non-negative integer")
    if start > len(current):
        raise ValueError(f"from {start} is past the current end {len(current)}")
    return [*current[:start], *items]


if __name__ == "__main__":
    assert splice([1, 2], None, [3]) == [1, 2, 3]
    assert splice([1, 2, 3], 1, [9]) == [1, 9]
    assert splice([1, 2], 2, []) == [1, 2]
    assert splice([1, 2], 0, []) == []
    try:
        splice([1], 2, [3])
    except ValueError as exc:
        assert "past the current end" in str(exc)
    else:
        raise AssertionError("from past the end must be refused")
    print("ok")
