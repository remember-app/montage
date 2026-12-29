"""Замысел режиссёра: что показать, в каком порядке и зачем, без деталей монтажа."""

MAX_NOTE = 500
FIELDS = {"story", "moments"}
MOMENT_FIELDS = {"itemId", "note", "sourceStartSeconds", "seconds"}


def validate(brief, order, final: bool = True) -> None:
    if not isinstance(brief, dict):
        raise RuntimeError("the brief must be an object")
    issues: list[str] = []
    unknown = sorted(set(brief) - FIELDS)
    if unknown:
        issues.append(f"unknown brief fields: {', '.join(unknown)}")
    story = brief.get("story")
    if story is None:
        if final:
            issues.append("story must be a non-empty string")
    elif not isinstance(story, str) or not story.strip():
        issues.append("story must be a non-empty string")
    moments = brief.get("moments")
    if moments is None:
        if final:
            issues.append("moments must be a non-empty array")
    elif not isinstance(moments, list) or (final and not moments):
        issues.append("moments must be a non-empty array")
    else:
        shots = {shot.item_id: shot for shot in order.shots}
        required = {str(one) for one in order.settings.get("requiredItemIds") or []}
        used: set[str] = set()
        photos: set[str] = set()
        for index, moment in enumerate(moments):
            if not isinstance(moment, dict):
                issues.append(f"moment {index} is not an object")
                continue
            extra = sorted(set(moment) - MOMENT_FIELDS)
            if extra:
                issues.append(f"moment {index} has unknown fields: {', '.join(extra)}")
            item_id = str(moment.get("itemId"))
            shot = shots.get(item_id)
            if shot is None:
                issues.append(f"moment {index}: item {item_id} is not in this project")
                continue
            note = moment.get("note")
            if note is not None and (not isinstance(note, str) or len(note) > MAX_NOTE):
                issues.append(f"moment {index}: item {item_id} has a bad note")
            start = moment.get("sourceStartSeconds")
            seconds = moment.get("seconds")
            if start is not None and not _number(start, 0):
                issues.append(f"moment {index}: item {item_id} has a bad sourceStartSeconds")
            if seconds is not None and not _number(seconds, 1e-6):
                issues.append(f"moment {index}: item {item_id} has a bad seconds")
            if shot.kind == "photo":
                if item_id in photos:
                    issues.append(f"photo {item_id} is chosen more than once")
                photos.add(item_id)
                if start is not None or seconds is not None:
                    issues.append(f"photo {item_id} carries no timing hints")
            else:
                if shot.duration and start is not None and start >= shot.duration:
                    issues.append(f"moment {index}: item {item_id} starts past the file")
                if shot.duration and seconds is not None:
                    offset = float(start or 0)
                    if offset + float(seconds) > shot.duration + 0.05:
                        issues.append(f"moment {index}: item {item_id} runs past the file")
            used.add(item_id)
        if final:
            for item_id in sorted(required - used):
                issues.append(f"required item {item_id} is missing from the moments")
    if issues:
        raise RuntimeError("; ".join(issues))


def _number(value, minimum: float) -> bool:
    return (
        isinstance(value, (int, float)) and not isinstance(value, bool) and float(value) >= minimum
    )


if __name__ == "__main__":
    from src.movie.preparation import Order, ShotRow

    def shot(item: str, kind: str = "video", duration: float | None = 10.0) -> ShotRow:
        return ShotRow(
            item,
            f"media-{item}",
            kind,
            None,
            None,
            duration,
            1080,
            1920,
            None,
            None,
            "0000000000000000",
            "original",
            [],
        )

    order = Order(
        {"requiredItemIds": ["a"]}, {}, [shot("a"), shot("p", "photo", None), shot("v")], []
    )
    good = {
        "story": "An evening in one arc.",
        "moments": [
            {"itemId": "a", "note": "the opening", "sourceStartSeconds": 1, "seconds": 3},
            {"itemId": "p", "note": "the faces"},
            {"itemId": "v"},
        ],
    }
    validate(good, order)
    try:
        validate({**good, "moments": good["moments"][1:]}, order)
    except RuntimeError as exc:
        assert "required item a" in str(exc)
    else:
        raise AssertionError("a missing required item must be refused")
    try:
        validate(
            {**good, "moments": [good["moments"][1], good["moments"][1], good["moments"][2]]}, order
        )
    except RuntimeError as exc:
        assert "chosen more than once" in str(exc)
    else:
        raise AssertionError("a repeated photo must be refused")
    try:
        validate(
            {
                **good,
                "moments": [
                    {**good["moments"][1], "seconds": 2},
                    good["moments"][0],
                    good["moments"][2],
                ],
            },
            order,
        )
    except RuntimeError as exc:
        assert "no timing hints" in str(exc)
    else:
        raise AssertionError("a photo with timing hints must be refused")
    try:
        validate({**good, "music": [{"mediaId": "nope"}]}, order)
    except RuntimeError as exc:
        assert "unknown brief fields: music" in str(exc)
    else:
        raise AssertionError("music belongs to the music supervisor, not the brief")
    print("ok")
