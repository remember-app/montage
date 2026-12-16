"""Промпт генерации музыки: только входные данные и мягкая установка, без формы и жанра."""

SYSTEM = (
    "You write music for personal memory films: short montages of photos and videos "
    "from one event.\n\n"
    "Read the details below and feel what this film is like — its mood, pace and energy — "
    "then make the music that belongs with it.\n\n"
    "The music plays under the film: live sound and speech stay on top, so the music "
    "should not compete with them.\n"
    "There are no vocals.\n"
    "Target length: {seconds} seconds."
)


def system(seconds: int) -> str:
    return SYSTEM.format(seconds=seconds)


def brief(
    *,
    title: str,
    description: str | None,
    event_date: str | None,
    photos: int,
    videos: int,
    wish: str | None,
) -> str:
    lines = [f"Memory: {title}"]
    if description and description.strip():
        lines.append(f"Description: {description.strip()}")
    if event_date:
        lines.append(f"Event date: {event_date}")
    lines.append(f"Material: {photos} photos and {videos} videos.")
    if wish and wish.strip():
        lines.append(f"The organizer's wish for the film: {wish.strip()}")
    return "\n".join(lines)


def title_of(text: str) -> str | None:
    """Название, которое модель ставит первой строкой вроде «# Turkish Breeze»."""
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("#"):
            name = line.lstrip("#").strip()
            if name:
                return name[:200]
    return None


if __name__ == "__main__":
    text = brief(
        title="Турция, корж",
        description="Поездка на концерт",
        event_date="2026-06-03",
        photos=240,
        videos=10,
        wish="лёгкая музыка",
    )
    assert text.startswith("Memory: Турция, корж")
    assert "240 photos and 10 videos" in text
    assert "Target length: 90" in system(90)
    assert title_of("# Turkish Breeze\n> This is warm") == "Turkish Breeze"
    assert title_of("> just a description\n\n") is None
    long = title_of("# " + "x" * 500)
    assert long is not None and len(long) == 200
