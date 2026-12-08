import datetime
import pathlib

# dHash: восемь строк по восемь сравнений соседних пикселей серой сетки 9×8.
SIDE = 8

DUPLICATE_BITS = 10
DUPLICATE_SECONDS = 30.0


def hash_of(path: pathlib.Path) -> str:
    """64-битный отпечаток картинки в 16 hex-знаках: у похожих кадров отличаются немногие биты."""
    from PIL import Image

    with Image.open(path) as image:
        small = image.convert("L").resize((SIDE + 1, SIDE), Image.Resampling.LANCZOS)
    pixels = small.tobytes()
    bits = 0
    for row in range(SIDE):
        start = row * (SIDE + 1)
        for col in range(SIDE):
            bits = (bits << 1) | int(pixels[start + col] > pixels[start + col + 1])
    return f"{bits:016x}"


def distance(first: str, second: str) -> int:
    return (int(first, 16) ^ int(second, 16)).bit_count()


def groups(items: list[tuple[str, str, str | None]]) -> dict[str, str]:
    """itemId → group label for items that show the same moment."""
    parent = list(range(len(items)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(first: int, second: int) -> None:
        left, right = find(first), find(second)
        if left != right:
            parent[right] = left

    for first in range(len(items)):
        for second in range(first + 1, len(items)):
            if _similar(items[first], items[second]):
                union(first, second)

    grouped: dict[int, list[int]] = {}
    for index in range(len(items)):
        grouped.setdefault(find(index), []).append(index)

    result: dict[str, str] = {}
    number = 0
    for members in grouped.values():
        if len(members) < 2:
            continue
        number += 1
        label = f"g{number}"
        for index in members:
            result[items[index][0]] = label
    return result


def _similar(
    first: tuple[str, str, str | None], second: tuple[str, str, str | None]
) -> bool:
    _, first_hash, first_at = first
    _, second_hash, second_at = second
    if not first_hash or not second_hash:
        return False
    if distance(first_hash, second_hash) > DUPLICATE_BITS:
        return False
    if first_at and second_at:
        left, right = _time(first_at), _time(second_at)
        if left and right:
            try:
                return abs((left - right).total_seconds()) <= DUPLICATE_SECONDS
            except TypeError:
                return True
    return True


def _time(value: str) -> datetime.datetime | None:
    try:
        return datetime.datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


if __name__ == "__main__":
    import tempfile

    from PIL import Image, ImageDraw

    def sample(shift: int) -> pathlib.Path:
        image = Image.new("L", (64, 64))
        ImageDraw.Draw(image).ellipse((10 + shift, 10, 50 + shift, 50), fill=255)
        file = pathlib.Path(tempfile.mkdtemp()) / f"{shift}.png"
        image.save(file)
        return file

    near, far = sample(2), sample(40)
    assert distance(hash_of(sample(0)), hash_of(near)) <= 12, "small shift stays close"
    assert distance(hash_of(sample(0)), hash_of(far)) > 12, "different picture does not"
    print("ok")
