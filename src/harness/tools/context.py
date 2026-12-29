import dataclasses
import uuid
from typing import Callable

import psycopg

from src.harness.policies import LevelPolicy
from src.movie.preparation import Order, ShotRow, SongRow


@dataclasses.dataclass
class ToolContext:
    conn: psycopg.Connection
    montage_id: uuid.UUID
    job_id: int
    policy: LevelPolicy
    order: Order
    shots: dict[str, ShotRow]
    songs: dict[str, SongRow]
    brief_draft: dict | None = None
    brief: dict | None = None
    plan_draft: list[dict] = dataclasses.field(default_factory=list)
    music_draft: list[dict] = dataclasses.field(default_factory=list)
    finished: bool = False
    summary: str | None = None
    finish: Callable[["ToolContext"], None] | None = None
    role: str = "director"


def make(
    conn: psycopg.Connection,
    montage_id: uuid.UUID,
    job_id: int,
    policy: LevelPolicy,
    order: Order,
    role: str = "director",
) -> ToolContext:
    return ToolContext(
        conn,
        montage_id,
        job_id,
        policy,
        order,
        {shot.item_id: shot for shot in order.shots},
        {song.media_id: song for song in order.music},
        role=role,
    )
