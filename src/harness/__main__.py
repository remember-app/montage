"""Сквозная проверка harness без реального ИИ: замысел → монтажный лист."""

from src.harness import policies
from src.harness.tools import registry
from src.harness.tools.brief_update import finish as finish_brief
from src.harness.tools.brief_update import run as brief_update
from src.harness.tools.context import make
from src.harness.tools.plan_update import finish as finish_plan
from src.harness.tools.plan_update import run as plan_update
from src.integrations import ai
from src.movie import editor
from src.movie.preparation import Order, ShotRow
from src.prompts.harness import directing, editing, music


class Result:
    rowcount = 1


class Conn:
    def __init__(self):
        self.rows = []

    def execute(self, sql, args):
        self.rows.append((sql, args))
        return Result()


def shot(item: str) -> ShotRow:
    return ShotRow(
        item,
        f"media-{item}",
        "photo",
        None,
        {"summary": "a moment", "scoreImportance": 7, "scoreQuality": 6},
        2.0,
        1080,
        1920,
        "2026-11-16T12:00:00+00:00",
        "thumb",
        "0000000000000000",
        "original",
        [],
    )


order = Order(
    {
        "targetSeconds": 2,
        "dimensions": {"width": 1080, "height": 1920},
        "includeItemIds": ["a"],
        "requiredItemIds": [],
        "musicIds": [],
    },
    {"title": "Evening", "description": ""},
    [shot("a")],
    [],
)
commands = [
    {
        "type": "shot",
        "itemId": "a",
        "mediaId": "media-a",
        "kind": "photo",
        "sourceStartSeconds": 0.0,
        "seconds": 2.0,
        "liveLevel": 0.0,
        "framing": None,
        "motion": "none",
        "transition": "cut",
        "transitionSeconds": 0.0,
        "role": "action",
    }
]
brief = {"story": "arc", "moments": [{"itemId": "a", "note": "opening"}]}

conn = Conn()
director = make(conn, "montage", 0, policies.LOW, order)
assert tuple(registry.specs(director, directing.TOOLS)) == directing.TOOLS
stored = brief_update(
    director,
    ai.ToolCall("c1", "brief_update", {"story": brief["story"], "moments": brief["moments"]}),
)
assert not stored.is_error and director.brief_draft == brief
finish_brief(director)
assert director.brief == brief

editor_context = make(conn, "montage", 0, policies.LOW, order, role="editor")
editor_context.brief = brief
assert tuple(registry.specs(editor_context, editing.TOOLS)) == editing.TOOLS
original = editor.validate
editor.validate = lambda *_args, **_kwargs: None
try:
    planned = plan_update(editor_context, ai.ToolCall("c2", "plan_update", {"commands": commands}))
    assert not planned.is_error and editor_context.plan_draft == commands
    finish_plan(editor_context)
finally:
    editor.validate = original
music_context = make(conn, "montage", 0, policies.LOW, order, role="music")
assert tuple(registry.specs(music_context, music.TOOLS)) == music.TOOLS
assert len(conn.rows) == 2, "one brief write and one plan write"
print("ok")
