from typing import Callable

from src.harness.tools import (
    brief_update,
    done,
    get_analysis,
    get_shots,
    get_song_analysis,
    music_update,
    plan_update,
    previous_montages,
    similar_items,
)
from src.harness.tools.context import ToolContext
from src.harness.tools.parts import FROM
from src.integrations.ai import Tool, ToolCall, ToolResult

SHOT_COMMAND = {
    "type": "object",
    "properties": {
        "type": {"type": "string", "enum": ["shot"]},
        "itemId": {"type": "string"},
        "mediaId": {"type": "string"},
        "kind": {"type": "string", "enum": ["photo", "video", "audio"]},
        "sourceStartSeconds": {"type": "number"},
        "seconds": {"type": "number"},
        "liveLevel": {"type": "number"},
        "framing": {
            "type": "object",
            "nullable": True,
            "properties": {
                "x": {"type": "number"},
                "y": {"type": "number"},
                "w": {"type": "number"},
                "h": {"type": "number"},
            },
            "required": ["x", "y", "w", "h"],
        },
        "motion": {"type": "string", "enum": ["none", "zoom_in", "zoom_out"]},
        "transition": {"type": "string", "enum": ["cut", "dissolve", "dip_black", "flash"]},
        "transitionSeconds": {"type": "number"},
        "role": {"type": "string"},
    },
    "required": [
        "type",
        "itemId",
        "mediaId",
        "kind",
        "sourceStartSeconds",
        "seconds",
        "liveLevel",
        "motion",
        "transition",
        "transitionSeconds",
        "role",
    ],
}

MUSIC_COMMAND = {
    "type": "object",
    "properties": {
        "type": {"type": "string", "enum": ["music"]},
        "songId": {"type": "string"},
        "mediaId": {"type": "string"},
        "sourceStartSeconds": {"type": "number"},
        "seconds": {"type": "number"},
        "atSeconds": {"type": "number"},
        "gain": {"type": "number"},
        "fadeInSeconds": {"type": "number"},
        "fadeOutSeconds": {"type": "number"},
    },
    "required": [
        "type",
        "songId",
        "mediaId",
        "sourceStartSeconds",
        "seconds",
        "atSeconds",
        "gain",
        "fadeInSeconds",
        "fadeOutSeconds",
    ],
}


MOMENT = {
    "type": "object",
    "properties": {
        "itemId": {"type": "string"},
        "note": {"type": "string"},
        "sourceStartSeconds": {"type": "number"},
        "seconds": {"type": "number"},
    },
    "required": ["itemId"],
    "additionalProperties": False,
}


def specs(
    context: ToolContext, names: tuple[str, ...]
) -> dict[str, tuple[Tool, Callable[[ToolContext, ToolCall], ToolResult]]]:
    all_specs = {
        "get_shots": (
            Tool(
                "get_shots",
                f"Descriptions for a batch of shots, at most {get_shots.BATCH_LIMIT} per call.",
                {
                    "type": "object",
                    "properties": {
                        "itemIds": {
                            "type": "array",
                            "items": {"type": "string"},
                            "minItems": 1,
                            "maxItems": get_shots.BATCH_LIMIT,
                        }
                    },
                    "required": ["itemIds"],
                    "additionalProperties": False,
                },
            ),
            get_shots.run,
        ),
        "get_analysis": (
            Tool(
                "get_analysis",
                "The complete analysis of one shot: description, tags, frames, sounds, words, "
                "uploader comment and labels, without truncation.",
                {
                    "type": "object",
                    "properties": {"itemId": {"type": "string"}},
                    "required": ["itemId"],
                    "additionalProperties": False,
                },
            ),
            get_analysis.run,
        ),
        "similar_items": (
            Tool(
                "similar_items",
                "Groups the shots of the order that look nearly the same by perceptual hash, "
                "so near-identical photos and videos can be told apart.",
                {"type": "object", "properties": {}, "additionalProperties": False},
            ),
            similar_items.run,
        ),
        "previous_montages": (
            Tool(
                "previous_montages",
                "Earlier montages of this memory. Without montageId, lists them with their "
                "story, used item ids, chosen songs and length. With montageId, returns that "
                "montage's manifest: config, brief, shot plan, music cues and journal.",
                {
                    "type": "object",
                    "properties": {"montageId": {"type": "string"}},
                    "additionalProperties": False,
                },
            ),
            previous_montages.run,
        ),
        "get_song_analysis": (
            Tool(
                "get_song_analysis",
                "The complete analysis of one song from the music block: description, score, "
                "tags, musical sections and transcribed words, without truncation.",
                {
                    "type": "object",
                    "properties": {"mediaId": {"type": "string"}},
                    "required": ["mediaId"],
                    "additionalProperties": False,
                },
            ),
            get_song_analysis.run,
        ),
        "plan_update": (
            Tool(
                "plan_update",
                "Add the next shots to the edit plan, or replace the plan from index from onward "
                "(omit from to append). Validates the chunk where it can and returns progress; "
                "done validates the whole plan. An empty commands with from shortens the plan.",
                {
                    "type": "object",
                    "properties": {
                        "commands": {"type": "array", "items": SHOT_COMMAND},
                        "from": FROM,
                    },
                    "required": ["commands"],
                    "additionalProperties": False,
                },
            ),
            plan_update.run,
        ),
        "music_update": (
            Tool(
                "music_update",
                "Add the next cues to the music plan, or replace the plan from index from onward "
                "(omit from to append). Validates the cues against the picture and returns "
                "progress; done validates the whole plan.",
                {
                    "type": "object",
                    "properties": {"cues": {"type": "array", "items": MUSIC_COMMAND}, "from": FROM},
                    "required": ["cues"],
                    "additionalProperties": False,
                },
            ),
            music_update.run,
        ),
        "brief_update": (
            Tool(
                "brief_update",
                "Add moments to the director's brief and/or set its story. Omit from to append "
                "moments; pass from to replace from that moment onward. Returns progress; done "
                "validates the whole brief.",
                {
                    "type": "object",
                    "properties": {
                        "story": {"type": "string"},
                        "moments": {"type": "array", "items": MOMENT},
                        "from": FROM,
                    },
                    "additionalProperties": False,
                },
            ),
            brief_update.run,
        ),
        "done": (
            Tool(
                "done",
                "Finish the work: validates and stores the complete result. On errors, fix them "
                "and call done again. Pass a short summary of the result.",
                {
                    "type": "object",
                    "properties": {"summary": {"type": "string"}},
                    "additionalProperties": False,
                },
            ),
            done.run,
        ),
    }
    return {name: all_specs[name] for name in names if name in all_specs}
