"""Расширенный конфиг монтажа: null означает поведение по умолчанию.

Add a field: API type, API shape (advance.ts), defaults here, consumer, self-check,
template seed. Remove it in reverse; old JSON keys are ignored.
"""

import copy
import logging
import uuid
from typing import Any

import psycopg

log = logging.getLogger("movie.advance")

DEFAULTS: dict[str, Any] = {
    "frame": {
        "background": "black",
        "color": "#000000",
        "blurPx": 24.0,
        "fit": "contain",
    },
    "photos": {
        "motion": "none",
        "zoomPct": 15.0,
        "panPct": 0.0,
    },
    "cuts": {
        "transitions": ["cut", "dissolve"],
        "dissolveMs": 500.0,
        "maxTransitionMs": 1000.0,
        "photos": {
            "minDurationMs": 1500.0,
            "maxDurationMs": 6000.0,
        },
        "videos": {
            "minDurationMs": 1000.0,
            "maxDurationMs": 10000.0,
        },
        "onePerDuplicateGroup": False,
    },
    "speech": {
        "protectPhrases": False,
        "paddingMs": 150.0,
        "maxStretchMs": 1000.0,
        "avoidOverlap": False,
        "minPhraseMs": 0.0,
    },
    "music": {
        "useSections": False,
        "fadeInMs": 50.0,
        "fadeOutMs": 50.0,
        "tailMs": 1500.0,
        "masterGain": 1.0,
        "crossfadeMs": 0.0,
        "trimSilence": False,
    },
    "rhythm": {
        "beatSync": True,
        "toleranceMs": 500.0,
    },
    "audio": {
        "ducking": {
            "threshold": 0.05,
            "ratio": 8.0,
            "attackMs": 20.0,
            "releaseMs": 400.0,
        },
        "loudness": {
            "targetLufs": -14.0,
            "truePeakDb": -1.5,
            "rangeLu": 11.0,
        },
        "liveGain": 1.0,
        "declickMs": 50.0,
        "normalizeClips": False,
        "musicToLiveMaxRatio": None,
    },
    "output": {
        "fps": 30,
        "crf": 20,
        "preset": "veryfast",
        "audioBitrateKbps": 192,
    },
}


def resolve(raw: Any) -> dict[str, Any]:
    """Значения из шаблона поверх внутренних; null и мусор оставляют внутреннее."""
    return _merge(copy.deepcopy(DEFAULTS), raw, "advanceSettings")


def _merge(defaults: dict[str, Any], raw: Any, path: str) -> dict[str, Any]:
    if not isinstance(raw, dict):
        return defaults
    for key, default in defaults.items():
        if key not in raw:
            continue
        value = raw[key]
        if value is None:
            continue
        if isinstance(default, dict):
            if isinstance(value, dict):
                defaults[key] = _merge(default, value, f"{path}.{key}")
            else:
                log.debug("%s.%s is not an object, keeping the default", path, key)
        elif isinstance(default, bool):
            if isinstance(value, bool):
                defaults[key] = value
            else:
                log.debug("%s.%s is not a boolean, keeping the default", path, key)
        elif isinstance(default, (int, float)):
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                defaults[key] = value
            else:
                log.debug("%s.%s is not a number, keeping the default", path, key)
        elif isinstance(default, str):
            if isinstance(value, str):
                defaults[key] = value
            else:
                log.debug("%s.%s is not a string, keeping the default", path, key)
        elif isinstance(default, list):
            if isinstance(value, list):
                defaults[key] = value
            else:
                log.debug("%s.%s is not an array, keeping the default", path, key)
        elif default is None:
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                defaults[key] = value
            else:
                log.debug("%s.%s is not a number, keeping the default", path, key)
    for key in raw:
        if key not in defaults:
            log.debug("%s.%s is unknown, ignored", path, key)
    return defaults


def load(conn: psycopg.Connection, montage_id: uuid.UUID) -> dict[str, Any]:
    row = conn.execute(
        "select manifest -> 'preparationConfig' -> 'advanceSettings' from montages where id = %s",
        (montage_id,),
    ).fetchone()
    return resolve(row[0] if row else None)


if __name__ == "__main__":
    assert resolve(None) == DEFAULTS
    assert resolve(None) is not DEFAULTS, "the defaults must be copied"
    kept = resolve(
        {
            "cuts": {
                "photos": {"minDurationMs": 2000, "maxDurationMs": 3000},
                "videos": {"maxDurationMs": 8000},
            },
            "unknown": 1,
        }
    )
    assert kept["cuts"]["photos"]["minDurationMs"] == 2000
    assert kept["cuts"]["photos"]["maxDurationMs"] == 3000
    assert kept["cuts"]["videos"]["maxDurationMs"] == 8000
    assert kept["cuts"]["videos"]["minDurationMs"] == 1000.0
    assert resolve({"frame": {"background": None}})["frame"]["background"] == "black"
    assert resolve({"cuts": {"photos": {"minDurationMs": "x"}}})["cuts"]["photos"][
        "minDurationMs"
    ] == 1500.0
    ratio = resolve({"audio": {"musicToLiveMaxRatio": 0.5}})
    assert ratio["audio"]["musicToLiveMaxRatio"] == 0.5
    photos = resolve({"photos": {"motion": "zoom_in", "zoomPct": 20, "panPct": 30}})
    assert photos["photos"]["motion"] == "zoom_in"
    assert photos["photos"]["zoomPct"] == 20
    assert photos["photos"]["panPct"] == 30
    print("ok")
