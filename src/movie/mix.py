"""Потолок музыки относительно живого звука."""

import logging
import math
import pathlib
import wave

import numpy as np

from src.integrations import ffmpeg

log = logging.getLogger("movie.mix")

SAMPLE_RATE = 16000
OUTPUT_RATE = 44100
WINDOW_SECONDS = 0.2
GATE_DB = -50.0
ATTACK_SECONDS = 0.05
RELEASE_SECONDS = 0.3
OUTPUT_BITRATE = "192k"


def cap_music(
    base: pathlib.Path,
    music: pathlib.Path,
    ratio: float,
    out: pathlib.Path,
    workdir: pathlib.Path,
) -> None:
    ratio = max(float(ratio), 1e-4)
    live = _pcm(base, workdir / "cap-live.wav")
    track = _pcm(music, workdir / "cap-music.wav")
    window = max(1, int(SAMPLE_RATE * WINDOW_SECONDS))
    count = min(len(live), len(track)) // window
    if count == 0:
        _copy(music, out)
        return
    live_db, music_db = _levels(live, track, window, count)
    gain_db = _smooth(_gains(live_db, music_db, ratio), WINDOW_SECONDS)
    duration = ffmpeg.duration(music) or (min(len(live), len(track)) / SAMPLE_RATE)
    _apply(music, gain_db, duration, out, workdir)
    log.info(
        "music capped in %s of %s windows, deepest %.1f dB",
        int((gain_db < -0.01).sum()),
        count,
        float(gain_db.min()),
    )


def _levels(
    live: np.ndarray, track: np.ndarray, window: int, count: int
) -> tuple[np.ndarray, np.ndarray]:
    live_windows = live[: count * window].reshape(count, window)
    track_windows = track[: count * window].reshape(count, window)
    live_db = _db(np.sqrt(np.mean(live_windows**2, axis=1)))
    music_db = _db(np.sqrt(np.mean(track_windows**2, axis=1)))
    return live_db, music_db


def _gains(live_db: np.ndarray, music_db: np.ndarray, ratio: float) -> np.ndarray:
    ceiling = live_db + 20 * math.log10(ratio)
    return np.where(live_db > GATE_DB, np.minimum(0.0, ceiling - music_db), 0.0)


def _db(values: np.ndarray) -> np.ndarray:
    return 20 * np.log10(np.maximum(values, 1e-9))


def _smooth(values: np.ndarray, seconds: float) -> np.ndarray:
    attack = math.exp(-seconds / ATTACK_SECONDS)
    release = math.exp(-seconds / RELEASE_SECONDS)
    result = np.empty_like(values)
    result[0] = values[0]
    for index in range(1, len(values)):
        coeff = attack if values[index] < result[index - 1] else release
        result[index] = coeff * result[index - 1] + (1 - coeff) * values[index]
    return result


def _pcm(path: pathlib.Path, out: pathlib.Path) -> np.ndarray:
    ffmpeg.run(
        "-i",
        str(path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(SAMPLE_RATE),
        "-c:a",
        "pcm_s16le",
        str(out),
    )
    with wave.open(str(out)) as file:
        data = np.frombuffer(file.readframes(file.getnframes()), dtype=np.int16)
    return data.astype(np.float32) / 32768.0


def _apply(
    music: pathlib.Path,
    gain_db: np.ndarray,
    duration: float,
    out: pathlib.Path,
    workdir: pathlib.Path,
) -> None:
    samples = max(1, round(duration * OUTPUT_RATE))
    times = np.arange(samples) / OUTPUT_RATE
    centers = (np.arange(len(gain_db)) + 0.5) * WINDOW_SECONDS
    curve = np.interp(times, centers, gain_db, left=gain_db[0], right=gain_db[-1])
    gains = 10 ** (curve / 20)
    gain_file = workdir / "cap-gain.wav"
    frames = np.clip(gains, 0, 1) * 32767
    stereo = np.repeat(frames.astype(np.int16), 2)
    with wave.open(str(gain_file), "wb") as file:
        file.setnchannels(2)
        file.setsampwidth(2)
        file.setframerate(OUTPUT_RATE)
        file.writeframes(stereo.tobytes())
    ffmpeg.run(
        "-i",
        str(music),
        "-i",
        str(gain_file),
        "-filter_complex",
        "[0:a][1:a]amultiply[a]",
        "-map",
        "[a]",
        "-t",
        f"{duration:.3f}",
        "-c:a",
        "aac",
        "-b:a",
        OUTPUT_BITRATE,
        "-ar",
        str(OUTPUT_RATE),
        "-ac",
        "2",
        str(out),
    )


def _copy(music: pathlib.Path, out: pathlib.Path) -> None:
    ffmpeg.run("-i", str(music), "-c", "copy", str(out))


if __name__ == "__main__":
    live = np.array([0.1, 0.1, 0.0, 0.0])
    music = np.array([0.5, 0.5, 0.5, 0.5])
    gains = _gains(_db(live), _db(music), 0.5)
    assert abs(gains[0] + 20) < 0.1, gains[0]
    assert gains[2] == 0 and gains[3] == 0, gains
    smoothed = _smooth(gains, 0.2)
    assert smoothed[0] == gains[0]
    assert np.all(smoothed <= 0)
    print("ok")
