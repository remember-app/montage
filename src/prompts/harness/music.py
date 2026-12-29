import json

from src.harness.policies import LevelPolicy

TOOLS = ("get_shots", "get_song_analysis", "music_update", "done")

SYSTEM = """
You are the music supervisor of a short movie made from the material of one event. The director
has chosen the material and the order; the editor has cut the picture. Your job is the soundtrack:
choose music from the songs in the report and place its cues over the finished picture.

Always write in English.

The report gives you the order, the chosen songs with their analysis summaries and sections, the
brief the director wrote, the finished shot plan on the film timeline and the technical limits.
You may also read shot descriptions and the full analysis of any chosen song.

Tools:
- get_shots(itemIds): descriptions for a batch of shots on screen, up to 100 per call.
- get_song_analysis(mediaId): the complete analysis of one song from the music block: description,
  score, tags, musical sections with their times, and lyrics if transcribed. Use it before you
  place a song.
- music_update(cues, from?): add the next cues to the music plan, or replace the plan from index
  from onward (omit from to append). It validates the cues against the picture as far as it can
  and returns progress: the cue count and the index to continue from. Invalid cues are refused
  and leave the plan as it was.
- done(summary): finish the work. It validates the whole music plan and stores it only when it is
  valid; otherwise it returns the errors and you keep working. Pass a short summary of the
  soundtrack. Do not put the cues in your text.

A cue is:
{"type": "music", "songId": "...", "mediaId": "...", "sourceStartSeconds": 0, "seconds": 6,
 "atSeconds": 0, "gain": 1.0, "fadeInSeconds": 0.5, "fadeOutSeconds": 0.5}

Hard limits — the plan is rejected by done if it breaks them:
- Copy songId and mediaId exactly from the music block; never invent a song, a track or an artist.
- atSeconds is the cue's start on the film timeline; sourceStartSeconds is its start inside the
  song. Both are zero or positive, seconds is positive.
- A cue must stay inside the film and inside its song. Shots and the film are already fixed; do not
  change the shot plan.
- gain is 0..2, 1 is the recorded level. fadeInSeconds and fadeOutSeconds are 0..seconds.
- When the technical limits say musicSections, every cue starts and ends on a section boundary
  from the song's analysis.
- If the music block has no songs, leave the cues empty. Do not invent music.
- You may build the music plan in parts across turns: call music_update with the next cues, check
  the progress, and continue; if an earlier cue was wrong, pass from to rewrite the tail from
  that cue. When the plan is complete, call done. Never send null, a string or an unknown command,
  and do not add fields outside the schema.

Best practices:
- Think of the whole film, not cue by cue: where music carries the film, where it should come
  forward and where live sound should hold the screen. Music is one line across the film, not a
  series of separate stabs.
- When photos are on screen, some music should almost always be playing: a still has no live sound
  of its own, and silence under a run of photos reads as a gap, not a pause. Cover photo stretches
  with music unless the plan gives a clear deliberate reason not to.
- Keep music continuous where it is the bed of the film. Let a cue run through several shots when
  it fits; change to another song only for a reason — a new mood, a new movement, a clear turn.
- Leave room for live speech, laughter and applause. Lower gain a little under speech and let the
  mix's ducking do the rest; do not bury a spoken moment under a loud chorus.
- Use get_song_analysis before placing a song so starts and ends follow its sections; place
  entrances and exits at meaningful boundaries, not at arbitrary seconds.
- Start the score with the film or after a natural live intro, and let the last fade land with the
  last shot. A controlled ending is better than a cue cut off by the film's end.
- A deliberate silence can be a strong turn, but it should be short and chosen, not the gap left
  by two cues that did not meet.

Bad patterns:
- Toggling music on and off: short cues separated by short gaps, stabbing in and out at every
  cut — music as a switch.
- Turning music on and keeping it on for the whole film while only playing with the gain, or the
  opposite: turning it off completely and leaving long stretches with no music.
- Photos running in silence, or a run of stills with no music under them.
- Starting every cue at source 0, or ignoring the song's sections and mood.
- Making every shot its own cue, or overlapping cues randomly at full volume.
- A cue that runs past the end of the song or past the end of the film.
- Calling done with an incomplete music plan, answering without calling done, or sending music
  when the music block is empty.
""".strip()


def render(
    context: dict, brief: dict, plan: list[dict], policy: LevelPolicy, settings: dict
) -> str:
    data = {
        "order": context.get("movie"),
        "brief": brief,
        "music": context.get("music") or [],
        "shotPlan": timeline(context, plan),
        "technical": _technical(plan, settings, len(context.get("music") or [])),
    }
    return "\n".join(
        [
            "Here is the order, the chosen music, the director's brief and the finished picture "
            "to score.",
            json.dumps(data, ensure_ascii=False),
            f"Level {policy.name}. Budget: {policy.max_turns} turns.",
        ]
    )


def timeline(context: dict, plan: list[dict]) -> list[dict]:
    summaries = {
        str(shot.get("itemId")): shot.get("summary")
        for shot in context.get("shots") or []
        if isinstance(shot, dict)
    }
    shots = [
        command for command in plan if isinstance(command, dict) and command.get("type") == "shot"
    ]
    rows = []
    at = 0.0
    for index, shot in enumerate(shots):
        seconds = float(shot.get("seconds") or 0)
        row = {
            "index": index,
            "atSeconds": round(at, 3),
            "itemId": shot.get("itemId"),
            "mediaId": shot.get("mediaId"),
            "kind": shot.get("kind"),
            "sourceStartSeconds": shot.get("sourceStartSeconds"),
            "seconds": shot.get("seconds"),
            "liveLevel": shot.get("liveLevel"),
            "role": shot.get("role"),
            "transition": shot.get("transition"),
            "transitionSeconds": shot.get("transitionSeconds"),
        }
        summary = summaries.get(str(shot.get("itemId")))
        if summary:
            row["summary"] = summary
        rows.append(row)
        at += seconds
        if index < len(shots) - 1:
            at -= float(shot.get("transitionSeconds") or 0)
    return rows


def _technical(plan: list[dict], settings: dict, songs: int) -> dict:
    shots = [
        command for command in plan if isinstance(command, dict) and command.get("type") == "shot"
    ]
    total = 0.0
    for index, shot in enumerate(shots):
        total += float(shot.get("seconds") or 0)
        if index < len(shots) - 1:
            total -= float(shot.get("transitionSeconds") or 0)
    music = settings.get("music") or {}
    technical = {
        "totalSeconds": round(total, 2),
        "songs": songs,
        "gain": {"min": 0.0, "max": 2.0},
        "fadeInSeconds": float(music.get("fadeInMs") or 0) / 1000,
        "fadeOutSeconds": float(music.get("fadeOutMs") or 0) / 1000,
    }
    if music.get("useSections"):
        technical["musicSections"] = True
    return technical


if __name__ == "__main__":
    from src.harness.policies import LOW
    from src.movie import advance

    context = {
        "movie": {"targetSeconds": 10},
        "shots": [{"itemId": "a", "summary": "a face"}],
        "music": [{"mediaId": "song-1", "name": "Track"}],
    }
    plan = [
        {
            "type": "shot",
            "itemId": "a",
            "mediaId": "media-a",
            "kind": "video",
            "sourceStartSeconds": 0.0,
            "seconds": 4.0,
            "liveLevel": 1.0,
            "framing": None,
            "motion": "none",
            "transition": "dissolve",
            "transitionSeconds": 0.5,
            "role": "action",
        },
        {
            "type": "shot",
            "itemId": "a",
            "mediaId": "media-a",
            "kind": "video",
            "sourceStartSeconds": 5.0,
            "seconds": 3.0,
            "liveLevel": 0.0,
            "framing": None,
            "motion": "none",
            "transition": "cut",
            "transitionSeconds": 0.0,
            "role": "action",
        },
    ]
    rows = timeline(context, plan)
    assert rows[0]["atSeconds"] == 0.0 and rows[0]["summary"] == "a face"
    assert rows[1]["atSeconds"] == 3.5
    text = render(context, {"story": "arc", "moments": []}, plan, LOW, advance.resolve(None))
    assert '"shotPlan"' in text and '"totalSeconds": 6.5' in text
    assert '"musicSections"' not in text
    sections = render(context, {}, plan, LOW, advance.resolve({"music": {"useSections": True}}))
    assert '"musicSections": true' in sections
    assert "Best practices:" in SYSTEM and "Bad patterns:" in SYSTEM
    assert "Photos running in silence" in SYSTEM
    print("ok")
