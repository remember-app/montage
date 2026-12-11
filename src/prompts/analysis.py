INSTRUCTION = (
    "You analyze files shot by people at the same event. Answer in English and reply with a "
    "JSON object only."
)
PHOTO_PROMPT = (
    "Look closely at the photo. Reply with a JSON object:\n"
    '{"summary": "...", "description": "...", "scoreImportance": 0.0, "scoreQuality": 0.0, '
    '"tags": {"key": "value"}}\n'
    "summary is one sentence for the participant who ordered the movie. description is a detailed "
    "observation: who and how many people, what they are doing, faces and expressions, what is in "
    "their hands, the place, light and colour, what is cut off or accidentally in frame, and what "
    "a person choosing a shot would care about. tags is a flat object of string keys and string "
    "values; choose the keys yourself and put there whatever else helps a director: shot size, "
    "role, people, faces, emotion, where the main subject is, where they face, what is moving, "
    "quality flags."
)
VIDEO_PROMPT = (
    "This is a whole video from an event. It is {seconds} seconds long and includes its sound. "
    "Reply with a JSON object:\n"
    '{"summary": "...", "description": "...", "scoreImportance": 0.0, "scoreQuality": 0.0, '
    '"tags": {"key": "value"}, '
    '"frames": [{"secStart": 0.0, "secEnd": 0.0, "description": "...", "tags": {"key": "value"}}], '
    '"sounds": [{"secStart": 0.0, "secEnd": 0.0, "description": "...", "tags": {"key": "value"}}], '
    '"words": [{"secStart": 0.0, "secEnd": 0.0, "description": "...", "tags": null}]}\n'
    "summary is one sentence for the participant. description is a detailed observation of the "
    "whole video. tags is a flat object of string keys and string values. frames are consecutive "
    "stretches of the video, in order, each with its start and end in seconds; together they cover "
    "the whole video. In the frame tags, choose the keys yourself: shot size, role, people, faces, "
    "emotion, subject position, camera motion, quality. sounds are non-speech events: laughter, "
    "applause, music, cheering, singing, noise. words are the speech, transcribed. Times are in "
    "seconds inside the video."
)
AUDIO_PROMPT = (
    "Listen to the recording. Reply with a JSON object:\n"
    '{"summary": "...", "description": "...", "scoreImportance": 0.0, "scoreQuality": 0.0, '
    '"tags": {"key": "value"}, '
    '"sounds": [{"secStart": 0.0, "secEnd": 0.0, "description": "...", "tags": {"key": "value"}}], '
    '"words": [{"secStart": 0.0, "secEnd": 0.0, "description": "...", "tags": null}]}\n'
    "summary is one sentence for the participant. description is a detailed observation of what "
    "is heard: voices, laughter, music, noise, what is happening. tags is a flat object of string "
    "keys and string values; choose the keys yourself. sounds are non-speech events. words are the "
    "speech, transcribed."
)
MUSIC_PROMPT = (
    "This is a music track. Reply with a JSON object:\n"
    '{"summary": "...", "description": "...", "score": 0.0, "tags": {"key": "value"}, '
    '"sounds": [{"secStart": 0.0, "secEnd": 0.0, "description": "...", "tags": {"key": "value"}}], '
    '"words": [{"secStart": 0.0, "secEnd": 0.0, "description": "...", "tags": null}]}\n'
    "summary is one sentence for the participant. description covers the mood, instruments and how "
    "the track develops. tags is a flat object of string keys and string values, for example bpm, "
    "key, energy, use. sounds are musical sections with their mood and instruments. words are the "
    "lyrics, transcribed."
)
