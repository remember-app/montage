import os


def env(name: str) -> str | None:
    value = os.environ.get(name, "").strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
        value = value[1:-1]
    return value or None


def required(name: str) -> str:
    value = env(name)
    if value is None:
        raise RuntimeError(f"{name} is not set")
    return value


def positive(name: str, fallback: int) -> int:
    value = env(name)
    if value is None:
        return fallback
    number = int(value)
    if number <= 0:
        raise RuntimeError(f"{name} must be a positive integer")
    return number


def database_url() -> str:
    return env("POSTGRES_URL") or required("DATABASE_URL")


def s3_endpoint() -> str:
    return required("S3_ENDPOINT").rstrip("/")


def s3_bucket() -> str:
    return required("S3_BUCKET")


def s3_region() -> str:
    return env("S3_REGION") or "auto"


def s3_access_key_id() -> str:
    return required("S3_ACCESS_KEY_ID")


def s3_secret_access_key() -> str:
    return required("S3_SECRET_ACCESS_KEY")


def sweep_interval_seconds() -> int:
    return positive("SWEEP_INTERVAL_SECONDS", 3600)


def worker_concurrency() -> int:
    return positive("WORKER_CONCURRENCY", 3)


def concat_group() -> int:
    """Сколько клипов тянет один ffmpeg при склейке. Больше — быстрее, но выше пик памяти."""
    return positive("CONCAT_GROUP", 6)


def encoder_threads() -> int:
    """Потоки энкодера на склейке: на маленьком лимите памяти их меньше."""
    return positive("ENCODER_THREADS", 2)


def upload_stale_seconds() -> int:
    return positive("UPLOAD_STALE_SECONDS", 24 * 3600)


def duplicate_stale_seconds() -> int:
    return positive("DUPLICATE_STALE_SECONDS", 24 * 3600)


def audio_cover_media_id() -> str | None:
    return env("AUDIO_COVER_MEDIA_ID")


def api_url() -> str | None:
    return env("API_URL")


def worker_token() -> str | None:
    return env("INTERNAL_WORKER_TOKEN")


def openrouter_api_key() -> str:
    return required("OPENROUTER_API_KEY")


def openrouter_model() -> str:
    return env("OPENROUTER_MODEL") or "qwen/qwen3.8-omni-flash"


def music_model() -> str:
    return env("OPENROUTER_MUSIC_MODEL") or "google/lyria-4"


def openrouter_endpoint() -> str:
    return env("OPENROUTER_ENDPOINT") or "https://openrouter.ai/api/v1/chat/completions"


def ai_timeout_seconds() -> int:
    return positive("AI_TIMEOUT_SECONDS", 600)


def ai_idle_timeout_seconds() -> int:
    return positive("AI_IDLE_TIMEOUT_SECONDS", 180)


def ai_context_tokens() -> int:
    return positive("AI_CONTEXT_TOKENS", 1000000)


def montage_max_files() -> int:
    return positive("MONTAGE_MAX_FILES", 500)
