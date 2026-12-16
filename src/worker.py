import contextlib
import json
import logging
import os
import signal
import threading
import time

import psycopg

from src import config
from src.integrations import charges
from src.integrations.db import connect
from src.jobs import analysis, derive, generation, montage
from src.schedules import SCHEDULES

# ponytail: analysis and montage fail fast until the provider's multimodal timeout is sorted.
MAX_ATTEMPTS = {"media_derive": 3, "media_analysis": 1, "montage": 1, "song_generation": 1}
BACKOFF_SECONDS = 30
IDLE_POLL_SECONDS = 30
HEARTBEAT_SECONDS = 30
STALE_SECONDS = 300
GRACE_SECONDS = 20
MAINTENANCE_SECONDS = 5

HANDLERS = {
    "media_derive": derive.run,
    "media_analysis": analysis.run,
    "montage": montage.run,
    "song_generation": generation.run,
}

log = logging.getLogger("worker")


def run_once(conn: psycopg.Connection) -> bool:
    job = conn.execute(
        """
        update jobs set status = 'running', updated_at = now()
        where id = (
            select j.id from jobs j
            where j.status = 'queued' and j.run_after <= now()
              and (
                  j.depends_on is null
                  or not exists (
                      select 1 from jobs d
                      where d.id = any(j.depends_on) and d.status in ('queued', 'running')
                  )
              )
            order by j.run_after, j.id
            limit 1
            for update skip locked
        )
        returning id, kind, ref, attempts, level
        """
    ).fetchone()
    if job is None:
        return False

    job_id, kind, ref, attempts, level = job
    try:
        handler = HANDLERS.get(kind)
        if handler is None:
            raise LookupError(f"no handler for job kind {kind!r}")
        with heartbeat(job_id):
            handler(conn, ref, level, job_id)
    except KeyboardInterrupt:
        hand_back(conn, job_id, kind)
        raise
    except Exception as exc:
        failed(conn, job_id, kind, ref, attempts + 1, exc)
    else:
        conn.execute("update jobs set status = 'done', updated_at = now() where id = %s", (job_id,))
        log.info("job %s (%s) done", job_id, kind)
    return True


def failed(conn: psycopg.Connection, job_id: int, kind: str, ref, attempts: int, exc) -> None:
    maximum = MAX_ATTEMPTS.get(kind, 1)
    delay = BACKOFF_SECONDS * 2 ** (attempts - 1)
    status = "failed" if attempts >= maximum else "queued"
    conn.execute(
        """
        update jobs
        set status = %s,
            attempts = %s,
            error = %s,
            run_after = now() + make_interval(secs => %s),
            updated_at = now()
        where id = %s
        """,
        (status, attempts, str(exc)[:2000], delay, job_id),
    )
    log.warning(
        "job %s (%s) attempt %s/%s failed: %s%s",
        job_id,
        kind,
        attempts,
        maximum,
        exc,
        "" if status == "queued" else " — giving up",
    )
    if status == "failed":
        try:
            charges.cancel(conn, job_id)
        except Exception:
            log.exception("job %s: could not cancel the charge", job_id)
        give_up(conn, kind, ref)


def give_up(conn: psycopg.Connection, kind: str, ref) -> None:
    if kind == "media_derive":
        derive.give_up(conn, ref)
    elif kind == "montage":
        montage.give_up(conn, ref)
    elif kind == "song_generation":
        generation.give_up(conn, ref)


def hand_back(conn: psycopg.Connection, job_id: int, kind: str) -> None:
    handed = conn.execute(
        """
        update jobs set status = 'queued', updated_at = now()
        where id = %s and status = 'running'
        """,
        (job_id,),
    ).rowcount
    if handed:
        log.info("job %s (%s) handed back to the queue", job_id, kind)


@contextlib.contextmanager
def heartbeat(job_id: int):
    stop = threading.Event()
    thread = threading.Thread(target=beat, args=(job_id, stop), daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()


def beat(job_id: int, stop: threading.Event) -> None:
    beat_conn = None
    try:
        while not stop.wait(HEARTBEAT_SECONDS):
            try:
                if beat_conn is None or beat_conn.closed:
                    beat_conn = connect()
                beat_conn.execute(
                    "update jobs set updated_at = now() where id = %s and status = 'running'",
                    (job_id,),
                )
            except Exception as exc:
                log.warning("job %s: heartbeat failed: %s", job_id, exc)
    finally:
        if beat_conn is not None:
            beat_conn.close()


def reap(conn: psycopg.Connection) -> int:
    reaped = conn.execute(
        """
        update jobs
        set status = case
                when attempts + 1 >= coalesce((%(max)s::jsonb ->> kind)::int, 1)
                then 'failed'
                else 'queued'
            end,
            attempts = attempts + 1,
            error = coalesce(error, 'the worker running it died'),
            updated_at = now()
        where status = 'running' and updated_at < now() - make_interval(secs => %(stale)s)
        returning id, kind, ref, attempts, status
        """,
        {"max": json.dumps(MAX_ATTEMPTS), "stale": STALE_SECONDS},
    ).fetchall()
    for job_id, kind, ref, attempts, status in reaped:
        log.warning(
            "job %s (%s) was left running, attempt %s/%s%s",
            job_id,
            kind,
            attempts,
            MAX_ATTEMPTS.get(kind, 1),
            "" if status == "queued" else " — giving up",
        )
        if status == "failed":
            try:
                charges.cancel(conn, job_id)
            except Exception:
                log.exception("job %s: could not cancel the charge", job_id)
            give_up(conn, kind, ref)
    return len(reaped)


def wait_for_job(conn: psycopg.Connection) -> None:
    next(conn.notifies(timeout=IDLE_POLL_SECONDS), None)


class Shutdown:
    def __init__(self) -> None:
        self.asked = False
        self.done = threading.Event()

    def __enter__(self):
        self.before = (
            signal.signal(signal.SIGTERM, self.terminate),
            signal.signal(signal.SIGALRM, interrupt),
        )
        return self

    def __exit__(self, *_):
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGTERM, self.before[0])
        signal.signal(signal.SIGALRM, self.before[1])

    def terminate(self, signum, frame):
        if self.asked:
            return
        self.asked = True
        self.done.set()
        log.info("SIGTERM: taking no new job, the ones in hand get %ss", GRACE_SECONDS)
        signal.setitimer(signal.ITIMER_REAL, GRACE_SECONDS)


def interrupt(signum, frame):
    raise KeyboardInterrupt


def work(shutdown: Shutdown) -> None:
    conn = connect()
    try:
        conn.execute("listen jobs")
        while not shutdown.asked:
            if run_once(conn):
                continue
            if shutdown.asked:
                break
            wait_for_job(conn)
    finally:
        conn.close()


def wake_workers() -> None:
    conn = connect()
    try:
        conn.execute("notify jobs")
    finally:
        conn.close()


def maintain(shutdown: Shutdown) -> None:
    conn = connect()
    try:
        next_sweep = 0.0
        while not shutdown.asked:
            if time.monotonic() >= next_sweep:
                next_sweep = time.monotonic() + config.sweep_interval_seconds()
                for schedule in SCHEDULES:
                    try:
                        schedule(conn)
                    except Exception:
                        log.exception("%s failed", schedule.__name__)
            reap(conn)
            shutdown.done.wait(timeout=MAINTENANCE_SECONDS)
    finally:
        conn.close()


def run() -> None:
    logging.basicConfig(
        level=os.environ.get("LOG_LEVEL", "INFO"),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    concurrency = config.worker_concurrency()
    log.info("waiting for jobs: %s, concurrency %s", ", ".join(HANDLERS), concurrency)
    with Shutdown() as shutdown:
        workers = [
            threading.Thread(target=work, args=(shutdown,), name=f"worker-{index + 1}", daemon=True)
            for index in range(concurrency)
        ]
        for worker in workers:
            worker.start()
        maintain(shutdown)
        wake_workers()
        try:
            for worker in workers:
                worker.join()
        except KeyboardInterrupt:
            log.warning("grace period is over, in-flight jobs will be reaped")
