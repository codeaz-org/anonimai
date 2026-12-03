"""Job queue tasks and enqueue helper.

The API enqueues ``process_job``; the worker executes it. With
``ANONIMAI_INLINE_JOBS=true`` (dev/tests/demo without Redis) the API runs the
orchestrator synchronously instead.
"""

from __future__ import annotations

import logging

from app.core.config import get_settings
from app.pipeline.orchestrator import mark_job_failed, run_job

logger = logging.getLogger("anonimai.worker")

QUEUE_NAME = "jobs"


def process_job(job_id: str) -> None:
    """RQ task entrypoint."""
    try:
        run_job(job_id)
    except Exception as exc:  # noqa: BLE001 - never let RQ lose the failure state
        logger.error("processing failed for job %s", job_id)
        try:
            mark_job_failed(job_id, str(exc))
        except Exception:  # noqa: BLE001
            pass


def enqueue_job(job_id: str) -> bool:
    """Enqueue via Redis/RQ. Returns False when Redis is unreachable
    (caller decides whether to fall back to inline processing)."""
    settings = get_settings()
    if settings.inline_jobs:
        return False
    try:
        from redis import Redis
        from rq import Queue

        conn = Redis.from_url(settings.redis_url)
        conn.ping()
        Queue(QUEUE_NAME, connection=conn).enqueue(
            "app.workers.tasks.process_job", job_id, job_timeout="30m"
        )
        return True
    except Exception as exc:  # noqa: BLE001 - degrade gracefully to inline
        logger.warning("enqueue failed (%s); falling back to inline processing", exc)
        return False
