"""RQ worker entrypoint: ``python -m app.workers.worker``.

On startup, performs a recovery sweep: jobs left in ``processing`` by a
crashed worker are reset to ``queued`` and re-enqueued (stages are
idempotent, so re-running is safe). This guarantees a worker crash never
loses jobs.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta

from app.core.config import get_settings
from app.core.logging import setup_logging
from app.db import get_session_factory, init_engine
from app.models import Job
from app.workers.tasks import QUEUE_NAME

logger = logging.getLogger("anonimai.worker")

STALE_AFTER_MINUTES = 15


def recover_stale_jobs() -> int:
    """Reset jobs stuck in processing back to queued and re-enqueue them."""
    from redis import Redis
    from rq import Queue

    settings = get_settings()
    cutoff = datetime.now(UTC) - timedelta(minutes=STALE_AFTER_MINUTES)
    db = get_session_factory()()
    recovered = 0
    try:
        stale = (
            db.query(Job)
            .filter(Job.status == "processing", Job.updated_at < cutoff)
            .all()
        )
        if not stale:
            return 0
        conn = Redis.from_url(settings.redis_url)
        queue = Queue(QUEUE_NAME, connection=conn)
        for job in stale:
            job.status = "queued"
            db.commit()
            queue.enqueue("app.workers.tasks.process_job", job.id, job_timeout="30m")
            recovered += 1
            logger.warning("recovered stale job %s", job.id)
    finally:
        db.close()
    return recovered


def main() -> None:
    settings = get_settings()
    setup_logging(settings.log_level, strict=settings.log_strict)
    settings.ensure_dirs()
    init_engine()
    recovered = recover_stale_jobs()
    if recovered:
        logger.info("recovery sweep re-enqueued %d job(s)", recovered)

    from redis import Redis
    from rq import Worker

    conn = Redis.from_url(settings.redis_url)
    logger.info("worker listening on queue %r", QUEUE_NAME)
    Worker([QUEUE_NAME], connection=conn).work(with_scheduler=False)


if __name__ == "__main__":
    main()
