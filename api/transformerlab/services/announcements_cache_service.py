"""Background worker that keeps the announcements gallery cache fresh.

Without this worker, the first /server/announcements call after server start
(or after the cache mtime is older than 5 min) blocks the request for ~10-15s
while urllib fetches manifest + announcement JSON. That blocks the webapp's
announcements modal from rendering, which the user sees as a 10+ second
spinner right after page load.

The worker pre-warms the cache on startup and refreshes it every
ANNOUNCEMENTS_CACHE_REFRESH_SECONDS (default 5 min). The HTTP handler
(/server/announcements) just reads the local cache file in <5ms.
"""

import asyncio
import os
import logging

from transformerlab.shared import galleries

logger = logging.getLogger(__name__)

ANNOUNCEMENTS_CACHE_REFRESH_SECONDS = int(os.getenv("ANNOUNCEMENTS_CACHE_REFRESH_SECONDS", "300"))

_announcements_cache_task: asyncio.Task | None = None


async def _announcements_cache_loop() -> None:
    """Refresh the announcements cache periodically in the background."""
    logger.info("Announcements cache worker: started (refresh every %ss)", ANNOUNCEMENTS_CACHE_REFRESH_SECONDS)
    try:
        while True:
            try:
                # Age-gated update: 5 min by default; if the cache file
                # doesn't exist this does the initial fetch.
                await galleries.maybe_update_gallery_cache_file(
                    galleries.ANNOUNCEMENTS_GALLERY_FILE,
                    max_age_seconds=ANNOUNCEMENTS_CACHE_REFRESH_SECONDS,
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                logger.debug("Announcements cache worker: cycle error, continuing: %s", exc)
            await asyncio.sleep(ANNOUNCEMENTS_CACHE_REFRESH_SECONDS)
    except asyncio.CancelledError:
        logger.info("Announcements cache worker: stopping")
        raise


async def start_announcements_cache_worker() -> None:
    """Start the background refresh worker. Idempotent."""
    global _announcements_cache_task
    if _announcements_cache_task and not _announcements_cache_task.done():
        return
    _announcements_cache_task = asyncio.create_task(_announcements_cache_loop(), name="announcements-cache-worker")


async def stop_announcements_cache_worker() -> None:
    """Stop the background refresh worker. Idempotent."""
    global _announcements_cache_task
    if _announcements_cache_task and not _announcements_cache_task.done():
        _announcements_cache_task.cancel()
        try:
            await _announcements_cache_task
        except asyncio.CancelledError:
            pass
