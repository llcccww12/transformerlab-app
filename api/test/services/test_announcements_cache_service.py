"""Tests for the announcements cache background worker.

The worker keeps the announcements gallery cache fresh so the
/server/announcements HTTP handler can return in <10ms without
ever blocking on a remote fetch. The webapp's announcements
modal polls this endpoint on page load; without the worker,
that fetch takes 10-15s and the user sees a 10+ second spinner.
"""

import asyncio
from unittest.mock import patch

import pytest

from transformerlab.services import announcements_cache_service as svc


@pytest.mark.asyncio
async def test_get_announcements_does_not_block_on_remote_fetch(monkeypatch):
    """get_announcements_gallery must NOT call any remote-fetch helper
    on the request path. The background worker handles the fetch.
    """
    from transformerlab.shared import galleries

    # If the request path tried to fetch, this spy would record it.
    async def _fail_if_called(*args, **kwargs):
        raise AssertionError("get_announcements_gallery must not call update/maybe_update on the request path")

    monkeypatch.setattr(galleries, "maybe_update_gallery_cache_file", _fail_if_called)
    monkeypatch.setattr(galleries, "update_cache_from_remote", _fail_if_called)

    # Pre-create a local cache file so get_gallery_file can return.
    from pathlib import Path

    from transformerlab.shared.galleries import ANNOUNCEMENTS_GALLERY_FILE

    cache_path = Path(await galleries.gallery_cache_file_path(ANNOUNCEMENTS_GALLERY_FILE))
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text('[{"date": "2026-01-01", "title": "Test", "content": "x", "expires": null}]')

    result = await galleries.get_announcements_gallery()
    assert isinstance(result, list)
    assert len(result) == 1
    assert result[0]["title"] == "Test"


@pytest.mark.asyncio
async def test_worker_loop_calls_maybe_update_and_sleeps(monkeypatch):
    """The worker loop must call maybe_update_gallery_cache_file then
    sleep ANNOUNCEMENTS_CACHE_REFRESH_SECONDS between cycles. Verifies
    the loop is short-circuiting cleanly when cancelled.
    """
    calls = []

    async def fake_update(filename, max_age_seconds):
        calls.append(("update", filename, max_age_seconds))

    # Patch galleries in the worker module
    monkeypatch.setattr(svc.galleries, "maybe_update_gallery_cache_file", fake_update)

    # Make sleep fast
    async def fake_sleep(_):
        calls.append(("sleep",))
        # Cancel after the first sleep to exit the loop cleanly.
        raise asyncio.CancelledError

    monkeypatch.setattr(svc.asyncio, "sleep", fake_sleep)

    with patch.object(svc, "ANNOUNCEMENTS_CACHE_REFRESH_SECONDS", 5):
        with pytest.raises(asyncio.CancelledError):
            await svc._announcements_cache_loop()

    # First call: update. Then sleep. Then loop again -> update. Then sleep -> cancel.
    assert ("update", svc.galleries.ANNOUNCEMENTS_GALLERY_FILE, 5) in calls
    assert any(c[0] == "sleep" for c in calls)


@pytest.mark.asyncio
async def test_start_and_stop_worker_lifecycle():
    """start_announcements_cache_worker must be idempotent and
    stop_announcements_cache_worker must cleanly cancel the task.
    """
    # Start
    await svc.start_announcements_cache_worker()
    assert svc._announcements_cache_task is not None
    assert not svc._announcements_cache_task.done()
    task_id = svc._announcements_cache_task

    # Second start is a no-op (same task)
    await svc.start_announcements_cache_worker()
    assert svc._announcements_cache_task is task_id

    # Stop
    await svc.stop_announcements_cache_worker()
    # Give the task a moment to settle
    for _ in range(10):
        if task_id.done():
            break
        await asyncio.sleep(0.05)
    assert task_id.done()
    assert svc._announcements_cache_task is task_id  # we don't clear the global

    # Second stop is a no-op
    await svc.stop_announcements_cache_worker()
