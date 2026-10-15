"""Lightweight timing/failure observer for synchronous checkpoint ``put`` calls."""
from __future__ import annotations

import logging
import time
from typing import Any, Callable

logger = logging.getLogger(__name__)


class CheckpointPutMonitor:
    """Instrument a saver instance without changing its checkpoint contract.

    The wrapper passes every argument unchanged to the saver, records duration
    for successful writes, and reports failures before re-raising the original
    exception. Observer errors are deliberately swallowed so telemetry cannot
    change persistence behaviour.
    """

    def __init__(self, saver: Any, observer: Callable[..., None]):
        self.saver = saver
        self.observer = observer
        self.original_put = getattr(saver, "put")
        self.installed = False
        self._wrapper = self._timed_put
        try:
            setattr(saver, "put", self._wrapper)
            self.installed = getattr(saver, "put") is self._wrapper
        except Exception:
            logger.exception("checkpoint_put_timing_unavailable")

    def _timed_put(self, *args, **kwargs):
        started = time.perf_counter()
        try:
            result = self.original_put(*args, **kwargs)
        except Exception as exc:
            elapsed_ms = round((time.perf_counter() - started) * 1000, 3)
            try:
                self.observer(
                    status="failed", duration_ms=elapsed_ms, error=exc,
                    args=args, kwargs=kwargs,
                )
            except Exception:
                logger.exception("checkpoint_failure_observer_failed")
            raise
        elapsed_ms = round((time.perf_counter() - started) * 1000, 3)
        try:
            self.observer(
                status="success", duration_ms=elapsed_ms, error=None,
                args=args, kwargs=kwargs,
            )
        except Exception:
            logger.exception("checkpoint_success_observer_failed")
        return result
