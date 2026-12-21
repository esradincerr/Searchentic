"""ResearchJob: run one research in a background thread so the UI can stop it at any time.

    job = ResearchJob(ResearchService(components), config).start()
    job.events          # workflow events so far (the live panel reads them)
    job.stop()          # ends the run at once and keeps what was already collected
    job.snapshot        # the result, available once job.done is True
"""

from __future__ import annotations

import logging
import threading
import time

from models.research import ResearchConfig
from models.session import ResearchSnapshot
from services.research_service import ResearchService, WorkflowEvent

logger = logging.getLogger("researchai.services.job")


class ResearchJob:
    """One research run executed outside the Streamlit script thread."""

    _active_ids: set[str] = set()  # sessions running in this process, so none is continued twice

    def __init__(
        self, service: ResearchService, config: ResearchConfig, resume_from: ResearchSnapshot | None = None
    ) -> None:
        self.resume_from = resume_from
        self.service = service
        self.config = config
        self.events: list[WorkflowEvent] = []
        self.snapshot: ResearchSnapshot | None = None
        self.error: str | None = None
        self.started = time.monotonic()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="research-job", daemon=True)

    @classmethod
    def is_active(cls, research_id: str) -> bool:
        return research_id in cls._active_ids

    def start(self) -> ResearchJob:
        self._active_ids.add(self.config.research_id)
        self._thread.start()
        return self

    def _run(self) -> None:
        try:
            self.snapshot = self.service.run(
                self.config, on_event=self.events.append, stop_event=self._stop, resume_from=self.resume_from
            )
        except Exception as exc:
            logger.exception("Research job failed for %s", self.config.research_id)
            self.error = self.service.settings.redact(f"{type(exc).__name__}: {exc}")
        finally:
            self._active_ids.discard(self.config.research_id)

    def stop(self, wait_seconds: float = 3.0) -> None:
        """Request the stop and wait briefly until the partial result is saved."""
        self._stop.set()
        self._thread.join(wait_seconds)

    def wait(self, seconds: float) -> bool:
        self._thread.join(seconds)
        return self.done

    @property
    def done(self) -> bool:
        return not self._thread.is_alive()

    @property
    def elapsed(self) -> float:
        return time.monotonic() - self.started
