"""Unix file locks coordinate match/startup slots across worker processes."""

from __future__ import annotations

import fcntl
import json
import time
from typing import TYPE_CHECKING, TextIO

if TYPE_CHECKING:
    from pathlib import Path


class HostSlots:
    """Hold a shared pool profile; the OS releases slots on process death."""

    def __init__(self, directory: Path, profile: dict[str, object]) -> None:
        """Freeze a common profile while any dispatcher is using the pool."""
        self.directory = directory
        directory.mkdir(parents=True, exist_ok=True)
        self._profile = (directory / "profile.json").open("a+", encoding="utf-8")
        try:
            try:
                fcntl.flock(self._profile, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                fcntl.flock(self._profile, fcntl.LOCK_SH)
            else:
                self._profile.seek(0)
                self._profile.truncate()
                json.dump(profile, self._profile)
                self._profile.flush()
                fcntl.flock(self._profile, fcntl.LOCK_SH)
            # Lock conversions need not be atomic. Recheck after acquiring
            # the shared lock, including when we initially created the pool.
            self._validate_profile(profile)
        except BaseException:
            self._profile.close()
            raise

    def _validate_profile(self, profile: dict[str, object]) -> None:
        self._profile.seek(0)
        if json.load(self._profile) != profile:
            msg = "active workers use a different host admission profile"
            raise ValueError(msg)

    def acquire(self, kind: str, count: int, timeout: float | None) -> TextIO | None:
        """Lock one slot, keeping its file open until the game/startup ends."""
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            for index in range(count):
                slot = (self.directory / f"{kind}-{index}.lock").open("a", encoding="utf-8")
                try:
                    fcntl.flock(slot, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    slot.close()
                except BaseException:
                    slot.close()
                    raise
                else:
                    return slot
            remaining = None if deadline is None else deadline - time.monotonic()
            if remaining is not None and remaining <= 0:
                return None
            time.sleep(0.02 if remaining is None else min(0.02, remaining))

    def close(self) -> None:
        """Release the profile after all executor threads have joined."""
        self._profile.close()
