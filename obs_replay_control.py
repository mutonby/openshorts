"""Short-lived requests to the OBS Lua script in the local replay folder."""

import asyncio
from contextlib import ExitStack, contextmanager, suppress
import fcntl
import json
import os
from pathlib import Path
import stat
import time
import uuid

from jsonfile import write_json_atomic
from obs_replay import _open_file, _open_inbox


class BridgeBusy(Exception):
    pass


class ObsUnavailable(Exception):
    pass


class ReplayBridge:
    def __init__(self, directory, trigger):
        self.directory = directory
        self.trigger = trigger
        self.session = uuid.uuid4().hex
        self.control = Path(directory, f".openshorts-{trigger}-control.json")
        self.status_name = f".openshorts-{trigger}-status.json"
        self.request = None
        self.next_lease = 0
        self.last_state = None

    @contextmanager
    def lease(self):
        with ExitStack() as opened:
            fd = opened.enter_context(_open_inbox(self.directory))
            # Voice keeps its original directory lock. Automatic listeners
            # have separate locks and can stay armed together.
            if self.trigger != "voice":
                fd = os.open(f".openshorts-{self.trigger}.lock", os.O_RDONLY | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK,
                             mode=0o600, dir_fd=fd)
                opened.callback(os.close, fd)
                if not stat.S_ISREG(os.fstat(fd).st_mode):
                    raise OSError("The replay marker lock must be a regular file")
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise BridgeBusy from None
            try:
                yield
            finally:
                if self.next_lease:
                    with suppress(OSError):
                        self.control.unlink(missing_ok=True)

    def _publish(self):
        write_json_atomic(self.control, {"version": 1, "session": self.session,
                                         "expires_at": int(time.time()) + 6, "request": self.request})
        self.next_lease = time.monotonic() + 2

    def mark(self, age, evidence=None):
        age_key = "audio_age" if self.trigger == "voice" else "event_age"
        self.request = {"id": uuid.uuid4().hex, "issued_at": int(time.time()),
                        "clock": time.monotonic(), age_key: age}
        if evidence is not None:
            self.request.update(evidence)
        self.last_state = None
        self._publish()

    def _status(self):
        try:
            with _open_inbox(self.directory) as fd, _open_file(fd, self.status_name) as (file, info):
                if info.st_size > 1024 or time.time() - info.st_mtime > 3:
                    return None
                data = json.loads(file.read(1024))
        except (OSError, ValueError):
            return None
        if isinstance(data, dict) and data.get("version") == 1 and data.get("session") == self.session:
            return data
        return None

    async def connect(self):
        self._publish()
        for _ in range(24):
            status = self._status()
            if status is not None:
                return status.get("active") is True
            await asyncio.sleep(0.1)
        return False

    def poll(self):
        status = self._status()
        if not status or status.get("active") is not True:
            raise ObsUnavailable

        now = time.monotonic()
        transition = None
        if self.request is not None:
            state = status.get("state") if status.get("request_id") == self.request["id"] else None
            terminal = state in ("saved", "busy", "duplicate", "failed")
            if (terminal or state == "saving") and state != self.last_state:
                transition = self.last_state = state
            if terminal or now - self.request["clock"] > (65 if state == "saving" else 3):
                transition = state if terminal else "failed"
                self.request = None
                self._publish()
        if now >= self.next_lease:
            self._publish()
        return transition
