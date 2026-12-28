"""The one-time "Initialize desk" button: page rules around the camera-only ``studio.desk_session``.

The person moves the desk, the camera measures it: 946 mm (normal), 846 mm (low, two checks), 946 mm again. Nothing
here can move the arm or the desk. The saved result is a record of a past check. It is never used as proof of where
the desk is now, and it releases no Stop, GO or pickup lock.
"""
from __future__ import annotations

import secrets
import threading
import time
from typing import Any, Callable, Dict, Optional

from pipeline import arm_release
from studio import power_off
from studio.desk_session import DeskError, DeskSession

CONFIRM = ("path", "arms", "idle")
BUSY = "Desk setup is running. Finish it or press Cancel setup first"
NEEDED = "Initialize the desk once first. Press Initialize desk at the top of the page"
WATCH_S = 0.5
JOBS_S = 2.0


class DeskControl:
    """One guided setup at a time. Every setup gets its own session object, so a late result has nowhere to go."""

    def __init__(self, eng: Any, make: Callable[[], Any] = DeskSession,
                 no_job: Callable[[], None] = arm_release.no_job) -> None:
        self.eng, self.make, self.no_job = eng, make, no_job
        self.lock = threading.RLock()
        self.session = make()
        self.run = ""                   # which setup this is, not secret
        self.token = ""                 # held only by the page that started the setup
        self.stage = ""                 # changes after every measurement: an old page cannot repeat one
        self.pending = False
        self.note = ""                  # why Studio itself ended the setup
        self.epoch = 0                  # raised by every cancel and Stop
        self._saved: Any = (0.0, {})

    # -- what the page shows -------------------------------------------------------
    def active(self) -> bool:
        return bool(self.session.status()["active"])

    def saved(self, fresh: bool = False) -> Dict[str, Any]:
        """The saved setup, checked against today's camera calibration. Display and start conditions only."""
        at, view = self._saved
        if view and not fresh and time.monotonic() - at < 3.0:
            return view
        try:
            p = self.session.verified_profile()
            view = {"state": "valid", "created": p["created_ns"] / 1e9, "normal_mm": p["normal_display_mm"],
                    "low_mm": p["low_display_mm"], "normal_table_mm": p["normal"]["table_mm"]["median"],
                    "low_table_mm": p["low"]["table_mm"]["median"], "reason": ""}
        except DeskError as exc:
            there = (self.session.root / "profile.json").exists()
            view = {"state": "invalid" if there else "missing", "reason": str(exc)}
        except Exception as exc:  # noqa: BLE001 - an unreadable record is not a record
            view = {"state": "invalid", "reason": f"The saved setup cannot be read ({type(exc).__name__})"}
        self._saved = (time.monotonic(), view)
        return view

    def view(self) -> Dict[str, Any]:
        with self.lock:
            session, run, stage, pending, note = self.session, self.run, self.stage, self.pending, self.note
        s = dict(session.status())
        if pending and s["active"]:
            s["state"] = "capturing"
        if s["active"]:
            saved = {"state": "running", "reason": "A new setup is running"}
        else:
            saved = self.saved()
        return {**s, "error": note or s.get("error"), "run": run,
                "stage": stage if s["active"] else "", "saved": saved,
                "blocked": "" if s["active"] else self.blocked()}

    # -- conditions ------------------------------------------------------------------
    def blocked(self) -> str:
        """Why a setup cannot start or go on now, with what to do. Empty if it can."""
        real = self.eng.real
        if real.state.get("latch"):
            if getattr(self.eng, "desk_only", False):
                return "Close setup. Use Clear the open Stop only after checking that arm power is off and both arms hang empty"
            return "The last Stop is not confirmed. Press STOP ARM and wait for the confirmation first"
        if real.active():
            return "The arm is in use. Wait until that run has ended"
        if getattr(self.eng, "desk_only", False) and self.eng.robot.status()["state"] != "off":
            return "The robot software must stay off for this camera check"
        if self.eng.services["camera"]["state"] != "ready":
            if getattr(self.eng, "desk_only", False):
                return "Start the camera and wait for a live picture before starting setup"
            return "The camera is not running. Press Load models and wait until Vision models is ready"
        age = self.eng.live_age()
        if age is None or age > 5.0:
            if getattr(self.eng, "desk_only", False):
                return "No live picture. Check the camera stream before starting setup"
            return "No live camera picture. Check that the Jetson is on, then press Load models"
        return ""

    def _start_blocked(self) -> str:
        if why := self.blocked():
            return why
        if self.eng.busy or not self.eng.jobs.empty():
            return "Studio is still working on the previous job. Wait until it has finished"
        if getattr(getattr(self.eng, "weight", None), "recovery", None):
            return "An object may still be held. Support it and use Unload first"
        if self.eng.robot.status(True)["state"] in ("starting", "stopping"):
            return "The robot software is starting or stopping. Wait until it is done"
        if getattr(self.eng, "desk_only", False) and (reason := power_off.look()):
            return reason
        try:
            self.no_job()
        except RuntimeError as exc:
            return str(exc)
        return ""

    def require(self) -> Optional[str]:
        """For an arm run that needs the saved setup: the reason it cannot be used, or None."""
        if self.active():
            return BUSY
        view = self.saved(fresh=True)
        if view["state"] == "valid":
            return None
        if view["state"] == "missing":
            return NEEDED
        return f"The saved desk setup cannot be used: {view['reason']}. Press Reinitialize desk"

    # -- the setup ---------------------------------------------------------------------
    def start(self, confirm: Any, epoch: Optional[int] = None) -> str:
        """Returns the page's token. ``epoch`` is the value the request saw on arrival: a later Stop wins."""
        if not isinstance(confirm, dict) or not all(confirm.get(k) is True for k in CONFIRM):
            raise DeskError("Confirm all three points first")
        seen = self.epoch if epoch is None else epoch
        if self.active():
            raise DeskError("Desk setup is already running")
        if why := self._start_blocked():            # may take seconds, so not under the lock the page view needs
            raise DeskError(why)
        with self.lock:
            if self.active():
                raise DeskError("Desk setup is already running")
            session = self.make()
            try:
                session.start()
            except OSError as exc:
                raise DeskError(f"The desk setup folder cannot be used: {exc.strerror or exc}") from exc
            self.session, self.pending, self.note = session, False, ""
            self.run, self.stage = secrets.token_hex(4), secrets.token_hex(8)
            self.token = f"{self.run}.{secrets.token_hex(16)}"
            self._saved = (0.0, {})
            token = self.token
            if self.epoch != seen:                  # Stop or Cancel came while this was starting
                session.cancel()
                raise DeskError("Stopped before the desk setup began")
        threading.Thread(target=self._watch, args=(session,), daemon=True, name="desk-watch").start()
        self.eng.log("[desk] setup started, camera only")
        return token

    def capture(self, token: Any, stage: Any, height_mm: Any) -> None:
        """Accept one measurement. It runs on its own thread, the result is in ``view()``."""
        with self.lock:
            session, s = self.session, self.session.status()
            if not s["active"]:
                raise DeskError("This desk setup has ended. Start it again")
            if not isinstance(token, str) or not secrets.compare_digest(token.encode(), self.token.encode()):
                raise DeskError("This desk setup was started in another window. Continue there, or cancel it")
            if self.pending or s["state"] != "waiting":
                raise DeskError("A desk measurement is already running")
            if stage != self.stage or type(height_mm) not in (int, float) or height_mm != s["next_height_mm"]:
                raise DeskError("This page was out of date. Check the height it shows now and press again")
            if why := self.blocked():
                raise DeskError(why)
            self.pending = True
        threading.Thread(target=self._measure, args=(session, height_mm), daemon=True, name="desk-measure").start()

    def _measure(self, session: Any, height_mm: float) -> None:
        said = f"{height_mm:.0f} mm measured"
        try:
            session.capture(height_mm)
        except Exception as exc:  # noqa: BLE001 - the session keeps the reason for the page
            said = f"{height_mm:.0f} mm not accepted: {exc}"
        with self.lock:
            if self.session is not session:
                return
            self.pending, self.stage, self._saved = False, secrets.token_hex(8), (0.0, {})
        self.eng.log("[desk] " + said)

    def cancel(self, why: str = "") -> bool:
        """End the setup now. Does not wait for the camera or for a request that is starting one."""
        self.epoch += 1
        session = self.session
        was = bool(session.status()["active"])
        session.cancel()
        if was:
            self.note, self._saved = why, (0.0, {})
            self.eng.log("[desk] setup cancelled" + (f": {why}" if why else ""))
        return was

    def _watch(self, session: Any) -> None:
        """The conditions must hold all the way through, not only at the start."""
        looked = time.monotonic()
        while session.status()["active"]:
            why = self.blocked()
            if not why and time.monotonic() - looked > JOBS_S:
                looked = time.monotonic()
                try:
                    self.no_job()
                except RuntimeError as exc:
                    why = str(exc)
            if why:
                if self.session is session:
                    self.cancel(why)
                session.cancel()
                return
            time.sleep(WATCH_S)
