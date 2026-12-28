"""Studio weight sessions. Only RealPick may launch a supervised motion script."""
from __future__ import annotations

import json
import os
from pathlib import Path
import threading
import time
from uuid import uuid4

import numpy as np

from pipeline.held_weight import held_weight, unavailable
from pipeline.pick_target import object_name, valid_held
from pipeline.pickup_guard import refusal
from pipeline.weight_calibration import Calibration
from pipeline.weight_feedback import passive
from scripts.weigh_object import OUT, load_tare, permitted
from studio.real_pick import dry_run_ok

DEMO = {
    "ok": ("level", 350, None), "empty": ("level", 0, None),
    "too light to weigh": ("level", 5, None), "heavy": ("down", 1400, None),
    "too heavy": ("down", 2300, None), "quick": ("level", 400, None),
    "slipping": ("level", 250, "slipping"), "moving": ("level", 250, "moving"),
    "warm": ("level", 250, "warm"), "frozen": ("level", 250, "frozen"),
    "disagree": ("level", 250, "disagree"), "old reading": ("level", 250, "old"),
}
RELEASE_CONFIRM = ("stationary", "support")


class Weights:
    def __init__(self, eng, demo=False, root=OUT):
        self.eng = eng
        self.demo = demo
        self.lock = threading.RLock()
        self.root = Path(root) / "demo" / uuid4().hex if demo else Path(root)
        self.recovery_path = self.root / "recovery.json"
        self.cal = Calibration(self.root, "left")
        self.session = self.root / "sessions" / uuid4().hex
        self.empty = None
        self.last = None
        self.can_release = False
        self.request = None
        self.scene = "ok"
        self.weighed = None
        self.cache = None
        self.recovery = None if demo else self._read_recovery()
        if demo:
            self.simulate("ok")

    # -- safe recovery state: never geometry, never automatic release -------------
    def _read_recovery(self):
        try:
            raw = json.loads(self.recovery_path.read_text())
            if (isinstance(raw, dict) and raw.get("active") is True and isinstance(raw.get("name"), str)
                    and isinstance(raw.get("why"), str) and np.isfinite(float(raw.get("at")))):
                return raw
        except (OSError, ValueError, TypeError):
            pass
        return None

    def _write_recovery(self):
        if self.demo:
            return
        if self.recovery is None:
            try:
                self.recovery_path.unlink()
            except FileNotFoundError:
                pass
            return
        self.root.mkdir(parents=True, exist_ok=True)
        tmp = self.recovery_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.recovery, allow_nan=False))
        tmp.replace(self.recovery_path)

    def _enter_recovery(self, name, why):
        """The hand may hold an object: only a separately confirmed, supported unload may open it."""
        if self.demo:
            return
        self.recovery = {"active": True, "name": str(name or "object"), "why": str(why), "at": time.time()}
        self._write_recovery()

    def _clear_recovery(self):
        self.recovery = None
        self._write_recovery()

    def note_go(self, mode):
        """Called when a full pickup sends its first GO, before any motion."""
        if self.demo or mode != "full":
            return
        with self.lock:
            name = getattr(self.eng.real, "name", None) or self.eng.real.state.get("name") or "object"
            self._enter_recovery(name, "pickup GO sent; the hand may hold the object")

    def note_real(self, mode):
        """Called after a full pickup run. An interrupted or finished pickup leaves the hand possibly held."""
        if self.demo or mode != "full":
            return
        with self.lock:
            st = self.eng.real.state
            phase = st.get("phase")
            if st.get("raised") and phase in ("done", "failed", "stopped"):
                why = ("pickup finished; the hand may hold the object, so unload before anything else"
                       if phase == "done" else
                       f"pickup ended as {phase}; the hand may hold the object. Support it before unloading")
                self._enter_recovery(st.get("name") or "object", why)

    def simulate(self, scene):
        from pipeline.weight_sim import Arm
        if scene == "weighed":
            if not self.weighed:
                raise ValueError("Simulate a weighing first")
            pose, grams = self.weighed
            r = Arm().weigh(pose, grams, fit=self.cal.fit(pose))
            self.scene, self.cache = scene, r
            return
        if scene == "robot off":
            r = unavailable(scene, "The arm is off. No live motor feedback")
        elif scene == "no reading":
            r = unavailable(scene, "Waiting for a complete set of motor readings")
        elif scene in DEMO:
            pose, g, fault = DEMO[scene]
            r = Arm().weigh(pose, g, fault=fault, fit=self.cal.fit(pose), precise=scene != "quick")
        else:
            raise ValueError("Unknown simulation")
        self.scene, self.cache = scene, r

    def quick(self):
        if self.demo:
            return self.cache
        if self.eng.robot.status()["state"] != "on":
            self.empty = None
            return unavailable("robot off", "The arm is off. No live motor feedback")
        if os.environ.get("OPENARM_NO_MOTION"):
            return unavailable("no reading", "Offline mode. Motor input disabled")
        if self.cache and time.monotonic() - self.cache[0] < .8:
            return self.cache[1]
        try:
            s = passive("left")
            if s is None:
                return unavailable("no reading", "No motor feedback")
            if self.empty and any(np.max(s.temperature-r.temperature) > 10
                                  for pair in self.empty.values() for r in pair):
                return unavailable("unreliable", "Motor warmed by over 10 °C. Repeat the empty reading")
            model = self.eng.models["left"]
            pose = "down" if model.tcp_pose(s.q)[2, 2] < -.90 else "level"
            # No command or direction is available from passive frames. Never subtract
            # an empty reading from an arbitrary pose or apply a precise calibration.
            r = held_weight(model, s, pose=pose, holding=.003 < s.finger < .040)
            self.cache = (s.stamp, r)
            return r
        except (OSError, ValueError) as exc:
            return unavailable("old reading" if "Old" in str(exc) else "unreliable", str(exc))

    def view(self):
        with self.lock:
            r = self.quick()
            pose = (self.cal.pending or self.last or r).get("pose", "level")
            return dict(reading=r, last=self.last, empty=self.empty is not None,
                        cal=self.cal.view(pose), pose=pose, demo=self.demo,
                        scene=self.scene if self.demo else None,
                        enabled=self.demo or permitted(),
                        can_release=self.can_release or bool(self.recovery),
                        recovery=None if self.demo else self.recovery,
                        pickup_locked=bool(refusal()), busy=self.eng.real.active())

    def change(self, data):
        with self.lock:
            a = data.get("action")
            if self.eng.real.active() or self.request:
                raise ValueError("Finish the current move first")
            if a == "enter":
                self.cal.enter(data.get("id"), data.get("grams"))
            elif a == "discard":
                if not self.cal.pending or data.get("id") != self.cal.pending["id"]:
                    raise ValueError("Check the locked reading")
                self.cal.pending = None
            elif a in ("undo", "apply", "remove"):
                self.cal.edit(a, data.get("revision"), data.get("id"))
                if self.demo:
                    self.simulate(self.scene)
            elif a == "scene" and self.demo:
                self.simulate(data.get("scene"))
            elif a == "empty" and self.demo:
                self.empty = {}
                self.simulate("empty")
            elif a == "weigh" and self.demo:
                if self.empty is None:
                    raise ValueError("Take the empty reading first")
                g = data.get("grams")
                if type(g) not in (int, float) or not 0 < g <= 2000:
                    raise ValueError("Choose a simulated object of 1 to 2,000 g")
                from pipeline.weight_sim import Arm
                pose = "level" if g <= 800 else "down"
                result = Arm().weigh(pose, g, fit=self.cal.fit(pose))
                self.record(result, data.get("name"))
                self.weighed, self.cache, self.scene = (pose, g), result, "weighed"
            else:
                raise ValueError("Unknown weight action")

    def record(self, result, name):
        if result["state"] in ("ok", "heavy", "too light to weigh") and result.get("precise"):
            self.cal.lock(result, name)
        self.last = dict(result, name=name, at=time.time())

    def prepare(self, step, prompt, release_confirm=None):
        """Everything except the object name and step is selected by the server."""
        with self.lock:
            if self.demo or not permitted():
                raise ValueError("Supervised weighing is disabled")
            if self.request or self.eng.real.active():
                raise ValueError("A weighing is in progress")
            if step not in ("empty", "hand", "pickup", "release"):
                raise ValueError("Choose a weighing step")
            if self.eng.robot.status(True)["state"] != "on":
                self.empty = None
                raise ValueError("Start the robot separately before weighing")
            if step != "release" and self.cal.pending:
                raise ValueError("Finish the locked scale reading")
            if step == "release":
                if not (self.can_release or self.recovery):
                    raise ValueError("No weighing to unload")
                if (not isinstance(release_confirm, dict)
                        or not all(release_confirm.get(k) is True for k in RELEASE_CONFIRM)):
                    raise ValueError("Confirm that the arm is stationary and that the object is supported outside "
                                     "its reach before unloading")
            elif self.recovery and step != "pickup":
                # The hand may still hold something. Do not start a new pose or empty check.
                # Weighing after a completed pickup is allowed only through the verified
                # target-bound record checked below; a failed pickup has no such state.
                raise ValueError("An object may still be held. Support it and use Unload first")
            if step in ("hand", "pickup") and self.empty is None:
                raise ValueError("Take an empty reading first")
            name = object_name(prompt) if step in ("hand", "pickup") else (
                self.recovery["name"] if step == "release" and self.recovery else step)
            cfg = dict(mode=step, name=name, fit=self.cal.current["active"])
            if step == "pickup":
                if why := refusal():
                    raise ValueError(why)
                r = self.eng.real.state
                target, held = r.get("target"), r.get("held")
                if (r.get("mode") != "full" or r.get("phase") != "done" or not r.get("raised")
                        or r.get("name") != name or not valid_held(held, target, name)):
                    raise ValueError("A verified pickup of this confirmed object is required; "
                                     "the measured geometry must come from that pickup")
                # The envelope of the confirmed object from the actual pickup only. No dry-run
                # geometry, no other same-name object and no record from an earlier session.
                cfg["geometry"] = held
                cfg["expected_finger_m"] = held["finger_m"]
            if step == "empty":
                self.empty = None
            if step in ("hand", "pickup"):
                # Persist before motion: a stop, refusal, Studio crash or restart still leaves a
                # way to unload, but only with the explicit supported-unload confirmation.
                self._enter_recovery(name, f"weighing step '{step}' started; the hand may hold the object")
            self.session.mkdir(parents=True, exist_ok=True)
            (self.session / "request.json").write_text(json.dumps(cfg, allow_nan=False))
            self.request = cfg
            return name

    def run(self):
        real = self.eng.real
        try:
            step = self.request["mode"]
            if not permitted() or self.demo:
                raise ValueError("Supervised weighing is disabled")
            if not real.run("weigh", ["scripts/weigh_object.py", step, "--session", str(self.session)]):
                # Refusal or Stop: keep the recovery state so the object can be supported and unloaded.
                return
            with self.lock:
                if step == "empty":
                    self.empty = load_tare(self.session / "empty.json")
                    self.can_release = False
                    self._clear_recovery()
                elif step == "release":
                    if not getattr(real, "release_ok", False):
                        why = (self.recovery or {}).get("why", "the hand may hold the object")
                        self._enter_recovery(self.request["name"], why)
                        raise ValueError("Gripper opening was not confirmed. Keep supporting the object")
                    self.can_release = False
                    self._clear_recovery()
                    if isinstance(getattr(real, "state", None), dict):
                        real.state["held"] = None       # old envelope can never be reused for weighing
                        real.state["target"] = None
                else:
                    if not real.weigh_result:
                        why = (self.recovery or {}).get("why", "the hand may hold the object")
                        self._enter_recovery(self.request["name"], why)
                        raise ValueError("The weighing script returned no weight reading")
                    self.can_release = True
                    self._enter_recovery(self.request["name"],
                                         "weighed and still held; support the object before unloading")
                    self.record(real.weigh_result, self.request["name"])
        finally:
            with self.lock:
                self.request = None
