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
from pipeline.pick_target import object_name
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


class Weights:
    def __init__(self, eng, demo=False, root=OUT):
        self.eng = eng
        self.demo = demo
        self.lock = threading.RLock()
        self.root = Path(root) / "demo" / uuid4().hex if demo else Path(root)
        self.cal = Calibration(self.root, "left")
        self.session = self.root / "sessions" / uuid4().hex
        self.empty = None
        self.last = None
        self.can_release = False
        self.request = None
        self.scene = "ok"
        self.weighed = None
        self.cache = None
        if demo:
            self.simulate("ok")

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
                        enabled=self.demo or permitted(), can_release=self.can_release,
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

    def prepare(self, step, prompt):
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
            if step != "empty" and self.empty is None:
                raise ValueError("Take an empty reading first")
            if step == "release" and not self.can_release:
                raise ValueError("No weighing to unload")
            name = object_name(prompt) if step in ("hand", "pickup") else step
            cfg = dict(mode=step, name=name, fit=self.cal.current["active"])
            if step == "pickup":
                if why := refusal():
                    raise ValueError(why)
                r = self.eng.real.state
                run = self.eng.run
                if (r["mode"] != "full" or r["phase"] != "done" or not r["raised"] or
                        r["name"] != name or not dry_run_ok(run, name=name)["ok"] or not run.get("held_geometry")):
                    raise ValueError("A verified pickup with matching geometry is required")
                cfg["geometry"] = run["held_geometry"]
            if step == "empty":
                self.empty = None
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
                return
            with self.lock:
                if step == "empty":
                    self.empty = load_tare(self.session / "empty.json")
                    self.can_release = False
                elif step == "release":
                    self.can_release = False
                else:
                    if not real.weigh_result:
                        raise ValueError("The weighing script returned no weight reading")
                    self.can_release = True
                    self.record(real.weigh_result, self.request["name"])
        finally:
            with self.lock:
                self.request = None
