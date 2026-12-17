"""OpenArm calibration guide. Display and measurement only."""
from __future__ import annotations

from collections import deque
from datetime import datetime
import json
from pathlib import Path
import time

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDoubleSpinBox,
                               QFrame, QGridLayout, QHBoxLayout, QLabel,
                               QMainWindow, QProgressBar, QPushButton, QSlider,
                               QStackedWidget, QVBoxLayout, QWidget)

from . import zero_guide as guide
from .zero_reader import DEFAULT_IFACE, LimpReader
from .zero_view import ArmView

STYLE = """
QWidget {font: 14px 'DejaVu Sans'; color: #243b51;}
QMainWindow, QWidget#root {background: #eff3f7;}
QFrame#card {background: white; border: 1px solid #d7e2ea; border-radius: 12px;}
QPushButton, QComboBox, QDoubleSpinBox {
  background: white; border: 1px solid #c4d4e0; border-radius: 7px; padding: 8px 12px;}
QPushButton:hover {background: #e5f4f4;}
QPushButton[primary="true"] {background: #086c65; color: white; border-color: #086c65; font-weight: bold;}
QPushButton[primary="true"]:hover {background: #005954;}
QPushButton:disabled {background: #ebf0f5; border-color: #ebf0f5; color: #8595a5;}
QLabel[role="brand"] {font-size: 22px; font-weight: bold; color: #102c46;}
QLabel[role="title"] {font-size: 23px; font-weight: bold; color: #112d43;}
QLabel[role="body"] {font-size: 16px; color: #2c4257;}
QLabel[role="sub"] {font-size: 13px; color: #51677a;}
QLabel[role="tag"] {font-size: 12px; font-weight: bold; color: #07675e;}
QLabel[role="warn"] {font-size: 13px; background: #fff2dc; color: #754009; padding: 9px; border-radius: 7px;}
QLabel[role="info"] {font-size: 14px; background: #e8f6f3; color: #0e5f58; padding: 9px; border-radius: 7px;}
QProgressBar {background: #dfe9ef; border: none; border-radius: 4px; height: 8px; max-height: 8px;}
QProgressBar::chunk {background: #10988a; border-radius: 4px;}
QSlider::groove:horizontal {height: 5px; background: #d8e4ed; border-radius: 2px;}
QSlider::sub-page:horizontal {background: #159787;}
QSlider::handle:horizontal {width: 15px; margin: -5px 0; background: #087669; border-radius: 7px;}
QCheckBox {spacing: 8px; padding: 4px;}
"""


def label(text="", role="sub", *, wrap=True):
    w = QLabel(text)
    w.setTextFormat(Qt.TextFormat.PlainText)
    w.setWordWrap(wrap)
    w.setProperty("role", role)
    return w


def button(text, callback, primary=False):
    b = QPushButton(text)
    b.setProperty("primary", primary)
    b.clicked.connect(lambda checked=False: callback())
    return b


def row(layout, *widgets):
    bar = QHBoxLayout()
    for w in widgets:
        if w is None:
            bar.addStretch()
        else:
            bar.addWidget(w)
    layout.addLayout(bar)


def page(stack):
    w = QWidget()
    stack.addWidget(w)
    lay = QVBoxLayout(w)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(12)
    return lay


def stable(samples, now):
    """Require recent, sustained stillness on every channel, including between GUI polls."""
    if len(samples) < 6 or now-samples[-1][0] > .24 or samples[-1][0]-samples[0][0] < .55:
        return None
    if max(np.diff([stamp for stamp, q in samples])) > .25:
        return None
    q = np.array([q for stamp, q in samples])
    if np.max(np.ptp(q, axis=0)) > .35*guide.D:
        return None
    return np.median(q, axis=0)


class Window(QMainWindow):
    def __init__(self, side="left", measure=False, out=Path("outputs/zero_guide")):
        super().__init__()
        self.setWindowTitle("OpenArm V1  /  Zero checks and kinematics")
        self.resize(1176, 816)
        self.setStyleSheet(STYLE)
        self.measure, self.out = measure, out
        self.reader = None
        self.buffer = deque(maxlen=8)
        self.timer = QTimer(self)
        self.timer.setInterval(110)
        self.timer.timeout.connect(self.poll)
        self.animation = QTimer(self)
        self.animation.setInterval(55)
        self.animation.timeout.connect(self.tick)
        root = QWidget()
        root.setObjectName("root")
        self.setCentralWidget(root)
        main = QVBoxLayout(root)
        main.setContentsMargins(22, 18, 22, 16)
        main.setSpacing(14)
        self.side = QComboBox()
        self.side.addItems(["Left arm", "Right arm"])
        self.side.setCurrentIndex(0 if side == "left" else 1)
        self.side.setEnabled(not measure)
        self.tab = button("FK / IK lab", self.switch)
        self.badge = label("ENCODER CHECK" if measure else "OFFLINE PRACTICE", "tag", wrap=False)
        row(main, label("OpenArm  /  V1", "brand", wrap=False), None, self.badge, self.side, self.tab)
        middle = QHBoxLayout()
        main.addLayout(middle, 1)
        middle.setSpacing(16)
        left = QVBoxLayout()
        self.view = ArmView()
        left.addWidget(self.view, 1)
        viewmenu = QComboBox()
        viewmenu.addItems(["3D view", "Front", "Body side", "From above"])
        viewmenu.currentIndexChanged.connect(self.view.set_view)
        self.demo = button("Show movement", self.play)
        self.closeup = QCheckBox("Close-up")
        self.closeup.toggled.connect(self.view.set_focus)
        row(left, viewmenu, self.demo, self.closeup, None, label("X forward   Y left   Z up", wrap=False))
        middle.addLayout(left, 6)
        card = QFrame()
        card.setObjectName("card")
        panel = QVBoxLayout(card)
        panel.setContentsMargins(21, 18, 21, 18)
        panel.setSpacing(11)
        self.pages = QStackedWidget()
        panel.addWidget(self.pages)
        middle.addWidget(card, 5)
        self.setup_page()
        self.guide_page()
        self.summary_page()
        self.lab_page()
        self.notice = label("", "sub")
        self.notice.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        row(main, self.notice)
        self.side.currentIndexChanged.connect(self.reset)
        self.reset()

    def setup_page(self):
        lay = page(self.pages)
        lay.addWidget(label("01   /   PREPARATION", "tag"))
        lay.addWidget(label("Before you begin", "title"))
        self.setup_note = label("", "body")
        lay.addWidget(self.setup_note)
        self.checks = []
        for text in ("I verified the arm, bus and emergency stop.",
                     "Controllers are off. All motors are disabled.",
                     "The arm is supported and the gripper is empty.",
                     "A helper and a clear workspace are available."):
            check = QCheckBox(text)
            check.toggled.connect(self.allow_connect)
            self.checks.append(check)
            lay.addWidget(check)
        lay.addWidget(label("Keep clear of joint gaps. Stop if you feel resistance or cannot support the arm. "
                            "Never try to reach an example angle by force.", "warn"))
        self.connection = label("", "sub")
        lay.addWidget(self.connection)
        lay.addStretch()
        self.start = button("Connect to disabled encoders", self.connect, True)
        lay.addWidget(self.start)

    def guide_page(self):
        lay = page(self.pages)
        self.progress = QProgressBar()
        self.progress.setTextVisible(False)
        self.counter = label("", "tag")
        self.header = label("", "title")
        self.cue = label("", "body")
        self.ref = label("", "info")
        self.safe = label("", "warn")
        self.readout = label("", "sub")
        self.hint = label("", "sub")
        for w in (self.counter, self.progress, self.header, self.cue, self.ref,
                  self.readout, self.safe, self.hint):
            lay.addWidget(w)
        lay.addStretch()
        self.pause = button("Pause", self.disconnect)
        self.pause.setVisible(self.measure)
        self.save = button("Save progress", self.save_file)
        self.skip = button("Skip", lambda: self.advance(True))
        self.back = button("Back", self.previous)
        self.next = button("Record", self.advance, True)
        row(lay, self.pause, self.save, None, self.back, self.skip)
        lay.addWidget(self.next)

    def summary_page(self):
        lay = page(self.pages)
        self.title = label("", "title")
        self.results = label("", "body")
        self.explain = label("", "warn")
        for w in [self.title, self.results, self.explain]:
            lay.addWidget(w)
        lay.addStretch()
        self.retry = button("Review steps", self.previous)
        row(lay, self.retry, button("Save report", self.save_file, True))

    def lab_page(self):
        lay = page(self.pages)
        lay.addWidget(label("FORWARD KINEMATICS   /   ANGLES TO POSITION", "tag"))
        self.xyz = label("", "body")
        lay.addWidget(self.xyz)
        self.sliders, self.values = [], []
        grid = QGridLayout()
        for i, name in enumerate(guide.NAMES):
            slider = QSlider(Qt.Orientation.Horizontal)
            slider.valueChanged.connect(self.forward)
            self.sliders.append(slider)
            val = label("", "tag", wrap=False)
            val.setMinimumWidth(64)
            self.values.append(val)
            grid.addWidget(label(f"J{i+1}  {name}", wrap=False), i, 0)
            grid.addWidget(slider, i, 1)
            grid.addWidget(val, i, 2)
        grid.setColumnStretch(1, 1)
        lay.addLayout(grid)
        self.offsets = button("Compare readings", self.use_offsets)
        row(lay, button("Hanging pose", lambda: self.pose(guide.hanging(self.model))),
            self.offsets, None, button("Copy XYZ", self.copy_xyz))
        lay.addWidget(label("INVERSE KINEMATICS   /   POSITION TO ANGLES", "tag"))
        self.inputs = []
        for axis in "XYZ":
            spin = QDoubleSpinBox()
            spin.setDecimals(2)
            spin.setRange(-1600, 1600)
            spin.setPrefix(axis+"  ")
            spin.setSingleStep(5)
            spin.setMinimumWidth(108)
            self.inputs.append(spin)
        row(lay, *self.inputs)
        self.lock = QCheckBox("Keep hand orientation")
        row(lay, self.lock, None, button("Solve in mm", self.ik, True))
        self.answer = label("", "info")
        lay.addWidget(self.answer)
        lay.addWidget(button("Compare XYZ with a physical measurement", self.compare))
        lay.addStretch()
        lay.addWidget(label("Screen only. Arm angles respect configured limits. A pose can still hit the robot "
                            "or desk. The right arm's physical stops are unverified.", "warn"))

    def reset(self):
        self.animation.stop()
        self.model = guide.load_model(["left", "right"][self.side.currentIndex()])
        self.closeup.setChecked(False)
        self.view.arm(self.model)
        self.rows = guide.steps(self.model)
        self.examples = guide.example(self.model)
        self.data, self.index, self.summary = {}, 0, None
        self.path = None
        self.lab = False
        self.bounds = guide.limits(self.model)
        for slider, a, b in zip(self.sliders, *self.bounds):
            slider.blockSignals(True)
            slider.setRange(int(np.ceil(a*1800/np.pi)), int(np.floor(b*1800/np.pi)))
            slider.blockSignals(False)
        self.lab_q = guide.hanging(self.model)
        self.tab.setText("FK / IK lab")
        self.progress.setRange(0, len(self.rows))
        self.iface = DEFAULT_IFACE[self.model.arm]
        self.setup_note.setText(f"Robot {self.model.arm} arm on {self.iface}. This mode requests motor status. "
                                "It cannot move the robot or change motor zeros.")
        self.notice.setText("No camera or motion commands.   •   The robot's left is on your right when you face it.")
        self.show_step()

    def allow_connect(self):
        self.start.setEnabled(all(w.isChecked() for w in self.checks))

    def connect(self):
        if not self.measure or self.reader or not all(w.isChecked() for w in self.checks):
            return
        try:
            self.reader = LimpReader(self.iface)
            self.reader.read()
        except Exception as error:
            self.disconnect(str(error))
            return
        self.show_step()
        self.timer.start()

    def disconnect(self, reason="Paused. Confirm the checklist before reconnecting."):
        self.timer.stop()
        self.buffer.clear()
        if self.reader is not None:
            self.reader.close()
            self.reader = None
        for check in self.checks:
            check.setChecked(False)
        self.connection.setText(reason)
        self.show_step()

    def poll(self):
        try:
            q = guide.angles(self.reader.read())
            t = time.monotonic()
            self.buffer.append((t, q))
            if not self.animation.isActive():
                self.preview(q)
            self.readout.setText("Encoders (°)    "+"   ".join(f"{v:+.1f}" for v in np.degrees(q)))
            value = stable(self.buffer, t)
            issue = "Hold still for a second." if value is None else guide.sample_problem(
                self.rows[self.index], value, self.data, self.model)
            self.hint.setText(issue or "Steady. Record this reading when ready.")
            self.next.setEnabled(not issue and not self.animation.isActive())
        except Exception as error:
            self.disconnect(f"Reading stopped. {error}")

    def show_step(self):
        self.animation.stop()
        self.demo.setText("Show movement")
        self.buffer.clear()
        self.demo.setEnabled(False)
        self.closeup.setEnabled(self.index < len(self.rows) and (not self.measure or self.reader is not None))
        self.tab.setEnabled(self.reader is None)
        if self.index == len(self.rows):
            self.timer.stop()
            if self.reader is not None:
                self.reader.close()
                self.reader = None
            self.tab.setEnabled(True)
            self.pages.setCurrentIndex(2)
            self.view.show_pose(self.rows[-1].target, status="Rest reference")
            self.render_summary()
            return
        if self.measure and self.reader is None:
            self.pages.setCurrentIndex(0)
            self.view.show_pose(guide.hanging(self.model), status="Offline display pose")
            self.allow_connect()
            return
        self.pages.setCurrentIndex(1)
        r = self.rows[self.index]
        self.demo.setEnabled(self.index > 0 and not (r.kind == "finish" and "unback" not in self.data))
        self.progress.setValue(self.index+1)
        self.counter.setText(f"STEP {self.index+1:02} OF {len(self.rows)}     /     J{r.joint}   "
                             f"{guide.NAMES[r.joint-1].upper()}")
        self.header.setText(r.title)
        self.cue.setText(r.cue)
        degrees = np.degrees(r.target)
        self.ref.setText(f"Model example    J{r.joint}   {degrees[r.joint-1]:+.1f}°\n"
                         + ("The hanging shoulder is away from encoder zero." if r.kind == "base" else
                            "Use the picture for direction. Never chase a number."))
        self.safe.setText("Support the arm. Stop if the path is obstructed. Skip uncertain checks." if self.measure
                          else "Practice uses synthetic readings. Keep the real robot still. No hardware is connected.")
        self.hint.setText("Waiting for fresh status." if self.measure else
                          "Watch the example and step through at your own pace.")
        self.readout.setText("Waiting for encoders…" if self.measure else
                             "Example (°)    "+"   ".join(f"{v:+.1f}" for v in degrees))
        self.back.setEnabled(self.index > 0)
        self.next.setEnabled(not self.measure)
        self.next.setText("Record steady reading" if self.measure else "Next example")
        self.preview()

    def preview(self, actual=None, fraction=1.):
        step = self.rows[self.index]
        origin = self.rows[self.index-1].target if self.index else None
        if step.kind == "finish" and "unback" not in self.data:
            origin = None
        q = step.target if origin is None else origin+(step.target-origin)*fraction
        self.view.show_pose(q, start=origin, joint=step.joint, actual=actual,
                            status="Robot coordinates   /   Hold and compare" if self.measure
                            else "Robot coordinates   /   Practice")

    def play(self):
        if self.animation.isActive():
            self.animation.stop()
            self.demo.setText("Show movement")
            self.preview()
        elif self.demo.isEnabled() and self.index and self.index < len(self.rows):
            self.begin = time.monotonic()
            self.demo.setText("Show end pose")
            self.animation.start()

    def tick(self):
        elapsed = min(1., (time.monotonic()-self.begin)/2.5)
        if elapsed >= 1:
            self.animation.stop()
            self.demo.setText("Show movement")
        self.preview(fraction=(1-np.cos(elapsed*np.pi))/2)

    def advance(self, skip=False):
        if self.pages.currentIndex() != 1:
            return
        r = self.rows[self.index]
        if not skip:
            if self.measure:
                if not self.reader or self.animation.isActive():
                    return
                q = stable(self.buffer, time.monotonic())
                if q is None or guide.sample_problem(r, q, self.data, self.model):
                    return
                try:
                    fresh = guide.angles(self.reader.read())
                except Exception as exc:
                    self.disconnect(f"Reading stopped. {exc}")
                    return
                if np.max(abs(q - fresh)) > .35*guide.D:
                    self.buffer.clear()
                    self.next.setEnabled(False)
                    self.hint.setText("Hold still for another second.")
                    return
                if guide.sample_problem(r, fresh, self.data, self.model):
                    self.buffer.clear()
                    self.next.setEnabled(False)
                    self.hint.setText("The last reading changed. Check the pose and hold still.")
                    return
                self.data[r.key] = q.tolist()
            else:
                self.data[r.key] = self.examples[r.key]
        self.index += 1
        if skip and r.key in ("out", "back"):
            # A skipped clearance check excludes all wrist movements.
            self.index = len(self.rows)-1
        self.show_step()
        if self.measure:
            self.save_file()

    def previous(self):
        if self.index:
            self.index -= 1
            if self.rows[self.index].key == "unback" and "back" not in self.data:
                key = "out" if "out" not in self.data else "back"
                self.index = next(i for i, r in enumerate(self.rows) if r.key == key)
            self.summary = None
            self.data.pop(self.rows[self.index].key, None)
            if self.measure and self.path:
                self.save_file()
            if self.measure and not self.reader:
                for box in self.checks:
                    box.setChecked(False)
            self.show_step()

    def calculate(self):
        return guide.report(self.model, self.data, practice=not self.measure, source_hash=self.model.guide_hash)

    def render_summary(self):
        self.summary = r = self.calculate()
        self.title.setText({"MEASURED": "Readings collected", "PRACTICE": "Practice complete",
                            "REVIEW": "Review the readings", "INCOMPLETE": "Checks incomplete"}[r["status"]])
        lines = [f"{len(self.data)} of {len(self.rows)} readings   ·   {self.model.arm} arm"]
        for joint, v in r["estimates_deg"].items():
            desc = f"{v:+.2f}°" if v is not None else "unresolved"
            lines.append(f"{joint}    {guide.NAMES[int(joint[1:])-1]}     {desc}")
        self.results.setText("\n\n".join(lines))
        self.explain.setText("\n".join(r["issues"][:3]) if r["issues"] else (
            "These are synthetic results. Use measurement mode for a real check." if not self.measure
            else "These estimates can be compared in the offline lab. Verify independently before use. "
                 "No encoder, controller or URDF settings were changed."))

    def save_file(self):
        try:
            if self.path is None:
                self.out.mkdir(parents=True, exist_ok=True)
                kind = "readings" if self.measure else "practice"
                self.path = self.out / (datetime.now().strftime("%Y%m%d_%H%M%S_%f")+
                                        f"_{self.model.arm}_{kind}.json")
            result = self.summary or self.calculate()
            tmp = self.path.with_suffix(".partial")
            tmp.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
            tmp.replace(self.path)
            self.notice.setText(f"Saved  {self.path}")
        except (ValueError, OSError) as exc:
            self.notice.setText(f"Could not save. {exc}")

    def switch(self):
        self.animation.stop()
        if self.reader:
            return
        self.lab = not self.lab
        self.tab.setText("Zero guide" if self.lab else "FK / IK lab")
        if not self.lab:
            self.show_step()
            return
        self.closeup.setEnabled(False)
        self.pages.setCurrentIndex(3)
        self.offsets.setVisible(bool(self.summary and self.summary["software_offset_rad"] is not None))
        self.demo.setEnabled(False)
        self.pose(self.lab_q)
        self.copy_xyz()

    def pose(self, q):
        for slider, v in zip(self.sliders, q):
            slider.blockSignals(True)
            slider.setValue(round(float(np.degrees(v))*10))
            slider.blockSignals(False)
        self.lab_q = np.clip(q, *self.bounds)
        self.forward(use_sliders=False)

    def forward(self, *args, use_sliders=True):
        if use_sliders:
            self.lab_q = np.array([v.value() for v in self.sliders])*guide.D/10
        for w, value in zip(self.values, np.degrees(self.lab_q)):
            w.setText(f"{value:+.1f}°")
        xyz = self.model.tcp_pose(self.lab_q)[:3, 3]*1000
        self.xyz.setText("TCP   "+"   ".join(f"{a} {v:.2f}" for a, v in zip("XYZ", xyz))+"  mm")
        self.view.show_pose(self.lab_q, status="TCP = gripper centre   /   Offline")
        self.answer.setText("Move a slider, then copy the gripper position or enter a target in millimetres.")

    def copy_xyz(self):
        for spin, value in zip(self.inputs, self.model.tcp_pose(self.view.target)[:3, 3]*1000):
            spin.setValue(float(value))

    def compare(self):
        difference = np.array([v.value() for v in self.inputs])-self.model.tcp_pose(self.view.target)[:3, 3]*1000
        self.answer.setText("Measured minus model in mm   "
                            + "   ".join(f"{axis} {x:+.1f}" for axis, x in zip("XYZ", difference))
                            + f"\nDistance   {np.linalg.norm(difference):.2f} mm")

    def ik(self):
        target = np.array([v.value() for v in self.inputs])
        q = guide.inverse(self.model, self.lab_q, target, lock_orientation=self.lock.isChecked())
        if q is None:
            self.answer.setText("No solution found within limits. Try a closer target or free the orientation.")
            return
        self.pose(q)
        residual = np.linalg.norm(self.model.tcp_pose(q)[:3, 3]*1000-target)
        self.answer.setText(f"FK checks this solution to {residual:.3f} mm in the model. Physical accuracy is unknown.")

    def use_offsets(self):
        q = np.asarray(self.data["finish"])
        corrected = q - self.summary["software_offset_rad"]
        shift = np.linalg.norm(self.model.tcp_pose(corrected)[:3, 3]-self.model.tcp_pose(q)[:3, 3])*1000
        self.view.show_pose(corrected, actual=q, status="Estimated reference   /   Offline only")
        xyz = self.model.tcp_pose(corrected)[:3, 3]*1000
        self.xyz.setText("Estimate   "+"   ".join(f"{a} {v:.1f}" for a, v in zip("XYZ", xyz))+"  mm")
        self.answer.setText(f"Final sample only. Corrected vs raw gripper position differs by {shift:.2f} mm. "
                            "Sliders retain the simulated pose. No offsets applied outside this preview.")

    def closeEvent(self, event):
        self.timer.stop()
        self.animation.stop()
        if self.reader is not None:
            self.reader.close()
            self.reader = None
        event.accept()


def run(side, measure, out):
    app = QApplication.instance() or QApplication([])
    window = Window(side, measure, out)
    window.show()
    return app.exec()
