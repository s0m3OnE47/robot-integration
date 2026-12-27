"""OpenArm calibration guide. Display and measurement only."""
from __future__ import annotations

from collections import deque
from datetime import datetime
import json
import re
from pathlib import Path
import time

import numpy as np
from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor, QKeySequence, QPainter, QPalette, QPen, QShortcut
from PySide6.QtWidgets import (QListView, QScrollArea, QSizePolicy, QApplication, QCheckBox, QComboBox, QDoubleSpinBox,
                               QFrame, QGridLayout, QHBoxLayout, QLabel,
                               QMainWindow, QProgressBar, QPushButton, QSlider,
                               QStackedWidget, QVBoxLayout, QWidget)

from . import arm_release, zero_guide as guide
from .zero_reader import DEFAULT_IFACE, LimpReader
from .zero_view import ArmView


LOCATIONS = (
    "J1 sits against the stand, inside the outer shoulder motor.",
    "J2 is the outer shoulder motor. Its lower cover moves with the arm.",
    "J3 sits just below the shoulder. Use a tape mark on the upper arm to see the twist.",
    "J4 is centred on the elbow hinge. Keep the upper arm still.",
    "J5 sits below the elbow. Use a tape mark on the forearm to see the twist.",
    "J6 sits above the wrist. Its linkage tips the hand at the lower pivot.",
    "J7 sits at the wrist hinge, immediately above the gripper motor.",
    "J8 sits in the palm housing. Both fingers travel together in opposite directions.",
)

STYLE = """
QWidget {font: @14px 'DejaVu Sans'; color: #18344b; selection-color: white; selection-background-color: #096c69;}
QToolTip {background: #ffffff; color: #16364d; padding: 4px; border: 1px solid #96aebf;}
QScrollArea, QScrollArea > QWidget > QWidget {border: none; background: white;}
QComboBox, QDoubleSpinBox {color: #142f44; background: white;}
QListView, QComboBox QAbstractItemView {color: #172f46; background: white;
    outline: none; border: 1px solid #c1d1df; selection-background-color: #096c69; selection-color: white;}
QListView::item {padding: 6px 8px; background: white; color: #18344b;}
QListView::item:hover {background: #dcf1f1; color: #103b40;}
QListView::item:selected {background: #086963; color: white;}
QComboBox::drop-down {border: none; width: 22px;}
QComboBox {padding-right: 21px;}
QPushButton[jump="true"] {padding: 6px 3px; font-weight: bold; color: #28465e;}
QPushButton[jump="true"]:checked {color: #963b06; background: #fff1e3; border: 1px solid #d78246;}
QComboBox:disabled {color: #355268; background: #e4edf5;}
QCheckBox:disabled {color: #586f81;}
QCheckBox::indicator {width: @19px; height: @19px;}
QPushButton:focus, QComboBox:focus, QDoubleSpinBox:focus {border-color: #07837b;}
QPushButton[primary="true"]:disabled {background: #e6eef4; color: #516575; border-color: #d6e1e9;}
QMainWindow, QWidget#root {background: #eff3f7;}
QFrame#card {background: white; border: 1px solid #d7e2ea; border-radius: 12px;}
QPushButton, QComboBox, QDoubleSpinBox {
  background: white; border: 1px solid #c4d4e0; border-radius: 7px; padding: 7px 10px;}
QPushButton:hover {background: #e5f4f4;}
QPushButton[primary="true"] {background: #086c65; color: white; border-color: #086c65; font-weight: bold;}
QPushButton[primary="true"]:hover {background: #005954;}
QPushButton:disabled {background: #ebf0f5; border-color: #ebf0f5; color: #8595a5;}
QLabel[role="brand"] {font-size: @22px; font-weight: bold; color: #102c46;}
QLabel[role="title"] {font-size: @23px; font-weight: bold; color: #112d43;}
QLabel[role="body"] {font-size: @16px; color: #2c4257;}
QLabel[role="sub"] {font-size: @13px; color: #51677a;}
QLabel[role="tag"] {font-size: @12px; font-weight: bold; color: #07675e;}
QLabel[role="warn"] {font-size: @13px; background: #fff2dc; color: #754009; padding: 9px; border-radius: 7px;}
QLabel[role="info"] {font-size: @14px; background: #e8f6f3; color: #0e5f58; padding: 9px; border-radius: 7px;}
QLabel[role="hint"] {font-size: @17px; font-weight: bold; color: #112d43;}
QProgressBar {background: #dfe9ef; border: none; border-radius: 4px; height: 8px; max-height: 8px;}
QProgressBar::chunk {background: #10988a; border-radius: 4px;}
QSlider::groove:horizontal {height: 5px; background: #d8e4ed; border-radius: 2px;}
QSlider::sub-page:horizontal {background: #159787;}
QSlider::handle:horizontal {width: 15px; margin: -5px 0; background: #087669; border-radius: 7px;}
QCheckBox {spacing: 8px; padding: 3px;}
"""


TEXT_SIZES = (1., 1.15, 1.3, 1.45, 1.6)          # Ctrl + and Ctrl - step through these
TEXT_SIZE = 1.3                                  # readable from beside the arm, away from the screen


def style(size):
    return re.sub(r"@(\d+)px", lambda m: f"{round(int(m[1])*size)}px", STYLE)


def set_light_palette():
    """Give native tick marks, spin buttons and detached popup windows a light base."""
    app = QApplication.instance()
    if app.style().objectName().lower() != "fusion":
        app.setStyle("Fusion")
    palette = app.style().standardPalette()
    for role, colour in {
        "Window": "#f0f5f8", "WindowText": "#18344b", "Base": "#ffffff",
        "AlternateBase": "#edf4f8", "Text": "#142f44", "Button": "#ffffff",
        "ButtonText": "#18344b", "Highlight": "#086963", "HighlightedText": "#ffffff",
        "ToolTipBase": "#ffffff", "ToolTipText": "#172f46", "PlaceholderText": "#52687b",
    }.items():
        palette.setColor(getattr(QPalette.ColorRole, role), QColor(colour))
    app.setPalette(palette)


class Choice(QComboBox):
    """Keep the menu affordance visible under native light and dark themes."""

    def paintEvent(self, event):
        super().paintEvent(event)
        with QPainter(self) as painter:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setPen(QPen(QColor("#31506a"), 1.8))
            x, y = self.width()-15, self.height()//2
            painter.drawLine(x-4, y-2, x, y+2)
            painter.drawLine(x, y+2, x+4, y-2)


def combo(items):
    w = Choice()
    w.setView(QListView())
    w.setMaxVisibleItems(10)
    w.addItems(items)
    return w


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
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setFrameShape(QFrame.Shape.NoFrame)
    w = QWidget()
    scroll.setWidget(w)
    stack.addWidget(scroll)
    lay = QVBoxLayout(w)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(10)
    return lay


def stable(samples, now, channels=slice(None)):
    """Require recent, sustained stillness, including between GUI polls.

    ``channels`` are the motors that must be still. An arm held by hand is never fully still.
    """
    if len(samples) < 6 or now-samples[-1][0] > .24 or samples[-1][0]-samples[0][0] < .55:
        return None
    if max(np.diff([stamp for stamp, q in samples])) > .25:
        return None
    try:
        q = np.array([guide.sample(q) for stamp, q in samples])
    except (TypeError, ValueError):
        return None
    if np.max(np.ptp(q, axis=0)[channels]) > .35*guide.D:
        return None
    return np.median(q, axis=0)


class Cleaner(QThread):
    """Stops leftover robot software and switches the bus on, without freezing the window."""
    said = Signal(str)
    ended = Signal(str)                          # empty: ready to connect

    def __init__(self, parent, iface, allow_stop):
        super().__init__(parent)
        self.job = iface, allow_stop

    def run(self):
        try:
            arm_release.prepare(*self.job, say=self.said.emit)
        except Exception as error:
            self.ended.emit(str(error) or type(error).__name__)
        else:
            self.ended.emit("")


class Window(QMainWindow):
    def __init__(self, side="left", measure=False, out=Path("outputs/zero_guide")):
        super().__init__()
        set_light_palette()
        self.setWindowTitle("OpenArm V1  /  Zero checks and kinematics")
        screen = self.screen().availableGeometry()
        self.resize(min(1600, screen.width()-30), min(1120, screen.height()-70))
        self.measure, self.out = measure, out
        self.reader = None
        self.cleaner = None
        self.todo = []
        self.watch = QTimer(self)
        self.watch.setInterval(2000)
        self.watch.timeout.connect(self.look)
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
        self.side = combo(["Left arm", "Right arm"])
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
        self.viewmenu = combo(["3D view", "Front", "Body side", "From above"])
        self.viewmenu.currentIndexChanged.connect(self.view.set_view)
        self.view.target_picked.connect(self.set_goal)
        self.demo = button("Show movement", self.play)
        self.closeup = QCheckBox("Close-up")
        self.closeup.toggled.connect(self.view.set_focus)
        self.axes = label("X forward    ·    Y left    ·    Z up", "tag", wrap=False)
        self.axes.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.axes.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        row(left, self.viewmenu, self.demo, self.closeup, self.axes)
        left.itemAt(1).layout().setStretch(3, 1)
        middle.addLayout(left, 6)
        card = QFrame()
        card.setObjectName("card")
        self.card = card
        panel = QVBoxLayout(card)
        panel.setContentsMargins(17, 15, 17, 15)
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
        self.set_text_size(TEXT_SIZE)
        for keys, step in (("Ctrl++", 1), ("Ctrl+=", 1), ("Ctrl+-", -1)):
            QShortcut(QKeySequence(keys), self, lambda step=step: self.change_text_size(step))
        self.reset()
        if measure:
            self.look()
            self.watch.start()

    def set_text_size(self, size):
        self.text_size = size
        self.setStyleSheet(style(size))
        self.view.set_text_size(size)
        self.card.setMinimumWidth(round(482*size))

    def change_text_size(self, step):
        n = TEXT_SIZES.index(self.text_size) + step
        if 0 <= n < len(TEXT_SIZES):
            self.set_text_size(TEXT_SIZES[n])

    def setup_page(self):
        lay = page(self.pages)
        lay.addWidget(label("01   /   PREPARATION", "tag"))
        lay.addWidget(label("Before you begin", "title"))
        self.setup_note = label("", "body")
        lay.addWidget(self.setup_note)
        self.checks = []
        for text in ("I verified the arm, bus and emergency stop.",
                     "Both arms hang or are held. They may go limp.",
                     "The arm is supported and the gripper is empty.",
                     "A helper and a clear workspace are available."):
            check = QCheckBox(text)
            check.toggled.connect(self.allow_connect)
            self.checks.append(check)
            lay.addWidget(check)
        lay.addWidget(label("Keep clear of joint gaps. Stop if you feel resistance or cannot support the arm. "
                            "Never try to reach an example angle by force.", "warn"))
        self.keep = QCheckBox()                  # readings of an unfinished session
        self.keep.setChecked(True)
        lay.addWidget(self.keep)
        lay.addStretch()
        self.connection = label("", "warn")             # next to the button: a refusal must not be missed
        self.connection.hide()
        lay.addWidget(self.connection)
        self.start = button("Connect to disabled encoders", self.connect, True)
        lay.addWidget(self.start)

    def guide_page(self):
        lay = page(self.pages)
        self.jump = combo([])
        self.jump.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.jump.setToolTip("Go to any step. Skipped steps stay unrecorded.")
        self.jump.activated.connect(self.jump_to)
        lay.addWidget(self.jump)
        self.progress = QProgressBar()
        self.progress.setTextVisible(False)
        self.counter = label("", "tag")
        self.header = label("", "title")
        self.cue = label("", "body")
        self.ref = label("", "info")
        self.safe = label("", "warn")
        self.readout = label("", "sub")
        self.hint = label("", "hint")
        for w in (self.counter, self.progress, self.header, self.cue, self.ref,
                  self.readout, self.safe, self.hint):
            lay.addWidget(w)
        self.by_motor = QWidget()
        picker = QVBoxLayout(self.by_motor)
        picker.setContentsMargins(0, 6, 0, 0)
        picker.addWidget(label("CHECK ANY MOTOR, IN ANY ORDER" if self.measure else "PRACTICE BY MOTOR", "tag"))
        self.motors = []
        for j, name in enumerate((*guide.NAMES, "Gripper"), 1):
            b = button(f"J{j}", lambda n=j: self.motor_example(n))
            b.setProperty("jump", True)
            b.setAccessibleName(f"Go to J{j} {name}")
            b.setCheckable(True)
            b.setToolTip(name)
            self.motors.append(b)
        row(picker, *self.motors)
        self.location = label("")
        picker.addWidget(self.location)
        self.stop_jump = button("Review both stops", self.endpoint_example)
        picker.addWidget(self.stop_jump)
        lay.addWidget(self.by_motor)
        self.confirm = QCheckBox()
        self.confirm.toggled.connect(self.confirm_changed)
        lay.addWidget(self.confirm)
        self.partial = button("Finish without fixture checks", self.finish_partial)
        lay.addWidget(self.partial)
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
        self.results = label("", "sub")
        self.table = QGridLayout()
        self.cells = []
        for col, heading in enumerate(["Joint", "Low", "High", "Offset"]):
            self.table.addWidget(label(heading, "tag", wrap=False), 0, col)
        for i, name in enumerate((*guide.NAMES, "Gripper")):
            self.table.addWidget(label(f"J{i+1}  {name}", wrap=False), i+1, 0)
            cells = [label("", "sub", wrap=False) for _ in range(3)]
            for k, cell in enumerate(cells):
                self.table.addWidget(cell, i+1, k+1)
            self.cells.append(cells)
        self.table.setVerticalSpacing(12)
        self.explain = label("", "warn")
        lay.addWidget(self.title)
        lay.addWidget(self.results)
        lay.addLayout(self.table)
        self.jaw_result = label("", "info")
        lay.addWidget(self.jaw_result)
        lay.addWidget(self.explain)
        lay.addStretch()
        self.retry = button("Review steps", self.previous)
        row(lay, self.retry, button("Save report", self.save_file, True))

    def lab_page(self):
        lay = page(self.pages)
        lay.setSpacing(7)
        lay.addWidget(label("GRIPPER CENTRE    /    BODY FRAME IN MM", "tag"))
        self.xyz = label("", "body")
        lay.addWidget(self.xyz)
        self.sliders, self.values = [], []
        grid = QGridLayout()
        grid.setVerticalSpacing(4)
        for i, name in enumerate(guide.NAMES):
            slider = QSlider(Qt.Orientation.Horizontal)
            slider.setAccessibleName(f"J{i+1} {name} degrees")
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
        self.offsets = button("Readings", self.use_offsets)
        self.undo = button("Undo solution", self.restore)
        row(lay, button("Hanging pose", self.reset_pose), self.offsets, None, self.undo)
        self.distance = label("", "tag", wrap=False)
        row(lay, label("IK TARGET    /    MM", "tag", wrap=False), None, self.distance)
        self.inputs, self.nudges = [], []
        axes = QGridLayout()
        axes.setVerticalSpacing(5)
        for i, (axis, minus, plus) in enumerate([("X", "Back", "Forward"),
                                                ("Y", "Right", "Left"), ("Z", "Down", "Up")]):
            spin = QDoubleSpinBox()
            spin.setDecimals(2)
            spin.setRange(-1600, 1600)
            spin.setSingleStep(10)
            spin.setButtonSymbols(QDoubleSpinBox.ButtonSymbols.NoButtons)
            spin.setAccessibleName(f"Target {axis} in millimetres")
            spin.setMinimumWidth(112)
            spin.valueChanged.connect(self.goal_changed)
            self.inputs.append(spin)
            axes.addWidget(label(axis, "tag", wrap=False), i, 0)
            axes.addWidget(spin, i, 1)
            decrease = button(f"−10  {minus}", spin.stepDown)
            increase = button(f"+10  {plus}", spin.stepUp)
            self.nudges.append((decrease, increase))
            axes.addWidget(decrease, i, 2)
            axes.addWidget(increase, i, 3)
        axes.setColumnStretch(1, 1)
        lay.addLayout(axes)
        self.lock = QCheckBox("Keep hand orientation")
        self.lock.toggled.connect(self.goal_changed)
        row(lay, self.lock, None, button("Use current", self.copy_xyz),
            button("Example", self.example_goal))
        self.solve = button("Solve target", self.ik, True)
        row(lay, self.solve, button("Compare measurement", self.compare))
        self.answer = label("", "info")
        lay.addWidget(self.answer)
        lay.addStretch()
        lay.addWidget(label("Screen only. Joint limits are checked. Collisions with the robot and desk "
                            "are not checked here.", "warn"))

    def reset(self):
        self.animation.stop()
        keep_lab = getattr(self, "lab", False)
        self.model = guide.load_model(["left", "right"][self.side.currentIndex()])
        self.closeup.setChecked(False)
        self.view.arm(self.model)
        self.rows = guide.steps(self.model)
        self.examples = guide.example(self.model)
        self.history, self.confirmed = [], set()
        self.jump.clear()
        for n, step in enumerate(self.rows, 1):
            self.jump.addItem(f"{n:02}   J{step.joint}    {step.title}")
        self.jump.view().setMinimumWidth(425)
        self.viewmenu.setCurrentIndex(0)
        self.data, self.index, self.summary = {}, 0, None
        self.path = None
        self.after_base = None
        self.lab = False
        self.old = guide.unfinished(self.model, Path(self.out)) if self.measure else None
        self.keep.setVisible(self.old is not None)
        if self.old:
            saved = datetime.fromtimestamp(self.old[0])
            day = "today" if saved.date() == datetime.now().date() else "yesterday"
            self.keep.setText(f"Continue from {saved:%H:%M} {day} ({len(self.old[1])} readings).")
            self.keep.setToolTip("Clear this if a motor zero was changed or a motor was moved on its mount since.")
        self.bounds = guide.limits(self.model)
        for slider, a, b in zip(self.sliders, *self.bounds):
            slider.blockSignals(True)
            slider.setRange(int(np.ceil(a*1800/np.pi)), int(np.floor(b*1800/np.pi)))
            slider.blockSignals(False)
        self.lab_q = guide.hanging(self.model)
        self.previous_q = None
        self.undo.setEnabled(False)
        self.lock.setChecked(False)
        self.tab.setText("FK / IK lab")
        self.axes.setVisible(self.width() >= 1200)
        self.progress.setRange(0, len(self.rows))
        self.iface = DEFAULT_IFACE[self.model.arm]
        self.setup_note.setText(f"Robot {self.model.arm} arm on {self.iface}. This mode requests motor status. "
                                "It cannot move the robot or change motor zeros.")
        self.notice.setText("No camera or motion commands.   •   The robot's left is on your right when you face it.")
        self.show_step()
        if keep_lab:
            self.switch()

    def allow_connect(self):
        self.start.setEnabled(self.cleaner is None and all(w.isChecked() for w in self.checks))

    def look(self):
        """Say on the button what a click will do first."""
        if self.reader or self.cleaner:
            return
        try:
            self.todo = arm_release.needs(self.iface)
        except Exception:                        # the connection itself still checks and explains
            self.todo = []
        self.start.setText("Stop the robot software and connect" if "stop" in self.todo else
                           "Switch on the arm connection and connect" if "can" in self.todo else
                           "Connect to disabled encoders")

    def connect(self):
        if not self.measure or self.reader or self.cleaner or not all(w.isChecked() for w in self.checks):
            return
        shown = self.todo                        # the user agreed to what the button said, not to more
        self.look()
        if not self.todo:
            self.open_reader()
            return
        self.cleaner = Cleaner(self, self.iface, "stop" in shown)
        self.cleaner.said.connect(self.progress_note)
        self.cleaner.ended.connect(self.cleaned)
        self.start.setEnabled(False)
        for check in self.checks:
            check.setEnabled(False)
        self.progress_note("Preparing the arm")
        self.cleaner.start()

    def progress_note(self, text):
        self.connection.setText(text+" ...")
        self.connection.show()

    def cleaned(self, problem):
        self.cleaner.wait()
        self.cleaner.deleteLater()
        self.cleaner = None
        for check in self.checks:
            check.setEnabled(True)
        if problem:
            self.disconnect(f"Not connected. {problem}\nThe boxes are cleared: check them again, then connect.")
            self.look()
        else:
            self.open_reader()

    def open_reader(self):
        try:
            self.reader = LimpReader(self.iface)
            guide.sample(self.reader.read_all())
        except Exception as error:
            self.disconnect(f"Not connected. {error}\nThe boxes are cleared: check them again, then connect.")
            return
        self.connection.hide()
        if self.old and self.keep.isChecked():
            _, self.data, self.confirmed = self.old
            self.index = self.unrecorded(0)
        self.old = None                          # decided once: a pause keeps this session
        self.keep.hide()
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
        self.connection.show()
        self.show_step()

    def confirm_changed(self, checked):
        if self.measure:
            # A checked box never substitutes for a fresh, stationary reading.
            self.next.setEnabled(False)

    def problem(self, q):
        return guide.sample_problem(self.rows[self.index], q, self.data, self.model,
                                    confirmed=self.confirm.isChecked())

    def poll(self):
        if self.reader is None:
            return
        try:
            q = guide.sample(self.reader.read_all())
            t = time.monotonic()
            self.buffer.append((t, q))
            if not self.animation.isActive():
                self.preview(q)
            self.readout.setText(self.readings(q, "Encoders"))
            value = stable(self.buffer, t, guide.channels(self.rows[self.index]))
            issue = f"Hold J{self.rows[self.index].joint} still for a second." if value is None else self.problem(value)
            if value is None:
                self.hint.setText(guide.live_hint(self.rows[self.index], q, self.model) or issue)
            else:
                self.hint.setText(issue or "Steady. Record this reading when ready.")
            self.next.setEnabled(not issue and not self.animation.isActive())
            if self.rows[self.index].kind == "finish":
                self.partial.setEnabled(self.next.isEnabled())
        except Exception as error:
            self.disconnect(f"Reading stopped. {error}")

    @staticmethod
    def readings(q, source):
        values = [f"J{i+1} {v:+.1f}°" for i, v in enumerate(np.degrees(q))]
        return source+"    "+"   ".join(values[:4])+"\n"+"   ".join(values[4:])

    def reference(self, r):
        if r.joint == 8:
            return ("J8 motor reference    " + f"{r.gripper_rad:+.4f} rad" +
                    "    ·    Empty jaws\nCheck the physical endpoint twice. Never force the fingers.")
        i = r.joint-1
        if r.kind in ("low", "high"):
            high = r.kind == "high"
            endpoint = guide.endpoint_references(self.model)[int(high)][i]
            source = "Prior left stop" if guide.known_stop(self.model, r.joint, high) else "Design reference"
            cap = self.bounds[int(high)][i]
            return (f"{source}  {np.degrees(endpoint):+.1f}°    ·    Operating limit  {np.degrees(cap):+.1f}°"
                    "\nUse the actual stop. An example angle cannot confirm it.")
        if r.fixture:
            mark = self.data.get(f"fixture{r.joint}") if self.measure and r.kind == "centre" else None
            if mark is not None:
                return (f"Your J{r.joint} mark    {np.degrees(mark[i]):+.1f}°    ·    Off the robot only"
                        "\nLine up the same tape mark, within 4°.")
            return (f"J{r.joint} reference mark    Example {np.degrees(r.target[i]):+.1f}°    ·    Off the robot only"
                    "\nAny angle works. Mark it, so you can return to it.")
        if r.kind == "base":
            return "Gravity reference   ·   Relaxed shoulder and straight elbow. Hanging differs from encoder zero."
        if r.kind == "finish":
            return "This last reading is only a record of the final pose. No motor is checked."
        before = (self.rows[self.index-1].target if r.start is None else r.start)[i]
        return (f"J{r.joint} example    {np.degrees(before):+.1f}°   →   {np.degrees(r.target[i]):+.1f}°"
                "\nFollow the direction. Never force the example angle.")

    def show_step(self):
        self.animation.stop()
        self.demo.setText("Show movement")
        self.demo.setVisible(True)
        self.closeup.setVisible(True)
        self.confirm.setChecked(False)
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
            self.closeup.setChecked(False)
            self.view.show_pose(guide.hanging(self.model), status="Offline display pose")
            self.render_summary()
            return
        if self.measure and self.reader is None:
            self.pages.setCurrentIndex(0)
            self.view.show_pose(guide.hanging(self.model), status="Offline display pose")
            self.allow_connect()
            return
        self.pages.setCurrentIndex(1)
        self.pages.currentWidget().verticalScrollBar().setValue(0)
        r = self.rows[self.index]
        self.jump.setCurrentIndex(self.index)
        self.demo.setEnabled(self.index > 0 and not r.fixture and r.kind != "finish")
        self.closeup.setEnabled(not r.fixture)
        self.closeup.setChecked(r.fixture or r.joint in (3, 5, 6, 7, 8))
        self.progress.setValue(self.index+1)
        name = (*guide.NAMES, "Gripper")[r.joint-1].upper()
        stage = "FIXTURE ONLY" if r.fixture else "IN PLACE"
        motor = "J1 AND J2" if r.kind == "base" else f"J{r.joint}   {name}"
        done = "     ·     RECORDED" if self.measure and r.key in self.data else ""
        self.counter.setText(f"{self.index+1:02} / {len(self.rows)}     {stage}     ·     {motor}{done}")
        self.header.setText(r.title)
        self.cue.setText(r.cue)
        self.ref.setText(self.reference(r))
        self.safe.setText(("Watch the hand near the desk and stand. The guide does not check for contact."
                           if r.joint in (6, 7) and not r.fixture else
                           "Support the arm. Stop if obstructed. Skip uncertain checks.") if self.measure
                          else "Practice uses simulated readings. Leave the real robot still.")
        self.hint.setText("Waiting for fresh status." if self.measure else
                          ("Review only. No mounted motion is shown for fixture checks." if r.fixture
                           else "Orange marks the motor. Teal shows the part to move."))
        self.readout.setText("Waiting for encoders…" if self.measure else
                             self.readings(self.examples[r.key], "Example"))
        self.confirm.setText(r.confirmation)
        self.confirm.setVisible(self.measure and bool(r.confirmation))
        self.confirm.setToolTip(r.confirmation)
        self.by_motor.setVisible(self.measure or not r.fixture)
        self.stop_jump.setVisible(not self.measure)
        chosen = r.joint if self.after_base is None else self.rows[self.after_base].joint
        for j, item in enumerate(self.motors, 1):
            item.setChecked(j == chosen)
            item.setText(f"J{j} ✓" if self.measure and self.recorded(j) else f"J{j}")
        self.location.setText(LOCATIONS[r.joint-1])
        self.location.setVisible(not r.fixture)
        suffix = "  ·  fixture only" if r.joint in guide.FIXTURE_JOINTS else ""
        if r.joint == 8:
            self.stop_jump.setText("Review open jaws" if r.key == "close8" else "Review closed jaws")
        elif r.kind in ("low", "high"):
            self.stop_jump.setText(f"Review the other J{r.joint} stop")
        else:
            self.stop_jump.setText(f"Review both J{r.joint} stops{suffix}")
        self.partial.setVisible(r.fixture or r.kind == "finish")
        self.partial.setEnabled(not self.measure or r.fixture)
        self.partial.setText("Finish without remaining fixture checks" if r.fixture
                             else "Skip fixtures and finish")
        self.back.setEnabled(bool(self.history))
        self.next.setEnabled(not self.measure)
        self.next.setText("Record steady reading" if self.measure else "Next example")
        if r.kind == "finish":
            self.next.setText("Record and review fixture steps" if self.measure else "Review fixture steps")
        elif self.index == len(self.rows)-1:
            self.next.setText("Record and show report" if self.measure else "Show report")
        self.preview()

    def preview(self, actual=None, fraction=1.):
        step = self.rows[self.index]
        origin = self.rows[self.index-1] if self.demo.isEnabled() else None
        start = None if origin is None else origin.target if step.start is None else step.start
        if origin is None:
            q, gripper, start_grip = step.target, step.gripper_rad, None
        else:
            q = start + (step.target-start)*fraction
            start_grip = guide.GRIPPER_OPEN_RAD if step.key == "close8" else origin.gripper_rad
            gripper = start_grip + (step.gripper_rad-start_grip)*fraction
        if actual is not None and not step.fixture and step.kind not in ("base", "finish"):
            # Show the arm where it is. Only the checked motor has somewhere to go.
            q = np.array(actual[:7])
            if step.joint != 8:
                q[step.joint-1], gripper = step.target[step.joint-1], actual[7]
        elif actual is not None and step.kind in ("fixture", "centre"):
            q = np.array(q)  # The mark is wherever the joint is now.
            q[step.joint-1] = actual[step.joint-1]
        status = "Fixture only" if step.fixture else "Model example"
        if step.joint == 8:
            status = f"Finger travel   {44*gripper/guide.GRIPPER_OPEN_RAD:.1f} mm each"
        elif step.joint == 6:
            status = "J6 drive above wrist pivot"
        self.view.show_pose(q, start=start, joint=step.joint,
                            actual=None if step.fixture else actual, status=status, grip=gripper,
                            start_grip=start_grip, fixture=step.fixture)

    def play(self):
        if self.animation.isActive():
            self.animation.stop()
            self.demo.setText("Show movement")
            self.preview()
        elif self.demo.isEnabled() and self.index and self.index < len(self.rows):
            self.begin = time.monotonic()
            self.demo.setText("Show end pose")
            if self.measure:
                self.next.setEnabled(False)
            self.animation.start()

    def tick(self):
        elapsed = min(1., (time.monotonic()-self.begin)/2.5)
        if elapsed >= 1:
            self.animation.stop()
            self.demo.setText("Show movement")
        self.preview(fraction=(1-np.cos(elapsed*np.pi))/2)

    def _sample(self):
        if not self.reader or self.animation.isActive():
            return None
        own = guide.channels(self.rows[self.index])
        q = stable(self.buffer, time.monotonic(), own)
        if q is None or self.problem(q):
            return None
        try:
            fresh = guide.sample(self.reader.read_all())
        except Exception as exc:
            self.disconnect(f"Reading stopped. {exc}")
            return None
        if np.max(abs(q - fresh)[own]) > .35*guide.D or self.problem(fresh):
            self.buffer.clear()
            self.next.setEnabled(False)
            self.hint.setText("The reading changed. Check the pose and hold still.")
            return None
        return q.tolist()

    def advance(self, skip=False, finish=False):
        if self.pages.currentIndex() != 1:
            return
        r = self.rows[self.index]
        if not skip:
            sample = self._sample() if self.measure else self.examples[r.key]
            if sample is None:
                return
            self.forget(self.index)
            self.data[r.key] = sample
            if r.confirmation and self.measure:
                self.confirmed.add(r.key)
        self.history.append(self.index)
        redoing = skip and r.key in self.data
        self.index += 1
        if finish:
            self.index = len(self.rows)
        elif r.kind == "base" and self.after_base is not None:
            self.index = self.after_base
        elif self.measure and not redoing and not (skip and r.kind == "fixture"):
            self.index = self.unrecorded(self.index)
        elif skip and r.kind == "fixture":
            # No approved fixture means no endpoint prompts for this joint.
            self.index += 3
        self.after_base = None
        self.show_step()
        if self.measure:
            self.save_file()

    def finish_partial(self):
        row = self.rows[self.index]
        if row.fixture or row.kind == "finish":
            self.advance(skip=row.fixture, finish=True)

    def unrecorded(self, index):
        """The next step from here that has no reading yet."""
        return next((i for i in range(index, len(self.rows)) if self.rows[i].key not in self.data), len(self.rows))

    def recorded(self, joint):
        """All in-place readings of this motor are there."""
        return all(r.key in self.data for r in self.rows
                   if r.joint == joint and not r.fixture and r.kind != "finish")

    def forget(self, index):
        """Drop this motor's readings from here on. They build on each other. Other motors keep theirs."""
        now = self.rows[index]
        for r in self.rows[index:]:
            if r.joint == now.joint and r.fixture == now.fixture and r.kind != "finish" or r is now:
                self.data.pop(r.key, None)
                self.confirmed.discard(r.key)

    def motor_example(self, joint):
        self.motors[joint-1].setChecked(True)
        first = next(i for i, r in enumerate(self.rows) if r.joint == joint and r.kind != "base")
        if self.measure and joint in (1, 2) and "base" not in self.data:
            self.jump_to(0, then=first)          # both shoulder motors start from the relaxed pose
        else:
            self.jump_to(first)

    def endpoint_example(self):
        current = self.rows[self.index]
        j = current.joint
        if j in guide.FIXTURE_JOINTS:
            key = f"fixture{j}"
        elif j == 8:
            key = "open8" if current.key == "close8" else "close8"
        else:
            key = f"high{j}" if current.kind == "low" else f"low{j}"
        self.jump_to(next(i for i, r in enumerate(self.rows) if r.key == key))

    def jump_to(self, index, then=None):
        """Go to a step. Every reading stays until it is recorded again."""
        if self.lab or (self.measure and not self.reader) or not (0 <= index < len(self.rows)):
            return
        if self.index != index:
            self.history.append(self.index)
        self.index, self.summary, self.after_base = index, None, then
        self.show_step()

    def revisit(self, index):
        self.index = index
        self.summary = None
        self.after_base = None
        if index < len(self.rows):
            self.forget(index)
        if self.measure and self.path:
            self.save_file()
        if self.measure and not self.reader:
            for box in self.checks:
                box.setChecked(False)
        self.show_step()

    def previous(self):
        if self.history:
            self.revisit(self.history.pop())

    def calculate(self):
        return guide.report(self.model, self.data, practice=not self.measure, source_hash=self.model.guide_hash,
                            confirmed_endpoints=self.confirmed)

    def render_summary(self):
        self.summary = r = self.calculate()
        self.title.setText({"MEASURED": "Readings collected", "PRACTICE": "Practice complete",
                            "REVIEW": "Review the readings", "INCOMPLETE": "Checks incomplete"}[r["status"]])
        self.results.setText(f"{len(self.data)} of {len(self.rows)} readings   ·   {self.model.arm} arm   ·   Degrees")
        def degrees(value):
            return "—" if value is None else f"{np.degrees(value):+.2f}°"
        jaw = r["gripper"]
        for j, cells in enumerate(self.cells, 1):
            if j == 8:
                values = jaw["open_raw_rad"], jaw["closed_raw_rad"], jaw["software_offset_rad"]
            else:
                ends = r["arm_endpoints"][f"J{j}"]
                offset = r["estimates_deg"].get(f"J{j}")
                values = (ends["low_raw_rad"], ends["high_raw_rad"],
                          None if offset is None else offset*guide.D)
            for cell, value in zip(cells, values):
                cell.setText(degrees(value))
        self.jaw_result.setText(f"J8   ·   {jaw['status']}    Open {degrees(jaw['open_raw_rad'])}    "
                                f"Closed {degrees(jaw['closed_raw_rad'])}\n"
                                f"Repeat error {degrees(jaw['repeat_error_rad'])}    Travel {degrees(jaw['travel_rad'])}")
        done = [name for name, motor in r["motors"].items() if motor["status"] in ("MEASURED", "PRACTICE")]
        look = [name for name, motor in r["motors"].items() if motor["status"] == "REVIEW"]
        todo = [name for name, motor in r["motors"].items() if motor["status"] == "INCOMPLETE"]
        each = "      ".join(f"{word}: {', '.join(names)}" for word, names in
                             (("Good", done), ("Review", look), ("Not finished", todo)) if names)
        self.explain.setText("\n".join([each, *r["issues"][:2]]) if r["issues"] else (
            "These are simulated readings. No offsets are saved for use." if not self.measure
            else "Compare these estimates in the offline lab. No encoder, controller or URDF settings changed."))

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
        self.axes.setVisible(self.width() >= 1200 or self.lab)
        self.tab.setText("Zero guide" if self.lab else "FK / IK lab")
        if not self.lab:
            self.show_step()
            return
        self.closeup.setChecked(False)
        self.closeup.hide()
        self.demo.hide()
        self.pages.setCurrentIndex(3)
        self.offsets.setVisible(bool(self.summary and self.summary["software_offset_rad"] is not None))
        self.pose(self.lab_q)
        self.copy_xyz()

    def pose(self, q):
        self.lab_q = np.clip(guide.angles(q), *self.bounds)
        for slider, v in zip(self.sliders, self.lab_q):
            slider.blockSignals(True)
            slider.setValue(round(float(np.degrees(v))*10))
            slider.blockSignals(False)
        self.forward(use_sliders=False)

    def reset_pose(self):
        self.previous_q = None
        self.undo.setEnabled(False)
        self.pose(guide.hanging(self.model))
        self.copy_xyz()

    def restore(self):
        if self.previous_q is not None:
            self.pose(self.previous_q)
            self.previous_q = None
            self.undo.setEnabled(False)
            self.goal_changed()
            self.answer.setText("Previous pose restored. Adjust the target or solve again.")

    def forward(self, *args, use_sliders=True):
        if use_sliders:
            self.lab_q = np.array([v.value() for v in self.sliders])*guide.D/10
        for w, value in zip(self.values, np.degrees(self.lab_q)):
            w.setText(f"{value:+.1f}°")
        self.goal_changed()

    def set_goal(self, xyz):
        for spin, value in zip(self.inputs, xyz):
            spin.blockSignals(True)
            spin.setValue(float(value))
            spin.blockSignals(False)
        self.goal_changed()

    def goal(self):
        return np.array([v.value() for v in self.inputs])

    def current_xyz(self):
        return self.model.tcp_pose(self.lab_q)[:3, 3]*1000

    def goal_changed(self, *args):
        if not self.lab:
            return
        now = self.current_xyz()
        self.xyz.setText("      ".join(f"{a}   {v:.2f}" for a, v in zip("XYZ", now)))
        difference = self.goal()-now
        dist = np.linalg.norm(difference)
        self.distance.setText(f"{dist:.2f} mm away")
        self.view.show_pose(self.lab_q, start=self.previous_q, goal=self.goal()/1000,
                            status="Offline   /   Body coordinates")
        if dist < .01:
            self.answer.setText("Choose Example or change the target below the sliders. Then choose Solve target.")
        else:
            self.answer.setText("Target minus gripper in mm     " +
                                "    ".join(f"{a} {d:+.1f}" for a, d in zip("XYZ", difference)))

    def copy_xyz(self):
        self.set_goal(self.current_xyz())

    def example_goal(self):
        self.reset_pose()
        self.set_goal(self.current_xyz()+[30, 0, 20])
        self.answer.setText("From hanging, reach 30 mm forward and 20 mm up. Choose Solve target to preview it.")

    def compare(self):
        self.goal_changed()
        difference = self.goal() - self.current_xyz()
        self.answer.setText("Measured minus model in mm   "
                            + "   ".join(f"{axis} {x:+.1f}" for axis, x in zip("XYZ", difference))
                            + f"\nDistance   {np.linalg.norm(difference):.2f} mm")

    def ik(self):
        target = self.goal()
        locked = self.lock.isChecked()
        q = guide.inverse(self.model, self.lab_q, target, lock_orientation=locked)
        self.goal_changed()
        if q is None:
            hint = ("Release the orientation lock or try a closer point." if locked else
                    "Try a closer point, raise Z or start from a bent elbow.")
            self.answer.setText("No solution from this pose. The arm display stayed in place. "+hint)
            return
        self.previous_q = self.lab_q.copy()
        self.undo.setEnabled(True)
        self.pose(q)
        residual = np.linalg.norm(self.current_xyz()-target)
        change = np.max(abs(np.degrees(q-self.previous_q)))
        self.answer.setText(f"FK checks the target within {residual:.3f} mm. "
                            f"Largest joint change {change:.1f}°. " +
                            ("Orientation held." if locked else "Orientation free."))

    def use_offsets(self):
        raw = guide.sample(self.data["finish"])
        corrected = raw[:7] - self.summary["software_offset_rad"]
        xyz = self.model.tcp_pose(corrected)[:3, 3]*1000
        shift = np.linalg.norm(xyz-self.model.tcp_pose(raw[:7])[:3, 3]*1000)
        jaw = raw[7] - self.summary["gripper"]["software_offset_rad"]
        self.view.show_pose(corrected, actual=raw, grip=jaw, status="Estimated reference   /   Offline only")
        self.xyz.setText("Estimate    "+"   ".join(f"{a} {v:.1f}" for a, v in zip("XYZ", xyz))+"  mm")
        self.distance.setText("Final sample")
        self.answer.setText(f"Corrected vs raw position differs by {shift:.2f} mm. "
                            "Sliders keep the simulation pose. No offsets applied.")

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "axes"):
            self.axes.setVisible(event.size().width() >= 1200 or self.lab)

    def closeEvent(self, event):
        if self.cleaner is not None:             # never leave the robot software half stopped
            self.progress_note("Still preparing the arm. Close the window when this is done")
            event.ignore()
            return
        self.watch.stop()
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
