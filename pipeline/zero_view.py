"""Offline Qt teaching view with link transforms from the active V1 URDF."""
from __future__ import annotations

import math
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QLinearGradient, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QWidget

from .droop import BIMANUAL_URDF
from .zero_guide import hanging, load_model

CYAN = "#69e6d5"
GOLD = "#ffc16c"


def font(size, bold=False):
    f = QFont("DejaVu Sans")
    f.setPixelSize(size)
    f.setBold(bold)
    return f


def point(p):
    return QPointF(float(p[0]), float(p[1]))


class ArmView(QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumSize(400, 400)
        self.model = None
        self.mode = 0
        self.focus = False
        with np.load(BIMANUAL_URDF.with_name("zero_guide.npz"), allow_pickle=False) as data:
            self.digest = str(data["digest"])
            self.meshes = {key: data[key] for key in data.files if key != "digest"}

    def arm(self, model):
        if model.guide_hash != self.digest:
            raise ValueError("Display mesh and URDF differ. Run scripts/build_guide_mesh.py.")
        self.model = model
        other = load_model("right" if model.arm == "left" else "left")
        self.idle = other.fk(hanging(other))
        self.show_pose(hanging(model))

    def set_focus(self, enabled):
        self.focus = bool(enabled)
        self.update()

    def set_view(self, index):
        self.mode = index
        self.update()

    def show_pose(self, target, *, start=None, joint=0, actual=None, status="Model"):
        self.target, self.start, self.joint = target, start, joint
        self.actual, self.status = actual, status
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        try:
            if self.model:
                self.draw(p)
        finally:
            p.end()

    def draw(self, p):
        w, h = self.width(), self.height()
        bg = QLinearGradient(0, 0, 0, h)
        bg.setColorAt(0, QColor("#14293c"))
        bg.setColorAt(1, QColor("#0c1b2a"))
        p.fillRect(self.rect(), bg)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        active = f"openarm_{self.model.arm}_"
        sign = 1 if self.model.arm == "left" else -1
        yaw = [sign*.71, 0., sign*math.pi/2, 0.][self.mode]
        pitch = [.22, 0., 0., math.pi/2][self.mode]
        c, s, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
        basis = np.array([[-s, c, 0], [sp*c, sp*s, -cp], [cp*c, cp*s, sp]])
        frames = self.model.fk(self.target)
        fv = self.model.joint_axes_world(self.target, frames)
        tcp = self.model.tcp_pose(self.target)
        anchor = np.array([0., 0., .483])
        scale = min((h-74)/1.04, (w-60)/.78)
        if self.mode == 3:
            scale = min(w-64, h-80)/.91
        shift = np.array([w/2-sign*.039*w, h/2+6])
        if self.joint and self.focus:
            # Use the same pivot for the full movement. A rotating joint never
            # translates its own centre when its neighbours are held still.
            anchor = fv[1][self.joint-1]
            scale = min(w-60, h-90)/(.74 if self.joint < 4 else .57)
            shift = np.array([w/2, h*.43])
        if self.joint == 0:
            # Keep the full arm in view when the user explores extended FK poses.
            pts = np.vstack((fv[1], tcp[:3, 3], [0, 0, 0], [0, 0, .984],
                             [0, -sign*.19, 0])) @ basis.T
            extent = np.ptp(pts[:, :2], axis=0)+[.23, .14]
            scale = min((w-30)/extent[0], (h-62)/extent[1])
            shift = np.array([w/2, h/2]) - ((pts.min(0)+pts.max(0))/2)[:2]*scale
            anchor = np.zeros(3)

        def uv(xyz):
            return ((np.asarray(xyz) - anchor) @ basis[:2].T)*scale + shift

        def stroke(colour, width, dashed=False):
            pen = QPen(QColor(colour), width)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            if dashed:
                pen.setStyle(Qt.PenStyle.DashLine)
            p.setPen(pen)

        def label(x, y, string, colour, size=12, bold=False):
            p.setFont(font(size, bold))
            p.setPen(QColor(colour))
            p.drawText(QPointF(x, y), string)

        stroke("#21394a", 1)
        for t in np.linspace(-.6, .6, 13):
            for a, b in [([-.6, t, 0], [.6, t, 0]), ([t, -.6, 0], [t, .6, 0])]:
                p.drawLine(point(uv(a)), point(uv(b)))
        # All fixed components and the other arm remain in their hanging transforms.
        # Painter's algorithm and low-detail surfaces are for orientation only.
        shapes, colours = [], []
        for name, mesh in self.meshes.items():
            moving = name.startswith(active)
            T = frames[name] if moving else self.idle[name]
            a = (mesh @ T[:3, :3].T + T[:3, 3] - anchor) @ basis.T
            if moving:
                colour = [95, 219, 210] if name.endswith(("link2", "link4", "hand")) else [167, 210, 222]
            else:
                colour = [99, 129, 150] if "body" not in name else [87, 116, 140]
            if moving and self.joint and name.endswith("link"+str(self.joint)):
                colour = [249, 177, 92]
            shapes.append(a)
            colours.append(np.tile(colour, (len(a), 1)))
        shapes = np.vstack(shapes)
        colours = np.vstack(colours)
        normals = np.cross(shapes[:, 1]-shapes[:, 0], shapes[:, 2]-shapes[:, 0])
        normals /= np.maximum(1e-12, np.linalg.norm(normals, axis=1)[:, None])
        light = .49 + .54*np.abs(normals @ [-.38, -.63, .67])
        shades = np.clip(colours*light[:, None], 0, 255).astype(np.uint8)
        xy = shapes[:, :, :2]*scale+shift
        p.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        visible = np.flatnonzero((xy[:, :, 0].max(1) >= 0) & (xy[:, :, 0].min(1) <= w)
                                 & (xy[:, :, 1].max(1) >= 0) & (xy[:, :, 1].min(1) <= h))
        for i in visible[np.argsort(shapes[visible, :, 2].mean(1))]:
            shade = QColor(*shades[i].tolist())
            p.setPen(shade)
            p.setBrush(shade)
            p.drawPolygon(QPolygonF([QPointF(*v) for v in xy[i].tolist()]))
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        # A small hand axis marker makes rotations about vertical joints visible.
        hand = tcp[:3, 3] - tcp[:3, 2]*.061
        tip = hand + tcp[:3, 1]*.052
        stroke(CYAN, 3)
        p.drawLine(point(uv(hand)), point(uv(tip)))
        p.setBrush(QColor(CYAN))
        p.drawEllipse(point(uv(tip)), 4, 4)
        if self.actual is not None or self.start is not None:
            measured = self.actual is not None
            q = self.actual if measured else self.start
            pts = self.model.joint_axes_world(q)[1]
            T = self.model.tcp_pose(q)
            trail = uv(np.vstack((pts, T[:3, 3], T[:3, 3] + T[:3, 1]*.06)))
            stroke("#e9a6ee" if measured else "#adc3d2", 2, True)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPolyline(QPolygonF([point(v) for v in trail]))
            p.drawEllipse(point(trail[-2]), 6, 6)

        if self.joint:
            k = self.joint-1
            centre = uv(fv[1][k])
            stroke(GOLD, 2)
            p.setBrush(QColor("#393329"))
            p.drawEllipse(point(centre), 11, 11)
            p.setBrush(QColor(GOLD))
            p.drawEllipse(point(centre), 4, 4)
            x = max(55, min(w-65, centre[0]+sign*52))
            y = max(62, min(h-48, centre[1]-26))
            p.drawLine(point(centre), QPointF(x, y))
            p.drawRoundedRect(QRectF(x-20, y-13, 40, 26), 8, 8)
            label(x-9, y+5, f"J{self.joint}", "#14293c", 14, True)
            if self.start is not None:
                delta = self.target[k]-self.start[k]
                # Draw an actual arc around the measured URDF rotation axis.
                axis = fv[0][k]
                # End the arrow on the hand side of the pivot. A twist
                # leaves the TCP in place, so use the gripper's Y marker.
                lever = tcp[:3, 1] if self.joint in (3, 5) else tcp[:3, 3] - fv[1][k]
                u = lever - np.dot(lever, axis)*axis
                u /= max(1e-9, np.linalg.norm(u))
                v = np.cross(axis, u)
                if abs(delta) > .002:
                    # This arc is a direction cue. The solid mesh follows the
                    # exact, unscaled joint angles during the demonstration.
                    angles = np.linspace(-np.sign(delta)*max(.48, min(np.pi, abs(delta))), 0, 32)
                    radius = .115 if self.joint <= 4 else .093
                    arc = uv(fv[1][k]+radius*(np.cos(angles[:, None])*u+np.sin(angles[:, None])*v))
                    stroke(GOLD, 3)
                    p.setBrush(Qt.BrushStyle.NoBrush)
                    p.drawPolyline(QPolygonF([point(a) for a in arc]))
                    direction = arc[-1]-arc[-5]
                    direction /= max(1, np.linalg.norm(direction))
                    perp = np.array([-direction[1], direction[0]])
                    p.setBrush(QColor(GOLD))
                    p.drawPolygon(QPolygonF([point(arc[-1]+direction*4),
                        point(arc[-1]-direction*8+perp*4), point(arc[-1]-direction*8-perp*4)]))
        else:
            centre = uv(tcp[:3, 3])
            stroke(GOLD, 2)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(point(centre), 8, 8)
            label(centre[0]+13, centre[1]+4, "TCP", GOLD, 12, True)
        if self.focus and self.joint:
            p.fillRect(QRectF(0, 0, min(w, 320), 58), QColor(12, 27, 42, 222))
        label(18, 27, self.model.arm.upper()+" ARM", CYAN, 13, True)
        label(18, 47, self.status, "#ccdae6", 12)
        origin = np.array([w-58., h-65.])
        for i, (title, col) in enumerate(zip(("X", "Y", "Z"), ("#ffae99", CYAN, "#a6baff"))):
            d = basis[:2, i]
            if np.linalg.norm(d) > .1:
                stroke(col, 2)
                p.drawLine(point(origin), point(origin+d*30))
                label(*(origin+d*42+[-4, 4]), title, col, 11, True)
        label(18, h-17, "Model" if self.start is None and self.actual is None else
              "Solid = example     Dashed = "+("encoders" if self.actual is not None else "start"),
              "#bdcfe1", 12)
