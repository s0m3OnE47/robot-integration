"""Offline teaching view. Motor housings and driven joints are distinct on V1."""
from __future__ import annotations

import math
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QLinearGradient, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QWidget

from .droop import BIMANUAL_URDF
from .zero_guide import GRIPPER_OPEN_RAD, endpoint_references, hanging, load_model

MOTOR = "#b44708"
MOTION = "#006e70"
INK = "#1b3650"
MUTED = "#49637b"

# Housing centre and axial band in the owning link's local frame, mm.
# Taken from the V1 visual/STL cylindrical sections after applying the visual
# origins. The simplified teaching mesh includes the case over each motor.
# J3 and J4 share one link. J6 drives its wrist pivot via a linkage. J8 lives
# above the palm and drives two prismatic fingers, not a revolute joint 8.
HOUSINGS = {
    1: ("link0", (0, 0, 31.5), 32),
    2: ("link1", (0, 0, 60), 50),
    3: ("link3", (0, 0, 28.25), 31),
    4: ("link3", (0, 0, 153.75), 32),
    5: ("link4", (0, -31.5, 73), 26),
    6: ("link5", (0, 0, 45.5), 31),
    7: ("link6", (-37.5, 0, 0), 29),
    8: ("link7", (0, 0, 67.5), 28),
}


def motor_centre(frames, arm, joint):
    name, centre, _ = HOUSINGS[joint]
    transform = frames[f"openarm_{arm}_{name}"]
    return transform[:3, :3] @ (np.array(centre) / 1000) + transform[:3, 3]


def housing_mask(mesh, joint):
    """Per-triangle mask on the owning link, never on a neighbouring cover."""
    _, centre, half_length = HOUSINGS[joint]
    return abs(mesh[:, :, 2].mean(axis=1) * 1000 - centre[2]) <= half_length


def driven_links(model, joint):
    """Walk the actual URDF chain so the passive side and upstream links stay grey."""
    if joint == 8:
        return {n for n, link in model.links.items() if link.kind == "prismatic"
                and n.startswith(f"openarm_{model.arm}_")}
    root = model.joint_names[joint-1]
    selected = set()
    for name, link in model.links.items():
        while link.parent:
            if link.joint_name == root:
                selected.add(name)
                break
            link = model.links[link.parent]
    return selected


def finger_travel(raw):
    """Display the V1 driver's nominal mapping in metres per finger."""
    return .044 * float(np.clip(raw / GRIPPER_OPEN_RAD, 0, 1))


def display_frames(model, q, raw):
    frames = model.fk(q)
    for name in driven_links(model, 8):
        t = frames[name].copy()
        t[:3, 3] += t[:3, :3] @ model.links[name].axis * finger_travel(raw)
        frames[name] = t
    return frames


def point(p):
    return QPointF(float(p[0]), float(p[1]))


def label(p, x, y, text, colour=INK, size=12, bold=False):
    font = QFont("DejaVu Sans")
    font.setPixelSize(size)
    font.setBold(bold)
    p.setFont(font)
    p.setPen(QColor(colour))
    p.drawText(QPointF(float(x), float(y)), text)


def stroke(p, colour, width, dashed=False):
    pen = QPen(QColor(colour), width)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    if dashed:
        pen.setStyle(Qt.PenStyle.DashLine)
    p.setPen(pen)
    p.setBrush(Qt.BrushStyle.NoBrush)


def arrow(p, path):
    d = path[-1] - path[-min(4, len(path))]
    if np.linalg.norm(d) < .5:
        return
    d /= np.linalg.norm(d)
    normal = np.array([-d[1], d[0]])
    for colour, width in (("#ffffff", 7), (MOTION, 3.5)):
        stroke(p, colour, width)
        p.drawPolyline(QPolygonF([point(a) for a in path]))
        p.setBrush(QColor(colour))
        p.drawPolygon(QPolygonF([point(path[-1]+d*5), point(path[-1]-d*8+normal*5),
                                 point(path[-1]-d*8-normal*5)]))


class ArmView(QWidget):
    """The target marker can be placed on a planar view without commanding motion."""

    target_picked = Signal(object)

    def __init__(self):
        super().__init__()
        self.setMinimumSize(362, 360)
        self.model = None
        self.mode = 0
        self.focus = False
        self.projection = None
        with np.load(BIMANUAL_URDF.with_name("zero_guide.npz"), allow_pickle=False) as data:
            self.digest = str(data["digest"])
            self.meshes = {k: data[k] for k in data.files if k != "digest"}

    def arm(self, model):
        if model.guide_hash != self.digest:
            raise ValueError("Display mesh and URDF differ. Run scripts/build_guide_mesh.py.")
        self.model = model
        other = load_model("right" if model.arm == "left" else "left")
        self.idle = other.fk(hanging(other))
        self.driven = {j: driven_links(model, j) for j in HOUSINGS}
        self.housings = {}
        for j, (link, _, _) in HOUSINGS.items():
            name = f"openarm_{model.arm}_{link}"
            mask = housing_mask(self.meshes[name], j)
            if not np.any(mask):
                raise ValueError(f"Missing V1 motor surface for J{j}.")
            self.housings[j] = name, mask
        self.show_pose(hanging(model))

    def set_focus(self, enabled):
        self.focus = bool(enabled)
        self.update()

    def set_view(self, index):
        self.mode = index
        self._interaction()
        self.update()

    def _interaction(self):
        self.projection = None
        pick = self.goal is not None and self.mode != 0
        self.setCursor(Qt.CursorShape.CrossCursor if pick else Qt.CursorShape.ArrowCursor)
        self.setToolTip("Click to set the target on this plane. The hidden coordinate stays fixed."
                        if pick else "")

    def show_pose(self, target, *, start=None, joint=0, actual=None, status="Model",
                  grip=0., start_grip=None, fixture=False, goal=None):
        self.target, self.start, self.joint = target, start, joint
        self.grip, self.start_grip = grip, start_grip
        self.actual, self.status = actual, status
        self.fixture, self.goal = fixture, goal
        self._interaction()
        self.update()

    def mousePressEvent(self, event):
        if (event.button() == Qt.MouseButton.LeftButton and self.projection is not None
                and self.goal is not None and self.mode != 0):
            pos = event.position()
            if 60 < pos.y() < self.height()-40:
                basis, scale, shift = self.projection
                offset = (np.array([pos.x(), pos.y()])-shift)/scale - basis @ self.goal
                self.target_picked.emit((self.goal + basis.T @ offset) * 1000)
                return
        super().mousePressEvent(event)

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
        bg.setColorAt(0, QColor("#ffffff"))
        bg.setColorAt(1, QColor("#edf3f8"))
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        stroke(p, "#d5e0ea", 1)
        p.setBrush(bg)
        p.drawRoundedRect(QRectF(.5, .5, w-1, h-1), 13, 13)
        p.save()
        p.setClipRect(QRectF(1, 59, w-2, h-100))
        active = f"openarm_{self.model.arm}_"
        sign = 1 if self.model.arm == "left" else -1
        yaw = [sign*.60, 0., sign*math.pi/2, 0.][self.mode]
        pitch = [.68 if self.joint in (3, 5) and self.focus else .24, 0., 0., math.pi/2][self.mode]
        c, s, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
        basis = np.array([[-s, c, 0], [sp*c, sp*s, -cp], [cp*c, cp*s, sp]])
        frames = display_frames(self.model, self.target, self.grip)
        axes, origins = self.model.joint_axes_world(self.target, frames)
        tcp = self.model.tcp_pose(self.target)
        j = self.joint
        motor = motor_centre(frames, self.model.arm, j) if j else None
        region = QRectF(1, 59, w-2, h-100)
        shift = np.array([w/2, region.center().y()])
        if j and (self.focus or self.fixture):
            # Stable framing around the housing, including the offset J6 drive.
            span = {1: .56, 2: .56, 3: .45, 4: .46, 5: .44, 6: .53, 7: .45, 8: .32}[j]
            scale = min(w-50, h-135)/span
            shift -= basis[:2] @ motor*scale
            if not self.fixture and self.mode != 3:
                shift[1] -= (h-135)*(.24 if j in (6, 8) else .15)
        else:
            bounds = [origins, [tcp[:3, 3]], [[0, 0, 0], [0, 0, .984], [0, -sign*.19, .06]]]
            if self.start is not None:
                bounds += [self.model.joint_axes_world(self.start)[1], [self.model.tcp_pose(self.start)[:3, 3]]]
            if j:
                # Leave space for both wrist sweeps without zooming during playback.
                bounds += [[[0, sign*.60, .06], [0, sign*.60, .70]]]
            pts = np.vstack(bounds) @ basis[:2].T
            extent = np.ptp(pts, axis=0)+[.24, .13]
            scale = min((w-36)/extent[0], (h-116)/extent[1])
            shift -= ((pts.min(0)+pts.max(0))/2)*scale
        if self.goal is not None and self.mode:
            self.projection = (basis[:2].copy(), scale, shift.copy())

        def uv(xyz):
            return np.asarray(xyz) @ basis[:2].T * scale + shift

        if not self.fixture:
            stroke(p, "#d9e4ec", 1)
            for t in np.linspace(-.6, .6, 13):
                for a, b in [([-.6, t, 0], [.6, t, 0]), ([t, -.6, 0], [t, .6, 0])]:
                    p.drawLine(point(uv(a)), point(uv(b)))
        self._surfaces(p, frames, basis, scale, shift, active, region)
        if not self.fixture:
            self._compare(p, uv)
        if j:
            if self.fixture:
                self._range(p, endpoint_references(self.model))
            elif j == 8:
                self._jaw_arrows(p, uv, tcp)
            elif self.start is not None:
                self._direction(p, uv, axes[j-1], origins[j-1], tcp)
            centre = uv(motor)
            # The label is attached to the case, not the moving pivot.
            x = np.clip(centre[0]+sign*87, 34, w-34)
            y = np.clip(centre[1]-37, 84, h-78)
            stroke(p, "#ffffff", 5)
            p.drawLine(point(centre), QPointF(x, y))
            stroke(p, MOTOR, 2)
            p.drawLine(point(centre), QPointF(x, y))
            p.setBrush(QColor("#ffffff"))
            p.drawEllipse(point(centre), 6, 6)
            p.setBrush(QColor(MOTOR))
            p.drawEllipse(point(centre), 2, 2)
            p.drawRoundedRect(QRectF(x-21, y-13, 42, 26), 8, 8)
            label(p, x-9, y+5, f"J{j}", "#ffffff", 14, True)
        else:
            self._target(p, uv, tcp[:3, 3], region)
        p.restore()
        label(p, 18, 25, self.model.arm.upper()+" ARM", INK, 13, True)
        label(p, 18, 46, self.status, MUTED, 12)
        if j:
            label(p, w-175, 25, "●  Motor", MOTOR, 13, True)
            label(p, w-92, 25, "●  Range" if self.fixture else "➜  Move", MOTION, 13, True)
        if self.fixture:
            note = "Isolated reference only   •   No mounted path"
        elif self.goal is not None:
            note = ("Choose Front, Body side or From above to place a target." if not self.mode
                    else "Click the view to set a target in this plane.")
        elif self.actual is not None:
            note = "Dashed line = encoder readings"
        elif self.start is not None:
            note = "Dashed line = starting pose"
        else:
            note = "Body coordinates"
        label(p, 17, h-17, note, MUTED, 12)
        if not self.fixture:
            origin = np.array([w-52., h-86.])
            for i, title in enumerate("XYZ"):
                d = basis[:2, i]
                if np.linalg.norm(d) > .1:
                    stroke(p, "#647e95", 2)
                    p.drawLine(point(origin), point(origin+d*22))
                    label(p, *(origin+d*33+[-4, 4]), title, MUTED, 11, True)

    def _surfaces(self, p, frames, basis, scale, shift, active, region):
        shapes, colours = [], []
        j = self.joint
        housing, mask = self.housings.get(j, (None, None))
        for name, mesh in self.meshes.items():
            selected = name.startswith(active)
            if self.fixture:
                if name != housing:
                    continue
                mesh = mesh[mask]
            t = frames[name] if selected else self.idle[name]
            shapes.append((mesh @ t[:3, :3].T + t[:3, 3]) @ basis.T)
            base = [137, 158, 180] if selected else [197, 210, 222]
            if j and name in self.driven[j]:
                base = [26, 177, 169]
            if not j and selected:
                base = [56, 124, 158] if name.endswith(("link0", "link3", "link5", "link7")) else [95, 164, 186]
            fill = np.tile(base, (len(mesh), 1))
            if name == housing:
                if self.fixture:
                    fill[:] = [255, 137, 41]
                else:
                    fill[mask] = [255, 137, 41]
            colours.append(fill)
        shapes = np.vstack(shapes)
        normals = np.cross(shapes[:, 1]-shapes[:, 0], shapes[:, 2]-shapes[:, 0])
        normals /= np.maximum(1e-12, np.linalg.norm(normals, axis=1)[:, None])
        light = .62 + .42*np.abs(normals @ [-.38, -.63, .67])
        shades = np.clip(np.vstack(colours)*light[:, None], 0, 255).astype(np.uint8)
        xy = shapes[:, :, :2]*scale+shift
        p.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        visible = np.flatnonzero((xy[:, :, 0].max(1) >= 0) & (xy[:, :, 0].min(1) <= region.right())
                                 & (xy[:, :, 1].max(1) >= region.top())
                                 & (xy[:, :, 1].min(1) <= region.bottom()))
        for i in visible[np.argsort(shapes[visible, :, 2].mean(1))]:
            shade = QColor(*shades[i].tolist())
            p.setPen(shade)
            p.setBrush(shade)
            p.drawPolygon(QPolygonF([QPointF(*v) for v in xy[i].tolist()]))
        p.setRenderHint(QPainter.RenderHint.Antialiasing)

    def _compare(self, p, uv):
        if self.actual is None and self.start is None:
            return
        q = self.actual[:7] if self.actual is not None else self.start
        t = self.model.tcp_pose(q)
        stroke(p, "#465c78", 2, True)
        if self.joint == 8:
            raw = self.actual[7] if self.actual is not None else self.start_grip
            if raw is not None:
                for side in (-1, 1):
                    jaw = t[:3, 3]+side*t[:3, 1]*(.005+finger_travel(raw))
                    p.drawLine(point(uv(jaw)), point(uv(jaw-.066*t[:3, 2])))
            return
        pts = self.model.joint_axes_world(q)[1]
        trail = uv(np.vstack((pts, t[:3, 3], t[:3, 3]+t[:3, 1]*.06)))
        p.drawPolyline(QPolygonF([point(v) for v in trail]))
        p.drawEllipse(point(trail[-2]), 5, 5)

    def _jaw_arrows(self, p, uv, tcp):
        opening = self.start_grip == 0.
        for sign in (-1, 1):
            path = uv(tcp[:3, 3]-.012*tcp[:3, 2]+sign*np.array([[.015], [.080]])*tcp[:3, 1])
            if np.linalg.norm(path[1]-path[0]) > 5:
                arrow(p, path if opening else path[::-1])

    def _direction(self, p, uv, axis, origin, tcp):
        j = self.joint
        delta = self.target[j-1]-self.start[j-1]
        if abs(delta) < .0005:
            return
        # J6's pivot sits on the wrist, 75 mm beyond the highlighted motor.
        # Project the TCP onto the pivot plane to avoid a shift along the axis.
        twist = j in (3, 5)
        lever = tcp[:3, 1] if twist else tcp[:3, 3]-origin
        u = lever-np.dot(lever, axis)*axis
        u /= max(1e-9, np.linalg.norm(u))
        v = np.cross(axis, u)
        phase = np.linspace(-np.sign(delta)*np.clip(abs(delta), .64, 2.7), 0, 36)
        radius = .086 if twist else .13 if j < 5 else .098
        arc = uv(origin+radius*(np.cos(phase[:, None])*u+np.sin(phase[:, None])*v))
        arrow(p, arc)

    def _range(self, p, limits):
        i = self.joint-1
        low, high = (a[i] for a in limits)
        w, y = self.width(), self.height()-99
        stroke(p, "#ffffff", 1)
        p.setBrush(QColor("#ffffff"))
        p.drawRoundedRect(QRectF(14, y-27, w-28, 80), 8, 8)
        stroke(p, "#bfcedd", 5)
        p.drawLine(QPointF(44, y), QPointF(w-44, y))
        x = 44+(w-88)*np.clip((self.target[i]-low)/(high-low), 0, 1)
        stroke(p, MOTION, 2)
        p.setBrush(QColor(MOTION))
        p.drawEllipse(QPointF(x, y), 6, 6)
        label(p, 25, y+28, f"{np.degrees(low):+.1f}°", MUTED)
        label(p, w-78, y+28, f"{np.degrees(high):+.1f}°", MUTED)
        label(p, w/2-60, y+28, "Reference range", MOTION, 12, True)

    def _target(self, p, uv, tcp, region):
        now = uv(tcp)
        if self.goal is not None:
            dest = uv(self.goal)
            pin = np.clip(dest, [25, region.top()+25], [self.width()-25, region.bottom()-25])
            stroke(p, MOTOR, 2, True)
            p.drawLine(point(now), point(pin))
            stroke(p, MOTOR, 2)
            p.drawEllipse(point(pin), 12, 12)
            for axis in np.eye(2):
                p.drawLine(point(pin-16*axis), point(pin+16*axis))
            name = "Target" if np.allclose(dest, pin) else "Off screen"
            self._pin_label(p, pin, name, MOTOR, -31)
        stroke(p, "#ffffff", 5)
        p.drawEllipse(point(now), 6, 6)
        stroke(p, MOTION, 3)
        p.drawEllipse(point(now), 6, 6)
        self._pin_label(p, now, "Gripper", MOTION, 28)

    def _pin_label(self, p, pin, text, colour, offset):
        direction = 1 if pin[0] < self.width()*.60 else -1
        x = pin[0] + direction*77
        y = np.clip(pin[1] + offset, 75, self.height()-56)
        stroke(p, colour, 1.5)
        p.drawLine(point(pin + [direction*12, 0]), point([x, y]))
        p.setBrush(QColor("#ffffff"))
        width = 86 if text == "Off screen" else 70
        p.drawRoundedRect(QRectF(x-width/2, y-12, width, 24), 7, 7)
        label(p, x-width/2+9, y+4, text, colour, 12, True)
