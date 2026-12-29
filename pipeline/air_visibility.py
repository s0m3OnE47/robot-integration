"""Will the head camera keep seeing the desk patch while the arm moves? Checked before the arm moves.

The live desk check needs an open view of one fixed patch of the desk. On some paths the hand comes between the
camera and that patch, and then the check would cancel the move with the arm raised. Here the collision meshes of the
left arm are drawn into the camera image at every sample of the path, and the same desk check is run on that picture.
A path that would blind the check is refused while both arms still hang. The desk check itself is never paused and the
arm is never masked out of it.

The picture is made worse than the model says, in three ways:

- the arm is drawn 25 mm larger on every side, and 20 mm larger for the two outer cases of the hand correction,
- desk points that only the left camera of the stereo pair can see count as covered too,
- a covered desk point reads as an obstacle just above the desk, never as "no data".

This is a model of the arm, not a measurement. Only the left arm is drawn. The right arm, a camera on the wrist, cables and
anything else that is not in the robot description are not drawn. No ROS, no hardware.
"""
from __future__ import annotations

import struct
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from . import desk_verification as dv, unfold
from .air_path import BACK, NAMES
from .droop import BIMANUAL_URDF
from .table_guard import GuardError

# How much larger the arm is drawn. The arm aims with fit B, so B gets the full margin. A and AB are the outer cases of
# the hand correction and already put the fingers 5 to 19 mm away from B. The way to home, the same for every remote,
# allows 54 mm and more. The tightest advised place allows 25 mm for A, 28 mm for AB and 36 mm for B.
MARGIN_M = {"B": .025, "A": .020, "AB": .020}
STEP_M = .004            # distance between the drawn surface points
COVERED_M = .030         # height of the obstacle that a covered desk point turns into
WINDOW_M = (.150, .200)  # half size of the desk patch that desk_verification.measure uses, around (0.450, 0)
# Every place in this area passed on a grid of 10 x 5 mm (x 200 to 300, y 175 to 200 mm) with the remote turned by up to
# 20 degrees and the desk at 142, 147 and 152 mm. At y 170 mm a few places are refused already.
ADVICE = ("Nothing has moved. Stop the robot software with both arms hanging. Then lay the remote with its long "
          "side pointing straight away from the robot, its middle 100 to 190 mm from the front edge of the desk and 175 "
          "to 200 mm to the robot's left of its centre line, measure its place again, and start again")


def mesh_path(filename, package):
    name, relative = filename.removeprefix("package://").split("/", 1)
    path = package(name) / relative
    if not path.is_file():
        raise GuardError(f"Missing mesh {path.name}")
    return path


def _triangles(path):
    raw = path.read_bytes()
    count = struct.unpack("<I", raw[80:84])[0] if len(raw) >= 84 else 0
    if not count or len(raw) != 84 + 50 * count:
        raise GuardError(f"Unreadable mesh {path.name}")
    rows = np.frombuffer(raw, np.dtype([("f", "<f4", 12), ("a", "<u2")]), count, 84)["f"]
    return rows[:, 3:].reshape(-1, 3, 3).astype(float)


def _surface(tri):
    """Points on every triangle, at most STEP_M apart, thinned to one per STEP_M cell."""
    parts = np.ceil(np.max(np.linalg.norm(tri - np.roll(tri, 1, 1), axis=2), axis=1) / STEP_M).astype(int)
    out = []
    for n in np.unique(np.maximum(parts, 1)):
        i, j = np.array([(i, j) for i in range(n + 1) for j in range(n + 1 - i)]).T
        out.append(np.einsum("kc,tcx->tkx", np.stack([i, j, n - i - j], 1) / n,
                             tri[np.maximum(parts, 1) == n]).reshape(-1, 3))
    p = np.concatenate(out)
    return p[np.unique(np.round(p / STEP_M).astype(int), axis=0, return_index=True)[1]]


def arm_shape(package):
    """{link: surface points in the link frame} of the left arm. Every collision mesh must be there."""
    out = {}
    for link in ET.parse(BIMANUAL_URDF).getroot().findall("link"):
        if not link.get("name").startswith("openarm_left_"):
            continue
        for item in link.findall("collision"):
            mesh, origin = item.find("geometry/mesh"), item.find("origin")
            if mesh is None or origin is None:
                raise GuardError("Cannot draw " + link.get("name"))
            roll, pitch, yaw = map(float, origin.get("rpy").split())
            if abs(roll) + abs(pitch) > 1e-9:
                raise GuardError("Cannot draw a tilted mesh of " + link.get("name"))
            c, s = np.cos(yaw), np.sin(yaw)
            scale = np.array(mesh.get("scale", "1 1 1").split(), float)
            tri = _triangles(mesh_path(mesh.get("filename"), package)) * scale
            tri = tri @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]).T + np.array(origin.get("xyz").split(), float)
            out.setdefault(link.get("name"), []).append(_surface(tri))
    needed = {f"openarm_left_link{i}" for i in range(1, 8)} | {
        "openarm_left_hand", "openarm_left_left_finger", "openarm_left_right_finger"}
    if not needed <= set(out):
        raise GuardError("Incomplete arm shape: " + ", ".join(sorted(needed - set(out))))
    return {name: np.concatenate(parts) for name, parts in out.items()}


class View:
    """The low desk as the calibrated head camera sees it, with the arm in front of it."""

    def __init__(self, camera, shape, low, jaw_mm):
        self.camera, self.low = camera, low
        n = np.array(low["normal"], float)
        top = float(low["table_mm"]["median"]) / 1000
        if n.shape != (3,) or not np.isfinite([*n, top]).all() or n[2] < .9:
            raise GuardError("Need the measured low desk to check the camera view")
        self.names = list(shape)
        slide = {"openarm_left_left_finger": 1, "openarm_left_right_finger": -1}
        self.points = [shape[k] + np.array([0, slide.get(k, 0) * jaw_mm / 2000, 0]) for k in self.names]
        centres = [(p.min(0) + p.max(0)) / 2 for p in self.points]
        self.balls = [(c, float(np.linalg.norm(p - c, axis=1).max())) for c, p in zip(centres, self.points)]
        T, P = camera.T_body_cam, camera.P1
        self.f = np.array([P[0, 0], P[1, 1]])
        self.c = np.array([P[0, 2], P[1, 2]])
        v, u = np.indices(camera.shape)
        rays = np.stack([(u - self.c[0]) / self.f[0], (v - self.c[1]) / self.f[1], np.ones_like(u, float)], -1)
        self.rays = rays @ T[:3, :3].T
        away = self.rays @ n
        point = np.array([.450, 0, top])
        with np.errstate(divide="ignore"):
            self.desk = float((point - T[:3, 3]) @ n) / away
            obstacle = float((point + [0, 0, COVERED_M] - T[:3, 3]) @ n) / away
        if not (away < 0).all():
            raise GuardError("The camera does not look down at the desk")
        xy = T[:2, 3] + self.rays[..., :2] * self.desk[..., None]
        self.patch = (abs(xy[..., 0] - .450) < WINDOW_M[0]) & (abs(xy[..., 1]) < WINDOW_M[1])
        # Desk outside the patch does not count in the desk check, so it is left out.
        self.desk = np.where(self.patch, self.desk, np.nan)
        self.obstacle = np.where(self.patch, obstacle, np.nan)
        self.back = np.linalg.inv(T)
        # Column of each desk pixel in the right camera image.
        self.right_u = np.round(u - self.f[0] * camera.baseline_m / np.where(self.patch, self.desk, 1)).astype(int)
        self.v = v
        # The two image areas, left and right camera, where anything in front of the patch must show up.
        rows, cols = np.nonzero(self.patch)
        right = self.right_u[self.patch]
        self.areas = [(c.min(), c.max() + 1, rows.min(), rows.max() + 1) for c in (cols, right)]
        self.measure(self.desk)              # the empty desk must pass, or the picture is wrong

    def measure(self, depth):
        """The live desk check on this picture. Only the part with depth in it is passed on, which is much faster."""
        rows, cols = np.nonzero(np.isfinite(depth).any(1))[0], np.nonzero(np.isfinite(depth).any(0))[0]
        if not len(rows):
            raise ValueError("no desk in view")
        P = self.camera.P1.copy()
        P[0, 2] -= cols[0]
        P[1, 2] -= rows[0]
        part = depth[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
        return dv.check_low_frame(dv.measure(part, P, self.camera.T_body_cam), self.low)

    def _covered(self, uv, z, area, margin):
        """Pixels of one image area covered by discs of ``margin`` around the points. None when there are none."""
        import cv2
        u0, u1, v0, v1 = area
        radius = margin * self.f[0] / z
        near = ((uv[:, 0] > u0 - radius - 1) & (uv[:, 0] < u1 + radius + 1) &
                (uv[:, 1] > v0 - radius - 1) & (uv[:, 1] < v1 + radius + 1))
        if not near.any():
            return None
        uv, radius = np.round(uv[near]).astype(int), np.ceil(radius[near] / 2).astype(int) * 2
        mask = np.zeros((v1 - v0, u1 - u0), np.uint8)
        for r in np.unique(radius):
            pad = int(r) + 2
            layer = np.zeros((v1 - v0 + 2 * pad, u1 - u0 + 2 * pad), np.uint8)
            col, row = (uv[radius == r] - [u0 - pad, v0 - pad]).T
            ok = (col >= 0) & (col < layer.shape[1]) & (row >= 0) & (row < layer.shape[0])
            layer[row[ok], col[ok]] = 1
            disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(r) + 1,) * 2)
            mask |= cv2.dilate(layer, disc)[pad:-pad, pad:-pad]
        full = np.zeros(self.camera.shape, bool)
        # The right image area can reach past the image edge. Those pixels are treated apart below.
        c0, c1 = max(u0, 0), min(u1, full.shape[1])
        full[v0:v1, c0:c1] = mask[:, c0 - u0:c1 - u0] > 0
        return full

    def _near(self, frame, ball, margin):
        """False only when a whole link, as a ball around it, is clear of both image areas and of the air above the patch."""
        centre, r = frame[:3, :3] @ ball[0] + frame[:3, 3], ball[1] + margin
        if abs(centre[0] - .450) < WINDOW_M[0] + r and abs(centre[1]) < WINDOW_M[1] + r:
            return True
        x, y, z = self.back[:3, :3] @ centre + self.back[:3, 3]
        near = z - r
        if z + r <= .05:
            return False
        if near <= .05:
            return True
        # Largest reach of the ball in the image: its nearest depth with its sideways extent.
        for (u0, u1, v0, v1), side in zip(self.areas, (0, self.camera.baseline_m)):
            bounds = []
            for value, f, c in ((x - side, self.f[0], self.c[0]), (y, self.f[1], self.c[1])):
                ends = [f * (value + d) / depth + c for d in (-r, r) for depth in (near, z + r)]
                bounds.append((min(ends) - 2, max(ends) + 2))
            if bounds[0][0] < u1 and bounds[0][1] > u0 and bounds[1][0] < v1 and bounds[1][1] > v0:
                return True
        return False

    def draw(self, frames, margin):
        """Depth picture for one set of link poses, or None when the arm is nowhere near the patch."""
        parts = [p @ frames[k][:3, :3].T + frames[k][:3, 3]
                 for k, p, ball in zip(self.names, self.points, self.balls) if self._near(frames[k], ball, margin)]
        if not parts:
            return None
        body = np.concatenate(parts)
        cam = body @ self.back[:3, :3].T + self.back[:3, 3]
        front = cam[:, 2] > .05
        body, cam = body[front], cam[front]
        z = cam[:, 2]
        left = cam[:, :2] / z[:, None] * self.f + self.c
        covered = self._covered(left, z, self.areas[0], margin)
        hidden = self._covered(left - np.stack([self.f[0] * self.camera.baseline_m / z, np.zeros(len(z))], 1),
                               z, self.areas[1], margin)
        # Points of the arm above the patch count as wrong desk heights wherever the image shows them.
        above = (abs(body[:, 0] - .450) < WINDOW_M[0]) & (abs(body[:, 1]) < WINDOW_M[1])
        if covered is None and hidden is None and not above.any():
            return None
        depth = self.desk.copy()
        if covered is not None:
            depth = np.where(covered, self.obstacle, depth)
        if hidden is not None:
            ok = self.patch & (self.right_u >= 0) & (self.right_u < depth.shape[1])
            behind = np.zeros_like(ok)
            behind[ok] = hidden[self.v[ok], self.right_u[ok]]
            depth = np.where(behind, self.obstacle, depth)
        u, v = np.round(left[above]).astype(int).T
        ok = (u >= 0) & (u < depth.shape[1]) & (v >= 0) & (v < depth.shape[0])
        np.fmin.at(depth, (v[ok], u[ok]), z[above][ok])
        return depth

    def refusal(self, frames, margin):
        """None when the desk check still passes with the arm in this pose, else its reason."""
        if not all(np.shape(frames.get(k)) == (4, 4) and np.isfinite(frames[k]).all() for k in self.names):
            return "the arm pose is not a number"
        depth = self.draw(frames, margin)
        if depth is None:
            return None
        try:
            self.measure(depth)
        except ValueError as exc:
            return str(exc)
        return None


def check(camera, shape, low, posture, legs, *, stopped=lambda: False):
    """Every sample of the way out, for every fit of the hand correction, at rest and with the start offset kept.

    The way back is the exact reverse of the way out, which is checked here again, so the same pictures cover it.
    """
    if tuple(leg.name for leg in legs) != NAMES + BACK or any(
            not np.array_equal(a.q, b.q[::-1]) for a, b in zip(legs[:5], reversed(legs))):
        raise GuardError("Need the complete round trip to check the camera view")
    if not all(np.isfinite(q).all() for q in (posture.left, posture.held, posture.jaw_mm, *(leg.q for leg in legs))):
        raise GuardError("The arm pose is not a number, so the camera view cannot be checked")
    # The approach first: it is the leg that depends on where the remote lies.
    view = View(camera, shape, low, posture.jaw_mm)
    samples, poses = _samples(view, posture, reversed(legs[:5]), legs[0], stopped,
                              "The arm would hide the desk from the camera on the way to the remote", ADVICE)
    return dict(samples=samples, poses=poses, covers_return=True, margin_mm=_margins())


def check_way(view, posture, legs, *, stopped=lambda: False):
    """The same check for a way that is flown once, from the live joints down to hanging."""
    if not all(np.isfinite(q).all() for q in (posture.left, posture.held, posture.jaw_mm, *(leg.q for leg in legs))):
        raise GuardError("The arm pose is not a number, so the camera view cannot be checked")
    samples, poses = _samples(view, posture, legs, legs[0], stopped,
                              "The arm would hide the desk from the camera on the way down", "Nothing has moved")
    return dict(samples=samples, poses=poses, margin_mm=_margins())


def _margins():
    return {k: round(1000 * v, 1) for k, v in MARGIN_M.items()}


def _samples(view, posture, legs, first, stopped, refused, advice):
    """Every sample at rest, with and without the start offset, for every fit. The first leg also from the live joints."""
    model = unfold.arm_model()
    residual = posture.left - unfold.settled(model, posture.held)
    report, poses = {}, 0
    for leg in legs:
        rest = [unfold.settled(model, q) for q in leg.q]
        if leg is first:
            rest.insert(0, posture.left)
        for i, q in enumerate(rest):
            if stopped():
                raise GuardError("Stopped")
            for pose in (q, q + residual):
                fits = model.fk_fits(pose)
                if set(fits) != set(MARGIN_M):
                    raise GuardError("Need every fit of the left-hand correction to check the camera view")
                for fit, frames in fits.items():
                    poses += 1
                    reason = view.refusal(frames, MARGIN_M[fit])
                    if reason:
                        raise GuardError(f"{refused} (leg {leg.name}, {100 * i // len(rest)} percent: {reason}). {advice}")
        report[leg.name] = len(rest)
    return report, poses
