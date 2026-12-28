"""The real left hand is lower than its joint readings say: one measured correction for every part that uses the hand.

The ruler (27 and 28 December 2026) put the left hand about 3 cm lower than the joints say. The marker fits of 28 December
explain most of it with two terms per joint::

    q_link = q_read - delta_rad - bend_rad_Nm * gravity_torques(q_read)

* ``delta`` is a constant offset. It is in the left joint origins of the robot description, so MoveIt, cuRobo, the table
  guard, the arm cut-out in the camera scene and the Studio view all get it from the same model.
* ``bend`` grows with the load, so it cannot be in a URDF. ``pipeline.droop.ChainModel`` adds it.
* Neither is the motor sag. Joint readings already contain the sag, so ``GravityModel`` predicts readings as before.

The camera pose comes from the same fit, and the table height from the tape in that frame. Arm, camera and table go in
together: with only one of them the hand misses the object. :func:`parts` looks at every copy, :func:`require_whole`
refuses a mix.

There is no switch. A model file whose left joint origins carry ``delta`` is corrected, one with the old origins is not.
Only fit B passed its own checks, so the arm aims with B. Room above the table is the lowest of all three fits.
Joint readings, commands and joint limits stay in encoder angles. See docs/LEFT_HAND_CORRECTION.md.
"""

from __future__ import annotations

import hashlib
import json
import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(__file__).resolve().parent / "calib" / "left_hand_correction.json"
# The arm as described before the correction. The marker fit, the zero guide and the joint audit measure against it.
NOMINAL_URDF = Path(__file__).resolve().parent / "model" / "openarm_v10_nominal.urdf"

CORRECTED, PLAIN, UNKNOWN = "corrected", "not corrected", "unknown"
TOL_RAD = 2e-6          # joint origins are written with 6 decimals or more
TOL_CAMERA = 1e-5       # m and rad
TOL_TABLE_M = 5e-4


class MixedModelError(RuntimeError):
    """Some parts carry the left-hand correction and others do not."""


@dataclass(frozen=True)
class Fit:
    name: str
    delta: np.ndarray       # rad, per joint
    bend: np.ndarray        # rad per N m, per joint


@dataclass(frozen=True)
class Correction:
    fits: Tuple[Fit, ...]           # the one to aim with first
    nominal: np.ndarray             # 7 x 3 x 3, left joint origins before the correction
    origins: np.ndarray             # 7 x 3 x 3, with the offsets of the aim fit
    turns: np.ndarray               # 7 x 3, what the offsets add to roll, pitch and yaw of each origin
    T_body_cam: np.ndarray
    table_top_z: float
    table_top_z_before: float
    digest: str

    @property
    def aim(self) -> Fit:
        return self.fits[0]


# Left joint axes of the V1 description, for the offsets in the joint origins.
AXES = ((0, 0, 1), (-1, 0, 0), (0, 0, 1), (0, 1, 0), (0, 0, 1), (1, 0, 0), (0, 1, 0))


def _rotation(rpy: Sequence[float]) -> np.ndarray:
    (cr, sr), (cp, sp), (cy, sy) = ((math.cos(float(v)), math.sin(float(v))) for v in rpy)
    return (np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]]) @ np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
            @ np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]]))


def _angle(A: np.ndarray, B: np.ndarray) -> float:
    return float(np.linalg.norm(A - B) / math.sqrt(2.0))    # rad, for small angles


@lru_cache(maxsize=None)
def load(path: Path = DATA) -> Correction:
    raw = Path(path).read_bytes()
    d = json.loads(raw)
    if d.get("arm") != "left" or d.get("aim") != "B" or set(d["fits"]) != {"B", "A", "AB"}:
        raise ValueError("Need left fit B and both clearance cross-checks")
    names = [d["aim"]] + [n for n in d["fits"] if n != d["aim"]]
    fits = tuple(Fit(n, np.array(d["fits"][n]["delta_rad"], float), np.array(d["fits"][n]["bend_rad_Nm"], float))
                 for n in names)
    if any(v.shape != (7,) or not np.isfinite(v).all() for f in fits for v in (f.delta, f.bend)):
        raise ValueError("Incomplete or non-finite left correction")
    rpy = np.array(d["nominal_origin_rpy"], float).reshape(7, 3)
    # Every left origin turns about one of its own rpy axes only, so the offset is a change of that one number.
    turns = np.array([-np.array(axis, float) * off for axis, off in zip(AXES, fits[0].delta)])
    return Correction(fits, np.array([_rotation(r) for r in rpy]), np.array([_rotation(r) for r in rpy + turns]), turns,
                      np.array(d["camera"]["T_body_cam_m"], float).reshape(4, 4), float(d["table_top_z"]),
                      float(d["table_top_z_before"]), hashlib.sha256(raw).hexdigest())


def state_of(origins: Sequence[np.ndarray]) -> str:
    """Do these seven left joint origins (3x3 rotations) carry the correction?"""
    c = load()
    if max(_angle(a, b) for a, b in zip(origins, c.origins)) < TOL_RAD:
        return CORRECTED
    return PLAIN if max(_angle(a, b) for a, b in zip(origins, c.nominal)) < TOL_RAD else UNKNOWN


def of_model(origins: Sequence[np.ndarray]) -> Optional[Correction]:
    return load() if state_of(origins) == CORRECTED else None


# ------------------------------------------------------------------ is every part the same?


def urdf_state(text: str) -> str:
    """State of the left arm in a URDF text."""
    rpy = {j.get("name"): (j.find("origin").get("rpy") if j.find("origin") is not None else None) or "0 0 0"
           for j in ET.fromstring(text).findall("joint")}
    try:
        return state_of([_rotation([float(v) for v in rpy[f"openarm_left_joint{i}"].split()]) for i in range(1, 8)])
    except KeyError:
        return UNKNOWN


def _chain_state(path: Path) -> str:
    rpy = {j["name"]: j["rpy"] for j in json.loads(path.read_text())["joints"]}
    return state_of([_rotation(rpy[f"openarm_left_joint{i}"]) for i in range(1, 8)])


def _camera_state(T: np.ndarray) -> str:
    D = np.abs(np.asarray(T, float) - load().T_body_cam)
    return CORRECTED if float(D.max()) < TOL_CAMERA else PLAIN


def _table_state(path: Path) -> str:
    """Only the fitted normal height and the old pre-correction height identify a state.

    Any other configured table top is unknown and refuses the whole-model check: a
    static table at a different height silently disagrees with the fitted camera
    pose, table height and arm offsets, even if the arm and camera files agree.
    """
    import yaml

    top, c = float(yaml.safe_load(path.read_text())["table"]["top_z"]), load()
    if abs(top - c.table_top_z) < TOL_TABLE_M:
        return CORRECTED
    if abs(top - c.table_top_z_before) < TOL_TABLE_M:
        return PLAIN
    return f"{UNKNOWN} (static table top_z {top:.4f} m is neither fitted {c.table_top_z:.4f} m nor old {c.table_top_z_before:.4f} m)"


def parts(root: Path = ROOT, *, curobo: Optional[Path] = None) -> Dict[str, str]:
    """{file: state} for every copy in this repository that must carry the correction, or none of them.

    ``curobo`` adds the arm files cuRobo plans with (``OPENARM_CUROBO_HOME``), which are outside the repository."""
    from pipeline.hand_eye import load_hand_eye
    from pipeline.sync_camera_mount import body_to_camera_T, load_mount

    model, calib = root / "pipeline" / "model", root / "pipeline" / "calib"
    out: Dict[str, str] = {}

    def look(path: Path, fn) -> None:
        try:
            state = fn(path)
        except (OSError, KeyError, TypeError, ValueError, ET.ParseError) as e:
            state = f"{UNKNOWN} ({e})"
        if state:
            out[str(path.relative_to(root)) if path.is_relative_to(root) else str(path)] = state

    for name in ("openarm_v10_bimanual.urdf", "openarm_left_arm.urdf"):
        look(model / name, lambda p: urdf_state(p.read_text()))
    look(calib / "openarm_v10_chain.json", _chain_state)
    look(calib / "hand_eye.yaml", lambda p: _camera_state(load_hand_eye(p)["T_base_cam"]))
    look(calib / "camera_mount.yaml", lambda p: _camera_state(body_to_camera_T(load_mount(p))))
    look(root / "config" / "static_scene.yaml", _table_state)
    if curobo and CORRECTED in out.values():
        import yaml
        for suffix in ("", "_free"):
            base = Path(curobo) / "robot" / ("openarm_left_v10" + suffix)
            def configured(path):
                urdf = Path(yaml.safe_load(path.read_text())["kinematics"]["urdf_path"])
                if urdf.resolve() != path.with_suffix(".urdf").resolve():
                    return UNKNOWN
                return urdf_state(urdf.read_text())
            look(base.with_suffix(".yml"), configured)
    for p in sorted((Path(curobo) / "robot").glob("openarm_left_v10*.urdf")) if curobo else []:
        look(p, lambda p: urdf_state(p.read_text()))
    return out


def mix(states: Dict[str, str]) -> Optional[str]:
    """Plain text when the parts do not belong together, else None."""
    if len(set(states.values())) == 1 and set(states.values()) <= {CORRECTED, PLAIN}:
        return None
    by: Dict[str, List[str]] = {}
    for name, s in states.items():
        by.setdefault(s, []).append(name)
    return ("Only a part of the left-hand correction is installed, so the camera, the table and the arm do not match. "
            + "; ".join(f"{s}: {', '.join(n)}" for s, n in sorted(by.items()))
            + ". Run python3 scripts/left_hand_correction.py")


def require_whole(root: Path = ROOT, **kw) -> str:
    """The common state of all parts. Raises :class:`MixedModelError` on a mix."""
    states = parts(root, **kw)
    text = mix(states)
    if text:
        raise MixedModelError(text)
    return next(iter(states.values()))
