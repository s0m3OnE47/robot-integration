"""Real room between the left hand and the table: the number a ruler would show.

The table guard measures a few protective points. This is the hand itself: the outer points of the fingers, the palm and
the last link, taken from the meshes of the robot description (``scripts/gen_kinematics_chain.py`` writes them). Each fit
of the left-hand correction puts the hand somewhere else, so there is one number per fit. The lowest one counts.

``q`` is always in encoder angles of the resting arm, with the motor sag in it. ``jaw`` is the travel of each finger, in
metres. Pure NumPy.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Sequence, Tuple

import numpy as np

SHAPE = Path(__file__).resolve().parent / "model" / "openarm_left_hand.json"
JAW_OPEN_M = 0.044
FRONT_END_M = np.array([0.0, 0.0023, 0.0955])   # middle of the rounded front end of the left finger, jaw closed


@lru_cache(maxsize=None)
def _shape() -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    return {name: (np.array(p["slide"], float), 1e-3 * np.array(p["points"], float))
            for name, p in json.loads(SHAPE.read_text())["parts"].items()}


def outer_points(jaw: float = JAW_OPEN_M) -> Dict[str, np.ndarray]:
    """{part: points} in the frame of openarm_left_hand."""
    return {name: P + slide * jaw for name, (slide, P) in _shape().items()}


def distances(scene: Any, hand: np.ndarray, points: Dict[str, np.ndarray]) -> Dict[str, Tuple[float, str]]:
    """{part: (metres to the nearest static box, its id)} for the hand pose ``hand``. Negative means inside."""
    out = {}
    for name, P in points.items():
        W = P @ hand[:3, :3].T + hand[:3, 3]
        out[name] = min((float(b.sdf(W).min()), b.id) for b in scene.boxes)
    return out


def rooms(scene: Any, model: Any, q: Sequence[float], jaw: float = JAW_OPEN_M) -> Dict[str, float]:
    """{fit: smallest distance of the hand to the static boxes, metres}. Without the correction the only key is ""."""
    points = outer_points(jaw)
    return {fit: min(distances(scene, frames["openarm_left_hand"], points).values())[0]
            for fit, frames in model.fk_fits(q).items()}


def front_ends(model: Any, q: Sequence[float], jaw: float) -> Dict[str, Dict[str, np.ndarray]]:
    """{fit: {finger: xyz}} of the middle of each rounded front end, where the ruler is held."""
    out = {}
    for fit, frames in model.fk_fits(q).items():
        T = frames["openarm_left_hand"]
        out[fit] = {name: T[:3, :3] @ (FRONT_END_M * [1, side, 1] + [0, side * jaw, 0]) + T[:3, 3]
                    for name, side in (("left_finger", 1), ("right_finger", -1))}
    return out
