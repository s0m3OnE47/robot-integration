"""The gate in front of a live pick-and-place trial (Bunty, 2026-11-27).

A live trial may start only when a dry-run batch of the SAME layout proves it:

* at least ``MIN_TRIALS`` trials, every one passed, none sent motion, all dry runs;
* every planned pose of every trial (grasp TCP, carry via, pre-release, release) at least ``MIN_MARGIN_M`` from
  every limit of the zone the live trial will use;
* that zone is not a dry-run-only extension;
* the batch's session box matches the live session's box (``drop_place.box_key_matches``: 3 mm, 2 deg, 3 mm rim);
* the batch is recent (``MAX_AGE_S``), and its layout preflight (if it ran one) said OK.

Nothing here relaxes a planner limit; the live trial itself still runs every zone refusal, guard and the
plan-before-move check.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

MIN_TRIALS = 10
MIN_MARGIN_M = 0.005
MAX_AGE_S = 6 * 3600


@dataclass
class GateResult:
    ok: bool
    reasons: List[str] = field(default_factory=list)
    evidence: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {"ok": self.ok, "reasons": self.reasons, "evidence": self.evidence}


def _batch_time(d: Path) -> Optional[float]:
    try:
        return datetime.strptime(d.name[:15], "%Y%m%d_%H%M%S").timestamp()
    except ValueError:
        return None


def check_live_gate(gate_dir: Path, zone: Any, live_box_key: Optional[Dict[str, float]], *,
                    now: Optional[float] = None, min_trials: int = MIN_TRIALS, min_margin_m: float = MIN_MARGIN_M,
                    max_age_s: float = MAX_AGE_S) -> GateResult:
    from .drop_place import box_key_matches
    from .layout_preflight import trial_poses, zone_margins

    gate_dir = Path(gate_dir)
    reasons: List[str] = []
    ev: Dict[str, Any] = {"gate": gate_dir.name, "zone": getattr(zone, "name", None)}
    if zone is None or getattr(zone, "dry_run_only", True):
        reasons.append(f"zone {getattr(zone, 'name', zone)!r} is not approved for motion")
    recs = []
    for f in sorted(gate_dir.glob("T*.json")):
        if f.stem.endswith("R"):
            continue
        try:
            recs.append(json.loads(f.read_text()))
        except (OSError, json.JSONDecodeError):
            reasons.append(f"unreadable trial record {f.name}")
    ev["trials"] = len(recs)
    if len(recs) < min_trials:
        reasons.append(f"{len(recs)} dry-run trials, need {min_trials}")
    failed = [r.get("trial") for r in recs if not r.get("ok")]
    if failed:
        reasons.append(f"dry-run trials failed: {failed}")
    moved = [r.get("trial") for r in recs if r.get("motion_sent") not in (0, None) or r.get("dry_run") is False]
    if moved:
        reasons.append(f"not dry runs (motion sent): {moved}")
    worst = {"x": None, "y": None, "z": None}
    for r in recs:
        zr = (r.get("zones") or {})
        if zone is not None and zr and any(v != zone.name for v in zr.values()):
            reasons.append(f"{r.get('trial')} planned in {zr}, not in {zone.name!r}")
        if not r.get("ok") or zone is None:
            continue
        m = zone_margins(trial_poses(r), zone)["min"]
        for a, v in m.items():
            if v is not None and (worst[a] is None or v < worst[a]):
                worst[a] = v
    ev["min_margin_mm"] = {a: None if v is None else round(v * 1e3, 1) for a, v in worst.items()}
    short = {a: v for a, v in ev["min_margin_mm"].items() if v is None or v < min_margin_m * 1e3}
    if recs and short:
        reasons.append(f"poses closer than {min_margin_m * 1e3:.0f} mm to a zone limit (mm): {short}")
    sess = {}
    if (gate_dir / "session.json").exists():
        sess = json.loads((gate_dir / "session.json").read_text())
    gate_key = (sess.get("drop_map") or {}).get("box_key")
    ev["gate_box_key"], ev["live_box_key"] = gate_key, live_box_key
    if not gate_key or not live_box_key:
        reasons.append("box pose of the gate or of the live session unknown: cannot prove the same layout")
    elif not box_key_matches(gate_key, live_box_key):
        reasons.append("the box moved since the dry-run gate (box key differs): re-run the 10 dry-run trials")
    pf = sess.get("preflight")
    if pf is not None and pf.get("verdict") != "OK":
        reasons.append(f"the gate's layout preflight was {pf.get('verdict')}")
    t0 = _batch_time(gate_dir)
    now = time.time() if now is None else now
    if t0 is None or now - t0 > max_age_s:
        reasons.append(f"the dry-run gate is older than {max_age_s / 3600:.0f} h (or undated)")
    return GateResult(ok=not reasons, reasons=reasons, evidence=ev)


__all__ = ["check_live_gate", "GateResult", "MIN_TRIALS", "MIN_MARGIN_M"]
