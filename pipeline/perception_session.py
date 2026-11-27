"""Warm pick-and-place perception for a session of trials (Arjun's harness). Dry run: passive captures only.

    from pipeline.perception_session import PerceptionSession
    ps = PerceptionSession(prompt="remote control. box.")     # needs pipeline.perception_server running
    init = ps.init()               # 5 spaced frames -> table init + session box (median over the frames)
    if not init["ok"]: refuse the session (init["reason"])
    t = ps.trial()                 # one fresh frame -> run_dir, table watch, box (cached while valid)
    t["run_dir"], t["watch"], t["box"], t["timing_ms"]

Why 5 spaced frames: the FFS table plane wobbles slowly (tilt std 0.15-0.17 deg across seconds, 0.08 deg
within one second; height std 0.75 mm). With a 3-frame reference, 1.3 % of watches abort on the 0.5 deg
tilt limit with nothing moved; with 5 spaced frames, 0.4 %. The 3 mm spread limit is applied to all 5
frames, unchanged (a 5-frame spread exceeds 3 mm on about 4 % of sessions with nothing moved).

The box is measured once, as the median over the init frames, and reused for a trial only while that trial's
table watch passes and the box's mask still overlaps the session's (IoU >= 0.85); otherwise it is
re-measured on the trial's own frame.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import pickplace_perception as PP
from .perception_client import warm_capture_detail

DEFAULT_PROMPT = "remote control. box."
INIT_FRAMES = 5
INIT_INTERVAL_S = 0.4
HELD_OFFSET_M = 0.0125


class PerceptionSession:
    def __init__(self, prompt: str = DEFAULT_PROMPT, *, container_id: str = "box", init_frames: int = INIT_FRAMES,
                 init_interval_s: float = INIT_INTERVAL_S, held_offset_m: Optional[float] = HELD_OFFSET_M,
                 log=lambda *_a: None) -> None:
        self.prompt = prompt
        self.container_id = container_id
        self.init_frames = max(3, int(init_frames))
        self.init_interval_s = float(init_interval_s)
        self.held_offset_m = held_offset_m
        self.log = log
        self.table: Optional[Dict[str, Any]] = None
        self.box: Optional[Dict[str, Any]] = None
        self.init_runs: List[Path] = []

    def init(self) -> Dict[str, Any]:
        tm: Dict[str, float] = {}
        t = time.perf_counter()
        r = warm_capture_detail(self.prompt, n=self.init_frames, interval_s=self.init_interval_s, seg_once=True)
        tm["capture"] = (time.perf_counter() - t) * 1e3
        self.init_runs = [Path(d) for d in r["run_dirs"]]
        t = time.perf_counter()
        self.table = PP.table_init(self.init_runs, log=self.log)
        tm["table_init"] = (time.perf_counter() - t) * 1e3
        out: Dict[str, Any] = {"ok": bool(self.table.get("ok")), "reason": self.table.get("reason"),
                               "table": {k: v for k, v in self.table.items() if k != "fits"},
                               "captures": [d.name for d in self.init_runs], "capture_timing_ms": r["timing_ms"]}
        if self.table.get("ok"):
            t = time.perf_counter()
            self.box = PP.box_geometry_session(self.init_runs, self.container_id, table_z=self.table["top_z"],
                                               held_offset_m=self.held_offset_m)
            tm["box_session"] = (time.perf_counter() - t) * 1e3
            out["box"] = self.box
        tm["total"] = sum(tm.values())
        out["timing_ms"] = tm
        return out

    def trial(self, *, phases=("grasp", "place")) -> Dict[str, Any]:
        """One fresh frame for a trial; the table watch for each descent phase is measured on it (dry run: no
        new frame without motion)."""
        if not (self.table and self.table.get("ok")):
            raise RuntimeError("session not initialised (call init() and check it passed)")
        tm: Dict[str, float] = {}
        t = time.perf_counter()
        r = warm_capture_detail(self.prompt, n=1)
        tm["capture"] = (time.perf_counter() - t) * 1e3
        run_dir = Path(r["run_dirs"][0])
        t = time.perf_counter()
        w = PP.table_watch(run_dir, phases[0], self.table)
        tm["table_watch"] = (time.perf_counter() - t) * 1e3
        watches = {p: dict(w, stage=p) for p in phases}
        t = time.perf_counter()
        box = (PP.box_geometry_cached(run_dir, self.box, w, self.container_id, held_offset_m=self.held_offset_m)
               if self.box else PP.box_geometry(run_dir, self.container_id, table_z=self.table["top_z"],
                                                held_offset_m=self.held_offset_m))
        tm["box"] = (time.perf_counter() - t) * 1e3
        tm["total"] = sum(tm.values())
        return {"ok": bool(w.get("ok")) and bool(box.get("ok")), "run_dir": run_dir, "capture": run_dir.name,
                "watch": watches, "box": box, "labels": r["labels"], "capture_timing_ms": r["timing_ms"][0],
                "timing_ms": tm}


__all__ = ["PerceptionSession", "DEFAULT_PROMPT", "INIT_FRAMES", "INIT_INTERVAL_S"]
