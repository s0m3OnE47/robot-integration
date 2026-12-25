#!/usr/bin/env python3
"""Tests for the Studio web app (studio/). No GPU, ROS, camera or arm needed.

    python3 -m pytest tests/test_studio.py -q
"""

from __future__ import annotations

import http.client
import json
import queue
import re
import subprocess
import sys
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from studio import app, engine  # noqa: E402

P1 = np.array([[300.0, 0, 320, 0], [0, 300.0, 200, 0], [0, 0, 1, 0]])
T = np.array([[0, 0, 1, 0.1], [-1, 0, 0, 0.2], [0, -1, 0, 0.3], [0, 0, 0, 1.0]])


def test_pixel_chain_matches_hand_calculation():
    r = engine.pixel_chain(np.full((400, 640), 0.6), P1, T, 420, 100, table_z=0.4)
    assert r["cam"] == pytest.approx([0.2, -0.2, 0.6])
    assert r["body"] == pytest.approx([0.7, 0.0, 0.5])
    assert r["above_table_mm"] == pytest.approx(100.0)


def test_pixel_chain_ignores_bad_depth_and_rejects_outside():
    d = np.full((400, 640), np.nan)
    assert engine.pixel_chain(d, P1, T, 5, 5)["valid"] is False
    d[4, 4] = 0.5
    assert engine.pixel_chain(d, P1, T, 5, 5)["z_m"] == 0.5
    for u, v in ((-1, 0), (640, 0), (0, 400)):
        with pytest.raises(ValueError):
            engine.pixel_chain(d, P1, T, u, v)


def test_densify_keeps_ends_and_limits_step():
    q = np.array([[0.0, 0.0], [0.5, -0.1], [0.5, 0.3]])
    s = engine.densify(q, 4.0, step=0.02)
    a = np.array([x["q"] for x in s])
    t = [x["t"] for x in s]
    assert np.allclose(a[0], q[0]) and np.allclose(a[-1], q[-1])
    assert np.abs(np.diff(a, axis=0)).max() <= 0.02 + 1e-9
    assert t[0] == 0 and t[-1] == 4.0 and all(y > x for x, y in zip(t, t[1:]))
    assert len(engine.densify(q[:1], 1.0)) == 1


def test_jsonable_gives_strict_json():
    x = engine.jsonable({"a": np.float32(1.5), "b": np.array([1.0, np.nan]), 3: Path("/x"), "c": (np.int64(2), float("inf"))})
    assert json.loads(json.dumps(x, allow_nan=False)) == {"a": 1.5, "b": [1.0, None], "3": "/x", "c": [2, None]}


@pytest.fixture()
def server():
    eng = SimpleNamespace(busy=False, jobs=queue.Queue(), run_dir=None, traj={}, snapshot=lambda: {"ok": 1},
                          services={k: {"state": "ready", "note": ""} for k in ("camera", "planner", "moveit")},
                          pixel=lambda u, v: engine.pixel_chain(np.ones((400, 640)), P1, T, u, v))
    srv = ThreadingHTTPServer(("127.0.0.1", 0), app.make_handler(eng))
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    def ask(method, path, body=None, **headers):
        c = http.client.HTTPConnection("127.0.0.1", srv.server_port, timeout=5)
        c.request(method, path, None if body is None else json.dumps(body), headers)
        r = c.getresponse()
        return r.status, r.read()

    yield eng, ask
    srv.shutdown()
    srv.server_close()


def test_other_sites_and_hosts_are_refused(server):
    eng, ask = server
    run = {"prompt": "remote", "source": "live"}
    assert ask("GET", "/api/state")[0] == 200
    assert ask("GET", "/api/state", Host="evil.test")[0] == 403
    assert ask("POST", "/api/run", run, Origin="http://evil.test")[0] == 403
    assert eng.jobs.empty()


def test_run_input_is_checked(server):
    eng, ask = server
    assert ask("POST", "/api/run", {"prompt": "  ", "source": "live"})[0] == 400
    assert ask("POST", "/api/run", {"prompt": "remote", "source": "execute"})[0] == 400
    assert ask("POST", "/api/run", {"prompt": " remote  control. ", "source": "live"})[0] == 200
    assert eng.jobs.get_nowait() == ("run", {"prompt": "remote control.", "source": "live"})
    eng.busy = True
    assert ask("POST", "/api/run", {"prompt": "remote", "source": "live"})[0] == 409
    assert ask("POST", "/api/release")[0] == 409


def test_files_stay_inside_static(server):
    _, ask = server
    assert ask("GET", "/")[0] == 200
    for p in ("/../engine.py", "/%2e%2e/engine.py", "/capture/../../x", "/live/../info.json", "/nope.js"):
        assert ask("GET", p)[0] == 404, p
    assert ask("GET", "/api/pixel?u=700&v=1")[0] == 400
    assert ask("GET", "/api/pixel?u=x")[0] == 400


def test_moveit_worker_refuses_the_robot_domain():
    r = subprocess.run([sys.executable, str(ROOT / "studio" / "moveit_worker.py")], input="", text=True, timeout=30,
                       capture_output=True, env={"PATH": "/usr/bin:/bin", "ROS_DOMAIN_ID": "0"})
    assert r.returncode != 0 and "43" in r.stdout + r.stderr


def test_no_motion_path_in_the_source():
    src = "\n".join(p.read_text() for p in (ROOT / "studio").glob("*") if p.suffix in (".py", ".zsh"))
    for bad in (r"--execute", r"--live\b", r"ExecuteTrajectory", r"FollowJointTrajectory", r"execute_trajectory",
                r"openarm_pick\.zsh", r"plan_only\s*=\s*False", r"use_fake_hardware:=false", r"\bcan[01]\b"):
        assert not re.search(bad, src), bad
    assert re.search(r"plan_only\s*=\s*True", src)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
