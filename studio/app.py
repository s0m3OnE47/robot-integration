"""OpenArm Studio: the whole pick pipeline in one local web app.

    Grounded-SAM-2/.venv/bin/python -m studio.app            # http://127.0.0.1:8765
    ... --idle                                               # page only; "Load models" loads the rest (the service)
    ... --desk-only                                          # camera and desk setup only, no robot starts
    ... --no-services                                        # interface and recorded capture only

Standard-library HTTP server, bound to this computer. See studio/README.md.
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import os
import signal
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

from studio.desk import BUSY as DESK_BUSY
from studio.desk_session import DeskError
from studio.engine import LIVE, ROOT, STAGES, Engine, jsonable
from studio.real_pick import AIR_MODES, CONFIRM, OBJECT, object_name

STATIC = Path(__file__).resolve().parent / "static"
IMAGES = {"left": "left.png", "right": "right.png", "boxes": "sam31/boxes.png", "mask": "sam2/masks_overlay.png",
          "depth": "ffs/depth.png", "disp": "ffs/disp.png"}
# Nothing here is given out while an air check waits for its tape readings, live or recorded. The plain left and right
# pictures stay. The depth picture goes too: its colours are distances.
PLACE_GETS = frozenset(("/api/pixel", "/api/cloud", "/api/trajectory", "/api/real/target", "/live/depth.jpg",
                        "/capture/boxes", "/capture/mask", "/capture/depth", "/capture/disp"))
PLACE_HIDDEN = "Hidden until the tape readings of the remote are accepted or this run ends"
# Each of these checks that nothing else runs and then starts something. One at a time, so two requests cannot both pass.
STARTS = ("/api/run", "/api/real/start", "/api/robot/start", "/api/release", "/api/start", "/api/desk/start")
DESK_POSTS = frozenset(("/api/start", "/api/release", "/api/desk/start", "/api/desk/capture", "/api/desk/cancel",
                        "/api/real/beat", "/api/real/stop", "/api/real/power_off"))


def robot_model() -> bytes:
    """All link meshes: uint32 header length, JSON header, then the raw arrays it describes."""
    z = np.load(ROOT / "pipeline" / "model" / "zero_guide.npz")
    links, blobs, off = [], [], 0
    for name in sorted({k.rsplit("__", 1)[0] for k in z.files if "__" in k}):
        e = {"name": name}
        poly = z[f"{name}__polys"].astype("<u4")
        # one colour per triangle, so the triangles are written out unindexed
        arrays = {"pos": z[f"{name}__points"][poly].astype("<f4"), "nrm": z[f"{name}__normals"][poly].astype("<f4"),
                  "col": np.repeat(z[f"{name}__colors"][:, None], 3, 1).astype("u1")}
        for k, a in arrays.items():
            b = a.tobytes()
            b += b"\0" * (-len(b) % 4)
            e[k] = [off, int(a.size)]
            blobs.append(b)
            off += len(b)
        links.append(e)
    head = json.dumps({"links": links}).encode()
    head += b" " * (-len(head) % 4)
    return np.array([len(head)], "<u4").tobytes() + head + b"".join(blobs)


def make_handler(eng: Engine):
    cache = {}
    gate = threading.Lock()
    desk = getattr(eng, "desk", None)
    desk_only = getattr(eng, "desk_only", False)

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):  # quiet
            pass

        def place_hidden(self) -> bool:
            return bool(getattr(getattr(eng, "real", None), "place_hidden", bool)())

        def send(self, body: bytes, ctype: str = "application/json", code: int = 200, cache_s: int = 0) -> None:
            if code == 200 and self.command == "GET" and urlparse(self.path).path in PLACE_GETS and self.place_hidden():
                body, ctype, code, cache_s = json.dumps({"error": PLACE_HIDDEN}).encode(), "application/json", 409, 0
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", f"max-age={cache_s}" if cache_s else "no-store")
            self.end_headers()
            self.wfile.write(body)

        def js(self, x, code: int = 200) -> None:
            self.send(json.dumps(jsonable(x)).encode(), code=code)

        def local(self) -> bool:
            """Only pages served by this app may talk to it (blocks DNS rebinding and other sites)."""
            host = (self.headers.get("Host") or "").rsplit(":", 1)[0]
            origin = self.headers.get("Origin")
            return host in ("127.0.0.1", "localhost") and (
                origin is None or urlparse(origin).netloc == self.headers.get("Host"))

        def do_GET(self) -> None:
            if not self.local():
                return self.js({"error": "forbidden"}, 403)
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            p = u.path
            if p in PLACE_GETS and self.place_hidden():      # send() asks again: a run can start during the work
                return self.js({"error": PLACE_HIDDEN}, 409)
            try:
                if p == "/api/weight":
                    return self.js(eng.weight.view())
                if p == "/api/state":
                    if hasattr(eng, "real") and hasattr(eng.real, "note_page"):
                        eng.real.note_page(q.get("page"))
                    return self.js(eng.snapshot())
                if p == "/api/real/target":
                    target = eng.real.state.get("target")
                    if not target or q.get("id") != target["token"]:
                        return self.js({"error": "no active target"}, 404)
                    f = ROOT / "outputs/auto_session" / target["token"] / "target.png"
                    return self.send(f.read_bytes(), "image/png")
                if p == "/api/calibration":
                    return self.js(eng.calibration())
                if p == "/api/pixel":
                    return self.js(eng.pixel(int(q["u"]), int(q["v"]), q.get("live") == "1"))
                if p == "/api/trajectory":
                    return self.js(eng.traj)
                if p == "/api/pose":
                    return self.js(eng.frames(eng.settled("left", eng.home["left"]), 0.044))
                if p == "/api/cloud":
                    return self.send(eng.cloud(q.get("live") == "1"), "application/octet-stream")
                if p == "/api/robot":
                    if "robot" not in cache:
                        cache["robot"] = robot_model()
                    return self.send(cache["robot"], "application/octet-stream", cache_s=3600)
                if p.startswith("/live/"):
                    name = p[6:]
                    f = LIVE / name if name in ("left.jpg", "right.jpg", "depth.jpg") else None
                    if f is None or not f.exists() or time.time() - f.stat().st_mtime > 3.0:
                        return self.js({"error": "no live frame"}, 404)
                    return self.send(f.read_bytes(), "image/jpeg")
                if p.startswith("/capture/"):
                    rel = IMAGES.get(p[9:])
                    f = eng.run_dir / rel if rel and eng.run_dir else None
                    if f is None or not f.exists():
                        return self.js({"error": "no such image"}, 404)
                    return self.send(f.read_bytes(), "image/png")
                f = (STATIC / ("index.html" if p == "/" else p.lstrip("/"))).resolve()
                if STATIC not in f.parents or not f.is_file():
                    return self.js({"error": "not found"}, 404)
                ct = "text/javascript" if f.suffix == ".js" else mimetypes.guess_type(f.name)[0] or "text/plain"
                data = f.read_bytes()
                if desk_only and f == STATIC / "index.html":
                    data = data.replace(b"<body>", b'<body class="desk-only">', 1)
                return self.send(data, ct)
            except (KeyError, ValueError) as e:
                return self.js({"error": str(e)}, 400)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_POST(self) -> None:
            n = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(min(n, 10000))
            if not self.local():
                return self.js({"error": "forbidden"}, 403)
            try:
                r = json.loads(body or b"{}")
            except ValueError:
                return self.js({"error": "bad JSON"}, 400)
            if not isinstance(r, dict):
                return self.js({"error": "expected an object"}, 400)
            if desk_only and self.path not in DESK_POSTS:
                return self.js({"error": "Camera only. Robot controls and planning are disabled."}, 403)
            if self.path == "/api/weight":
                try:
                    eng.weight.change(r)
                    return self.js({"ok": True})
                except (ValueError, OSError) as exc:
                    return self.js({"error": str(exc)}, 400)
            if getattr(getattr(eng, "weight", None), "demo", False):
                return self.js({"error": "Offline weight demo only"}, 403)
            if self.path.startswith("/api/desk/") and desk is None:
                return self.js({"error": "not found"}, 404)
            if self.path not in STARTS:                      # Stop and Cancel never wait for a start
                return self.act(r)
            seen = desk.epoch if desk else 0
            with gate:
                if desk and self.path != "/api/desk/start" and desk.active():
                    return self.js({"error": DESK_BUSY}, 409)
                return self.act(r, seen)

        def act(self, r: dict, seen: int = 0) -> None:
            if self.path == "/api/desk/cancel":
                return self.js({"ok": True, "cancelled": desk.cancel()})
            if self.path in ("/api/desk/start", "/api/desk/capture"):
                try:
                    if self.path.endswith("start"):
                        return self.js({"ok": True, "token": desk.start(r.get("confirm"), seen)})
                    desk.capture(r.get("token"), r.get("stage"), r.get("height_mm"))
                    return self.js({"ok": True})
                except DeskError as exc:
                    return self.js({"error": str(exc)}, 409)
            if self.path == "/api/run":
                prompt = " ".join(str(r.get("prompt") or "").split())[:80].strip(". ")
                if not prompt or r.get("source") not in ("live", "recorded"):
                    return self.js({"error": "give an object name and a source (live or recorded)"}, 400)
                if eng.busy or not eng.jobs.empty() or self.place_hidden():
                    return self.js({"error": "still working on the previous job"}, 409)
                eng.jobs.put(("run", {"prompt": prompt + ".", "source": r["source"]}))
                return self.js({"ok": True})
            if self.path == "/api/real/beat":
                if hasattr(eng.real, "note_page"):
                    eng.real.note_page(r.get("page"))
                return self.js({"ok": True})
            if self.path == "/api/real/stop":                # never refused: safe to press at any time
                if hasattr(eng.real, "note_page"):
                    eng.real.note_page(r.get("page"))
                ended = []
                also = threading.Thread(target=lambda: ended.append(desk.cancel("STOP ARM was pressed")), daemon=True)
                if desk:                                     # beside the arm Stop, never in front of it
                    also.start()
                try:
                    out = eng.real.stop()
                except Exception as exc:  # noqa: BLE001 - a Stop request must answer, never crash the page
                    out = {"ok": False, "message": f"Stop not confirmed: {exc}"}
                out = dict(out)
                if desk:
                    also.join(2)
                    if any(ended) and out.get("idle"):
                        out["message"] = "Desk setup cancelled. No arm run was active"
                out.setdefault("message", eng.real.state.get("message", ""))
                return self.js(out)
            if self.path == "/api/real/go":
                if hasattr(eng.real, "note_page"):
                    eng.real.note_page(r.get("page"))
                why = eng.real.go(r.get("grip"), r.get("again") is True, r.get("target"), air=r.get("air"))
                return self.js({"error": why} if why else {"ok": True}, 409 if why else 200)
            if self.path == "/api/real/start":
                if hasattr(eng.real, "note_page"):
                    eng.real.note_page(r.get("page"))
                if eng.busy or not eng.jobs.empty():
                    return self.js({"error": "still working on the previous job"}, 409)
                if eng.robot.status(True)["state"] == "stopping":
                    return self.js({"error": "the robot software is stopping. Wait until it is off"}, 409)
                why = eng.real.refusal(r.get("mode"), r.get("confirm"), eng.run)
                if not why and desk and r["mode"] in AIR_MODES:
                    why = desk.require()
                if why:
                    return self.js({"error": why}, 409)
                if r["mode"] in ("full", "approach") and getattr(getattr(eng, "weight", None), "recovery", None):
                    return self.js({"error": "An object may still be held. Support it and use Unload first"}, 409)
                try:
                    if r["mode"] == "weigh":
                        name = eng.weight.prepare(r.get("step"), r.get("prompt"), r.get("release_confirm"))
                    else:
                        name = object_name(r.get("prompt")) if r["mode"] in ("full", "approach") else OBJECT
                except ValueError as e:
                    return self.js({"error": str(e)}, 400)
                eng.real.accept(r["mode"], name, page=r.get("page"))
                eng.jobs.put(("real", r["mode"]))
                return self.js({"ok": True})
            if self.path == "/api/real/power_off":           # clears an open Stop, touches no motor
                why = eng.power_already_off(r.get("confirm"), r.get("since"))
                return self.js({"error": why} if why else {"ok": True}, 409 if why else 200)
            if self.path in ("/api/robot/start", "/api/robot/stop"):
                if eng.real.active():
                    return self.js({"error": "a real run is active. Stop it first"}, 409)
                yes = r.get("confirm") if isinstance(r.get("confirm"), dict) else {}
                if self.path.endswith("stop"):
                    if yes.get("held") is not True:
                        return self.js({"error": "confirm first that both arms hang or are held"}, 409)
                    if desk:
                        desk.cancel("The robot software was stopped")
                    threading.Thread(target=eng.stop_robot, daemon=True).start()    # its result is in the state
                    return self.js({"ok": True})
                if not all(yes.get(k) is True for k in CONFIRM):
                    return self.js({"error": "confirm all three safety points first"}, 409)
                try:
                    eng.robot.start()
                except RuntimeError as e:
                    return self.js({"error": str(e)}, 409)
                return self.js({"ok": True})
            if self.path in ("/api/release", "/api/start"):
                if eng.busy:
                    return self.js({"error": "wait for the current run to finish"}, 409)
                services = [eng.services["camera"]] if desk_only else eng.services.values()
                on = all(s["state"] in ("ready", "loading") for s in services)
                if self.path == "/api/start" and on:
                    return self.js({"error": "already running"}, 409)
                eng.jobs.put((self.path[5:], None))
                return self.js({"ok": True})
            return self.js({"error": "not found"}, 404)

    return H


def prefork_seed_pool() -> None:
    """WarmSession forks CPU workers; do it now, before this process has any thread."""
    from pipeline import droop as D

    pool = D.SeedPool(D.GravityModel(model=D.ChainModel(D.BIMANUAL_URDF, arm="left")))
    real_close = pool.close
    pool.close = lambda: None                    # kept for a later restart of the services
    D.SeedPool = lambda gm, workers=None: pool
    import atexit

    atexit.register(real_close)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--idle", action="store_true", help="wait for 'Load models' before using the GPU or camera")
    ap.add_argument("--desk-only", action="store_true", help="only the camera and desk setup, with robot starts disabled")
    ap.add_argument("--no-services", action="store_true", help="do not load the models, planners or camera")
    ap.add_argument("--weight-demo", action="store_true", help="isolated weight simulator without hardware or models")
    a = ap.parse_args()
    if a.desk_only:
        if a.weight_demo:
            ap.error("--desk-only cannot run a weight demo")
        os.environ["OPENARM_NO_MOTION"] = "1"
    if a.weight_demo:
        a.no_services = True
        os.environ["OPENARM_NO_MOTION"] = "1"
        if "OPENARM_STUDIO_LIVE" not in os.environ:              # closing the demo must not write the real Stop record
            os.environ["OPENARM_STUDIO_LIVE"] = tempfile.mkdtemp(prefix="openarm-weight-demo-")
        if "OPENARM_DESK_STATE" not in os.environ:               # nor the real saved desk setup
            os.environ["OPENARM_DESK_STATE"] = tempfile.mkdtemp(prefix="openarm-weight-demo-desk-")
    if not a.no_services and not a.desk_only:
        prefork_seed_pool()
    from studio.weight import Weights
    eng = Engine()
    eng.desk_only = a.desk_only
    eng.weight = Weights(eng, a.weight_demo)
    if not a.weight_demo:
        eng.real.on_touch = eng.weight.note_go
    if a.weight_demo:
        eng.robot.status = lambda *args: dict(state="off", lines=[], note="Offline simulation")
        eng.real.checks = lambda: [dict(ok=False, text="Offline", fix="Simulation only")] * 3
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(eng))
    srv.daemon_threads = True
    me = os.getpid()

    def on_term(*_):
        if os.getpid() != me:                    # a pool worker inherited this handler
            os._exit(0)
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, on_term)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    print(f"OpenArm Studio: http://127.0.0.1:{a.port}  ({len(STAGES)} stages)", flush=True)
    if not (a.no_services or a.idle):
        eng.start_services()
    try:
        eng.loop()
    except KeyboardInterrupt:
        pass
    finally:
        eng.real.stop("Studio was closed")
        eng.desk.cancel("Studio was closed")
        eng.stop_services()


if __name__ == "__main__":
    main()
