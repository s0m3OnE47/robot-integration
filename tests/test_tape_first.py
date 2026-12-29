"""The camera's place of the remote stays hidden until the tape readings are accepted (review of 1397ec9, M1).

Real request handler, engine views, runner and page. The worker, the Stop helper and the camera files are stand-ins:
no ROS, no robot, no camera.
"""
from __future__ import annotations

import http.client
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace as NS

import cv2
import numpy as np
import pytest

from studio import app, engine, real_pick
from studio.weight import Weights
from tests.test_studio import HELPER, P1, YES, T, row, until

# Says what the real worker says: it asks "home" only when the readings agreed, and ends the run when they do not.
WORKER = """
import json, sys, time
def ask(stage):
    print('AIR ' + json.dumps(dict(token=stage, stage=stage, text='question')), flush=True)
    a = json.loads(sys.stdin.readline())
    assert a['token'] == stage
    return a
ask('desk')
a = ask('place')
if a['data']['from_edge'] != 150: sys.exit('Your tape readings and the camera do not agree')
print('Comparing the readings', flush=True)
time.sleep(PAUSE)
ask('home')
print('AIR_END within_tolerance', flush=True)
"""
TOOLS = ("/api/pixel?live=1&u=420&v=100", "/api/pixel?u=420&v=100", "/api/cloud?live=1", "/api/cloud", "/api/trajectory",
         "/api/real/target?id=x", "/live/depth.jpg", "/capture/boxes", "/capture/mask", "/capture/depth", "/capture/disp")
PLAIN = ("/live/left.jpg", "/live/right.jpg", "/capture/left", "/capture/right", "/api/state", "/api/calibration", "/api/pose", "/")
SECRET = 123.456                                                     # stands for every number of an older dry run


@pytest.fixture
def studio(tmp_path, monkeypatch):
    live, shot = tmp_path / "live", tmp_path / "shot"
    monkeypatch.setattr(engine, "LIVE", live)
    monkeypatch.setattr(app, "LIVE", live)
    grey = np.full((400, 640, 3), 128, np.uint8)
    for f in (*(live / n for n in ("left.jpg", "right.jpg", "depth.jpg")), *(shot / f for f in app.IMAGES.values())):
        f.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(f), grey)
    (live / "info.json").write_text("{}")
    np.savez(live / "scene.npz", depth=np.full((400, 640), .6), bgr=grey, P1=P1)
    alive = threading.Event()

    def camera():
        while not alive.wait(.3):
            for n in ("left.jpg", "right.jpg", "depth.jpg", "scene.npz"):
                os.utime(live / n)

    threading.Thread(target=camera, daemon=True).start()
    eng = object.__new__(engine.Engine)
    eng.lock, eng.jobs, eng.version, eng.busy = threading.RLock(), queue.Queue(), 0, False
    eng.services = {k: dict(state="ready", note="") for k in ("camera", "planner", "moveit")}
    eng.pause = 0.
    eng.real = real_pick.RealPick(eng.log, eng._bump, checks=lambda: [row(True)] * 3, command=lambda argv: [
        sys.executable, "-c", HELPER.replace("HEALTH_VALUE", "''") if "stop_helper" in argv[0] else WORKER.replace("PAUSE", str(eng.pause))])
    eng.robot = NS(status=lambda *_: dict(state="on", where="studio", lines=[], note="", off_sent=False))
    eng.T_body_cam, eng.table_z, eng.params = T, .4, dict(P1=P1.tolist(), baseline_measured_m=.06)
    eng.calibration = lambda: dict(P1=P1.tolist(), T_body_cam=T.tolist(), T_cam_body=np.linalg.inv(T).tolist(),
                                   baseline_measured_m=.06)
    eng.home, eng.settled = dict(left=[0.] * 7), lambda *_: [0.] * 7
    eng.frames = lambda *_: {}
    eng._reset("live", "remote control.")
    eng.run.update(id="20261229-101500", finished=time.time(), held_geometry=dict(x=SECRET))   # an older dry run
    eng.stage("coords", "done", 5, chain=dict(valid=True, u=420, v=100, z_m=.6, cam=[.2, -.2, .6], body=[SECRET, 0, .5]))
    eng.stage("detect", "done", 5, target_seg=1, boxes=[[1, 2, 3, 4]], scores=[.9], labels=["remote"])
    eng.log(f"remote found at {SECRET}")
    eng.traj = dict(t=[0., 1.], tcp=[list(np.eye(4)[:3].ravel())] * 2, frames=[{}, {}], phases=[dict(name="go", t0=0, t1=1)])
    eng.run_dir, eng.depth = shot, np.full((400, 640), .6)
    np.save(shot / "sam2/segmap.npy", np.ones((400, 640), int))
    eng.weight = Weights(eng, root=tmp_path / "weight")
    eng.desk = NS(active=lambda: False, require=lambda: None, epoch=0, cancel=lambda *_: False, view=lambda: dict(
        active=False, state="verified", step=4, message="", token=None, saved=dict(state="valid")))
    eng.extra, base = {}, app.make_handler(eng)

    class Handler(base):
        def do_GET(self):
            made = eng.extra.get(self.path.split("?")[0])
            self.send(made.encode(), "text/html") if made else super().do_GET()

        def do_POST(self):
            if self.path != "/told":
                return super().do_POST()
            eng.told = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.js({})

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    eng.url, threads, done = f"http://127.0.0.1:{srv.server_port}", [], threading.Event()

    def ask(path, body=None):
        c = http.client.HTTPConnection("127.0.0.1", srv.server_port, timeout=10)
        c.request("GET" if body is None else "POST", path, None if body is None else json.dumps(body))
        r = c.getresponse()
        return r.status, r.read()

    def worker():                                                    # the engine's job loop
        while not done.is_set():
            try:
                _, mode = eng.jobs.get(timeout=.05)
            except queue.Empty:
                continue
            eng.busy = True
            eng.real.run(mode)
            eng.busy = False

    threads.append(threading.Thread(target=worker))
    threads[0].start()
    eng.ask = ask
    yield eng
    eng.real.stop()
    done.set()
    threads[0].join(10)
    alive.set()
    srv.shutdown()
    srv.server_close()


def start(eng):
    code, said = eng.ask("/api/real/start", {"mode": "air", "confirm": YES})
    assert code == 200, said


def stage(eng, name):
    until(lambda: (eng.real.state.get("air") or {}).get("stage") == name)


def answer(eng, name, **data):
    stage(eng, name)
    code, said = eng.ask("/api/real/go", {"air": dict(token=name, data=data)})
    assert code == 200, said


def readings(eng, edge=150):
    answer(eng, "desk", low_before_power=True)
    answer(eng, "place", from_edge=edge, left=178, measured_before_power=True)


def hidden(eng):
    """Every way to the place is shut, everything else still works."""
    for p in TOOLS:
        code, said = eng.ask(p)
        assert code == 409 and json.loads(said) == {"error": app.PLACE_HIDDEN}, p
    for p in PLAIN:
        assert eng.ask(p)[0] == 200, p
    assert eng.ask("/api/run", {"prompt": "remote", "source": "recorded"})[0] == 409
    raw = eng.ask("/api/state")[1]
    s = json.loads(raw)
    assert s["place_hidden"] is True and str(SECRET).encode() not in raw
    assert not s["has_traj"] and not s["run"]["log"] and not s["real"]["lines"]
    assert all(x["data"] == {} for x in s["run"]["stages"].values())
    return True


def shown(eng):
    for p in TOOLS:
        if p != "/api/real/target?id=x":                             # only a weighing or pickup run has one
            assert eng.ask(p)[0] == 200, p
    raw = eng.ask("/api/state")[1]
    return json.loads(raw)["place_hidden"] is False and str(SECRET).encode() in raw


def test_the_place_is_hidden_from_start_until_the_readings_are_accepted(studio):
    assert shown(studio)
    studio.pause = 1.5
    start(studio)
    assert hidden(studio)                                            # from the first moment, before any question
    stage(studio, "desk")
    assert hidden(studio)
    answer(studio, "desk", low_before_power=True)
    stage(studio, "place")
    assert hidden(studio)
    answer(studio, "place", from_edge=150, left=178, measured_before_power=True)
    assert hidden(studio)                                            # typed, but not accepted yet
    stage(studio, "home")
    assert shown(studio)


def test_a_refused_reading_ends_the_run_and_a_new_run_hides_again(studio):
    start(studio)
    readings(studio, edge=80)
    until(lambda: not studio.real.active() and not studio.busy)
    assert studio.real.state["phase"] == "failed" and shown(studio)
    start(studio)
    assert hidden(studio)


@pytest.mark.parametrize("at", ["at once", "desk", "place"])
def test_stop_works_while_the_place_is_hidden(studio, at):
    start(studio)
    if at != "at once":
        stage(studio, "desk")
    if at == "place":
        answer(studio, "desk", low_before_power=True)
        stage(studio, "place")
    assert hidden(studio)
    worker = studio.real.proc
    code, said = studio.ask("/api/real/stop", {})
    assert code == 200 and json.loads(said)["ok"], said
    until(lambda: studio.real.state["phase"] == "stopped" and not studio.busy)
    assert worker is None or worker.poll() is not None
    assert studio.ask("/api/real/go", {"air": dict(token=at, data={})})[0] == 409
    assert shown(studio)


@pytest.mark.parametrize("tool", ["pixel", "cloud"])
def test_an_answer_already_being_made_at_start_is_held_back(studio, monkeypatch, tool):
    made, going, on = getattr(studio, tool), threading.Event(), threading.Event()

    def slow(*a):
        out = made(*a)
        going.set()
        on.wait(10)
        return out

    monkeypatch.setattr(studio, tool, slow)
    got = []
    t = threading.Thread(target=lambda: got.append(studio.ask(f"/api/{tool}?live=1&u=420&v=100")))
    t.start()
    assert going.wait(5)
    start(studio)
    on.set()
    t.join(10)
    assert got[0][0] == 409 and b"error" in got[0][1]


def test_the_camera_keeps_computing_depth_for_the_desk_watch(studio):
    want = engine.LIVE / "want_depth"
    start(studio)
    want.unlink(missing_ok=True)
    assert studio.ask("/api/state")[0] == 200 and want.exists()


def test_other_jobs_hide_nothing(studio):
    for mode in ("lower", "weigh", "marker", "full"):
        studio.real.accept(mode)
        assert studio.real.active() and not studio.real.place_hidden(), mode
        studio.real.state["phase"] = "idle"


def test_the_page_says_tape_first_before_a_run():
    page = (app.STATIC / "index.html").read_text()
    note = page[page.index('id="tapeFirst"'):].split("</p>")[0]
    assert page.index('id="tapeFirst"') < page.index('id="cvL"')
    assert "write both tape readings of the remote down before you click the picture" in note
    assert "before you open the picture tools" in page[page.index('value="air"'):].split("</label>")[0]
    assert "before you opened the picture tools" in page[page.index('id="airPlace"'):].split("<label>")[0]


# ---------------------------------------------------------------- the real page in a real browser

def _chrome():
    for n in ("google-chrome", "chromium", "chromium-browser", "chrome"):
        if p := shutil.which(n):
            return p
    return next(map(str, sorted(Path.home().glob(".cache/ms-playwright/chromium-*/chrome-linux*/chrome"), reverse=True)), None)


DRIVER = """
<iframe id="a" src="/" style="width:1400px;height:900px"></iframe><iframe id="b" src="/" style="width:1400px;height:900px"></iframe>
<script>
const nap = (ms) => new Promise((r) => setTimeout(r, ms)), told = {};
const until = async (f, what) => { for (let i = 0; i < 300; i++) { let v; try { v = f(); } catch {} if (v) return v; await nap(50); } throw new Error('timeout: ' + what); };
const tabs = ['a', 'b'].map((i) => document.getElementById(i));
const $ = (f, id) => f.contentDocument.getElementById(id);
const ink = (f, id) => { const c = $(f, id); return c.getContext('2d').getImageData(0, 0, c.width, c.height).data.some((v) => v); };
const look = (f) => ({ text: $(f, 'detail').innerText, big: $(f, 'detail').querySelectorAll('.big').length, marks: ink(f, 'cvL') || ink(f, 'cvR') || ink(f, 'cvD'),
  depth: $(f, 'imD').hasAttribute('src'), left: $(f, 'imL').getAttribute('src'), traj: !!f.contentWindow.studio.traj, phases: $(f, 'phases').innerHTML, note: $(f, 'tapeFirst').innerText,
  state: JSON.stringify(f.contentWindow.studio.state.run) });
const click = (f) => { const r = $(f, 'cvL').getBoundingClientRect(); $(f, 'cvL').dispatchEvent(new f.contentWindow.MouseEvent('click', { clientX: r.left + r.width * .6, clientY: r.top + r.height * .3, bubbles: true })); };
const clicked = (f) => /Point you clicked/.test($(f, 'detail').innerText);
(async () => {
  for (const f of tabs) { await until(() => f.contentWindow.studio.state && $(f, 'imL').src && f.contentWindow.studio.traj, 'page'); click(f); await until(() => clicked(f), 'click'); }
  const past = tabs[1]; $(past, 'live').click(); $(past, 'ovl').querySelector('[data-k=mask]').click();      // this tab looks at the recorded result
  await until(() => $(past, 'imL').src.includes('/capture/mask') && $(past, 'imD').src.includes('/capture/depth'), 'recorded pictures');
  told.before = tabs.map(look);
  const f = tabs[0]; $(f, 'real').click(); await nap(300);
  $(f, 'rp').querySelector('input[value=air]').click(); f.contentDocument.querySelectorAll('[data-c]').forEach((c) => { if (!c.checked) c.click(); });
  await until(() => !$(f, 'rpStart').disabled && !$(f, 'rpStart').hidden, 'start button'); $(f, 'rpStart').click(); told.start = look(f);
  await until(() => tabs.every((x) => x.contentWindow.studio.state.real.air?.stage === 'desk'), 'question'); await nap(800);
  click(f); click(tabs[1]); await nap(500); told.question = tabs.map(look); told.stop = !$(f, 'rpStop').hidden || !$(f, 'stop').hidden;
  const say = (stage, data) => fetch('/api/real/go', { method: 'POST', body: JSON.stringify({ air: { token: stage, data } }) });
  await say('desk', { low_before_power: true }); await until(() => f.contentWindow.studio.state.real.air?.stage === 'place', 'place'); told.place = tabs.map(look);
  if (END === 'stop') $(f, 'rpStop').click(); else await say('place', { from_edge: 150, left: 178, measured_before_power: true });
  await until(() => tabs.every((x) => !x.contentWindow.studio.state.place_hidden && x.contentWindow.studio.traj), 'tools back');
  told.kept = tabs.map(clicked); click(tabs[1]); await until(() => clicked(tabs[1]), 'click again'); told.after = tabs.map(look); told.phase = f.contentWindow.studio.state.real.phase;
})().catch((e) => { told.error = String(e); }).finally(() => fetch('/told', { method: 'POST', body: JSON.stringify(told) }));
</script>"""


@pytest.mark.skipif(not _chrome(), reason="needs Chrome or Chromium")
@pytest.mark.parametrize("end", ["accepted", "stop"])
def test_the_page_clears_what_it_showed_in_every_tab(studio, tmp_path, end):
    studio.extra["/driver"] = DRIVER.replace("END", repr(end))
    studio.told = None
    web = subprocess.Popen([_chrome(), "--headless", "--no-sandbox", "--disable-gpu-sandbox", "--enable-unsafe-swiftshader",
                            "--no-first-run", "--window-size=1500,1900", f"--user-data-dir={tmp_path / 'web'}", studio.url + "/driver"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    try:
        until(lambda: studio.told is not None, 60)
    finally:
        web.kill()
        web.wait(10)
    told = studio.told
    assert "error" not in told, told
    for x in told["before"]:
        assert x["big"] and x["marks"] and x["traj"] and str(SECRET) in x["state"], x
        assert "write both tape readings" in x["note"] and "do not look here first" in x["text"]
    for x in (told["start"], *told["question"], *told["place"]):
        assert not (x["big"] or x["marks"] or x["traj"] or x["phases"] or x["depth"]), x
        assert "hidden until the tape readings" in x["text"] and str(SECRET) not in x["state"], x
    for a, b in (told["question"], told["place"]):                   # plain pictures only, live and recorded
        assert a["left"].startswith("/live/left.jpg") and b["left"].startswith("/capture/left?"), (a, b)
    assert told["stop"] and told["kept"] == [False, False]
    assert all(x["traj"] and str(SECRET) in x["state"] for x in told["after"])
    assert told["phase"] == ("stopped" if end == "stop" else "waiting_go")
