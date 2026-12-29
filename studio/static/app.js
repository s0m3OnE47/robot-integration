import * as THREE from 'three';
import { OrbitControls } from './vendor/OrbitControls.js';

const $ = (id) => document.getElementById(id);
const deskOnly = document.body.classList.contains('desk-only');
if (deskOnly) {
  $('offClear').hidden = true;
  $('deskOpen').before($('offClear'));
  $('gpu').textContent = 'Start camera';
  $('gpu').disabled = true;
  $('safe').textContent = 'Camera only';
  $('offB').textContent = 'Start camera';
}
const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const num = (v, d = 2) => (v === null || v === undefined || Number.isNaN(+v) ? 'n/a' : (+v).toFixed(d));
const get = async (u) => { const r = await fetch(u); const j = await r.json(); if (!r.ok) throw new Error(j.error || r.status); return j; };
let S = null, cal = null, sel = 'capture', tab = 'stage', overlay = 'none', third = 'depth', traj = null, point = null, grasp = 0;
let runKey = '', trajKey = '', detailKey = '', live = true, guides = false;
/* While an air check waits for its tape readings, nothing on the page may say where the camera sees the remote.
   The server refuses it too. This clears what is already here. ``sealing``: Start is pressed, not answered yet. */
let seals = 0, sealing = false;
const sealed = () => sealing || !!S?.place_hidden;
function seal() {
  seals++; point = null; grasp = 0; traj = null; playing = false; liveN = 0; $('play').textContent = 'Play';
  if (S) { S.place_hidden = true; S.has_traj = false; S.run.log = []; delete S.run.held_geometry; S.real.lines = []; for (const s of Object.values(S.run.stages)) s.data = {}; }
  for (const k of ['point', 'grasps', 'path', 'ompl', 'cloud', 'object', 'table']) wipe(G[k]);
  overlay = 'none'; [...$('ovl').children].forEach((b) => b.classList.toggle('on', b.dataset.k === 'none'));
  $('phases').innerHTML = ''; $('clock').textContent = '0.0 s'; $('imD').removeAttribute('src'); $('imD').style.visibility = 'hidden';
  marks(); render(true); label();
}

function toast(m) { $('toast').textContent = m; $('toast').classList.add('on'); clearTimeout(toast.t); toast.t = setTimeout(() => $('toast').classList.remove('on'), 4000); }

/* ---------------------------------------------------------------- 3D scene */
const gl = $('gl').getContext('webgl2', {antialias: true});
const renderer = gl && new THREE.WebGLRenderer({canvas: $('gl'), context: gl});
if (!gl) $('gl').setAttribute('aria-label', 'No 3D preview on this device');
renderer?.setPixelRatio(Math.min(devicePixelRatio, 2));
const scene = new THREE.Scene(); scene.background = new THREE.Color(0x0b0e0f);
const cam3 = new THREE.PerspectiveCamera(42, 1, 0.01, 20); cam3.up.set(0, 0, 1); cam3.position.set(1.12, 0.86, 0.86);
const orbit = new OrbitControls(cam3, $('gl')); orbit.target.set(0.25, 0.07, 0.38); orbit.update();
let dirty = true; orbit.addEventListener('change', () => { dirty = true; });
scene.add(new THREE.HemisphereLight(0xffffff, 0x48525a, 2.1));
const sun = new THREE.DirectionalLight(0xffffff, 1.9); sun.position.set(1.5, 1, 2.5); scene.add(sun);
const G = {}; for (const k of ['robot', 'cloud', 'object', 'table', 'frames', 'grasps', 'path', 'ompl', 'point']) { G[k] = new THREE.Group(); scene.add(G[k]); }
const LAYERS = [['robot', 'Robot model', '#c9d2d4'], ['cloud', 'Point cloud', '#7a8c96'], ['table', 'Table plane', '#3f6f8f'], ['frames', 'Camera and body frames', '#f2c14e'], ['grasps', 'Grasps (GraspGen-X)', '#2fc4b8'], ['path', 'Tool path (cuRobo)', '#ff8f3a'], ['ompl', 'Tool path (MoveIt 2)', '#b98cff']];
$('layers').innerHTML = LAYERS.map(([k, t, c]) => `<label><input type="checkbox" data-k="${k}" checked><span style="background:${c}"></span>${t}</label>`).join('');
$('layers').onchange = (e) => { const k = e.target.dataset.k; G[k].visible = e.target.checked; if (k === 'cloud') G.object.visible = e.target.checked; dirty = true; };
const wipe = (g) => { g.traverse((o) => { o.geometry?.dispose(); o.material?.dispose?.(); }); g.clear(); dirty = true; };
const mat34 = (a) => new THREE.Matrix4().set(...a, ...(a.length === 12 ? [0, 0, 0, 1] : []));
const links = {};
function line(pts, color, dashed) { const g = new THREE.BufferGeometry().setFromPoints(pts.map((p) => new THREE.Vector3(...p))); const l = new THREE.Line(g, dashed ? new THREE.LineDashedMaterial({ color, dashSize: .012, gapSize: .008 }) : new THREE.LineBasicMaterial({ color })); if (dashed) l.computeLineDistances(); return l; }
function tube(pts, color, r) { const u = pts.filter((p, i) => !i || Math.hypot(...p.map((v, k) => v - pts[i - 1][k])) > 1e-4); if (u.length < 2) return new THREE.Group(); const c = new THREE.CatmullRomCurve3(u.map((p) => new THREE.Vector3(...p))); return new THREE.Mesh(new THREE.TubeGeometry(c, 160, r, 6), new THREE.MeshBasicMaterial({ color })); }

async function loadRobot() {
  const buf = await (await fetch('/api/robot')).arrayBuffer();
  const n = new DataView(buf).getUint32(0, true), h = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, n))), base = 4 + n;
  for (const l of h.links) {
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(buf, base + l.pos[0], l.pos[1]), 3));
    g.setAttribute('normal', new THREE.BufferAttribute(new Float32Array(buf, base + l.nrm[0], l.nrm[1]), 3));
    const rgb = new Uint8Array(buf, base + l.col[0], l.col[1]), col = new Float32Array(rgb.length);
    for (let i = 0; i < rgb.length; i++) col[i] = Math.pow(rgb[i] / 255, 2.2);
    g.setAttribute('color', new THREE.BufferAttribute(col, 3));
    const m = new THREE.Mesh(g, new THREE.MeshStandardMaterial({ vertexColors: true, roughness: .62, metalness: .12, side: THREE.DoubleSide }));
    m.matrixAutoUpdate = false; m.visible = false; links[l.name] = m; G.robot.add(m);
  }
  pose(await get('/api/pose'));
}
function pose(fr) { for (const [k, a] of Object.entries(fr)) if (links[k]) { links[k].matrix.copy(mat34(a)); links[k].visible = true; links[k].matrixWorldNeedsUpdate = true; } dirty = true; }

async function loadCloud(now) {              // now: the live scene, else the capture that was planned on
  if (sealed()) return 0; const at = seals, r = await fetch('/api/cloud?' + (now ? 'live=1' : runKey)); if (!r.ok) return 0;
  const buf = await r.arrayBuffer(); if (at !== seals || sealed()) return 0; const [n, m] = new Int32Array(buf, 0, 2);
  const xyz = new Float32Array(buf, 8, n * 3), rgb = new Uint8Array(buf, 8 + n * 12, n * 3);
  if (now && !live) return 0; if (now || !live) wipe(G.cloud); if (!now) wipe(G.object);
  const mk = (a, b, size, tint) => { const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(xyz.slice(a * 3, b * 3), 3)); const c = new Float32Array((b - a) * 3); for (let i = 0; i < c.length; i++) c[i] = Math.pow(rgb[a * 3 + i] / 255, 2.2); if (tint) for (let i = 0; i < c.length; i += 3) { c[i] = c[i] * .5 + .5; c[i + 1] = c[i + 1] * .5 + .14; c[i + 2] *= .5; } g.setAttribute('color', new THREE.BufferAttribute(c, 3)); return new THREE.Points(g, new THREE.PointsMaterial({ size, vertexColors: true })); };
  if (now || !live) G.cloud.add(mk(0, n - m, .0022)); if (m) { const o = mk(n - m, n, .003, true); o.matrixAutoUpdate = false; G.object.add(o); } dirty = true; return n;
}
let liveN = 0;
(async function liveScene() { if (live && !document.hidden && camOn() && !sealed()) { try { liveN = await loadCloud(true); } catch { liveN = 0; } } else if (live && liveN) { wipe(G.cloud); liveN = 0; } label(); setTimeout(liveScene, 350); })();
function camOn() { return S?.live_age_s != null && S.live_age_s < 3; }
function label() {
  if (!S) return; const id = S.run.id, at = id && S.run.source !== 'none' ? `${id.slice(6, 8)}/${id.slice(4, 6)} ${id.slice(9, 11)}:${id.slice(11, 13)}` : '';
  const h = live ? (camOn() ? `<b>Live scene</b>${sealed() ? ', coordinates hidden until the tape readings are accepted' : liveN ? '' : ', waiting for depth'}${at ? `, plan from ${at}` : ''}` : S.services.camera.state === 'loading' ? 'Camera is starting' : '<b>Camera off.</b> Press Load models for the live scene') : at ? `<b>${S.run.source === 'live' ? 'Captured' : 'Recorded'} scene</b> ${at}` : 'No capture yet';
  const source = deskOnly && !camOn() ? 'Camera only' : h;
  if ($('source').innerHTML !== source) $('source').innerHTML = source;
  const c = S.services.camera, load = c.state === 'loading', off = live && !camOn() && !S.real?.active; $('off').hidden = !off; $('offB').hidden = load;
  $('offT').textContent = load ? 'Starting the camera' : c.state === 'error' ? 'The camera did not start' : c.state === 'ready' ? 'No video from the camera' : 'The live scene is off';
  $('offN').textContent = load ? 'The first picture takes about a minute' : c.state === 'error' ? c.note : c.state === 'ready' ? 'Check the camera computer (Jetson)' : 'Loads the camera and the models, about a minute';
  if (deskOnly && c.state === 'off') $('offN').textContent = 'Start the camera to check the desk height.';
  if (c.state === 'ready') $('offB').hidden = true;
}
$('offB').onclick = () => post('/api/start');
function drawFrames() {
  wipe(G.frames); const T = mat34(cal.T_body_cam.flat());
  const ax = (M, s) => { const a = new THREE.AxesHelper(s); a.applyMatrix4(M); G.frames.add(a); };
  ax(new THREE.Matrix4(), .16); ax(T, .1);
  const K = cal.P1, z = .16, c = [[0, 0], [640, 0], [640, 400], [0, 400]].map(([u, v]) => new THREE.Vector3((u - K[0][2]) * z / K[0][0], (v - K[1][2]) * z / K[1][1], z).applyMatrix4(T).toArray());
  const o = new THREE.Vector3().applyMatrix4(T).toArray(); G.frames.add(line([...c, c[0]], 0xf2c14e)); c.forEach((p) => G.frames.add(line([o, p], 0xf2c14e)));
}
function drawTable(z) { wipe(G.table); if (z == null || !cal?.desk) return; const { center: c, size: d } = cal.desk, m = new THREE.Mesh(new THREE.PlaneGeometry(d[0], d[1]), new THREE.MeshBasicMaterial({ color: 0x3f6f8f, transparent: true, opacity: .2, side: THREE.DoubleSide, depthWrite: false })); m.position.set(c[0], c[1], z); G.table.add(m); }
function drawGrasps(list) {
  wipe(G.grasps); if (!list?.length) return; const ss = list.map((g) => g.score), lo = Math.min(...ss), hi = Math.max(...ss);
  list.forEach((g, i) => { const T = mat34(g.T), w = g.width_mm / 2000, b = .045, k = (g.score - lo) / (hi - lo || 1), on = i === grasp;
    const P = [[-w, 0, -b], [-w, 0, .004], [-w, 0, -b], [0, 0, -b], [0, 0, -b - .035], [0, 0, -b], [w, 0, -b], [w, 0, .004]].map((p) => new THREE.Vector3(...p).applyMatrix4(T).toArray());
    const c = on ? new THREE.Color(0xffffff) : new THREE.Color().setHSL(.02 + .45 * k, .75, .5); if (on) G.grasps.add(tube(P.slice(1), 0xffffff, .0014)); else { const l = line(P, c); l.material.transparent = true; l.material.opacity = .65; G.grasps.add(l); } });
}
function drawPoint() { wipe(G.point); if (!point?.valid) return; const s = new THREE.Mesh(new THREE.SphereGeometry(.006, 16, 12), new THREE.MeshBasicMaterial({ color: 0xff4fa0 })); s.position.set(...point.body); G.point.add(s, line([[0, 1, 2].map((i) => cal.T_body_cam[i][3]), point.body], 0xff4fa0, true)); }
function resize() { const r = $('view').getBoundingClientRect(); renderer?.setSize(r.width, r.height, false); cam3.aspect = r.width / r.height; cam3.updateProjectionMatrix(); dirty = true; }
new ResizeObserver(resize).observe($('view'));

/* ---------------------------------------------------------------- playback */
let t = 0, playing = false, last = 0;
function show(time) {
  if (!traj?.t?.length) return; t = Math.max(0, Math.min(time, traj.duration_s));
  let i = 0; while (i < traj.t.length - 2 && traj.t[i + 1] <= t) i++;
  const a = Math.min(1, Math.max(0, (t - traj.t[i]) / ((traj.t[i + 1] - traj.t[i]) || 1))), mix = (x, y) => x.map((v, k) => v + (y[k] - v) * a);
  const fr = {}; traj.links.forEach((n, k) => { fr[n] = mix(traj.frames[i][k], traj.frames[i + 1][k]); }); pose(fr);
  const o = G.object.children[0]; if (o) { if (traj.held[i]) o.matrix.copy(mat34(mix(traj.tcp[i], traj.tcp[i + 1]))).multiply(mat34(traj.tcp_at_grasp).invert()); else o.matrix.identity(); o.matrixWorldNeedsUpdate = true; }
  $('seek').value = 1000 * t / traj.duration_s; $('clock').textContent = `${t.toFixed(1)} / ${traj.duration_s.toFixed(1)} s`;
  [...$('phases').children].forEach((d, k) => d.classList.toggle('on', t >= traj.phases[k].t0 && t < traj.phases[k].t1 + 1e-6));
  if (sel === 'dryrun' && tab === 'stage') { const j = document.querySelectorAll('[data-j]'); if (j.length) { const q = mix(traj.q_deg[i], traj.q_deg[i + 1]); j.forEach((e, k) => { e.textContent = q[k].toFixed(1); }); const tc = mix(traj.tcp[i], traj.tcp[i + 1]); $('tcpnow').textContent = [3, 7, 11].map((k) => (tc[k] * 1000).toFixed(0)).join(', ') + ' mm'; } }
}
$('play').onclick = () => { if (!traj?.t?.length) return toast('Run the pipeline first'); if (t >= traj.duration_s) t = 0; playing = !playing; last = performance.now(); $('play').textContent = playing ? 'Pause' : 'Play'; };
$('seek').oninput = (e) => { playing = false; $('play').textContent = 'Play'; if (traj?.t?.length) show(e.target.value / 1000 * traj.duration_s); };
function loop(now) { requestAnimationFrame(loop); if (playing) { show(t + (now - last) / 1000 * +$('rate').value); if (t >= traj.duration_s) { playing = false; $('play').textContent = 'Play'; } } last = now; if (dirty) { dirty = false; renderer?.render(scene, cam3); } }
requestAnimationFrame(loop);

/* ---------------------------------------------------------------- images */
const seg = (el, opts, cur, fn) => { el.className = 'seg'; el.innerHTML = opts.map(([k, l]) => `<button type="button" data-k="${k}" class="${k === cur ? 'on' : ''}">${l}</button>`).join(''); el.onclick = (e) => { const k = e.target.dataset.k; if (k) { fn(k); [...el.children].forEach((b) => b.classList.toggle('on', b.dataset.k === k)); } }; };
seg($('ovl'), [['none', 'Plain'], ['boxes', 'Boxes'], ['mask', 'Mask'], ['grasps', 'Grasps']], overlay, (k) => { overlay = k; images(); });
seg($('third'), [['depth', 'Depth'], ['disp', 'Disparity'], ['mask', 'Mask']], third, (k) => { third = k; images(); });
$('guides').onchange = (e) => { guides = e.target.checked; marks(); };
const setLive = (on) => { live = $('live').checked = on; images(); if (!on) loadCloud(); label(); };
$('live').onchange = (e) => setLive(e.target.checked);
const liveIm = () => live && overlay === 'none';      // overlays belong to the capture they were computed on
const im = (id, u) => { $(id).src = u; };
function images() {
  const k = '?' + runKey; $('thirdT').textContent = { depth: 'Depth', disp: 'Disparity', mask: 'Segmentation' }[third];
  $('leftT').textContent = `Left, ${liveIm() ? 'live' : 'captured'}`; $('rightT').textContent = `Right, ${liveIm() ? 'live' : 'captured'}`;
  if (!liveIm()) { im('imL', `/capture/${overlay === 'mask' ? 'mask' : 'left'}${k}`); im('imR', '/capture/right' + k); }
  if (!sealed() && !(live && third === 'depth')) im('imD', `/capture/${third}${k}`); marks();
}
let lt = 0;
for (const id of ['imL', 'imR', 'imD']) { $(id).addEventListener('error', () => { if (id === 'imL' && $(id).src.includes('/capture/mask')) im(id, '/capture/left?' + runKey); else $(id).style.visibility = 'hidden'; }); $(id).addEventListener('load', () => { $(id).style.visibility = ''; }); }
setInterval(() => { if (!live || document.hidden) return; lt++; if (!camOn()) return; if (liveIm()) { im('imL', '/live/left.jpg?' + lt); im('imR', '/live/right.jpg?' + lt); } if (third === 'depth' && lt % 3 === 0 && !sealed()) im('imD', '/live/depth.jpg?' + lt); }, 150);
function ctx(id) { const c = $(id), r = c.getBoundingClientRect(), d = devicePixelRatio || 1; c.width = r.width * d; c.height = r.height * d; const x = c.getContext('2d'); x.scale(c.width / 640, c.height / 400); x.lineWidth = 1.6; return x; }
function marks() {
  const L = ctx('cvL'), R = ctx('cvR'), D = ctx('cvD'); if (!S) return; const st = S.run.stages;
  if (!liveIm()) {
    if (overlay === 'boxes' && st.detect.data.boxes) st.detect.data.boxes.forEach((b, i) => { L.strokeStyle = i === st.detect.data.target ? '#ff8f3a' : '#2fc4b8'; L.lineWidth = 2; L.strokeRect(b[0], b[1], b[2] - b[0], b[3] - b[1]); L.font = '600 14px sans-serif'; const s = `${st.detect.data.labels[i]} ${num(st.detect.data.confidences[i])}`; L.fillStyle = '#101314cc'; L.fillRect(b[0], b[1] - 19, L.measureText(s).width + 8, 18); L.fillStyle = '#fff'; L.fillText(s, b[0] + 4, b[1] - 5); });
    if (overlay === 'grasps') (st.grasps.data.grasps || []).forEach((g, i) => { L.strokeStyle = i === grasp ? '#fff' : '#2fc4b8aa'; L.lineWidth = i === grasp ? 2.5 : 1; L.beginPath(); g.px.forEach((p, k) => (k ? L.lineTo(...p) : L.moveTo(...p))); L.stroke(); });
  }
  if (guides) for (const x of [L, R]) { x.strokeStyle = '#2fc4b855'; x.lineWidth = 1; for (let y = 40; y < 400; y += 40) { x.beginPath(); x.moveTo(0, y); x.lineTo(640, y); x.stroke(); } }
  if (point) { const cross = (x, u, v) => { x.strokeStyle = '#ff4fa0'; x.lineWidth = 2; x.beginPath(); x.arc(u, v, 6, 0, 7); x.moveTo(u - 11, v); x.lineTo(u + 11, v); x.moveTo(u, v - 11); x.lineTo(u, v + 11); x.stroke(); }; cross(L, point.u, point.v); cross(D, point.u, point.v);
    if (point.valid && cal) { cross(R, point.u - cal.P1[0][0] * cal.baseline_measured_m / point.z_m, point.v); } }
}
addEventListener('resize', marks);
$('cvL').onclick = async (e) => { if (sealed()) return; const at = seals, r = $('cvL').getBoundingClientRect(); try { const p = await get(`/api/pixel?u=${Math.floor((e.clientX - r.left) / r.width * 640)}&v=${Math.floor((e.clientY - r.top) / r.height * 400)}${liveIm() ? '&live=1' : ''}`); if (at !== seals || sealed()) return; point = p; if (!point.valid) toast('No valid depth at this pixel'); sel = 'coords'; tab = 'stage'; drawPoint(); marks(); render(true); } catch (x) { toast(x.message); } };

/* ---------------------------------------------------------------- detail panels */
const mx = (m, d = 3) => { const r = Array.isArray(m[0]) ? m : m.map((v) => [v]); return `<span class="mx" style="grid-template-columns:repeat(${r[0].length},auto)">${r.flat().map((v) => `<span>${Math.abs(v) >= 1000 ? (+v).toFixed(1) : (+v).toFixed(d).replace(/^-(0\.?0*)$/, '$1')}</span>`).join('')}</span>`; };
const dl = (rows) => `<dl>${rows.filter(Boolean).map(([a, b]) => `<dt>${a}</dt><dd>${b}</dd>`).join('')}</dl>`;
const TAPE = '<p class="warn"><b>Before First approach in the air: do not look here first.</b> Measure the remote with the tape and write both readings down, then open the picture tools. Numbers copied from the camera prove nothing.</p>';
const mm = (a) => a.map((v) => (v * 1000).toFixed(1)).join(', ') + ' mm';
const P = {
  capture: (d) => `${dl([['Frames in burst', d.frames], ['Image size, per eye', d.size && d.size.join(' x ')], d.first_frame_ms != null && ['First frame, all perception', num(d.first_frame_ms, 0) + ' ms'], ['Baseline', cal && num(cal.baseline_measured_m * 1000, 2) + ' mm']])}<p>The Jetson removes lens distortion and aligns both images, so one point sits on the same row in both. Tick Guides to check that with lines. Click the left image to see its match on the right.</p>`,
  calib: () => { if (!cal) return ''; const c = cal; return `<h2>Camera calibration</h2><p><span class="algo">OpenCV stereoCalibrate</span>, ${c.num_pairs_used} image pairs, ${c.calib_image_width} x ${c.calib_image_height}</p>${dl([['RMS error, left / right / stereo', [c.left_rms, c.right_rms, c.stereo_rms].map((v) => num(v, 3)).join(' / ') + ' px'], ['Baseline, measured / by design', `${num(c.baseline_measured_m * 1000, 2)} / ${num(c.baseline_expected_m * 1000, 1)} mm`]])}
    <h3>Intrinsics, rectified left (P1, used for all 3D)</h3>${mx(c.P1.map((r) => r.slice(0, 3)))}<h3>Intrinsics, raw left (K1) and right (K2)</h3>${mx(c.K1)} ${mx(c.K2)}<h3>Distortion, left and right</h3>${mx([c.D1.flat(), c.D2.flat()].map((r) => r.slice(0, 5)), 4)}
    <h3>Extrinsics, left camera to right camera (R, T in metres)</h3><div class="eq">${mx(c.R, 4)}${mx(c.T.flat(), 4)}</div><h3>Extrinsics, camera to robot body (hand-eye)</h3>${mx(c.T_body_cam, 4)}<h3>Disparity to depth (Q)</h3>${mx(c.Q, 3)}`; },
  detect: (d) => `<table><tr><th>Object</th><th class="n">Confidence</th><th class="n">Box, px</th></tr>${(d.labels || []).map((l, i) => `<tr><td>${esc(l)}${i === d.target ? ' <span class="algo">target</span>' : ''}</td><td class="n">${num(d.confidences[i])}</td><td class="n">${d.boxes[i].map((v) => Math.round(v)).join(', ')}</td></tr>`).join('')}</table>${dl([['Runtime', esc(d.runtime)], d.detail && ['Image encoder', num(d.detail.image, 0) + ' ms'], d.detail && ['Text prompts', num(d.detail.prompts, 0) + ' ms']])}`,
  segment: (d) => dl([['Mask pixels', d.pixels], ['Share of image', num(d.share_pct) + ' %'], ['Objects', d.instances]]) + `<p>Box and mask come from one SAM 3.1 pass, so the two stages share one time.</p>`,
  depth: (d) => `${dl([['Network time', num(d.inference_ms, 0) + ' ms'], ['Runtime', esc(d.runtime)], ['Pixels with depth', num(d.valid_pct, 1) + ' %'], ['Distance to object', num(d.object_z_m * 1000, 1) + ' mm'], ['Disparity at object', num(d.object_disparity_px, 1) + ' px'], ['Depth change per 1 px disparity', num(d.mm_per_px, 1) + ' mm']])}<div class="eq"><var>Z = f B / d</var> = ${num(d.focal_px, 1)} x ${num(d.baseline_m * 1000, 2)} / ${num(d.object_disparity_px, 2)} = <span class="big">${num(d.object_z_m * 1000, 1)} mm</span></div>`,
  table: (d) => dl([['Table height, body frame', num(d.top_z * 1000, 1) + ' mm'], ['Configured height', num(d.config_top_z * 1000, 1) + ' mm'], ['Tilt', num(d.tilt_deg) + ' deg'], ['Captures used', d.captures], ['Spread', d.spread_mm == null ? 'one capture only' : num(d.spread_mm) + ' mm']]) + '<p>The pipeline stops here if the measured table does not match the configured one.</p>',
  coords: (d) => { const p = point?.valid ? point : d.chain; if (!p?.valid || !cal) return TAPE + '<p>Click a point on the left image.</p>'; const K = cal.P1.map((r) => r.slice(0, 3)); return `${TAPE}<p>${point?.valid ? 'Point you clicked' : 'Object centre'}: pixel (${p.u}, ${p.v}). Click the left image to measure any point.</p><h3>1. Pixel to camera frame</h3><div class="eq"><var>P<sub>cam</sub> = Z K<sup>-1</sup> [u v 1]<sup>T</sup></var></div><div class="eq">${num(p.z_m, 4)} x ${mx(K, 2)}<sup>-1</sup>${mx([p.u, p.v, 1], 0)}</div><div class="eq">= ${mx(p.cam, 4)} m</div><h3>2. Camera frame to robot body frame</h3><div class="eq"><var>P<sub>body</sub> = T<sub>body,cam</sub> P<sub>cam</sub></var></div><div class="eq">${mx(cal.T_body_cam, 3)}${mx([...p.cam, 1], 3)}</div><div class="eq">= <span class="big">${mm(p.body)}</span></div>${dl([p.above_table_mm != null && ['Height above table', num(p.above_table_mm, 1) + ' mm'], d.length_mm && ['Object size seen', `${num(d.length_mm, 0)} x ${num(d.width_mm, 0)} mm`], d.yaw_deg != null && ['Object angle on table', num(d.yaw_deg, 0) + ' deg'], d.points && ['Object 3D points', d.points]])}`; },
  grasps: (d) => `${dl([['Candidates', d.count], ['Sampler used', esc(d.sampler)], ['Best score', num(d.best, 3)]])}<table><tr><th>#</th><th class="n">Score</th><th class="n">Opening</th><th class="n">Tilt</th><th>Source</th></tr>${(d.grasps || []).map((g, i) => `<tr class="pick ${i === grasp ? 'on' : ''}" data-g="${i}"><td>${i + 1}</td><td class="n">${num(g.score, 3)}</td><td class="n">${num(g.width_mm, 0)} mm</td><td class="n">${num(g.tilt_deg, 0)} deg</td><td>${esc(g.source.replace('graspgenx:', ''))}</td></tr>`).join('')}</table>`,
  plan: (d) => `${d.legs ? `<table><tr><th>Move</th><th class="n">Points</th><th class="n">Time</th><th class="n">Clearance</th></tr>${d.legs.map((l) => `<tr><td>${esc(l.name)}</td><td class="n">${l.waypoints}</td><td class="n">${num(l.duration_s, 1)} s</td><td class="n ok">${num(l.guard.min_clearance_mm, 1)} mm</td></tr>`).join('')}</table>${dl([['Chosen grasp, tool point', d.chosen.tcp_xyz && mm(d.chosen.tcp_xyz)], ['cuRobo time, chosen grasp', num(d.chosen.plan_ms, 0) + ' ms'], ['Speed scale', num(d.speed * 100, 0) + ' %'], ['Arm sag corrected at the tool', num(d.droop_mm, 1) + ' mm'], ['Tool to grasp, after sag', num(d.tool_error_mm, 1) + ' mm']])}<p>Times are at the robot's own first-pick speed. Clearance is to the table, with arm sag included.</p>` : ''}${d.note ? `<p class="warn">${esc(d.note)}</p>` : ''}<h3>Attempts</h3>${(d.attempts || []).map((a, i) => `<p><b class="${a.ok ? 'ok' : 'bad'}">${i + 1}. ${a.ok ? 'Accepted' : 'Refused'}</b>, ${num(a.ms / 1000, 1)} s, ${a.tried.length} grasps planned</p><table>${a.tried.map((c) => `<tr><td>${esc(c.key.replace(/^.*#/, 'Option '))}</td><td>${c.refused ? esc(c.refused) : '<span class="ok">passed every guard</span>'}</td></tr>`).join('')}</table>`).join('')}`,
  moveit: (d) => d.check ? `<table><tr><th>Move</th><th class="n">Checked</th><th class="n">Collisions</th></tr>${d.check.legs.map((l) => `<tr><td>${esc(l.name)}</td><td class="n">${l.checked}</td><td class="n ${l.invalid ? 'bad' : 'ok'}">${l.invalid}</td></tr>`).join('')}</table>${d.check.legs.flatMap((l) => l.bad.slice(0, 2).map((b) => `<p class="err">${esc(l.name)} point ${b.i}: ${esc(b.contacts.join('; ') || 'joint limit or constraint')}</p>`)).join('')}<h3>Same approach, two planners</h3><table><tr><th></th><th class="n">cuRobo</th><th class="n">MoveIt 2 (OMPL)</th></tr><tr><td>Total time to answer</td><td class="n">${num(d.curobo_plan_ms, 0)} ms</td><td class="n">${d.ompl.ok ? num(d.ompl.ms, 0) + ' ms' : 'no plan'}</td></tr><tr><td>Joint travel</td><td class="n">${num(d.curobo_path_rad)} rad</td><td class="n">${num(d.ompl.path_rad)} rad</td></tr></table><p>Not a race: cuRobo's time covers approach, grasp and lift. MoveIt's covers the approach only. MoveIt also checks the other arm, which the cuRobo model leaves out. Each move is checked twice: as commanded, and as the arm settles under gravity.</p>` : '',
  dryrun: (d) => `${dl([['Length', num(d.duration_s, 1) + ' s'], ['Poses', d.samples], ['Commands sent to the arm', '<span class="ok">0</span>'], ['Tool point now', '<span id="tcpnow">start</span>']])}<h3>Left arm joints, degrees</h3><table><tr>${[1, 2, 3, 4, 5, 6, 7].map((j) => `<th class="n">J${j}</th>`).join('')}</tr><tr>${[1, 2, 3, 4, 5, 6, 7].map(() => '<td class="n" data-j>0</td>').join('')}</tr></table><p>The object rides with the gripper after the fingers close. That is drawn, not simulated physics: grip force and slip are not modelled.</p>`,
};
const ALG = [['SAM 3.1', 'Finds and outlines objects from text', 'Meta', 'segment'], ['Fast-FoundationStereo', 'Depth from the two cameras', 'NVIDIA', 'depth'], ['GraspGen-X', 'Proposes gripper poses', 'NVIDIA', 'grasps'], ['cuRobo', 'Collision-free arm motion on the GPU', 'NVIDIA', 'plan'], ['MoveIt 2 with OMPL', 'Second collision check and planner', 'ROS 2', 'moveit'], ['OpenCV stereo', 'Calibration and rectification', 'OpenCV', null], ['Hand-eye transform', 'Camera frame to robot frame', 'This project', 'coords'], ['Table plane fit', 'Measures the table height', 'This project', 'table'], ['Gravity sag model', 'Corrects arm droop before planning', 'This project', null], ['Safety guards', 'Refuse low clearance or joint limits', 'This project', null]];
function algos() { return `<h2>Algorithms in use</h2><p>Times are from the run shown now, on this computer.</p><table><tr><th>Algorithm</th><th>Job</th><th class="n">This run</th></tr>${ALG.map(([n, j, by, s]) => { const x = s && S.run.stages[s]; return `<tr><td><span class="algo">${n}</span><br><small>${by}</small></td><td>${j}</td><td class="n">${x?.ms != null ? (x.ms >= 1000 ? num(x.ms / 1000, 1) + ' s' : num(x.ms, 0) + ' ms') : s ? 'n/a' : 'built in'}</td></tr>`; }).join('')}</table>`; }
function render(force) {
  if (!S) return; const st = S.run.stages, s = st[sel];
  const key = JSON.stringify([sealed(), tab, sel, grasp, point, tab === 'log' ? S.run.log.length : 0, tab === 'algo' ? Object.values(st).map((x) => x.ms) : s, !!cal]); if (key === detailKey && !force) return; detailKey = key;
  $('tabs').innerHTML = [['stage', 'Stage'], ['calib', 'Calibration'], ['algo', 'Algorithms'], ['log', 'Log']].map(([k, l]) => `<button role="tab" aria-selected="${tab === k}" class="${tab === k ? 'on' : ''}" data-t="${k}">${l}</button>`).join('');
  let h; if (tab === 'calib') h = P.calib(); else if (tab === 'algo') h = algos(); else if (tab === 'log') h = `<pre>${esc(S.run.log.join('\n') || 'Nothing logged yet.')}</pre>`;
  else { h = `<h2>${s.title}</h2><p><span class="algo">${s.algorithm}</span><br>${s.about}</p>`; if (sealed()) h += '<p class="warn">Results and coordinates are hidden until the tape readings of the remote are accepted or this run ends.</p>'; else if (s.data.error) h += `<p class="err">${esc(s.data.error)}</p>`; if (sealed()); else if (s.status === 'waiting' && sel !== 'coords') h += '<p>Not run yet. Press Run live or Run recorded.</p>'; else if (s.status === 'skipped') h += '<p class="warn">Skipped, an earlier stage stopped.</p>'; else if (Object.keys(s.data).some((k) => k !== 'error') || sel === 'coords') h += P[sel](s.data); }
  $('detail').innerHTML = h; if (sel === 'dryrun' && traj?.t?.length) show(t);
}
$('tabs').onclick = (e) => { if (e.target.dataset.t) { tab = e.target.dataset.t; render(true); $('detail').scrollTop = 0; } };
$('detail').onclick = (e) => { const r = e.target.closest('[data-g]'); if (r) { grasp = +r.dataset.g; drawGrasps(S.run.stages.grasps.data.grasps); overlay = 'grasps'; [...$('ovl').children].forEach((b) => b.classList.toggle('on', b.dataset.k === 'grasps')); images(); render(true); } };
$('stages').onclick = (e) => { const b = e.target.closest('[data-s]'); if (!b) return; sel = b.dataset.s; tab = 'stage'; const o = { capture: 'none', detect: 'boxes', segment: 'mask', grasps: 'grasps' }[sel]; if (o) { overlay = o; [...$('ovl').children].forEach((x) => x.classList.toggle('on', x.dataset.k === o)); images(); } marks(); side(); render(true); $('detail').scrollTop = 0; };
function side() { $('stages').innerHTML = Object.values(S.run.stages).map((s, i) => `<button class="st ${s.status} ${sel === s.id ? 'sel' : ''}" data-s="${s.id}" aria-label="${s.title}, ${s.status}"><i>${s.status === 'done' ? '✓' : s.status === 'failed' ? '!' : s.status === 'running' ? '' : i + 1}</i><b>${s.title}</b><time>${s.ms == null ? '' : s.ms >= 1000 ? num(s.ms / 1000, 1) + ' s' : num(s.ms, 0) + ' ms'}</time><small>${s.algorithm}</small></button>`).join(''); }

/* ---------------------------------------------------------------- state */
async function post(u, b) { const r = await fetch(u, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(b || {}) }); const j = await r.json(); if (!r.ok) toast(j.error || 'Request failed'); return r.ok; }
async function start(source) { playing = false; $('play').textContent = 'Play'; if (await post('/api/run', { prompt: $('prompt').value, source })) { point = null; grasp = 0; traj = null; drawPoint(); sel = 'capture'; if (source === 'recorded') setLive(false); } }
$('run').onsubmit = (e) => { e.preventDefault(); start('live'); };
$('rec').onclick = () => start('recorded');
const loaded = () => deskOnly ? S.services.camera.state === 'ready' : Object.values(S.services).every(s => s.state === 'ready');
$('gpu').onclick = () => post(loaded() ? '/api/release' : '/api/start');
/* real pickup: the server checks everything again, this only shows it */
let weighing = null;
const pageId = Math.random().toString(36).slice(2) + Date.now().toString(36);
setInterval(() => { post('/api/real/beat', { page: pageId }); }, 500);
const badStop = () => { const r = S?.real || {}; return !!(r.latch || (r.phase === 'failed' && /STOP WAS NOT CONFIRMED|Stop was not confirmed/i.test(r.message || ''))); };
const needStop = () => !!(S?.real.active || S?.real.latch || S?.desk?.active || badStop());
const checks = () => [...document.querySelectorAll('#rp [data-c]')], mode = () => weighing ? 'weigh' : document.querySelector('#rp [name=mode]:checked').value;
const stopArm = async () => {
  const c = new AbortController(); const t = setTimeout(() => c.abort(), 8000);
  let r = null;
  try {
    r = await Promise.race([
      fetch('/api/real/stop', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ page: pageId }), signal: c.signal }).then((x) => x.json()),
      new Promise((res) => setTimeout(() => res(null), 8000)),
    ]);
  } catch { r = null; } finally { clearTimeout(t); }
  if (!r?.ok) toast('Stop not confirmed. Keep clear and press Stop again, or use the power switch only if safe: a raised arm falls without power');
  else if (r.message) toast(r.message);
};
$('real').onclick = () => { if (!S) return; weighing = null; real(); $('rp').showModal(); };
addEventListener('weigh-request', e => {
  if (!S || S.real.active) return;
  weighing = e.detail;
  checks().forEach(c => { c.checked = false; });
  $('relStationary').checked = $('relSupport').checked = false;
  $('weight').close();
  real();
  $('rp').showModal();
});
$('rp').onclose = () => {
  if (weighing) {
    weighing = null;
    $('weightOpen').click();
  }
};
$('rpClose').onclick = () => $('rp').close();
$('stop').onclick = $('rpStop').onclick = stopArm;
$('rp').oncancel = (e) => { if (needStop()) e.preventDefault(); };
addEventListener('keydown', (e) => { if (e.key === 'Escape' && needStop()) { e.preventDefault(); stopArm(); } }, true);
const yes = () => Object.fromEntries(checks().map((c) => [c.dataset.c, c.checked]));
$('rpStart').onclick = async () => {
  sealing = mode() === 'air'; if (sealing) seal();
  try { await startReal(); } finally { if (sealing) { sealing = false; seals++; } }
};
const startReal = () => post('/api/real/start', { mode: mode(), step: weighing?.step, prompt: weighing?.name || $('prompt').value, confirm: yes(), page: pageId,
  release_confirm: weighing?.step === 'release' ? {stationary: $('relStationary').checked, support: $('relSupport').checked} : undefined });
$('robB').onclick = async () => {
  if (S.robot.state === 'off') { if (!checks().every((c) => c.checked)) return toast('Tick the three safety points first'); $('robB').disabled = true; await post('/api/robot/start', { confirm: yes() }); }
  else if (confirm('Stop the robot software? Both arms go limp and a raised arm falls. Press OK only if both arms hang.')) { $('robB').disabled = true; await post('/api/robot/stop', { confirm: { held: true } }); }
};
$('offClear').onclick = async () => {
  const since = S.real.latch_since;
  if (!confirm('1 of 2. Is the arm power physically switched off or unplugged? Press OK only if you checked it just now.')) return;
  if (!confirm('2 of 2. Do both arms hang down freely, with nothing in either gripper? Press OK only if you see it now.')) return;
  $('offClear').disabled = true;
  try { await post('/api/real/power_off', { confirm: { power_off: true, both_hang_empty: true }, since }); } finally { $('offClear').disabled = false; }
};
const HAND = ['home', 'lower'];                  // GOs that also confirm a clear left hand
const landmarks = ['outer', 'inner', 'motor'], place = ['from_edge', 'left'];
$('rpGo').onclick = async () => {
  const a = S.real.air;
  let body = {grip: +$('gripN').value, target: $('targetYes').checked ? S.real.target?.token : null};
  if (a) {
    let data = {go: true};
    if (a.stage === 'desk') data = {low_before_power: true};
    if (HAND.includes(a.stage)) {
      if (!$('handYes').checked) return toast('Confirm that nothing sticks out of the left hand. If something does, press Stop');
      data = {go: true, left_hand_clear: true};
    }
    if (a.stage === 'open') {
      if (!$('jawYes').checked) return toast('Confirm that the left gripper is empty. If it is not, press Stop');
      data = {go: true, jaw_empty: true};
    }
    if (a.stage === 'place') {
      if (!place.every(k => $(k).value !== '' && $(k).validity.valid)) return toast('Enter both tape readings in mm');
      if (!$('tapeYes').checked) return toast('Confirm that you measured before the robot software was started. If not, press Stop');
      data = {...Object.fromEntries(place.map(k => [k, $(k).valueAsNumber])), measured_before_power: true};
    }
    if (a.stage.startsWith('read_')) {
      if (!landmarks.every(k => $(k).valueAsNumber > 0 && $(k).validity.valid)) return toast('Enter three readings in mm');
      data = Object.fromEntries(landmarks.map(k => [k, $(k).valueAsNumber]));
    }
    body = {air: {token: a.token, data}, page: pageId};
  }
  $('rpGo').disabled = true;
  try { await post('/api/real/go', body); } finally { if (a) $('rpGo').disabled = false; }
};
$('rpAgain').onclick = () => { $('rpAgain').disabled = true; post('/api/real/go', { again: true, page: pageId }); };
const gripText = () => { const n = +$('gripN').value; $('gripT').textContent = `About ${n} N per finger, like the weight of ${num(n / 10, 1)} kg. Calculated, not measured. Used the next time the gripper closes.`; };
$('gripN').value = localStorage.getItem('grip') || 20; $('gripN').oninput = () => { localStorage.setItem('grip', $('gripN').value); gripText(); }; gripText();
$('rp').onchange = () => real();
const AIR = ['air', 'air_down', 'air_open'];    // moves that need the desk low, watched by the camera
function deskRow() {                          // the air check uses the saved desk setup, the server checks it again
  if (!AIR.includes(mode()) || !S.desk) return [];
  return [{ ok: S.desk.saved.state === 'valid', text: 'Desk initialized at 946 and 846 mm', fix: 'Do this once: close this window and press Initialize desk' }];
}
function real() {
  const r = S.real, low = ['lower', 'weigh', ...AIR].includes(mode()), req = [...r.requirements.slice(0, low || mode() === 'marker' ? 3 : 9), ...deskRow()], can = (x) => x.ok || (x.auto && !low), ok = req.every(can), go = r.phase === 'waiting_go';
  const isWeight = r.active ? r.mode === 'weigh' : !!weighing;
  ['pickTitle','pickOptions','pickInfo','robB'].forEach(id => $(id).hidden = isWeight);
  $('weighTitle').hidden = $('weighInfo').hidden = !isWeight;
  $('weighTitle').textContent = weighing?.label || 'Weighing · left arm';
  $('weighInfo').textContent = 'The left arm moves at 5% speed. Follow each GO message. Keep clear during motion. Support the object before opening the gripper.';
  const name = r.active ? r.name : $('prompt').value.trim().replace(/ +/g, ' ');
  document.querySelectorAll('[data-object]').forEach(el => el.textContent = name || 'object');
  if (req[3]?.name && req[3].name !== name) {
    const run = S.run;
    const ok = run.source === 'live' && run.prompt.slice(0,-1).toLowerCase() === name.toLowerCase()
      && Date.now()/1000-run.finished <= 600 && Object.values(run.stages).every(x => x.status === 'done');
    req[3] = {ok, auto:true, text:`Live dry run of the ${name} in the last 10 minutes`, fix:`A new dry run will look for the ${name}.`};
  }
  const releasing = isWeight && weighing?.step === 'release';
  $('rpRelease').hidden = !releasing;
  const releaseOk = !releasing || ($('relStationary').checked && $('relSupport').checked);
  const h = req.map((x) => `<li class="${x.ok ? 'ok' : can(x) ? 'auto' : 'bad'}">${esc(x.text)}${x.ok ? '' : `<small>${esc(x.auto && low ? 'The robot software is off, so no motor holds the arm.' : x.fix)}</small>`}</li>`).join(''); if ($('req').innerHTML !== h) $('req').innerHTML = h;
  const bad = badStop(), stopOn = r.active || r.latch || bad;
  $('safe').textContent = bad && !r.active ? 'Stop not confirmed' : { moving: r.mode === 'air_open' ? 'GRIPPER IS OPENING' : 'ARM IS MOVING', waiting_go: 'Waiting for GO', stopping: 'Stopping, waiting for proof' }[r.phase] || (r.raised ? AIR.includes(r.mode) && !r.active ? 'Arm raised, holding. Desk height not watched' : 'Arm raised, holding' : r.active ? 'Real run, arm not moving' : 'Arm not moving'); $('safe').classList.toggle('hot', r.phase === 'moving' || r.raised || stopOn);
  $('stop').hidden = !needStop(); $('rpStop').hidden = !stopOn; $('rpForm').hidden = r.active || stopOn; $('rpClose').hidden = r.active; $('rpStart').hidden = r.active; $('rpStart').disabled = !ok || S.desk?.active || !releaseOk || S.busy || r.latch || bad || !checks().every((c) => c.checked);
  $('grip').hidden = (r.active ? r.mode : mode()) !== 'marker';
  $('rpGo').hidden = !go; if (!go || real.asked !== r.message) $('rpGo').disabled = $('rpAgain').disabled = false; real.asked = r.message; $('rpAgain').hidden = !go || !r.again;
  const a = go && r.air;
  $('rpAir').hidden = !a;
  $('rpGo').textContent = isWeight ? 'GO · confirm this step' : a?.stage === 'desk' ? 'Yes, it was lowered with the motors off' : a?.stage === 'place' ? 'Compare readings' : a?.prediction_mm ? 'Save readings' : a?.stage === 'lower' ? 'GO, lower the arm' : a?.stage === 'open' ? 'GO, open the gripper' : 'GO, move the arm';
  if (a && real.token !== a.token) {
    real.token = a.token;
    [...landmarks, ...place].forEach(k => { $(k).value = ''; });
    $('tapeYes').checked = false;
    $('handYes').checked = false;
    $('jawYes').checked = false;
    $('airJaw').hidden = a.stage !== 'open';
    $('airPlace').hidden = a.stage !== 'place';
    $('airHand').hidden = !HAND.includes(a.stage);
    $('airRuler').hidden = !a.prediction_mm;
    $('airRoom').textContent = a.stage === 'place' ? 'The readings are compared with the camera. They must agree within 10 mm. If they do not, this run ends and you measure again.' : a.legs ? 'Predicted closest hand gap in mm, lowest of all fits. ' +
      Object.entries(a.legs).map(([k,v]) => k.replaceAll('_', ' ') + ' ' + Math.min(...Object.values(v.room_mm), v.stress_room_mm).toFixed(1)).join(' · ') :
      a.prediction_mm ? 'Predicted height in mm. ' + landmarks.map(k => k + ' ' + a.prediction_mm[k].toFixed(1)).join(' · ') + '. All readings must agree within 10 mm.' : '';
  }
  { const t = go && r.target;
  $('targetBox').hidden = !t;
  if (t) {
    const im = $('targetImg');
    if (im.dataset.token !== t.token) {
      $('targetYes').checked = false;
      im.dataset.token = t.token;
      im.src = '/api/real/target?id=' + t.token;
      $('targetInfo').textContent = `I confirm the outlined ${t.name} (${t.count} found, score ${Math.round(100*t.score)}%). If wrong, stop and isolate the object.`;
    }
    $('rpGo').disabled = !im.complete || !im.naturalWidth || !$('targetYes').checked;
  }
  }
  $('rpMsg').textContent = (r.name && ['approach','full'].includes(r.mode) ? r.name + ' · ' : '') + r.message; $('rpMsg').className = { failed: 'err', moving: 'warn', stopped: 'warn', done: 'ok' }[r.phase] || '';
  const b = S.robot, on = b.state === 'on';
  $('robT').textContent = b.state === 'starting' ? 'Starting, up to 90 seconds' : b.state === 'stopping' ? b.note || 'Stopping' : (on ? `On, started ${b.where === 'studio' ? 'here' : 'in a terminal'}. The motors hold the arms` : b.off_sent ? 'Off. The switch-off command was sent to both arms, but not checked at the motors' : 'Off') + (b.note && !(b.state === 'off' && b.note.startsWith('The robot software is off')) ? `. ${b.note}` : '');
  $('offRow').hidden = !(r.latch && !r.active && b.state === 'off');
  if (deskOnly) {
    $('offClear').hidden = $('offRow').hidden;
    if (!needStop() || (S.desk?.active && !badStop())) $('safe').textContent = 'Camera only · Arm controls locked';
  }
  $('robB').textContent = b.state === 'off' ? 'Start robot' : 'Stop robot'; $('robB').disabled = r.active || b.state === 'stopping' || (b.state === 'off' && !req.slice(0, 3).every((x) => x.ok || x.auto));
  const own = b.state === 'starting' || b.state === 'stopping' || !r.lines.length, t = (own ? b.lines : r.lines).join('\n'), l = $('rpLog'); l.hidden = !t; if (l.textContent !== t) { l.textContent = t; l.scrollTop = l.scrollHeight; }
  $('weightOpen').disabled = r.active; $('deskOpen').disabled = r.active;
  if (r.active && !$('rp').open) {
    $('weight').close(); $('desk').close();
    $('rp').showModal();
  }
}
let ver = -1, failed = null;
async function poll() {
  try {
    const at = seals, s = await get('/api/state?page=' + pageId);
    if (at !== seals) { setTimeout(poll, 50); return; }         // asked before Start: it may still carry the place
    if (!!s.desk_only !== deskOnly) { location.reload(); return; }
    const was = sealed(); S = s; if (sealed() && (sealing || !was)) seal(); if (was !== sealed()) ver = -1; real(); dispatchEvent(new CustomEvent('studio-state', { detail: s }));
    const nm = { camera: 'Vision models', planner: 'cuRobo + GraspGen-X', moveit: 'MoveIt 2' }, on = s.services;
    const h = Object.entries(on).map(([k, v]) => `<span title="${esc(v.note)}"><span class="dot ${v.state}"></span>${nm[k]}${v.state === 'loading' ? ' loading' : v.state === 'error' ? ' error' : v.state === 'off' ? ' off' : ''}</span>`).join('') + `<span><span class="dot ${s.live_age_s != null && s.live_age_s < 3 ? 'ready' : ''}"></span>Camera ${s.live_age_s != null && s.live_age_s < 3 ? 'live' : 'no signal'}</span><span><span class="dot ${{ on: 'ready', off: '' }[s.robot.state] ?? 'loading'}"></span>Robot ${s.robot.state}</span>`;
    if ($('services').innerHTML !== h) $('services').innerHTML = h;
    const pl = on.planner.state === 'ready'; $('go').disabled = s.busy || !pl || on.camera.state !== 'ready'; $('rec').disabled = s.busy || !pl; $('go').textContent = s.busy ? 'Running' : 'Run live'; $('gpu').disabled = s.busy || Object.values(on).some((x) => x.state === 'loading'); $('gpu').textContent = Object.values(on).every((x) => x.state === 'ready') ? 'Release GPU' : 'Load models';
    if (deskOnly) {
      $('gpu').textContent = loaded() ? 'Stop camera' : 'Start camera';
      $('gpu').disabled ||= s.desk.active;
      $('deskOpen').title = s.real.latch ? 'View setup. Resolve the open Stop before measuring.' : '';
    }
    if (s.version !== ver) {
      ver = s.version; const st = s.run.stages, bad = Object.values(st).find((x) => x.status === 'failed'); if (!s.busy && bad && failed !== s.run.started) { failed = s.run.started; sel = bad.id; tab = 'stage'; } side(); const rk = `${sealed()}-${s.run.id}-${s.run.started}-${st.segment.status}-${st.depth.status}`;
      if (rk !== runKey) { runKey = rk; cal = await get('/api/calibration'); drawFrames(); images(); await loadCloud(); }
      label();
      drawTable(st.table.data.top_z); drawGrasps(st.grasps.data.grasps); wipe(G.ompl); if (st.moveit.data.ompl_tcp?.length > 1) G.ompl.add(tube(st.moveit.data.ompl_tcp, 0xb98cff, .0022));
      const tk = sealed() ? 'sealed' : s.has_traj ? s.run.started + '-' + s.run.id : ''; if (tk !== trajKey) { trajKey = tk; wipe(G.path); traj = s.has_traj ? await get('/api/trajectory') : null; $('phases').innerHTML = ''; if (traj?.t?.length) { G.path.add(tube(traj.tcp.map((a) => [a[3], a[7], a[11]]), 0xff8f3a, .0024)); $('phases').innerHTML = traj.phases.map((p) => `<div style="flex:${p.t1 - p.t0} 0 0" title="${p.name}">${p.name}</div>`).join(''); t = 0; show(0); } else { $('clock').textContent = '0.0 s'; pose(await get('/api/pose')); const o = G.object.children[0]; if (o) o.matrix.identity(); } }
      marks(); render();
    }
  } catch (e) { dispatchEvent(new CustomEvent('studio-state')); $('services').innerHTML = '<span><span class="dot error"></span>Studio is not running</span>'; console.error(e); }
  setTimeout(poll, S?.busy ? 300 : 800);
}
window.studio = { show, get state() { return S; }, get traj() { return traj; } };
/* A tab in the background asks rarely, so it may have missed a Start. Cover its results until the server has answered. */
document.addEventListener('visibilitychange', async () => {
  if (document.hidden || !S) return; const parts = ['view', 'images', 'detail'].map($); parts.forEach((p) => { p.style.visibility = 'hidden'; });
  try { const s = await get('/api/state?page=' + pageId); if (s.place_hidden && !sealed()) { S = s; seal(); ver = -1; } } catch { /* poll reports it */ } finally { parts.forEach((p) => { p.style.visibility = ''; }); }
});
loadRobot().catch(() => toast('Robot preview unavailable')).then(poll);
