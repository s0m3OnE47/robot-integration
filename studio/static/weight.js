/* Weight is a separate instrument. Only the supervised Studio dialog can ask for a move. */
const $ = id => document.getElementById(id);
const esc = value => String(value ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;', '<':'&lt;', '>':'&gt;', '"':'&quot;', "'":'&#39;'}[c]));
const title = s => s.charAt(0).toUpperCase() + s.slice(1);
const g = r => r?.grams == null ? '' : r.grams + ' ± ' + r.plus_minus_g + ' g';
const f = (x,n=1) => Number.isFinite(x) ? x.toFixed(n) : '–';
const pc = x => Math.round(100*x) + '%';
const tone = x => x >= 1 ? 'var(--alarm)' : x >= .8 ? 'var(--amber)' : 'var(--green)';
const demoStates = ['ok','quick','empty','too light to weigh','heavy','too heavy','slipping','moving','warm','frozen','disagree','robot off','no reading','old reading'];
const modal = $('weight');
let state, tab = 'live', changing = false, serial = 0, expire;
modal.innerHTML = `
 <div class="wbar">
   <h2 id="wtTitle">Held weight</h2><span class="k">Left arm</span>
   <label id="wDemo" class="k sim" hidden>Simulation
     <select id="wScene" aria-label="Simulated state">${demoStates.map(x=>`<option value="${x}">${title(x)}</option>`).join('')}<option value="weighed">Last simulated object</option></select>
   </label>
   <button class="push" id="wLive">Reading</button><button id="wCal">Calibrate</button>
   <button id="wTheme">Light</button><button id="wClose" aria-label="Close weight panel">Close</button>
 </div>
 <div class="wrap">
  <div id="wErr" role="alert"></div>
  <div id="wData" class="cols"></div>
  <div class="cols" id="wPairs" hidden>
   <div class="tile flow">
    <h3>Compare with a scale</h3>
    <div id="wLock"></div>
    <div id="wEntry" hidden class="inputLine">
      <label for="wScale">Scale, g</label>
      <input id="wScale" type="number" min="0.1" max="6000" step="any" placeholder="Grams">
      <button class="strong" id="wSave">Save pair</button><button id="wDiscard">Discard</button>
    </div>
    <div id="wFit"></div>
    <div class="flex"><button id="wApply" class="strong">Apply calibration</button><button id="wUndo">Undo</button></div>
   </div>
   <div class="tile">
    <div class="panelHead"><h3>Robot vs scale</h3><span class="k" id="wCount"></span></div>
    <div id="wChart"></div>
    <div class="scroll" id="wTable"></div>
    <p class="note" id="wTableNote"></p>
   </div>
  </div>
  <div class="tile flow">
   <div class="panelHead"><h3>Precise weighing</h3><span id="wStatus" class="note"></span></div>
   <div class="inputLine">
     <button id="wEmpty"><span class="step">1</span>Read empty hand</button>
     <label for="wName">Object</label><input id="wName" maxlength="80" autocomplete="off">
     <label for="wSim" id="wSimLabel" hidden>Simulated g</label><input type="number" min="1" max="2000" id="wSim" value="350" hidden>
     <button id="wHand" class="strong"></button>
     <button id="wPick">Weigh after pickup</button><button id="wRelease">Unload</button>
     <button id="wToScale">3 · Enter scale value</button>
   </div>
   <div id="wLast" class="note"></div>
   <p id="wHelp" class="note"></p>
  </div>
  <p class="note"><a href="https://docs.openarm.dev/1.0/hardware/" target="_blank" rel="noopener">OpenArm v1.0 ratings</a> include the gripper. 4.1 kg for one minute with the arm extended, 6 kg for one second after a three-second move. 5 kg is a short load only. Weighing stops at 0.8 kg level or 2 kg down, and sooner if a motor reaches its limit.</p>
 </div>`;

function renderReading(r) {
  const valid = r.grams != null, peak = Math.max(0, ...r.motors.map(m=>m.rated));
  const color = valid ? tone(peak) : 'var(--quiet)';
  const alert = r.state === 'too heavy' ? 'var(--alarm)' : ['heavy','unreliable','old reading'].includes(r.state) ? 'var(--amber)' : color;
  const name = title(r.state);
  const motor = m => `<tr><td title="${m.model}"><b>${m.joint}</b></td><td>${f(m.torque_nm,2)}</td><td>${f(m.needed_nm,2)}</td>
   <td style="color:${tone(m.rated)}"><span class="track"><i style="background:currentColor;width:${pc(Math.min(m.rated,1))}"></i></span>${pc(m.rated)}</td>
   <td>${pc(m.peak)}</td><td>${f(m.calculated_a,2)}</td><td>${f(m.temperature_c,0)}</td></tr>`;
  return `<div class="tile measure" style="--tone:${alert}">
    <div class="panelHead">
      <span class="k">${valid ? (r.precise ? 'Two directions' : 'Quick estimate') + ' · hand ' + r.pose : 'Weight unavailable'}</span>
      <span class="state">${valid ? name : ''}</span>
    </div>
    <div class="bigweight ${valid?'':'none'}">${valid?`${r.grams}<span> ± ${r.plus_minus_g} g</span>`:name}</div>
    <p class="note">${esc(r.reason)}</p>
    <p class="${r.outside_range?'warning':'muted'}">${valid? (r.calibrated?'Calibrated':'Not calibrated')+' · estimated 95% range' : 'No weight shown until fresh readings pass all checks.'}
       ${r.outside_range?' · Outside the calibrated range':''}</p>
    <div class="rail" role="img" aria-label="${valid?g(r)+', weighing limit '+f(r.limit_kg,2)+' kg':'No reading'}">
     ${valid?`<i style="background:${color};width:${pc(Math.min(1,r.grams/6000))}"></i>
       <b class="cap" style="left:${100*r.limit_kg/6}%">${f(r.limit_kg,2)} kg limit</b>`:''}
     <b style="left:0">0 kg</b><b style="left:68.33%">4.1</b><b>6.0 kg</b>
    </div>
    <div class="metrics">
     <div><div class="k">Hand drop</div><strong>${valid?f(r.extra_sag_mm)+' mm':'–'}</strong></div>
     <div><div class="k">Joints used</div><strong>${valid?r.used.join(' · '):'–'}</strong></div>
    </div>
  </div>
  <div class="tile">
   <div class="panelHead"><h3>Motor load</h3><b style="color:${color}">${valid? r.most_loaded + ' · ' +pc(peak)+' of rated':'No fresh data'}</b></div>
   ${valid?`<div class="scroll"><table><thead><tr><th>Joint</th><th>Now Nm</th><th>Needed Nm</th><th>Rated</th><th>Peak</th><th>Calc. A</th><th>°C</th></tr></thead>
   <tbody>${r.motors.map(motor).join('')}</tbody></table></div>
   <p><b>${r.limiting} limits this pose</b> at about ${f(r.rated_limit_kg,2)} kg of added load by rated torque alone.</p>`
   :`<div class="dataEmpty"><b>Motor readings paused</b><span>Waiting for seven joints and a steady grip</span></div>`}
   <p class="note">Amps are calculated from torque. Needed torque includes the arm and object. The bars turn amber at 80% of rated torque and red at 100%.</p>
  </div>`;
}

function drawChart(pairs) {
  if (!pairs.length) return '<div class="dataEmpty"><b>Waiting for the first pair</b><span>Weigh the object here before entering its scale value.</span></div>';
  const max = Math.ceil(Math.max(100,...pairs.flatMap(p=>[p.scale_g,p.raw_g]))/100)*100;
  const x = g => 61+372*Math.max(0,g)/max, y = g => 186-154*Math.max(0,g)/max;
  const ticks = [0,.25,.5,.75,1].map(v=>v*max);
  return `<svg viewBox="0 0 470 232" role="img" aria-label="Robot before calibration along the bottom, scale up the side, grams. Diagonal is perfect agreement.">
    <text x="10" y="16">Scale (g)</text><text x="152" y="228">Robot before calibration (g)</text>
    ${ticks.map(t=>`<path d="M61 ${y(t)}H433M${x(t)} 32V186" stroke="var(--line)"/>
      <text x="50" y="${y(t)+4}" text-anchor="end">${t}</text><text x="${x(t)}" y="203" text-anchor="middle">${t}</text>`).join('')}
    <path d="M61 186L433 32" fill="none" stroke="var(--quiet)" stroke-dasharray="4 4"/>
    ${pairs.map(p=>`<circle cx="${x(p.raw_g)}" cy="${y(p.scale_g)}" r="5" fill="var(--accent)" stroke="var(--panel)" stroke-width="1.5"><title>${esc(p.name)}</title></circle>`).join('')}
    </svg>`;
}

function renderCalibration(c) {
  const p = c.pending, all = c.proposed.all, fit = c.proposed[state.pose] || all;
  $('wLock').innerHTML = p ? `<b class="dotText">Locked · ${esc(p.name)} · ${g(p)}</b><p class="note">Support and unload the object, then use your scale. This reading stays fixed.</p>`
    : '<p class="note">First read the empty hand. Weigh each object here, then type the value from your scale. Use different names for different objects.</p>';
  $('wEntry').hidden = !p;
  $('wFit').innerHTML = `<p><b>${c.active.all?'Calibration in use':'Not calibrated'}</b> · ${c.pairs.length} saved</p>
     ${fit?`<div class="line"></div><p><b>Proposed · ${fit===all?'both poses':'hand '+state.pose}</b></p>
         <p class="note">Multiply by ${f(fit.gain,3)}, then add ${f(fit.offset_g)} g. Range ${fit.low_g} to ${fit.high_g} g.</p>
         <p>Average error <b>${f(fit.mae_g)} g</b> on ${Object.keys(fit.holdout).length} readings left out of the fit.</p>`
       :'<p class="note">Use at least 3 different objects with a spread of weights. Separate pose fits start at 5 readings with enough examples in each pose.</p>'}
     <div class="line"></div><p>Largest gap for hand ${state.pose} · try near <b>${c.next_g} g</b> if within limits.</p>`;
  $('wCount').textContent = c.pairs.length + ' pairs · grams';
  $('wApply').disabled = !all || !!p || JSON.stringify(c.active) === JSON.stringify(c.proposed);
  $('wUndo').disabled = !c.can_undo || !!p;
  $('wChart').innerHTML = drawChart(c.pairs);
  $('wTable').innerHTML = !c.pairs.length ? '' : `<table><thead><tr><th>Object</th><th>Robot ± g</th><th>Scale g</th><th>Left out Δ g</th><th></th></tr></thead>
    <tbody>${c.pairs.slice().reverse().map(row=>`<tr><td>${esc(row.name)}<br><small>${row.pose} · ${f(row.temperature_c,0)} °C · ${row.date.slice(0,10)}</small></td>
     <td>${g(row)}</td><td>${row.scale_g}</td><td>${f((c.proposed[row.pose]||all)?.holdout[row.id])}</td>
     <td><button class="mini" data-remove="${row.id}" ${p?'disabled':''}>Remove</button></td></tr>`).join('')}</tbody></table>`;
  $('wTableNote').textContent = c.pairs.length ? 'The dashed line is perfect agreement. Each error uses a fit that left that object out. Removing a pair turns off calibration until you apply it again.' : '';
}

function render() {
  if (!state) return;
  const {reading:r, cal:c, demo, enabled, busy, last, empty} = state;
  $('weightOpen').textContent = (demo?'Simulated weight':'Weight')+' · '+(g(r)||title(r.state));
  if (!modal.open) return;
  $('wDemo').hidden = $('wSim').hidden = $('wSimLabel').hidden = !demo;
  if (demo) $('wScene').value = state.scene;
  $('wData').hidden = tab !== 'live';
  $('wPairs').hidden = tab !== 'cal';
  $('wCal').setAttribute('aria-pressed',tab==='cal');
  $('wLive').setAttribute('aria-pressed',tab==='live');
  const html = renderReading(r);
  if (render.data !== html) { $('wData').innerHTML = html; render.data = html; }
  const key = [c.revision,c.pending?.id,state.pose,tab].join(',');
  if (render.cal !== key && tab === 'cal') { renderCalibration(c); render.cal = key; }
  $('wHand').textContent = demo?'2 · Simulate weighing':'2 · Load by hand';
  $('wStatus').textContent = !enabled?'Motion disabled · review required': empty?'Empty reading saved this session':'Start with the empty hand';
  const blocked = !enabled || busy || !!c.pending;
  $('wEmpty').disabled = blocked;
  $('wHand').disabled = blocked || !empty;
  $('wPick').hidden = $('wRelease').hidden = demo;
  $('wPick').disabled = blocked || state.pickup_locked || !empty;
  $('wRelease').disabled = !state.can_release || busy || !enabled;
  $('wToScale').disabled = !c.pending;
  $('wToScale').hidden = tab === 'cal';
  $('wLast').hidden = !last;
  if (last) $('wLast').textContent = 'Saved at '+new Date(last.at*1000).toLocaleTimeString()+' · '+last.name+' · '+(g(last)||last.state)+' · '+last.reason+(last.outside_range?' · Outside the calibrated range':'');
  $('wHelp').textContent = demo ? 'Offline simulation. No arm commands. Simulated readings and scale pairs stay separate from real calibration.' :
    'Use a known light object for hand loading. Expect about 7 mm of drop per 100 g when you let go. Keep fingers clear. Support the object before unloading.'+(state.pickup_locked?' Left pickup is locked.':'');
}

function stale() {
  if (!state) { $('weightOpen').textContent='Weight · unavailable'; return; }
  state.reading = {grams:null, motors:[], state:'old reading',reason:'Studio stopped receiving fresh data'};
  state.enabled = false;
  render();
}
async function sync() {
  const id = ++serial;
  try {
    const response = await fetch('/api/weight', {cache:'no-store',signal:AbortSignal.timeout(1900)});
    if (!response.ok) throw Error();
    const next = await response.json();
    if (id !== serial) return;
    state = next;
    clearTimeout(expire);
    expire = setTimeout(stale,2000);
    render();
  } catch (_) { if (id === serial) stale(); }
}
async function change(action, extra={}) {
  if (changing) return;
  changing = true;
  $('wErr').textContent = '';
  try {
    const result = await fetch('/api/weight',{method:'POST', headers:{'Content-Type':'application/json'},
      body:JSON.stringify({action,revision:state.cal.revision,...extra})});
    const data = await result.json();
    if (!result.ok) throw Error(data.error);
    if (action === 'weigh') tab = 'cal';
    if (['discard','enter'].includes(action)) $('wScale').value = '';
  } catch (e) { $('wErr').textContent = e.message; }
  finally { await sync(); changing=false; }
}
function request(step,label) {
  const name = $('wName').value;
  if (!window.studio?.state) { $('wErr').textContent='Waiting for the Studio safety checks'; return; }
  window.dispatchEvent(new CustomEvent('weigh-request',{detail:{step,name,label}}));
}
function theme(light) {
  modal.classList.toggle('light',light);
  $('wTheme').textContent = light?'Dark':'Light';
}
theme((localStorage.getItem('weightTheme') || (matchMedia('(prefers-color-scheme: light)').matches?'light':'dark')) === 'light');
$('wTheme').onclick = () => { theme(!modal.classList.contains('light')); localStorage.setItem('weightTheme',modal.classList.contains('light')?'light':'dark'); };
$('weightOpen').onclick = () => {
  $('wName').value = $('prompt').value;
  $('wErr').textContent = '';
  modal.showModal(); render(); sync();
};
$('wClose').onclick = () => modal.close();
$('wLive').onclick = () => {tab='live'; render();};
$('wCal').onclick = $('wToScale').onclick = () => {tab='cal'; render();};
$('wScene').onchange = () => change('scene',{scene:$('wScene').value});
$('wEmpty').onclick = () => state.demo?change('empty'):request('empty','Read empty hand');
$('wHand').onclick = () => state.demo?change('weigh',{name:$('wName').value,grams:+$('wSim').value}):request('hand','Load by hand · '+$('wName').value);
$('wPick').onclick = () => request('pickup','Weigh after pickup · '+$('wName').value);
$('wRelease').onclick = () => request('release','Unload the supported object');
$('wSave').onclick = () => change('enter',{id:state.cal.pending.id,grams:+$('wScale').value});
$('wDiscard').onclick = () => change('discard',{id:state.cal.pending.id});
$('wApply').onclick = () => change('apply');
$('wUndo').onclick = () => change('undo');
$('wTable').onclick = e => {if (e.target.dataset.remove) change('remove',{id:e.target.dataset.remove});};
if (new URLSearchParams(location.search).has('weight')) $('weightOpen').click();
async function poll() { if (!changing && !document.hidden) await sync(); setTimeout(poll,900); }
document.addEventListener('visibilitychange',()=>{if(document.hidden) stale(); else sync();});
poll();
