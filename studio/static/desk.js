/* One-time desk setup. The server decides everything; this page only shows it and sends the button presses. */
const $ = id => document.getElementById(id);
const box = $('desk');
const STEPS = [['Normal height', 946], ['Low height, check 1', 846], ['Low height, check 2', 846], ['Back to normal', 946]];
let D = null, sending = false, lost = false, opened = false, keyed = '';

/* The key of a running setup stays with this browser tab, so a reload can go on. */
const key = {
  get: () => sessionStorage.getItem('deskKey') || '',
  set: v => sessionStorage.setItem('deskKey', v),
};
const ours = () => !!D.run && key.get().startsWith(D.run + '.');
const boxes = () => [...box.querySelectorAll('[data-d]')];
const text = (id, value) => { if ($(id).textContent !== value) $(id).textContent = value; };
const when = s => new Date(s * 1000).toLocaleString([], {day: 'numeric', month: 'short', year: 'numeric', hour: '2-digit', minute: '2-digit'});

async function send(path, body) {
  sending = true; text('dkFail', ''); render();
  try {
    const r = await fetch(path, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body || {})});
    const j = await r.json();
    if (!r.ok) { text('dkFail', j.error || 'Studio refused this step'); return null; }
    return j;
  } catch { text('dkFail', 'Studio did not answer. Check that it is running, then try again'); return null; }
  finally { sending = false; render(); }
}

function render() {
  if (!D) return;
  const s = D.saved, on = D.active, mine = on && ours(), measuring = D.state === 'capturing';
  const had = s.state === 'valid' || s.state === 'invalid' || D.state === 'verified';
  $('deskOpen').textContent = on ? `Desk setup ${D.step} of ${D.steps}` : had ? 'Reinitialize desk' : 'Initialize desk';
  $('deskOpen').dataset.state = on ? 'running' : s.state;
  text('dkT', had && !on ? 'Reinitialize desk' : 'Initialize desk');

  $('dkSaved').dataset.state = s.state;
  text('dkSavedT', {valid: 'Saved and ready', missing: 'Not saved yet', invalid: 'Saved, but cannot be used', running: 'In progress'}[s.state]);
  text('dkSavedN', s.state === 'valid'
    ? `${s.normal_mm} mm normal, ${s.low_mm} mm low. Checked on ${when(s.created)}. You do not need to do this again.`
    : s.state === 'missing' ? 'Do this once. Studio keeps the result after a restart.'
    : s.state === 'invalid' ? `${s.reason}. Do the setup again.`
    : 'The new result counts only after all four checks pass.');
  text('dkNowT', on ? (measuring ? 'Camera is measuring' : `Waiting for ${D.next_height_mm} mm`) : 'Not measured');
  text('dkNowN', on ? 'Nothing is saved until the last check passes.' : 'The saved setup does not tell where the desk is now. Each arm run checks that live.');

  $('dkAsk').hidden = on; $('dkRun').hidden = !on;
  $('dkSteps').hidden = !on && D.state !== 'verified';           // no height before the path is confirmed clear
  const done = on ? D.step - 1 : D.state === 'verified' ? D.steps : 0;
  STEPS.forEach((_, i) => {
    const li = $('dkSteps').children[i];
    li.className = i < done ? 'done' : on && i === done ? 'now' : '';
    if (on && i === done) li.setAttribute('aria-current', 'step'); else li.removeAttribute('aria-current');
  });
  if (on) {
    text('dkGoal', `${D.next_height_mm} mm`);
    text('dkDo', !mine ? 'This setup was started in another window. Continue there, or cancel it here.'
      : measuring ? (D.next_height_mm === 846 ? `Check ${D.step - 1} of 2. Do not touch the desk, both checks run by themselves.` : 'Keep the desk still and the camera view clear. This takes up to 45 seconds.')
      : 'Move the desk with its own buttons until its display shows this number. Then wait until it stands still.');
    $('dkBar').hidden = !measuring;
  }
  const ended = !on && ['failed', 'cancelled', 'verified'].includes(D.state);
  $('dkEnd').hidden = !ended; $('dkEnd').className = D.state === 'verified' ? 'ok' : 'err';
  if (ended) text('dkEnd', D.state === 'verified' ? 'Done. The desk is initialized and saved.'
    : [D.state === 'failed' ? 'Setup did not pass.' : 'Setup cancelled. Nothing new was saved.', D.error ? D.error + '.' : '', D.state === 'failed' ? 'Start again from the beginning.' : ''].filter(Boolean).join(' '));
  text('dkBlock', !on && D.blocked ? D.blocked + '.' : '');
  text('dkLost', lost ? 'Studio is not answering. This page may be out of date.' : '');

  $('dkStart').hidden = on; $('dkStart').textContent = had ? 'Start again' : 'Start setup';
  $('dkStart').disabled = sending || lost || !!D.blocked || !boxes().every(c => c.checked);
  $('dkGo').hidden = !on; $('dkGo').disabled = sending || lost || measuring || !mine;
  $('dkGo').textContent = measuring ? 'Measuring' : `Display shows ${D.next_height_mm} mm, measure`;
  $('dkCancel').hidden = $('dkStop').hidden = !on;
}

addEventListener('studio-state', e => {
  lost = !e.detail; D = e.detail?.desk || D;
  if (!D) return;
  const now = D.active + D.stage;
  if (now !== keyed) { keyed = now; text('dkFail', ''); }
  render();
  if (!opened && D.active && ours() && !document.querySelector('dialog[open]')) box.showModal();
  opened = true;
});
$('dkSteps').innerHTML = STEPS.map(([t, h]) => `<li><b>${h} mm</b><span>${t}</span></li>`).join('');
$('deskOpen').onclick = () => { if (!D) return; if (!D.active) boxes().forEach(c => { c.checked = false; }); text('dkFail', ''); render(); box.showModal(); };
box.onchange = render;
$('dkClose').onclick = () => box.close();
$('dkStart').onclick = async () => {
  const j = await send('/api/desk/start', {confirm: Object.fromEntries(boxes().map(c => [c.dataset.d, c.checked]))});
  if (j) { key.set(j.token); boxes().forEach(c => { c.checked = false; }); }
};
$('dkGo').onclick = async () => {
  const j = await send('/api/desk/capture', {token: key.get(), stage: D.stage, height_mm: D.next_height_mm});
  if (j) { D = {...D, state: 'capturing'}; render(); }
};
$('dkCancel').onclick = () => send('/api/desk/cancel');
$('dkStop').onclick = () => $('stop').click();                 // the same Stop as everywhere else
