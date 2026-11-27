#!/usr/bin/env python3
"""Dry-run: render the box push on each trial capture, then run the 10-trial pick/place harness.

The box is moved in −y by ``push_m``; the rendered scene carries its walls/floor at the pushed pose and
the measured flap solids are added to the collision world. Nothing moves. Usage: run_rearranged.py [push_m] [n]"""
import sys, json, copy
from pathlib import Path

ROOT = Path('/home/aniket/Projects/Work/robot-integration')
for p in (ROOT, ROOT/'scripts'):
    sys.path.insert(0, str(p))
import pick_place_trials as PPT
from box_push_scene import render
from pipeline import skills as S

# the box push is already applied to the rendered scene: the template's nudge (remote away from box)
# must not run again. Dry-run harness only; labelled in the captures JSON.
def _skip_nudge(self, object, away_from):  # noqa: A002
    return S.SkillResult(True, "nudge", "not_needed",
                         f"rearrange already applied (dry run): box pushed {push*1e3:.0f} mm", {})
S.RealBackend.nudge = _skip_nudge

push = float(sys.argv[1]) if len(sys.argv) > 1 else 0.050
n = int(sys.argv[2]) if len(sys.argv) > 2 else 10
mm = int(round(push * 1e3))
box = json.loads((ROOT/'docs/box_geom_1234.json').read_text())
flaps = [c for c in (box.get('collision_cuboids') or []) if str(c.get('name', '')).startswith('box_flap')]
rec = json.loads((ROOT/'docs/pickplace_captures_1234.json').read_text())
trials = []
for t in rec['trials'][:n]:
    src = ROOT/'outputs'/'grasp_runs'/t['capture']
    out = render(src, box, (0.0, -push), 0.2385, src.parent/f'{src.name}_boxpush{mm}w')
    extra = []
    for i, c in enumerate(flaps):
        c2 = copy.deepcopy(c)
        c2['name'] = f'push_flap_{i}'
        c2['pose'][0] += 0.0; c2['pose'][1] += -push
        extra.append(c2)
    PPT.BOX_EXTRA_CUBOIDS_BY_CAPTURE[out.name] = extra
    trials.append({'capture': out.name, 'from': src.name})
if n >= 10:
    # invalidation proof: a genuinely different scene (11:10: the remote and box moved), same session
    trials.append({'capture': '20261127_111024', 'from': 'moved scene: cache invalidation',
                   'note': 'a different capture, not the pushed scene; must miss the cache'})
j = {'what': f'12:34 scene, box rendered at -y {push*1e3:.0f} mm from its known solids (rearrange simulated, dry run)',
     'rearrange': {'kind': 'box_push', 'push_m': push, 'scene': 'rendered solids + measured flap at the pushed pose',
                   'note': 'rendered geometry, dry run only; not an approved scene'},
     'prompt': rec['prompt'], 'init': rec['init'], 'trials': trials}
p = ROOT/f'docs/pickplace_captures_1234_boxpush{mm}w.json'
p.write_text(json.dumps(j, indent=1))
print(p, flush=True)
PPT.main(['--captures-json', str(p), '--warm', '--dryrun-zone-ext', '--jaw-pitch-thin', '25',
          '--retry-grasp', '--tag', f'boxpush{mm}w'])
