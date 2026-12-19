import sys, json
sys.path.insert(0,'.')
from pathlib import Path
import numpy as np
from pipeline.nudge import simulate_pushed_capture
ROOT=Path(__file__).resolve().parents[1]
rec=json.loads((ROOT/'docs/pickplace_captures_1234.json').read_text())
d=float(sys.argv[1]) if len(sys.argv)>1 else 0.055
outs=[]
for t in rec['trials']:
    src=ROOT/'outputs/grasp_runs'/t['capture']
    out=src.parent/f"{src.name}_boxpush{int(round(d*1e3))}"
    if not out.exists():
        simulate_pushed_capture(src, 2, (0.0,-d), 0.2385, out)
    outs.append({'capture':out.name,'from':src.name})
j={'what':f'12:34 scene, box segment moved -y {d*1e3:.0f} mm (simulated wall push, dry run)',
   'prompt':'remote control. box.','init':rec['init'],'trials':outs}
p=ROOT/f'docs/pickplace_captures_1234_boxpush{int(round(d*1e3))}.json'
p.write_text(json.dumps(j,indent=1))
print(p)
