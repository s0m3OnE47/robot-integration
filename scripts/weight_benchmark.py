"""Reproducible blinded calibration/test split, including all refusals in the denominator."""
from pathlib import Path
import sys
import json

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from pipeline.held_weight import held_weight
from pipeline.weight_calibration import fits
from pipeline.weight_sim import Arm

TEST = (0, 100, 250, 500, 1000, 2000)
TRAIN = {"level": (70, 150, 200, 300, 350, 400, 450, 550, 600, 650, 700, 750),
         "down": (230, 370, 520, 630, 740, 860, 950, 1100, 1300, 1450, 1550, 1700, 1800, 1900)}


def benchmark(systems=6, repeats=10):
    rows = []
    for i in range(2*systems):
        arm = ("left", "right")[i % 2]
        sim = Arm(arm, seed=1234+i)
        train = []
        for pose, weights in TRAIN.items():
            for g in weights:
                t = sim.weigh(pose, g)
                if t["state"] in ("ok", "too light to weigh", "heavy"):
                    train.append(dict(id=str(g), name=str(g), pose=pose, scale_g=g, raw_g=t["raw_g"]))
        fit = fits(train)
        for g in TEST:
            pose = "level" if g <= 500 else "down"
            for _ in range(repeats):
                pair = sim.pair(pose, g)
                r = held_weight(sim.model, pair, sim.empty[pose], pose=pose, holding=g>0,
                                fit=fit.get(pose, fit.get("all")))
                good = r["grams"] is not None
                rows.append(dict(arm=arm, g=g, raw=abs(max(0, round(r["raw_g"]))-g) if good else None,
                                 error=abs(r["grams"]-g) if good else None,
                                 half=r["plus_minus_g"], covered=bool(good and abs(r["grams"]-g) <= r["plus_minus_g"]),
                                 state=r["state"]))
    def stats(sub):
        ok = [r for r in sub if r["error"] is not None]
        avg = lambda k: round(float(np.mean([r[k] for r in ok])), 1)
        return dict(n=len(sub), missing=len(sub)-len(ok), raw_mae=avg("raw"), mae=avg("error"),
                    half=avg("half"), covered=sum(r["covered"] for r in sub),
                    coverage_pct=round(100*sum(r["covered"] for r in sub)/len(sub), 1),
                    too_heavy=sum(r["state"] == "too heavy" for r in sub))
    return {str(g):stats([r for r in rows if r["g"]==g]) for g in TEST} | {
        a:stats([r for r in rows if a=="all" or r["arm"]==a]) for a in ("left", "right", "all")}


if __name__ == "__main__":
    print(json.dumps(benchmark(), indent=2))
