"""Offline left finger mesh study. Reads files only. No motion or release decision."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pipeline.droop import ChainModel, GravityModel, is_normal_branch
from pipeline.hand_correction import NOMINAL_URDF
from pipeline.table_guard import StaticScene

STUDY = Path.home() / "OpenBot/Shared/table-clearance-analysis/candidate.json"
MESH = ROOT.parent / "openarm_ros2/openarm_description/assets/end_effector/parallel_link/meshes/collision/finger.stl"


def vector(value, size):
    a = np.asarray(value)
    if a.shape != (size,) or a.dtype.kind not in 'iuf' or not np.isfinite(a).all():
        raise ValueError(f"expected {size} finite numbers")
    return a.astype(float)


class Study:
    def __init__(self, data):
        if data["arm"] != "left" or data["activation_allowed"] is not False:
            raise ValueError("expected offline left study")
        self.seed = vector(data["q_rad"], 7)
        self.table = float(data["tape_table_mm"])
        self.chain = ChainModel(NOMINAL_URDF, arm="left")   # gaps() adds the fits itself
        self.gravity = GravityModel(model=self.chain)
        self.low, self.high = self.chain.joint_limits()
        scene = StaticScene.load()
        for i in range(7):
            lo, hi = scene.joint_limits.get(f"openarm_left_joint{i+1}", (None, None))
            if lo is not None:
                self.low[i] = max(self.low[i], lo)
            if hi is not None:
                self.high[i] = min(self.high[i], hi)
        # Same collision origins and mirrored prismatic axes as replay.py, in mm.
        triangles = np.fromfile(MESH, dtype="3<f4,(3,3)<f4,<u2", offset=84)
        self.vertices = np.unique(triangles["f1"].reshape(-1, 3).astype(float), axis=0) - [0, 45, 658.001]
        if abs(self.vertices[:, 2].max() - 95.501) > .01:
            raise ValueError("unexpected finger geometry")
        self.fits = {"nominal": (np.zeros(7), np.zeros(7))}
        for key in ("B", "AB_exploratory"):
            fit = data["models"][key]
            self.fits[key] = vector(fit["delta_rad"], 7), vector(fit["bend_rad_Nm"], 7)

    def gaps(self, q, width, table, key):
        delta, bend = self.fits[key]
        hand = self.chain.fk(q - delta - bend*self.chain.gravity_torques(q))["openarm_left_hand"]
        v = self.vertices + [0, width/2, 0]
        return 1000*hand[2, 3] - table + np.min(v @ (hand[2, :3]*[[1, 1, 1], [-1, -1, 1]]).T, axis=0)

    def limits(self, q, u):
        issues = [f"J{i+1}" for i in np.flatnonzero((q-u < self.low) | (q+u > self.high))]
        if not all(is_normal_branch(x) for x in (q-u, q+u)):
            issues.append("branch")
        return issues

    def compare(self, row):
        q = vector(row["encoder_rad"], 7)
        table = vector(row["local_table_mm"], 2)
        observed = vector(row["gap_mm"], 2) if "gap_mm" in row else None
        w, uw, uq, ut, ug = vector([row[k] for k in
            ("width_mm", "width_error_mm", "joint_error_rad", "table_error_mm", "gap_error_mm")], 5)
        if min(uw, uq, ut, ug) < 0 or not 0 <= w <= 88:
            raise ValueError("invalid uncertainty or jaw width")
        flags = self.limits(q, uq)
        if observed is not None and min(observed) <= ug:
            flags.append("measured gap unresolved or contact")
        models = {}
        for key in self.fits:
            gap = self.gaps(q, w, table, key)
            # Sum independent axis sensitivities, not a certified nonlinear bound.
            err = np.full(2, ut + ug)
            for dq in np.eye(7)*uq:
                err += np.maximum.reduce([abs(self.gaps(q+s*dq, w, table, key)-gap) for s in (-1, 1)])
            err += np.maximum.reduce([abs(self.gaps(q, np.clip(w+s*uw, 0, 88), table, key)-gap)
                                      for s in (-1, 1)])
            result = dict(predicted_mm=gap.tolist(), sensitivity_mm=err.tolist())
            if min(gap-err) <= 0:
                flags.append(key + " possible contact")
            if observed is not None:
                result["measured_minus_predicted_mm"] = (observed-gap).tolist()
                if np.any(abs(observed-gap) > err):
                    flags.append(key + " discrepancy exceeds stated inputs")
            models[key] = result
        return dict(models=models, issues=flags)

    def simulate(self):
        rows = []
        for label, shoulder, wrist in [("central", 0, 0), ("inboard", .14, -.10), ("outboard", -.14, .10)]:
            for target in (100, 75, 50):
                for width in (0, 40, 88):
                    q = self.seed.copy()
                    q[[1, 5]] += [shoulder, wrist]
                    def error(x):
                        return min(self.gaps(x, width, self.table, "B")) - target
                    for _ in range(10):
                        e = error(q)
                        if abs(e) < .05:
                            break
                        slope = (error(q + np.eye(7)[0]*.001)-e)*1000
                        if abs(slope) < 1:
                            break
                        q[0] -= np.clip(e/slope, -.1, .1)
                    r = self.compare(dict(encoder_rad=q, width_mm=width, local_table_mm=[self.table]*2,
                                          width_error_mm=1, joint_error_rad=.002, table_error_mm=1, gap_error_mm=1))
                    cmd = q.copy()
                    for _ in range(6):
                        cmd = q + self.gravity.predict(cmd).dq
                    settled = cmd - self.gravity.predict(cmd).dq
                    r["issues"] += ["command " + j for j in self.limits(cmd, .002)]
                    r["issues"] += ["settled " + j for j in self.limits(settled, .002)]
                    if abs(error(settled)) > .1 or max(abs(settled-q)) > .0001:
                        r["issues"].append("target unresolved")
                    r.update(pose=label, target_mm=target, width_mm=width,
                             nominal_tcp_xy_mm=(1000*self.chain.tcp_pose(q)[:2, 3]).tolist())
                    rows.append(r)
        return rows


def changes(a, b):
    """Compare independent observations only, accounting for both readings' tolerances."""
    changed = []
    for name, field, uncertainty in [("arm", "encoder_rad", "joint_error_rad"),
                                     ("jaw", "width_mm", "width_error_mm"),
                                     ("desk relative to base", "local_table_mm", "table_error_mm")]:
        if np.any(abs(np.asarray(b[field])-np.asarray(a[field])) > a[uncertainty]+b[uncertainty]):
            changed.append(name)
    # Height above the base cancels an independent change of local tabletop height.
    def height(row):
        return np.asarray(row["gap_mm"]) + row["local_table_mm"]
    return dict(changed_above_resolution=changed, finger_height_change_mm=(height(b)-height(a)).tolist())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--candidate", type=Path, default=STUDY)
    p.add_argument("--observations", type=Path)
    args = p.parse_args()
    try:
        data = json.loads(args.candidate.read_text())
        study = Study(data)
        if args.observations:
            records = json.loads(args.observations.read_text())
            if not isinstance(records, list) or not records:
                raise ValueError("expected observations")
            rows = []
            for row in records:
                vector(row["gap_mm"], 2)
                result = dict(inputs=row, **study.compare(row))
                if rows:
                    result["vs_previous"] = changes(rows[-1]["inputs"], row)
                rows.append(result)
        else:
            rows = study.simulate()
        print(json.dumps(dict(scope="offline endpoints only", eligibility=data["eligibility"],
                              fingers=["left", "right"], rows=rows), indent=2, allow_nan=False))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
