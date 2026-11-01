# cuRobo spike — collision-aware IK/planning for the OpenArm v1 left arm

Offline evaluation of [cuRobo](https://github.com/NVlabs/curobo) (cuRoboV2, a.k.a.
`nvidia-curobo`) as a replacement for the MoveIt/OMPL + KDL stack in
`pipeline/moveit_client.py`. **No ROS node, no controller, no trajectory, no
hardware.** The arm did not move during this spike.

Answers the three questions that decided the last two failures:

1. Can it solve the poses KDL cannot?
2. Does a target inside an obstacle come back **infeasible** instead of "solved"?
3. What does it cost, and does a plan actually route around the box?

---

## TL;DR

| Question | Result |
|---|---|
| Installs on this machine? | **Yes.** Isolated uv env, python 3.10, `nvidia-curobo[cu12]` from the NVlabs repo. 7.5 GB env, ~40 s install, 63 s to build the robot model. |
| KDL-failing poses | 1 of 3 now solves; the other 2 are **genuinely unreachable**, not IK failures (straight-down poses in this workspace are mostly out of reach). |
| Target inside the cardboard box | free IK solves it; **collision-aware IK returns infeasible**. |
| Straight-down grasp poses | 8/100 reachable without the box, **4/100** with it. The dominant problem is kinematics, not the solver. |
| Plan through the box | Without the box the TCP path goes **through** it (0.0 mm clearance). With the box: **20.4 mm** clearance, planned in 95 ms. |
| Verdict | **Usable as an offline IK/planning oracle now; not a drop-in MotionPlanRequest planner.** See "Verdict". |

---

## What was installed (and what was not)

`pip install curobo` is **not** NVIDIA's package. PyPI `curobo` only has 0.1/0.2,
which are empty placeholders (metadata summary: "A simple python package", no
module contents), and `pypi.nvidia.com` has no `curobo` at all. The real package
is `nvidia-curobo`, from GitHub — the repo is `NVlabs/curobo`, **not**
`NVIDIA-Omniverse/cuRobo` (404).

```bash
cd tools/curobo_spike
uv venv --python 3.10 .venv
uv pip install --python .venv/bin/python "torch==2.11.0" \
    --index-url https://download.pytorch.org/whl/cu128
git clone --depth 1 https://github.com/NVlabs/curobo.git vendor/curobo
uv pip install --python .venv/bin/python "./vendor/curobo[cu12]"
```

Notes from doing it:

* `uv pip install -e .` needs git tags for `setuptools_scm`; a `--depth 1`
  clone has none, so fetch them (`git fetch --tags --depth 1`) or the version
  comes out as `0.0.post1.dev1`.
* Every command must clear the ROS environment, which otherwise injects
  python3.14 site-packages into a 3.10 interpreter:
  `env -u PYTHONPATH -u PYTHONHOME -u LD_LIBRARY_PATH .venv/bin/python …`
* Size: **7.5 GB** (`.venv`) + 365 MB (vendor clone). Both gitignored.
* Driver 595.99.02 / CUDA 13.2 with torch cu128 works; cuRobo JIT-compiles its
  kernels through `cuda.core`/Warp on first use (the LM IK kernel took 35 s to
  compile once, then it is cached in `~/.cache/warp`).
* VRAM: it runs in ~7.2 GB of the 10 GB card with `max_batch_size` sized for a
  100-pose batch. Sizing the batch too large (or the interpolation buffer to
  4000) **OOMs**. Keep batches ≤ 100 or use `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.

## Robot model

`render_urdf.py` renders `openarm_v10.urdf.xacro` with `bimanual:=true` and
prunes it to the left chain: base `openarm_body_link0`, tip
`openarm_left_hand_tcp`, 7 revolute joints.

The gripper fingers are **not** ancestors of the TCP, so a pure chain walk drops
them — and then cuRobo models a gripper with no fingers, which happily puts its
TCP inside a 46 mm-thick box because nothing is there to collide. They are kept
as fixed joints at a 20 mm opening (`finger_open_m`). This changes the colli‑
sion answer and is not optional.

```bash
python3 tools/curobo_spike/render_urdf.py        # needs ROS sourced, xacro only
env -u PYTHONPATH .venv/bin/python -m curobo.examples.getting_started.build_robot_model \
    --urdf robot/openarm_left_arm.urdf \
    --asset-path ~/Projects/Work/openarm_ros2/install/openarm_description/share \
    --output robot/openarm_left_arm.yml --tool-frames openarm_left_hand_tcp
```

The sphere fit and self-collision matrix are computed in ~63 s on the 3080.

## Results

### 1. IK on the poses that matter

Straight-down tool pose (180° about X, same convention as `camera_mount.yaml`
`place.rpy`). "boxed" = the obstacle from the crash is in the world.

| target (body frame) | no obstacle | with box |
|---|---|---|
| (0.30, 0.20, 0.20) — solves today | **solved** | **solved** |
| (0.30, 0.20, 0.03) — KDL NO_IK | infeasible | infeasible |
| (0.33, 0.00, 0.20) — KDL NO_IK | infeasible | infeasible |
| (0.30, 0.14, 0.20) — **inside the box** | **solved** | **infeasible** ✅ |
| (0.3065, 0.139, 0.15) — inside the box, low | infeasible | infeasible |

The last two rows are the point: with the collision world the same pose flips
from solvable to infeasible, which is exactly what the MoveIt run could not say.
The two KDL failures are **not** solver failures — the arm cannot reach them in
that orientation. That is a finding about the *task poses*, not about cuRobo.

### 2. Benchmark (100 poses, 32 seeds)

| set | success | batch | per pose | single pose (median) |
|---|---|---|---|---|
| A: FK-generated (reachable by construction), no obstacle | 68/100 | 735 ms | 7.4 ms | 18 ms |
| A: same, with box | 68/100 | 766 ms | 7.7 ms | 18 ms |
| A: same, self-collision off | 63/100 | 685 ms | 6.9 ms | 17 ms |
| A: same, **128 seeds** | 69/100 | 1600 ms | 16 ms | 16 ms |
| B: straight-down over the table, no obstacle | 8/100 | 170 ms | 1.7 ms | 28 ms |
| B: same, with box | 4/100 | 188 ms | 1.9 ms | 27 ms |

Reading these honestly:

* **68 %, not 100 %, on reachable poses.** Disabling self-collision does not
  improve it (63 %), and 4x the seeds does not either (69 %). So the misses are
  not self-collision and not seed budget — the pose targets come from random
  joint samples, and the IK's optimizer with `position_tolerance 5 mm` /
  `orientation_tolerance 0.05 rad` does not always converge on them. Treat 68 %
  as the *upper bound of what this solver gives you per call*; the batch version
  costs almost nothing extra, so the practical move is to ask for many
  candidates at once rather than to trust a single call.
* **The batch is the product.** 1.7–7.7 ms per pose amortised is 10–100x cheaper
  than a KDL call, which is what makes "solve 100 grasp candidates, keep the
  reachable ones" viable inside a pick loop.
* **Straight-down grasping is mostly unreachable (8 %).** With the box in the
  world it halves again. This is the honest headline: the next bottleneck after
  collision-awareness is *pose feasibility*, and cuRobo has just measured it for
  you.

### 3. Planning across the box

Two poses the arm can reach at table height (z = 0.17 m, below the box top at
0.208 m), on either side of it: start (0.25, 0.05, 0.17), goal (0.25, 0.25, 0.17).

| world | plan | time | TCP min distance to box |
|---|---|---|---|
| no obstacle | OK | 1.35 s | **0.0 mm** (the path goes through it) |
| with the box | OK | **0.10 s** | **20.4 mm** |

The first row is the MoveIt failure reproduced offline, with a solver that has
the box available and was not given it. The second row is the fix.

Caveat worth knowing before trusting 20 mm: the IK/trajopt metrics config
(`metrics_base.yml`) uses `activation_distance: 0.0`, i.e. **only real
penetration is penalised**. Set it to 0.02–0.03 m if you want a true clearance
margin rather than "just barely not touching".

## Verdict

**Install and run: yes.** It is a working, fast, collision-aware IK and planner
on this 3080, and it answers the question MoveIt could not ("this pose is
infeasible because the box is there").

**Drop-in replacement for `/move_action`: no, not yet.** Three gaps:

1. It plans in *joint space with its own trajectory representation*, not
   `moveit_msgs/MotionPlanRequest`. Fitting it means owning the conversion both
   ways and giving up MoveIt's planning-scene, controller-manager and RViz tooling.
2. 68 % single-call success on reachable poses means it has to be used as a
   *batched candidate filter*, not as a single-call oracle.
3. Nothing here is validated against the real arm. The model is a pruned URDF
   with a fixed gripper opening and sphere approximations; the map from its
   joints to the hardware's is the same unverified chain as today.

## Best fallback if this is not adopted

**Keep MoveIt as the executor and fix the two things that actually caused the
two failures**, because cuRobo would not have fixed them either:

1. **The planning scene was empty.** Publish the depth-derived collision objects
   (already in progress) into the MoveIt planning scene. The crash was not a
   planner-quality problem; it was a missing-world problem. cuRobo with no world
   does the same thing (row 1 of the planning table).
2. **The 65 mm gravity droop is not a planning problem at all.** No planner,
   GPU or CPU, positions an arm better than its controller does. Fix the
   feedforward/gains before blaming IK; a 54 mm x-miss is a control error of the
   same size as the grasp tolerance.

If a GPU planner is still wanted after that, cuRobo belongs **beside** MoveIt,
as the thing that scores 100 grasp candidates for reachability and clearance
before MoveIt plans the one that survives — which is exactly the shape
`pipeline/autonomy.py` already has (`rank_candidates` → plan → verify).

## Integration sketch (not implemented)

Keep `MoveItPickClient`'s public surface; swap the internals:

```python
# pipeline/moveit_client.py (proposed)
class MoveItPickClient(Node):
    def __init__(..., planner: str = "moveit"):   # "moveit" | "curobo"
        self.ik_oracle = CuroboIK(robot="tools/curobo_spike/robot/openarm_left_arm.yml")

    def plan_pose(self, arm, pose, *, plan_only=True, pos_tol=0.01, ori_tol=0.1):
        if self.planner != "curobo":
            ...existing MoveGroup path...
        # 1. refresh the world from the collision-object topic (same source the
        #    MoveIt scene uses, so the two cannot disagree)
        self.ik_oracle.update_world(boxes_from_latest_collision_objects())
        # 2. ask for a collision-free IK; report infeasible instead of raising
        res = self.ik_oracle.solve(pose, seeds=32)
        if not res.success:
            return False, None, f"curobo: infeasible ({res.reason})"
        # 3. hand the joint-space path to the existing JTC as a
        #    FollowJointTrajectory, i.e. keep MoveIt out of execution entirely
        return True, res.to_joint_trajectory(arm), "ok"
```

Notable design choices for whoever picks this up:

* **Publish the same world to both.** If cuRobo and the MoveIt scene are fed
  from different places, they will disagree, and the disagreement will show up
  as a "planned path" that the other side considers a collision.
* **Fail closed.** `plan_pose` should return `False` with a reason for
  infeasible, never a plan with a hidden collision cost — that is what today's
  `error_code == 1` check already does, and it should stay that way.
* **Batch at the autonomy layer.** `autonomy.rank_candidates()` already ranks
  candidates; running `solve_batch()` over the top N and dropping the infeasible
  ones replaces the current "plan one, retry on failure" loop with "plan the
  best feasible one".
* Keep the URDF and the collision-sphere yml in version control next to the
  pipeline, and rebuild them when the description changes — the spheres are a
  build artefact of the URDF, not a constant.

## Files

| file | what |
|---|---|
| `render_urdf.py` | renders + prunes the URDF (run with ROS sourced; xacro only) |
| `spike.py` | the whole experiment: IK cases, benchmark, planning; writes `results/spike.json` |
| `robot/` | generated URDF + cuRobo yml (gitignored) |
| `results/spike.json` | machine-readable output of the last run |
| `vendor/`, `.venv/` | clone and env (gitignored) |

Reproduce:

```bash
cd tools/curobo_spike
# once
uv venv --python 3.10 .venv && uv pip install --python .venv/bin/python "torch==2.11.0" \
    --index-url https://download.pytorch.org/whl/cu128
git clone --depth 1 https://github.com/NVlabs/curobo.git vendor/curobo
git -C vendor/curobo fetch --tags --depth 1
uv pip install --python .venv/bin/python "./vendor/curobo[cu12]"
# every time
env -u PYTHONPATH -u PYTHONHOME -u LD_LIBRARY_PATH .venv/bin/python spike.py
```
