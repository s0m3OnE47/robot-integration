# Left pickup suspended after table contact

In auto session 20261227_212918, the home instruction completed before the approach failed to select a reachable grasp (summary.md, lines 7–14). The operator reported table contact and measured 22 mm where the model expected 54 mm. The log alone cannot identify the contact instant. Commit 51913e7 changed how a trajectory joins the held command. It did not validate the physical fingertip position. Do not apply a constant height correction from one pose.

## Scope

- Studio refuses Approach only and Full pickup before startup or elbow preparation. The worker checks again. Existing processes must load the new code before relying on this protection. Stop and lowering remain available. Marker collection is a separate supervised operation. The supervised height check ("First approach in the air", `docs/AIR_OBSERVATION.md`) is also separate: it records ruler readings and never releases the lock, even when all readings agree.
- The session, instruction runner (including standalone home), live trials, transfer and replay commands, legacy pick and direct approach use pipeline/pickup_guard.py. The combined bring-up launcher refuses all execution requests before driver startup, including explicit right. Planning, simulation and bring-up alone remain separate.
- The software lock covers the repository's pickup paths. It is not a controller interlock. Independent diagnostics, raw motor commands, external clients and previously running code are outside it. Explicit right-only paths outside the combined launcher are not certified by this change. Replay checks every leg's joint names before any send.
- With gravity prediction enabled, TrajectoryGuard checks the dense predicted settled path against configured usable bounds in addition to the command. It interpolates gravity between sampled predictions. A refused measurement or lowering path must be reviewed, never forced. The saved 20261228_022323 approach endpoint passes the commanded J3 check at 1.500 rad but predicts about 1.549 rad against the 1.533 rad cap.

## Conditions for a reviewed release

1. Independently validate the actual table plane and both finger pads across arm configurations, wrist angles, jaw openings and loads. Use held-out observations to bound height error and repeatability. Keep the lock if uncertainty can consume the available clearance.
2. Rebuild affected models and invalidate cached plans. Replay the incident and held-out cases offline, including the held-command join, unfold, home, approach, descent and return. Require positive clearance after uncertainty and tracking allowances throughout, valid joint margins and two-arm collision checks. Reject stale or missing evidence.
3. Only under separate authorization, verify high-clearance poses with independent measurements and supervised stop capability before considering a closer approach. Stop on disagreement. Validate descent separately before a pickup.
4. Require reviewed code and regression evidence to replace the lock. No dry-run count, environment variable, confirmation, placeholder flag or marker fit releases it.
