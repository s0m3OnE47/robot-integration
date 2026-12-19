# Recorded-scene diagnostics

These experiments explore two ways to expose a remote control partly blocked by a box. The [trial log](../docs/PICK_PLACE_LOG.md) records the reasoning and the [trial folders](../docs/pick_place_trials/) preserve individual outcomes.

- [Compare dragging the remote with pushing the box](probe_rearrange.py)
- [Check the box push geometry](check_boxpush_pose.py)
- [Plan a push against a recorded scene](plan_boxpush.py)

These scripts use session-specific captures and local planner dependencies. Some write derived files under the project directory. Review the paths before running them. The [offline examples](../README.md#run-a-small-test-offline) are the simplest way to explore a fresh checkout.
