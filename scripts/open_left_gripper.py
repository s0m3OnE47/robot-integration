#!/usr/bin/env python3
"""Studio worker: open the left jaw for the air check. No standalone GO, no arm trajectory, no right gripper."""
from __future__ import annotations

import os
import sys
import time
import uuid
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline import air_observation as obs
from pipeline.autonomy import FINGER_MAX_M
from pipeline.jaw_open import PERIOD, REACH_M, TOUCH_M, open_jaw
from pipeline.supervised_goal import ACCEPT_S, WorkerLink, cancel_and_wait
from pipeline.table_guard import GuardError
from scripts.observe_in_air import StudioStation, run, supervised

ACTION = "/left_gripper_controller/gripper_cmd"


class JawStation(StudioStation):
    """The station of the air check, plus small steps of the left fingers. Every step looks at everything again."""
    start = link = server = None
    goal = None                                          # the last step: its id, send future, handle and result

    clock = staticmethod(time.monotonic)

    def spin(self):
        self.executor._rclpy.spin_once(self.executor.client, timeout_sec=.02)

    def jaw(self, mm):
        """Studio shows this live reading."""
        print(f"AIR_JAW {mm:.1f}", flush=True)

    def finger(self):
        """The left finger now, m. Fresh, with Studio, camera, both arms and the right jaw as they were at GO."""
        self.link.check()
        if self.stopped():
            raise GuardError("Studio disconnected")
        self.check_scene()
        pos = self.fresh()
        for side, q, held in (("left", self.start.left, self.start.held), ("right", self.start.right, self.start.right_held)):
            self.arm_still(side, pos, q, held)
        if not abs(2000 * pos[self.names["right"]["gripper_joint"]] - self.start.right_jaw_mm) <= 1:
            raise GuardError("Right jaw moved")
        q = float(pos[self.names["left"]["gripper_joint"]])
        if not np.isfinite(q):
            raise GuardError("No left jaw reading")
        return q

    def begin(self, start):
        from action_msgs.srv import CancelGoal
        self.start, self.link = start, WorkerLink()
        if self.link.sock is None:
            raise GuardError("Studio must own the Stop connection")
        node = self.executor.client
        self.server = node.create_client(CancelGoal, ACTION + "/_action/cancel_goal")
        if not self.server.wait_for_service(timeout_sec=1.) or not node._gripper_clients["left"].wait_for_server(timeout_sec=1.):
            raise GuardError("The left gripper controller does not answer. Nothing was sent")

    def step(self, command):
        """One small goal, at most ``REACH_M`` from the live finger. The controller replaces the one before."""
        from control_msgs.action import ParallelGripperCommand
        from sensor_msgs.msg import JointState
        from unique_identifier_msgs.msg import UUID

        q = self.finger()
        if os.environ.get("OPENARM_NO_MOTION") or not (0 <= command <= FINGER_MAX_M and abs(command - q) <= REACH_M + TOUCH_M):
            raise GuardError("Jaw step outside its limits. Nothing was sent")
        goal = ParallelGripperCommand.Goal()
        goal.command = JointState(name=[self.names["left"]["gripper_joint"]], position=[float(command)])
        goal_id = UUID(uuid=list(uuid.uuid4().bytes))
        began = self.clock()
        self.goal = [goal_id, None, None, None]
        self.goal[1] = self.executor.client._gripper_clients["left"].send_goal_async(goal, goal_uuid=goal_id)
        while self.goal[2] is None or self.clock() - began < PERIOD:
            self.spin()
            q = self.finger()
            if self.goal[2] is None and self.goal[1].done():
                self.goal[2] = self.goal[1].result()
                if self.goal[2] is None or not self.goal[2].accepted:
                    raise GuardError("The left gripper controller refused a step")
                self.goal[3] = self.goal[2].get_result_async()
            if self.goal[2] is None and self.clock() - began > ACCEPT_S:
                raise GuardError("The left gripper controller did not answer a step")
        return q

    def end(self):
        """See the last step end, or cancel exactly that one. A cancelled step leaves the fingers where they are."""
        try:
            if self.goal is not None:
                goal_id, sent, handle, result = self.goal
                how = cancel_and_wait(self.executor.client, self.server, goal_id, self.spin, sent, handle, result, self.clock)
                print(f"Last jaw step: {how}", flush=True)
                if "NOT confirmed" in how:
                    raise GuardError(how)
        finally:
            if self.link is not None:
                self.link.close()
            if self.server is not None:
                self.executor.client.destroy_client(self.server)
            self.goal = self.server = None


def main():
    supervised(open_jaw, JawStation)


if __name__ == "__main__":
    run(main)
