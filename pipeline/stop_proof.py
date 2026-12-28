"""Proof that both arms have stopped, for the Studio's Stop helper and ``scripts/estop.py``.

A reply, a number of cancelled moves or a finished move is never enough: the controller marks a move as cancelled
before the arm stands still, it answers just the same when it has not seen the move yet, and it can still accept that
move later. Stopped means all of this at once:

1. asked after the stop, both arm controllers answered a cancel-all with "no error" and an empty list, so neither has
   a move left;
2. every move registered here has ended. One that was sent and never seen stays open, however long ago that was;
3. no known action server reports an active move;
4. for ``QUIET_S`` both arms sent fresh feedback in which neither the command nor the joints moved.

Without the CAN bus the controller repeats the last joint angles, which looks like an arm at rest. Whoever asks must
also check that the motors answer. The fingers are not measured: for the grippers only rule 3 counts.
"""
from __future__ import annotations

import math
import time
from functools import partial
from typing import Any, Callable, Dict, List, Sequence, Tuple

ARMS = ("left", "right")
ARM_ACTIONS = {a: f"/{a}_joint_trajectory_controller/follow_joint_trajectory" for a in ARMS}
OTHERS = (*(f"/{a}_gripper_controller/gripper_cmd" for a in ARMS), "/execute_trajectory", "/move_action",
          *(f"/{a}_arm_controller/follow_joint_trajectory" for a in ARMS))       # the last two: an older setup
ACTIONS = (*ARM_ACTIONS.values(), *OTHERS)

QUIET_S = .5                        # both arms unchanged for this long
FRESH_S = .25                       # feedback comes 50 times a second; after a longer gap the half second starts again
SAME_COMMAND, SAME_JOINTS = 1e-6, .005                  # rad, against the start of the half second
TRY_S = 4.                          # one try to prove it; the end of a try proves nothing
ASK_S, ASK_ONE_S, LOST_S = .25, .5, 2.                  # between two questions; an answer after LOST_S does not count

ACTIVE = (1, 2, 3)                        # action_msgs/GoalStatus
ENDED = {4: "reached its end", 5: "was cancelled", 6: "was given up by the controller"}



def alike(a: Sequence[float], b: Sequence[float], tolerance: float) -> bool:
    """False for a joint without a number too."""
    return len(a) == len(b) and all(abs(x - y) <= tolerance for x, y in zip(a, b))


class Rest:
    """Since when one arm has reported the same command and the same joints, without a gap."""

    def __init__(self) -> None:
        self.first: Any = None                          # stamp, arrival, command, joints
        self.last = (float("-inf"), float("-inf"))      # stamp, arrival

    def add(self, stamp: float, command: Sequence[float], joints: Sequence[float], now: float) -> None:
        if (not math.isfinite(stamp) or len(command) != 7 or len(joints) != 7 or
                not all(math.isfinite(v) for v in (*command, *joints))):
            self.first = None
            return
        if stamp == self.last[0]:                       # the same message again says nothing new
            return
        goes_on = (self.first is not None and 0 < stamp - self.last[0] <= FRESH_S and now - self.last[1] <= FRESH_S
                   and alike(command, self.first[2], SAME_COMMAND) and alike(joints, self.first[3], SAME_JOINTS))
        self.last = (stamp, now)
        if not goes_on:
            self.first = (stamp, now, list(command), list(joints))

    def fresh(self, now: float, limit: float = FRESH_S) -> bool:
        return self.first is not None and 0 <= now - self.last[1] <= limit

    def long(self, since: float) -> float:
        """Seconds of rest after ``since``, by the controller's clock and by ours."""
        if self.first is None:
            return 0.
        return min(self.last[0] - self.first[0], self.last[1] - max(self.first[1], since))


class Evidence:
    """What the controllers said, without ROS. Every time is an argument, so it can be tested with made-up ones."""

    def __init__(self) -> None:
        self.rest = {a: Rest() for a in ARMS}
        self.registered: List[str] = []                 # moves this run was allowed to send
        self.ended: Dict[str, str] = {}                 # move: how it ended
        self.running: Dict[str, Dict[str, Tuple[int, float]]] = {}      # action: move: state, when it was reported
        self.empty: Dict[str, float] = {}               # action: when the question was asked that found no move
        self.refused: Dict[str, int] = {}               # action: the error code of the last answer
        self.active_at = float("-inf")                  # when a move was last known to be active

    def open(self) -> List[str]:
        return [g for g in self.registered if g not in self.ended]

    def status(self, action: str, states: Dict[str, int], now: float) -> None:
        """The complete list of one action server, as it publishes it on every change."""
        active = {g: (s, now) for g, s in states.items() if s not in ENDED}
        if active or self.running.get(action) or set(self.open()).intersection(states):
            self.active_at = now
        self.running[action] = active
        if action == ARM_ACTIONS["left"]:              # only the supervised left arm may register moves
            self.ended.update({g: ENDED[s] for g, s in states.items() if s in ENDED})

    def answer(self, action: str, asked: float, code: int, moves: Sequence[str], now: float) -> None:
        """The answer to a cancel-all that was sent at ``asked``."""
        if code == 0 and not moves:
            self.empty[action] = max(asked, self.empty.get(action, float("-inf")))
            self.refused.pop(action, None)
        else:
            self.empty.pop(action, None)
            self.active_at = now
            if code:
                self.refused[action] = code

    def answer_one(self, move: str, code: int, moves: Sequence[str], now: float) -> None:
        # Even ERROR_GOAL_TERMINATED is not a terminal *status*. A canceling
        # goal can already be non-cancelable. Wait for the actual result.
        if move in moves:
            self.active_at = now

    def missing(self, since: float, now: float, *, cancel: bool = True) -> str:
        """A passive check never sends a cancel and cannot certify a Stop."""
        for arm, rest in self.rest.items():
            if not rest.fresh(now):
                return f"no fresh feedback from the {arm} arm"
        for arm, rest in self.rest.items():
            if rest.long(float("-inf")) < QUIET_S:
                return f"the {arm} arm did not stand still for half a second"
        for action, moves in self.running.items():
            if moves:
                return f"{action.split('/')[1].replace('_', ' ')} still reports a running move"
        if self.open():
            return "a move was sent and its end was never seen, so it could still start"
        for arm, rest in self.rest.items():
            action = ARM_ACTIONS[arm]
            if cancel and self.empty.get(action, float("-inf")) < max(since, self.active_at, rest.first[1], now - .75):
                return (f"the {arm} arm controller refused to cancel" if action in self.refused else
                        f"the {arm} arm controller did not confirm that no move is left")
            if rest.long(max(since, self.active_at)) < QUIET_S:
                return f"the {arm} arm has not stood still long enough after its last move"
        return ""


class Stopper:
    """The ROS side of it, on a node that someone else spins. It never waits and never sends a move."""

    def __init__(self, node: Any, clock: Callable[[], float] = time.monotonic) -> None:
        from action_msgs.msg import GoalStatusArray
        from action_msgs.srv import CancelGoal
        from control_msgs.msg import JointTrajectoryControllerState
        from rclpy.qos import qos_profile_action_status_default

        self.clock, self.Request, self.evidence = clock, CancelGoal.Request, Evidence()
        self.wall = time.time
        self.servers = {a: node.create_client(CancelGoal, f"{a}/_action/cancel_goal") for a in ACTIONS}
        for a in ACTIONS:
            node.create_subscription(GoalStatusArray, f"{a}/_action/status", partial(self._status, a),
                                     qos_profile_action_status_default)
        for arm in ARMS:
            node.create_subscription(JointTrajectoryControllerState, f"/{arm}_joint_trajectory_controller/controller_state",
                                     partial(self._feedback, arm), 1)
        self.hunt = False                               # after a stop, a registered move is cancelled when it turns up
        self.asks: List[Tuple[Any, bool, float]] = []   # name, cancel, since when
        self.sent: List[Tuple[Any, Any, str, str, float]] = []          # server, reply, action, move or "", when
        self.cancelled: Dict[str, float] = {}           # move: when its cancel was answered
        self.next_all = self.next_one = float("-inf")

    def _feedback(self, arm: str, msg: Any) -> None:
        names = [f"openarm_{arm}_joint{i}" for i in range(1, 8)]
        rest = self.evidence.rest[arm]
        try:
            stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            idx = [list(msg.joint_names).index(n) for n in names]
            command, output, joints = ([field.positions[i] for i in idx]
                                       for field in (msg.reference, msg.output, msg.feedback))
            if (not 0 <= self.wall() - stamp <= FRESH_S or len(set(msg.joint_names)) != len(msg.joint_names)
                    or not all(math.isfinite(v) for v in (*output,))):
                raise ValueError("stale or inconsistent controller state")
            rest.add(stamp, command, joints, self.clock())
        except (IndexError, ValueError, TypeError, AttributeError):
            rest.first = None

    def _status(self, action: str, msg: Any) -> None:
        states = {bytes(s.goal_info.goal_id.uuid).hex(): int(s.status) for s in msg.status_list}
        self.evidence.status(action, states, self.clock())
        if self.hunt and any(g in states and states[g] not in ENDED for g in self.evidence.open()):
            self.next_one = float("-inf")               # it was accepted late: cancel it now

    def watch(self, move: str) -> None:
        """Register a move before it is sent. From then on nothing is proven until its end was seen."""
        if len(move) != 32 or len(bytes.fromhex(move)) != 16 or not int(move, 16):
            raise ValueError("not a move id")
        if move not in self.evidence.registered:
            self.evidence.registered.append(move)

    def stop(self, name: Any) -> None:
        """Cancel everything now, and every registered move that turns up later. ``poll`` returns the answer."""
        self.hunt, self.next_all, self.next_one = True, float("-inf"), float("-inf")
        self.asks.append((name, True, self.clock()))

    def look(self, name: Any) -> None:
        """Check rest before an ordinary move without disturbing any other action."""
        self.asks.append((name, False, self.clock()))

    def healthy(self) -> str:
        """Why a stop could not be sent or proven right now. Empty: it can."""
        for arm in ARMS:
            if not self.servers[ARM_ACTIONS[arm]].service_is_ready():
                return f"the {arm} arm controller cannot be reached"
            if not self.evidence.rest[arm].fresh(self.clock()):
                return f"no fresh feedback from the {arm} arm"
        return ""

    def _ask(self, action: str, move: str, now: float) -> None:
        server, request = self.servers[action], self.Request()          # as it is: every move, whenever accepted
        if move:
            request.goal_info.goal_id.uuid = list(bytes.fromhex(move))
        if server.service_is_ready():
            self.sent.append((server, server.call_async(request), action, move, now))

    def _read(self, now: float) -> None:
        for item in list(self.sent):
            server, reply, action, move, asked = item
            if reply.done() and now - asked <= LOST_S:
                self.sent.remove(item)
                try:
                    code = int(reply.result().return_code)
                    moves = [bytes(g.goal_id.uuid).hex() for g in reply.result().goals_canceling]
                except Exception:  # noqa: BLE001 - an answer that cannot be read is no answer
                    continue
                self.cancelled.update({g: now for g in moves})
                if move:
                    self.evidence.answer_one(move, code, moves, now)
                else:
                    self.evidence.answer(action, asked, code, moves, now)
            elif now - asked > LOST_S:
                self.sent.remove(item)
                server.remove_pending_request(reply)

    def poll(self) -> List[Dict[str, Any]]:
        """Read the answers, ask what is due, return each finished try. Call it in the spin loop."""
        now = self.clock()
        self._read(now)
        if any(x[1] for x in self.asks) and now >= self.next_all:
            self.next_all = now + ASK_S
            for action in ACTIONS:
                self._ask(action, "", now)
        if self.hunt and now >= self.next_one:
            self.next_one = now + ASK_ONE_S
            for move in self.evidence.open():
                self._ask(ARM_ACTIONS["left"], move, now)
        out = []
        for ask in list(self.asks):
            name, cancel, since = ask
            why = self.evidence.missing(since, now, cancel=cancel) or self.healthy()
            if not why or now - since > TRY_S:
                self.asks.remove(ask)
                out.append({"answer": name, "confirmed": not why, "why": why, "at": now,
                            "kind": "stop" if cancel else "rest", "ms": round((now - since) * 1e3),
                            "quiet": {a: r.long(max(since, self.evidence.active_at))
                                      for a, r in self.evidence.rest.items()},
                            "cancelled": sum(t >= since for t in self.cancelled.values()),
                            "ended": {g: self.evidence.ended[g] for g in self.evidence.registered
                                      if g in self.evidence.ended}})
        return out
