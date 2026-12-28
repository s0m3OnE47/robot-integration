"""One arm trajectory. Record its UUID before send and keep watching during acceptance and execution."""
from __future__ import annotations

import os
import select
import socket
import time
import uuid

from pipeline.stop_proof import ARM_ACTIONS, ENDED

FD = "OPENARM_SUPERVISOR_FD"
ACCEPT_S = CANCEL_S = 2.
WATCH_S, REST_S = 2., 6.


class Interrupted(RuntimeError):
    pass


class WorkerLink:
    """The worker's private socket to Studio, separate from operator prompts and logs.

    Studio registers the move UUID with the independent cancel observer before it
    answers ``watch``. EOF or any refusal revokes the permit, even if the worker is
    orphaned or Studio dies.
    """

    def __init__(self):
        self.sock = None
        self.buf = b""
        if FD in os.environ:
            self.sock = socket.socket(fileno=os.dup(int(os.environ[FD])))
            self.sock.setblocking(False)

    def check(self):
        if self.sock is None:
            return
        try:
            data = self.sock.recv(1, socket.MSG_PEEK)
        except BlockingIOError:
            return
        except OSError as exc:
            raise Interrupted(f"Supervisor connection failed: {exc}") from exc
        if not data:
            raise Interrupted("Studio disconnected or revoked permission")
        raise Interrupted("Unexpected message from Studio")

    def ask(self, op, move, monitor=None):
        if self.sock is None:
            return
        self.check()
        if monitor is not None:
            monitor()
        line = f"{op} {move}\n".encode()
        try:
            self.sock.sendall(line)
        except OSError as exc:
            raise Interrupted(f"Supervisor connection failed: {exc}") from exc
        limit = WATCH_S if op == "watch" else REST_S
        end = time.monotonic() + limit
        while b"\n" not in self.buf:
            # Keep the camera and Studio checks alive while waiting for the
            # helper's rest proof, not only until the trajectory result arrives.
            if monitor is not None:
                monitor()
            left = end - time.monotonic()
            if left <= 0:
                raise Interrupted(f"No supervisor answer for {op}")
            ready, _, _ = select.select([self.sock], [], [], min(left, .1))
            if not ready:
                continue
            try:
                chunk = self.sock.recv(256)
            except OSError as exc:
                raise Interrupted(f"Supervisor connection failed: {exc}") from exc
            if not chunk:
                raise Interrupted("Studio disconnected before permission")
            self.buf += chunk
        reply, self.buf = self.buf.split(b"\n", 1)
        if reply != f"OK {move}".encode():
            raise Interrupted(f"Supervisor refused {op}: " + reply.decode(errors="replace")[:120])
        self.check()

    def close(self):
        if self.sock:
            self.sock.close()
            self.sock = None


def cancel_and_wait(node, server, goal_id, spin, sent, handle, result, clock):
    """Keep targeting exactly this goal, even when the send response is missing.

    A reply lists goals *entering* canceling. Only a terminal action result can
    tell the worker how it ended. Neither establishes physical standstill.
    """
    from action_msgs.srv import CancelGoal

    until, again = clock() + CANCEL_S, float("-inf")
    last = "no cancellation response"
    while clock() < until:
        if handle is None and sent is not None and sent.done():
            try:
                handle = sent.result()
                if handle is not None and not handle.accepted:
                    return "controller rejected the goal"
            except Exception:
                sent = None
        if result is None and handle is not None:
            try:
                result = handle.get_result_async()
            except Exception:
                pass
        if result is not None and result.done():
            try:
                status = result.result().status
                if status in ENDED:
                    return "goal " + ENDED[status]
            except Exception:
                pass
        if clock() >= again:
            again = clock() + .2
            try:
                req = CancelGoal.Request()
                req.goal_info.goal_id = goal_id
                reply = server.call_async(req)
                spin()
                if reply.done():
                    response = reply.result()
                    last = f"cancel code {response.return_code}, no terminal result"
                else:
                    last = "cancel sent, no terminal result"
            except Exception:
                last = "cancel service unavailable"
                if handle is not None:
                    try:
                        handle.cancel_goal_async()
                    except Exception:
                        pass
        spin()
    return "goal cancellation NOT confirmed: " + last


def run_goal(node, action, arm, goal, timeout_s, spin, monitor, *, clock=time.monotonic):
    from action_msgs.srv import CancelGoal
    from unique_identifier_msgs.msg import UUID

    link = WorkerLink()
    move = uuid.uuid4()
    goal_id = UUID(uuid=list(move.bytes))
    sent = handle = result = server = None
    try:
        # Prepare a cancel path that doesn't depend on receiving the acceptance.
        server = node.create_client(CancelGoal, ARM_ACTIONS[arm] + "/_action/cancel_goal")
        if not server.wait_for_service(timeout_sec=1.):
            raise Interrupted("No cancellation service, nothing sent")
        if link.sock and arm != "left":
            raise Interrupted("Studio permits left arm trajectories only")
        monitor()
        link.ask("watch", move.hex, monitor)
        monitor()
        link.check()
        start = clock()
        try:
            sent = action.send_goal_async(goal, goal_uuid=goal_id)
            while True:
                link.check()
                monitor()
                now = clock()
                if handle is None:
                    if now - start >= ACCEPT_S:
                        raise Interrupted("acceptance timed out")
                    if sent.done():
                        handle = sent.result()
                        if handle is None:
                            raise Interrupted("acceptance missing")
                        if not handle.accepted:
                            raise Interrupted("trajectory rejected")
                        result = handle.get_result_async()
                if now - start >= timeout_s:
                    raise Interrupted("trajectory timed out")
                if result is not None and result.done():
                    answer = result.result()
                    if answer.status not in ENDED:
                        raise Interrupted("unknown trajectory result")
                    break
                spin()
        except (Exception, KeyboardInterrupt) as exc:
            try:
                outcome = cancel_and_wait(node, server, goal_id, spin, sent, handle, result, clock)
            except Exception as err:
                outcome = f"goal cancellation NOT confirmed ({err})"
            raise Interrupted(f"{exc or 'interrupted'}. {outcome}. Standstill not established by worker") from exc
        if answer.status == 4 and answer.result.error_code == 0:
            # Require the independent observer's terminal status AND fresh
            # stillness window before the worker can proceed to the next leg.
            # Camera and Studio checks continue throughout that hold.
            try:
                monitor()
                link.ask("rest", move.hex, monitor)
            except Exception as exc:
                raise Interrupted(f"{exc}. Standstill not established by worker") from exc
        return answer
    finally:
        link.close()
        if server is not None:
            node.destroy_client(server)
