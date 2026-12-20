# Can every motor account for itself?

A disabled dual-arm OpenArm V1 rig, one USB2CAN-X2, two 1 Mbit/s Classical CAN channels. Each recording contains 500 rounds of 16 status requests at a nominal 50 Hz. This diagnostic runs separately from ROS control. It cannot enable a motor, issue a motion setpoint, change a zero or authorize operation.

| Recording · 20 Dec 2026 | Replies | Longest interval between round starts | Longest interval at one motor | Slowest individual reply | Stale events |
| --- | ---: | ---: | ---: | ---: | ---: |
| [First](traces/first.csv.gz) · blocking process check | 8,000 | 64.49 ms | 64.64 ms | 3.75 ms | 30 |
| [Second](traces/second.csv.gz) · worker | 8,000 | 20.22 ms | 20.49 ms | 2.16 ms | 0 |
| [Third](traces/third.csv.gz) · worker | 8,000 | 22.91 ms | 23.05 ms | 2.16 ms | 0 |

The first capture checked for a competing controller synchronously every 50 rounds. All nine intervals above 25 ms occurred at those boundaries. The current sampler checks before and after, runs periodic checks in a worker, rejects a failed or overdue check, and never issues catch-up bursts. Process checks cannot guarantee exclusive access. These short trials measure Linux application timing, including scheduling and USB overhead. No motor, frame or adapter failure was established.

## Replay on Linux without a robot

From the repository root, use Python 3.10+, NumPy, PyYAML, pytest and g++ with C++17.

```sh
d=benchmarks/arm_health
g++ -std=c++17 -O2 -Wall -Wextra -Werror "$d/monitor.cpp" -o /tmp/arm-watch
python3 -m benchmarks.arm_health.inventory --replay "$d/traces/third.csv.gz"
python3 -m benchmarks.arm_health.observe /tmp/arm-watch --replay "$d/traces/first.csv.gz"
python3 -m benchmarks.arm_health.pose "$d/traces/third.csv.gz"
python3 -m pytest -q "$d" --junitxml=/tmp/arm-health.xml
```

1. **Identity.** [Inventory](inventory.py) pairs channel and motor number, checks reply address, body ID, eight-byte length, disabled status, deadlines, complete rounds and ordering. It reports electronics and rotor temperature ranges without assigning a safety rating. Matching IDs cannot prove which physical arm is plugged into which port. Each compressed CSV holds cycle, bus, motor, monotonic send and read offsets in ns, reply address and payload in hex. No overlapping requests to the same motor. The protocol provides no transaction number.
2. **Timing.** [C++ monitor](freshness.hpp) tracks 16 logical slots. A 60 ms gap (three nominal periods) triggers one alert. Three arrivals separated by two intervals of 10–30 ms clear it. These are experiment settings. Stream input is time in ns and slot 0–15, or −1 for a timer tick. The observer evaluates time at arrivals, so a pause is reported on the next event. For continuous silence the capture aborts at its own 15 ms round deadline. An independent caller must tick the C++ class during idle periods for standalone detection. Exit 0 means fresh at the end, 1 incomplete or stale, 2 invalid event. Read the event log for transient failures.
3. **Pose.** [Consistency report](pose.py) checks all samples against the bimanual URDF and stricter configured limits. It measures Euclidean distance from the tool point computed at the per-joint median. J8 stays separate. The largest deviations across recordings were 0.309 mm left and 0.245 mm right. Encoder scaling assumes stock ±12.5 rad. These are model results from sequential joint readings, not an independent measurement of tool accuracy.

[Replay tests](test_evidence.py) mask five right gripper replies, corrupt one shoulder value and vary the gripper without changing arm kinematics. No physical fault was injected. The first recording preserves the original timing failure. The sampler now includes the fix.

## Hardware boundary

Capture is opt-in via the observer's `--capture-disabled NEW.csv.gz` option in place of replay. Use only on the identified, supported, disabled V1 bench under exclusive ownership. The program requires already configured and active can0 (left) and can1 (right), and never reconfigures them. It transmits status queries. It rejects observed competing traffic, enabled or fault replies, queue overflow and changes in interface error counters. A failure ends the capture without sending corrective commands. It does not replace a safety controller or a physical stop.

[Previous rate sweep](../motor_can/) · [Startup check](https://aniketdhere.com/posts/openarm-motor-inventory/) · [Timing investigation](https://aniketdhere.com/posts/openarm-freshness/) · [Encoder consistency](https://aniketdhere.com/posts/openarm-stillness/)
