# OpenArm motor communication and diagnostics benchmark

[Technical article](https://aniketdhere.com/posts/openarm-can-benchmark/) · [PDF report](OpenArm-CAN-Benchmark.pdf) · [All nine runs](summary.csv) · [Raw traces and per-motor results](results/) · [Regression tests](test_bench.py)

**How many late motor replies are actually missing?** In trial 500-1, the host observed 60 apparently empty time slots across eight motor IDs. Matching sequence numbers accounted for all but the 12 replies deliberately withheld. Three enabled replies then cleared a timeout in 0.305 ms. A backlog can satisfy a count-based recovery rule.

These measurements cover the Linux SocketCAN software path on **virtual CAN** with eight simulated motors. Both robot interfaces were down. No motor commands went to the robot. The experiment excludes arbitration, wire time, bit stuffing, the USB adapter and physical motor response. It cannot establish a real bus rate or a hard real-time guarantee.

![Empty slots and unmatched requests for each trial](missing.png)

## Reproduce the result

From the repository root, use Python 3 on Linux. Replay and unit tests use only the standard library and the project's [Damiao feedback decoder](../../pipeline/dm_can.py). They do not open sockets.

```sh
cd benchmarks/motor_can
python3 -m unittest -v test_bench
python3 bench.py replay results/500-1.csv.gz
```

The tests compare every archived replay to its JSON, check the identities of omitted frames, reconcile simulator counters and exercise timers, recovery, malformed feedback, boundary loss, reordered replies, duplicates, passive pairing and the virtual interface guard. Exact times apply only to archived inputs. A fresh run should vary.

For new experiments, Linux must support virtual CAN and unprivileged user and network namespaces. Install iproute2 and util-linux. Run from this directory.

```sh
./smoke.sh
./run.sh new-trials
python3 bench.py replay new-trials/500-1.csv.gz
```

Each script creates a private network namespace. The smoke test creates a virtual interface named `can0`, sends 96 request/reply pairs and checks that exactly the 192 generator frames were sent. The trial runner creates `vcanbench`. Both transmitting benchmark processes require this virtual device to be the only non-loopback interface. If the host disallows namespaces or lacks vcan, use offline replay. The runner requires a new output directory.

To regenerate the archived plots and report, install Matplotlib and ReportLab and the system Lato fonts under `/usr/share/fonts/truetype/lato`. The plotting script verifies the saved JSON against replay before writing the CSV and figures. The report text describes this particular dataset.

```sh
python3 figures.py
python3 report.py
```

## Experiment

The host was an AMD Ryzen 7 5800X with Ubuntu 26.04.1, Linux 7.0.0-48-generic and Python 3.14.4. One process sent an eight-frame burst in J1 to J8 order each cycle, including the gripper. The other process received and answered each request through a separate SocketCAN socket. The sender used absolute monotonic deadlines and caught up after delays. Each trial included startup with no discarded warm-up samples. There were three four-second trials per rate, rotating the order as shown in [run.sh](run.sh).

Standard Classical CAN requests used IDs 1–8 and feedback used 0x11–0x18. Virtual requests held the marker `BEN1` followed by a big-endian 32-bit cycle number starting at zero. Each synthetic reply kept the status and motor ID nibbles and echoed the cycle number in its last four bytes. These payloads have no physical position, torque or temperature meaning.

| Target | Injection per run | What it exercises |
| --- | --- | --- |
| J2 | Omit one reply at 0.5, 1.5, 2.5 and 3.5 s of scheduled time | Four isolated losses |
| J4 | Omit eight successive replies starting at 1 s | Silence timer and recovery |
| J6 | Set status 0xB for five replies starting at 2 s | Reported MOS overtemperature and recovery |

## Measurement rules

- **Round trip** runs from the monotonic timestamp immediately before send to the timestamp immediately after the matching receive call. The key is the pair of motor ID and cycle. Host scheduling, batching and queue delays are included.
- **Absolute jitter** is the absolute difference between the observed feedback interval and the expected period, computed as `abs((t[i] - t[i-1]) - T)` per motor. Here `T = 1 / Hz`. Deliberate gaps are included. For each run, pool observations across IDs and compute nearest-rank percentiles. The table shows medians of three run statistics per rate.
- **Missing replies** are request keys without a matching reply by capture end. Compare them with the injection schedule and responder counters. A late frame beyond the capture window is indistinguishable from loss in this count. Duplicate, orphan and invalid frames are recorded separately. The receiver also records the latest cumulative socket overflow count reported via `SO_RXQ_OVFL`. Drops without a later delivered message can go unreported.
- **Empty slots** sum `max(0, floor(gap / T + 0.5) - 1)` over internal gaps per ID. This estimate ignores leading and trailing losses. Closely spaced reads never subtract from it.
- **Alarm timing** uses actual host checks, including timer wakes with no traffic. Once three periods have elapsed since the last valid feedback or capture start, the watchdog flags silence before processing a new frame. Status faults are independent. Measure detection from transmission of the first affected request. Normally one period has already elapsed by the first omission.
- **Recovery timing** starts at transmission of the first request after injection ends. Three consecutive enabled replies clear the corresponding alarm. Disabled, unknown or fault states and timeouts reset the streak. The benchmark never resets, enables or restarts a motor.

| Hz per ID | Round trip p99 | Absolute jitter p99 | J4 detect / clear | J6 detect / clear |
| ---: | ---: | ---: | ---: | ---: |
| 100 | 192 µs | 124 µs | 20.115 / 20.077 ms | 0.111 / 20.122 ms |
| 250 | 178 µs | 153 µs | 8.125 / 8.092 ms | 0.109 / 8.151 ms |
| 500 | 187 µs | 195 µs | 4.061 / 4.056 ms | 0.087 / 4.086 ms |

![Run-level timing and jitter percentiles with medians](timing.png)

The responder received 81,600 requests and sent 81,492 replies. All sent replies matched. There were 108 deliberate omissions, 252 estimated empty slots and zero recorded socket overflows. The longest round trip was 4.287 ms. At 500 Hz there were 15 additional silence alarms. Each indicates a real gap in host observations even though no extra sequences were missing.

![A 6.03 ms read gap followed by three consecutive replies on J2](burst.png)

## Inspect a trace or observe an existing bus

Each gzip file begins with one JSON metadata line and then a CSV header. The columns are elapsed monotonic nanoseconds, decimal CAN ID and hexadecimal payload. ID zero is a timer check. Each alarm entry gives elapsed nanoseconds, motor number, reason and transition. The JSON contains both pooled and per-motor statistics in microseconds.

For a controller **already running** on the OpenArm layout, the following example assumes a known 100 Hz cadence on the left arm. Choose the actual rate and interface (`can0` left or `can1` right). Use a fresh file name. The listener leaves interface configuration unchanged, sends no CAN frames and prints transitions during capture followed by a JSON summary.

```sh
python3 bench.py listen left-observation.csv.gz --iface can0 --hz 100 --seconds 10
```

Real frames have no benchmark sequence tag. Passive latency pairs the latest observed eight-byte command with the next valid feedback for that ID, using host read times for both. Superseded requests and unmatched feedback make pairing ambiguous. Exact missing counts are therefore null in passive mode. Use an independent timestamped capture for physical latency or confirmed frame loss. Before relying on a recovery signal, check sample age and sustained cadence separately.
