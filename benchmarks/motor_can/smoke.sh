#!/bin/sh
# Verify raw filters and the listen-only path without any host devices.
set -eu
cd "$(dirname "$0")"
unshare --user --map-root-user --net sh -eu -c '
ip link add can0 type vcan
ip link set can0 up
python3 - <<"PY"
import json, subprocess, threading, time
import bench as b
links=json.loads(subprocess.check_output(["ip","-j","-d","link","show","can0"]))
assert links[0]["linkinfo"]["info_kind"] == "vcan"

def traffic():
    time.sleep(.12)
    with b.bus("can0", [1]) as writer:
        for n in range(12):
            for j in b.IDS:
                writer.send(b.FRAME.pack(j,8,bytes(8)))
                status = 11 if j == 6 and n == 5 else 1
                writer.send(b.FRAME.pack(j+16,8,bytes([16*status+j])+bytes(7)))
            time.sleep(.01)

worker=threading.Thread(target=traffic)
worker.start()
meta,rows,alarms=b.capture("can0",100,1,False)
worker.join()
result=b.analyse(meta,rows)
assert alarms==result["alarms"]
assert result["missing"] is None
assert sum(m["pairs"] for m in result["motors"].values())==96
assert [e[3] for e in alarms if e[2]=="status"]==["alarm","clear"]
counts=json.loads(subprocess.check_output(["ip","-s","-j","link","show","can0"]))
assert counts[0]["stats64"]["tx"]["packets"]==192
print("96 observed pairs, only 192 generator frames on isolated vcan")
PY
'
