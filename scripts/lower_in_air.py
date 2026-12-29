#!/usr/bin/env python3
"""Studio worker: lower the left arm after a Stop of the air check, with the desk low. No standalone GO, no gripper."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline.air_return import bring_down
from scripts.observe_in_air import run, supervised


def main():
    supervised(bring_down)


if __name__ == "__main__":
    run(main)
