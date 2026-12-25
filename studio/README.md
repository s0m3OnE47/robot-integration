# OpenArm Studio

One local web app for the whole OpenArm pick pipeline: live rectified stereo images, calibration, detection,
segmentation, depth, 3D coordinates, grasps, motion planning, a second collision check and a dry run.

**It never moves the arm.** There is no execute path in this folder. MoveIt 2 runs plan-only, on fake hardware, in
its own ROS domain (43, localhost only).

## Start

```bash
# 1. camera stream, on the Jetson (only one receiver at a time)
ssh jetson 'cd ~/robot-integration && python3 scripts/stream_to_pc.py --host <this PC>'

# 2. the app, on the PC (about 65 s to load the models)
cd ~/Projects/Work/robot-integration
Grounded-SAM-2/.venv/bin/python -u -m studio.app
```

Open <http://127.0.0.1:8765>, type an object name and press **Run live**. **Run recorded** uses the saved capture
`20261127_191300` and needs no camera. Stop with Ctrl+C.

The models use about 7.5 GB of GPU memory. **Release GPU** unloads them and keeps the page open; **Load models** brings
them back.

## Stages

| Stage | Algorithm | Code it runs |
|---|---|---|
| Stereo capture | OpenCV `stereoRectify`, on the Jetson | `pipeline/perception_server.py` |
| Object detection, segmentation | SAM 3.1 | `pipeline/perception_server.py` |
| Stereo depth | Fast-FoundationStereo | `pipeline/perception_server.py` |
| Table plane | Robust plane fit over the burst | `pipeline/pickplace_perception.py` |
| 3D coordinates | `P_cam = Z K^-1 [u v 1]^T`, `P_body = T_body_cam P_cam` | `studio/engine.py` |
| Grasp estimation | GraspGen-X, plus an oriented-box sampler | `pipeline/grasp_sampler.py` |
| Motion planning | cuRobo, gravity sag correction, table and joint guards | `pipeline/curobo_pick.py` |
| Second check | MoveIt 2 state validity and an OMPL plan | `studio/moveit_worker.py` |
| Dry run | Forward kinematics of the settled arm | `studio/engine.py` |

Click the left image to measure any point; its match is marked on the right image.

## Limits

- Grip force, slip and contact are not simulated. The object is drawn as attached once the fingers close.
- The path is home, approach, grasp, close, lift, return. Placing is not part of this app.
- GraspGen-X samples at random. If the guards refuse every grasp, the app samples again, up to 5 times, and lists each attempt.
- The planned joints are commands that include the sag correction. The playback shows where the arm should settle.

## Files

- `app.py`: local HTTP server (127.0.0.1 only, refuses other hosts and origins)
- `engine.py`: runs the stages and holds the state
- `camera_worker.py`: the existing perception server plus a live preview
- `moveit_worker.py`, `moveit.zsh`: isolated MoveIt 2
- `static/`: the page. `static/vendor/` holds three.js (MIT licence, included)

Logs are in `outputs/studio/`. Tests: `python3 -m pytest tests/test_studio.py -q`.
