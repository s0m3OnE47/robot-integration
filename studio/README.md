# OpenArm Studio

One local web app for the whole OpenArm pick pipeline: live rectified stereo images, calibration, detection,
segmentation, depth, 3D coordinates, grasps, motion planning, a second collision check and a dry run.

The pipeline stages and the dry run never move the arm. MoveIt 2 runs plan-only, on fake hardware, in its own ROS
domain (43, localhost only). Only **Pick up for real** can move it, see below.

## Start

The app is a user service, `openarm-studio.service`, and starts with the PC.

```bash
ln -sfn "$PWD/studio/openarm-studio.service" ~/.config/systemd/user/    # once, from the repository root
systemctl --user daemon-reload && systemctl --user enable --now openarm-studio.service
systemctl --user status|restart|stop openarm-studio.service
journalctl --user -u openarm-studio -f
```

Open <http://127.0.0.1:8765>. The service starts with the models off (`--idle`), so it uses no GPU memory. Press
**Load models** (about 65 s, about 7.5 GB). If no video arrives, this also starts `scripts/stream_to_pc.py` on the
Jetson over SSH. Then type an object name and press **Run live**. **Run recorded** uses the saved capture
`20261127_191300`. **Release GPU** unloads the models and keeps the page open.

With the models loaded, the 3D scene, both camera images and the depth image are live (about 3 depth frames per second,
only while the page is open). Nothing old is shown at start: without a camera the scene stays empty. Untick **Live view**
to see the capture that the plan was made on. The right arm takes no part, so it hangs straight down in the model and
in the MoveIt check.

By hand, with the models loaded at once: `Grounded-SAM-2/.venv/bin/python -u -m studio.app` (stop the service first).

## Initialize desk (once)

For a camera-only session run `Grounded-SAM-2/.venv/bin/python -m studio.app --desk-only`. Add `--idle` to start
the camera later. In this mode the server accepts only camera controls, desk setup, the Stop button, the page
heartbeat and the two-confirmation recovery for an existing Stop. It refuses motor starts, motion, weighing and
planning requests, including from a page left open before a restart. It leaves the motion planners off.
For the installed user service, `studio/desk-only.conf` is the matching optional drop-in at
`~/.config/systemd/user/openarm-studio.service.d/desk-only.conf`. It stays in effect across restarts.

Keep external arm power off and both arms hanging empty. Check the full desk path in both directions before
starting. The camera cannot verify either physical condition. If an open Stop needs recovery, read the two
prompts at the time you clear it. Keep Stop open if either answer is uncertain.

The button **Initialize desk** at the top measures the desk with the camera and saves the result. It is needed only
before **First approach in the air**. Nothing in it moves the arm or the desk: you move the desk with its own control.

1. Press **Start camera** in camera-only mode or **Load models** in full Studio. Wait for a live picture.
2. Press **Initialize desk**. Check the path is clear, both arms hang empty and still, and no robot job is running.
   Confirm all three conditions and press **Start setup**.
3. Desk display **946 mm**, press the measure button.
4. Desk display **846 mm**, press the measure button. Two separate measurements run by themselves. Do not move the desk.
5. Back to **946 mm**, press the measure button. The page says "Done. The desk is initialized and saved."

After that the button says **Reinitialize desk**. The setup stays saved after closing the page, restarting the Studio or
restarting the computer. Do it again only when the page says the saved setup cannot be used (the camera calibration
changed or the file is damaged), or when the camera, head, shoulder mount or desk was moved. A changed camera setting is
found when the air check starts.

- **Cancel setup** or **STOP ARM** ends it at once. A stopped camera, a failed measurement or a ten-minute wait
  between readings also ends the session. You can refresh the same tab without losing the current step.
  The first measurement of a new setup retires the old one, so an unfinished repeat leaves the desk not initialized.
- While it runs, no robot job can start, and it cannot start while one runs or while a Stop is not confirmed.
- **The saved setup is not proof of where the desk is now.** The air check needs the desk at 846 mm before the
  robot software is started, and checks that height live from its first look until the arm hangs again. Move the desk only
  while the robot software is off and both arms hang, and watch both arms while it passes them.
- **Measure the remote before you start the robot software.** The air check asks for two tape readings to the middle of the
  remote: from the front edge of the desk, and from the robot's centre line to its left. Take them with the desk low and the
  motors off. Do not reach in later. More than 10 mm away from what the camera sees ends the check before anything moves. The page shows
  the camera's place only after your readings agree with it. After a refusal, start again with a new picture.
- **Write the readings down before you open any picture tool:** a click on the picture, the 3D view, the depth picture, a
  dry run. From Start until the readings are accepted or the run ends, Studio clears and refuses all of these in every tab
  and shows no results of earlier runs. The plain left and right pictures and Stop keep working. What you saw before Start
  it cannot take back. If you saw the camera's numbers first, press Stop.
- **Before the first GO you confirm the left hand is bare:** nothing sticks out 30 mm or more sideways, on either side. The
  camera view check does not know a wrist camera, a holder or a cable loop.
- **After a Stop with the arm raised nobody watches the desk height.** The page says so. Do not move the desk.
- **Then use Lower after a Stop.** The desk stays low. The motors keep holding the arm: it sinks a little after each Stop and
  then stays, so do not hold it, push it or switch anything off: **the arm falls if the robot software or the arm power
  goes off.** Studio looks where the arm is now, searches a checked way down, shows the closest gap and asks for one GO. If
  there is no checked way, nothing moves. Whenever it refuses with the arm raised, Studio says how two people bring the arm
  down by hand. Afterwards the arm power stays off until the robot software is stopped, and Stop robot will probably refuse
  because the last reading still says raised. Studio says what to do then. Details: "Lower after a Stop" in `docs/AIR_OBSERVATION.md`.
- **Open left gripper** opens the empty left jaw to about 87 mm for the air check, slowly, with one GO, while both arms hang. Do
  it after the robot software is started and leave the software on. Without power the jaw is limp. The Stop
  proof does not measure the fingers: a calculated push of up to 10 N may remain. Details: "Open left gripper" in `docs/AIR_OBSERVATION.md`.

Files, limits and what is checked: `docs/DESK_INITIALISATION.md`.

## Pick up for real

One press on **Start** runs the whole routine for the remote control, at 5 % speed. No terminal is needed. The motion
code is in `scripts/`, not in this folder. The three safety boxes must be ticked first. Then, in this order:

1. **Robot software**: starts `scripts/openarm_pick.zsh --no-prompt`, which brings up the CAN buses, the controllers
   and MoveIt. Skipped if it already runs, also when you started it in a terminal
2. **Motors**: exactly one `ros2_control_node` and one `move_group`, and the motors of both arms answer (CAN receive
   counters rise). After a USB drop the bring-up keeps publishing old joint positions and does not reconnect: press
   Stop robot and start again
3. **Elbow**: a relaxed arm hangs with joint 4 at about 1 deg, outside its usable range (from 2.3 deg), and no move can be
   planned from there. `scripts/bend_elbow.py` bends only that joint to 4.6 deg, after its own **GO**. Skipped if it is in range
4. **Live dry run** of the remote. Skipped if one passed less than 10 minutes ago
5. **The run**: the app unloads its own models and `scripts/auto_session.py` checks the robot, measures the scene again
   and plans. The arm moves only after a click on **GO**; without it the run ends after 2 minutes

| Move | What it does |
|---|---|
| Approach only | Stops about 6 cm above the remote. Use this for the first real run (`docs/TEST_PROTOCOL.md`) |
| Full pickup | Grips the remote, lifts it and holds it |
| Lower the arm | `scripts/fold_arm.py`, back to hanging |

**STOP ARM** (or Esc) ends the script and asks the independent Stop helper to cancel every goal. Studio says "Stopped"
and that the arm is standing still only after proof: no move is left or active, every move UUID the worker registered
has ended, and both arms' held commands and measured joints stayed unchanged for half a second with fresh feedback
and live motor-bus traffic. A reply, a cancel count or a shorter wait is never accepted as proof. Until that proof
arrives, the page says "Stop not confirmed", keeps STOP and Esc available, refuses any new run or GO, and remembers the
doubt in `stop_latch.json` across a Studio restart. Closing the browser tab, losing the Stop helper or losing the
worker also triggers a Stop. If the controller stays silent, press **Stop robot** only when both arms hang;
Studio clears the latch only if the controller's log proves that this shutdown switched off both arms. It is a software
stop and does not replace the E-stop. Without power or bring-up a raised arm falls: lower it first.

**Start robot** and **Stop robot** in the same window do only step 1. The robot software runs as its own background unit
(`openarm-robot`), so the motors keep holding when the Studio restarts. Stopping makes both arms limp: it is refused while
an arm is raised or a robot job runs. If the controller's own log proves that this shutdown sent the switch-off command
to both arms, Studio says so. It never says that the motors or the arm power are off: no software here can see that.
After a crash, a kill or an unclear log it says "Motors not confirmed off". Its log is `outputs/studio/robot.log`.

**Clear the open Stop** is the way out when somebody already switched the arm power off by hand, so no controller can
prove anything any more. The button shows only while a Stop is open and the robot software is off. It asks two separate
questions: is the arm power physically off, and do both arms hang freely with nothing in either gripper. Studio then
only looks (user unit, processes, CAN packet counters) and keeps the Stop open if anything still runs, moves or cannot
be read. It never starts, drives or asks a motor, and it opens no other lock: the pickup lock and an object that may
still be held stay as they were. Do not use it while the arm power is on. Contract: `docs/AIR_OBSERVATION.md`.

Tested offline with simulated controllers and fake feedback only (including the 28 review Stop cases and camera
failure tests). Real stopping time, stopping distance and real controller late acceptance have not been measured:
treat the Stop as unproven on the physical robot until the checks in `docs/AIR_OBSERVATION.md` are done.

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

**Before First approach in the air, write both tape readings of the remote down first.** The picture tools below show where
the camera sees the remote, and a number copied from there makes the tape check worthless.

Click the left image to measure any point; its match is marked on the right image. **Guides** draws horizontal
lines on both images to check the rectification. They are off by default and are not part of the video.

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
- `real_pick.py`: conditions, start, GO and stop of a real run
- `desk.py`: the Initialize desk button: who may start it, when it must end. `desk_session.py`: the measurement and the saved file
- `robot.py`: starts, watches and stops the robot software
- `stop_helper.py`, `robot.zsh`: stay connected to the controllers and cancel all goals
- `openarm-studio.service`: the user service
- `static/`: the page. `static/vendor/` holds three.js (MIT licence, included)

Logs are in `outputs/studio/`. Tests: `python3 -m pytest tests/test_studio.py tests/test_studio_desk.py -q`.
