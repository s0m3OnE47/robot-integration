# How to measure the OpenArm camera mount (stereo)

This guide tells you **what is the source**, **what is the destination**, and **exactly what numbers to put** in
`~/Projects/Work/openarm_ros2/openarm_description/config/camera/camera_mount.yaml`
(then sync into `hand_eye.yaml`).

Your physical setup: **bimanual OpenArm v1**, **stereo** camera head **fixed between the shoulders** using the enclosure STLs:

| Part | File |
|------|------|
| Head shell | `Camera-enclosure/Head3-BodyChamfer.stl` |
| Faceplate | `Camera-enclosure/Faceplate-BodyHole001.stl` |
| Neck axle L/R | `Neck_Axel_L-Body001Pad001.stl`, `Neck_Axel_R-BodyPad.stl` |

Those four STLs already share **one CAD coordinate frame (millimeters)**. The URDF mounts them with scale `0.001` (mm → m).

---

## Stereo: what matters for pick-and-place

You have **two** optical frames. The grasp stack does **not** use their midpoint.

| Frame | Role |
|-------|------|
| **`left_camera`** | **Hand-eye destination.** CREStereo depth + Contact-GraspNet poses live in this OpenCV frame. Measure `optical_*` to the **left lens**. |
| **`right_camera`** | Second stereo eye. Pose vs left comes from **`stereo_params.yaml`** (`T`, `R`, baseline ≈ **79.16 mm**). Do **not** re-measure this for hand-eye. |

```text
                 ┌─ left_camera   ← DEST for hand_eye / CGN / depth
faceplate ───────┤
                 └─ right_camera  ← left + stereo (T,R) only
```

Your Jetson calib already has:

- `baseline_measured_m: 0.07916`
- OpenCV `T ≈ [-0.07913, -0.00074, -0.00208]` (right origin in the **left** camera frame)

That is copied into `right_from_left_xyz` / `right_from_left_rpy` in `camera_mount.yaml`. If you re-run stereo calibration, refresh those fields from the new `T`/`R`.

**Common mistake:** measuring to the point halfway between the two lenses. That breaks grasp XYZ by ~half baseline (~4 cm). Always use the **left** optical center.

---

## Source and destination (read this first)

### Transform chain

```text
openarm_body_link0  ──assembly_xyz/rpy──▶  camera_mount (CAD origin)
        SOURCE / PARENT                         intermediate

camera_mount  ──optical_xyz/rpy──▶  left_camera (LEFT OpenCV optical)
                                        DEST / CHILD for hand-eye

left_camera  ──right_from_left_*──▶  right_camera
                 (from stereo_params; not hand-eye)
```

Composed result written to `hand_eye.yaml`:

```text
T_body_cam = T_body_assembly × T_assembly_optical_LEFT
```

That maps a **point in the left camera frame** into **`openarm_body_link0`**.

### Who is source? Who is destination?

| Role | Frame | What it is |
|------|--------|------------|
| **Source / parent** | `openarm_body_link0` | Fixed body frame of the OpenArm torso. |
| **Intermediate** | `camera_mount` | Origin of your FreeCAD / STL assembly (all four parts share this mm frame). |
| **Destination / child (hand-eye)** | `left_camera` | OpenCV optical frame of the **left** stereo eye. |
| **Sibling (stereo only)** | `right_camera` | OpenCV optical frame of the **right** eye = left ⊕ stereo calib. |

**Convention for both eyes (OpenCV optical):**

- **+X** = right in the image  
- **+Y** = down in the image  
- **+Z** = forward out of the lens (into the scene)

**Convention for body (ROS / URDF):** right-handed; OpenArm v1 arms attach near `(0, ±0.031, 0.698)` m in `openarm_body_link0`.

**Sign of the transform:**  
`xyz` / `rpy` describe the pose of the **child** as seen from the **parent** (same as a URDF `<joint><origin …/>`).

---

## Two measurements (do not mix them)

### Measure 1 — `assembly_xyz` / `assembly_rpy`

**Question:** Where is the **CAD assembly origin** relative to **`openarm_body_link0`**?

- Parent: `openarm_body_link0`  
- Child: `camera_mount`  
- Units: **meters** and **radians**

Find a repeatable feature that matches the CAD origin (neck bolt, faceplate plane, FreeCAD origin mark). Measure its pose in the body frame (calipers, or snap enclosure to body in FreeCAD/Blender).

Default placeholder (shoulder height only):

```yaml
assembly_xyz: [0.0, 0.0, 0.698]
assembly_rpy: [0.0, 0.0, 0.0]
```

### Measure 2 — `optical_xyz` / `optical_rpy` (**LEFT lens only**)

**Question:** Where is the **left camera optical origin** relative to the **CAD assembly origin**?

- Parent: `camera_mount`  
- Child: `left_camera`  
- Units: **meters** and **radians**

In FreeCAD, mark the **left** lens optical center (not right, not midpoint), OpenCV axes (z out of that lens), read pose in the shared STL mm frame → ÷1000.

```yaml
optical_xyz: [-0.115, 0.055, -0.090]
optical_rpy: [0.0, 0.0, 0.0]
```

### Do not measure — `right_from_left_*`

Filled from [`stereo_params.yaml`](stereo_params.yaml):

```yaml
right_from_left_xyz: [-0.07913, -0.00074, -0.00208]
right_from_left_rpy: [0.00314, -0.00767, -0.00159]
```

Update only after a new stereo calibration.

---

## Files

| File | Edit? | Contents |
|------|-------|----------|
| `openarm_description/config/camera/camera_mount.yaml` | **Yes** | `assembly_*`, left `optical_*`, `right_from_left_*`, `place` |
| `pipeline/calib/stereo_params.yaml` | Stereo calib only | Intrinsics, `T`/`R`, baseline |
| `pipeline/calib/hand_eye.yaml` | Sync only | Composed `T_body → left_camera` |

```bash
cd ~/Projects/Work/robot-integration
python3 -m pipeline.sync_camera_mount
```

Set `placeholder: false` only when measures are trusted, then `--execute` is allowed.

---

## Validation

1. RViz: head between shoulders; left/right cameras ~79 mm apart.  
2. `tf2_echo openarm_body_link0 left_camera` matches composed xyz/rpy.  
3. `tf2_echo left_camera right_camera` ≈ stereo `T`.  
4. Dry-run pick looks plausible over the real object.  
5. Then `placeholder: false` + `--execute`.

---

## Diagrams

- STL CAD frame: [`camera_stl_cad_frame.png`](camera_stl_cad_frame.png)  
- Mount overview: [`camera_mount_measure_overview.png`](camera_mount_measure_overview.png)  
- Robot mount: [`openarm-camera-mount-measurement.png`](openarm-camera-mount-measurement.png)  
- Stereo left-eye rule: [`stereo-left-eye-handeye.png`](stereo-left-eye-handeye.png)
