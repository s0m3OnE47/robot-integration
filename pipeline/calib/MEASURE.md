# How to measure the OpenArm camera mount (stereo)

This guide tells you **what is the source**, **what is the destination**, and **exactly what numbers to put** in
`~/Projects/Work/openarm_ros2/openarm_description/assets/robot/openarm_v1.0/config/camera/camera_mount.yaml`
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
- OpenCV `T ≈ [-0.07913, -0.00074, -0.00208]`

`stereoCalibrate` returns `R`, `T` for the **left → right** transform (`X_right = R X_left + T`). The right camera's origin in the left frame is therefore `-Rᵀ T ≈ [+0.07914, +0.00087, +0.00147]`, not `T`. `camera_mount.yaml` stores that inverse (with `Rᵀ`) as `right_from_left_xyz` / `right_from_left_rpy`. If you re-run stereo calibration, refresh those fields from the new `T`/`R`.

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

### Which camera frame does this map? (read before trusting the numbers)

Depth is built from `Q` and back-projected with `P1`, i.e. in the **rectified**
left image, which is the raw frame rotated by `R1` from `stereo_params.yaml`
(1.24° on this rig). The pose above is *not* a bare CAD pose: its pitch was
fitted on 2026-11-01 against physical ground-truth points seen through this
pipeline, so it already carries that rotation.

`pipeline.hand_eye.load_hand_eye` therefore returns the stored pose by default
and exposes the alternative explicitly:

```text
T_base_cam      # default: the stored, fitted pose (what targets use)
rectified=True  # T_base_cam @ R1.T, for a calibration experiment only
```

Do not compose `R1` on the live arm: on the reference capture it tilts the desk
plane from 1.03° to 2.10° and moves targets ~11 mm sideways without matching the
known-point residuals. Numbers and the deciding measurement:
`docs/CAMERA_FRAME_RECTIFICATION.md`.

Measured result (2026-10-29, mirrored in `hand_eye.yaml`):

```text
T_body_link0_left_camera:
  xyz: [0.118467, 0.040, 0.781770] m
  rpy: [-2.3722516, 0.0, -1.5707963] rad   # camera looks 45.92° down
  |xyz|: 0.79171 m
```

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

The neck axle is **centred on the body’s vertical structure rod**. The neck outside, neck inside, round plate and bearing stay **aligned in their original vertical pose**; the neck leaf is rotated ~15° from the clamp line so it is perpendicular to the body top. The neck bearing’s flat end is glued to the head; its other end sits on the neck at **45.91°**, so the head can only rotate on it: the face/optical axis points **45.92° below horizontal**. The head shell clears the torso top by ~4 mm; the faceplate sits forward of the torso upper structure.

Measured from the STLs + `body_link0` mesh (2026-10-29, vertical aligned neck):

```yaml
assembly_xyz: [-0.010709, -0.090, 0.752728]
assembly_rpy: [-1.5707963, 0.769341, 3.1415927]
```

The `camera_mount` frame is the head CAD origin. The stand and neck-axle links carry their assembled offsets in `openarm_camera_head.xacro`; the bearing is now part of the `camera_head` link because it is glued to the head face.

The faceplate is glued to the **outside** of the head shell: its rear face is at CAD `Y = 45 mm`, 15 mm forward of the raw STL rear (`Y = 30 mm`). The URDF faceplate joint carries that `+0.015 m` offset.

The non-zero `rpy` is required: the STL faceplate normal is **+Y** (body +X forward), the stereo baseline is **Z** (body lateral), and the head "up" is **−X** (body +Z). With `rpy = 0` the head renders sideways and 90 mm off-centre.

### Measure 2 — `optical_xyz` / `optical_rpy` (**LEFT lens only**)

**Question:** Where is the **left camera optical origin** relative to the **CAD assembly origin**?

- Parent: `camera_mount`  
- Child: `left_camera`  
- Units: **meters** and **radians**

In the shared STL frame the two lens axes are at `X = -113 mm` and `Z = -130 mm` / `Z = -50 mm`; their midpoint is `Z = -90 mm`. The **left** eye is the `Z = -130 mm` lens (it maps to body `+Y`), so do not use the midpoint.

Measured LEFT lens (raw front face at `Y = 54 mm`, plus the 15 mm faceplate offset → `Y = 69 mm`):

```yaml
optical_xyz: [-0.113, 0.069, -0.130]
optical_rpy: [0.0, -1.5707963, -1.5707963]
```

OpenCV axes: `+Z` = mount `+Y` (forward), `+X` = mount `+Z` (image right), `+Y` = mount `+X` (image down).

### Do not measure — `right_from_left_*`

Filled from [`stereo_params.yaml`](stereo_params.yaml), inverting the OpenCV left→right convention:

```yaml
right_from_left_xyz: [0.0791422, 0.00087432, 0.00146811]
right_from_left_rpy: [-0.00312499, 0.00767966, 0.00156633]
```

Update only after a new stereo calibration.

---

## Files

| File | Edit? | Contents |
|------|-------|----------|
| `openarm_description/assets/robot/openarm_v1.0/config/camera/camera_mount.yaml` | **Yes** | `assembly_*`, left `optical_*`, `right_from_left_*`, `place` |
| `pipeline/calib/stereo_params.yaml` | Stereo calib only | Intrinsics, `T`/`R`, baseline |
| `pipeline/calib/hand_eye.yaml` | Sync only | Composed `T_body → left_camera` |

```bash
cd ~/Projects/Work/robot-integration
python3 -m pipeline.sync_camera_mount
```

Set `placeholder: false` only when measures are trusted, then `--execute` is allowed.

Reproduce the CAD measurement and rebuild the combined body:

```bash
uv run --with numpy python scripts/measure_camera_hand_eye.py
uv run --with trimesh --with numpy --with scipy --with lxml \
  python scripts/build_openarm_body_complete.py
```

The combined body is written to `outputs/openarm_body_complete.{glb,stl,3mf}`; the
review copy `outputs/openarm_body_complete_with_eyes.glb` adds red/green lens markers
and the yellow `camera_mount` origin.

---

## Validation

1. RViz: head between shoulders; left/right cameras ~79 mm apart.  
2. `tf2_echo openarm_body_link0 left_camera` matches composed xyz/rpy.  
3. `tf2_echo left_camera right_camera` ≈ `-RᵀT` (the right origin in the left frame, ≈ 79 mm along +X), not the raw OpenCV `T`.  
4. Dry-run pick looks plausible over the real object.  
5. Then `placeholder: false` + `--execute`.

---

## Diagrams

- STL CAD frame: [`camera_stl_cad_frame.png`](camera_stl_cad_frame.png)  
- Mount overview: [`camera_mount_measure_overview.png`](camera_mount_measure_overview.png)  
- Robot mount: [`openarm-camera-mount-measurement.png`](openarm-camera-mount-measurement.png)  
- Stereo left-eye rule: [`stereo-left-eye-handeye.png`](stereo-left-eye-handeye.png)
