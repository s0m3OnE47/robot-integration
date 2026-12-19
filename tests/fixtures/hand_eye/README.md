# Stereo calibration replay

This fixture preserves the geometry from run `20261127_190646` used in the [camera frame investigation](../../../docs/CAMERA_FRAME_RECTIFICATION.md).

- `params.json` contains only the recorded left rectification rotation (`R1`) and projection matrix (`P1`).
- `geometry.npz` stores the original 400 × 640 depth map in metres and losslessly encodes the segmentation labels as unsigned bytes. Label 0 is background, 1 is the remote and 2 is the box. No colour frames are included.

Run `python3 tests/test_hand_eye_rectified.py` from the repository root with NumPy and PyYAML. The replay reads this fixed snapshot even if later runs exist in the local output directory.
