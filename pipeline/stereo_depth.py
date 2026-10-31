"""CREStereo disparity and depth from rectified stereo + calib."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from . import calib as calib_mod

ROOT = Path(__file__).resolve().parents[1]
CRE_ROOT = ROOT / "CREStereo-Pytorch"
DEFAULT_WEIGHTS = CRE_ROOT / "models" / "crestereo_eth3d.pth"


def _ensure_cre_path() -> None:
    p = str(CRE_ROOT)
    if p not in sys.path:
        sys.path.insert(0, p)


def _pad_to_multiple(img: np.ndarray, multiple: int = 8) -> Tuple[np.ndarray, Tuple[int, int]]:
    h, w = img.shape[:2]
    nh = (h + multiple - 1) // multiple * multiple
    nw = (w + multiple - 1) // multiple * multiple
    if nh == h and nw == w:
        return img, (0, 0)
    out = cv2.copyMakeBorder(img, 0, nh - h, 0, nw - w, cv2.BORDER_REPLICATE)
    return out, (nh - h, nw - w)


def disparity_to_depth(
    disp: np.ndarray,
    params: Dict[str, Any],
    *,
    min_disp: float = 0.5,
) -> np.ndarray:
    """Depth in meters from left-eye disparity. Invalid → 0."""
    disp = np.asarray(disp, dtype=np.float32)
    depth = np.zeros_like(disp, dtype=np.float32)
    valid = disp > min_disp

    if "Q" in params and params["Q"] is not None:
        Q = calib_mod.get_Q(params).astype(np.float32)
        pts = cv2.reprojectImageTo3D(disp, Q)
        z = pts[:, :, 2]
        depth[valid] = z[valid]
        depth[~np.isfinite(depth)] = 0.0
        depth[depth < 0] = 0.0
        return depth

    # disparity is measured on the RECTIFIED pair, so f must be the rectified
    # focal (P1), not the raw K1.
    K = calib_mod.get_rectified_K(params)
    fx = float(K[0, 0])
    baseline = calib_mod.get_baseline_m(params)
    depth[valid] = (fx * baseline) / disp[valid]
    depth[~np.isfinite(depth)] = 0.0
    return depth


class CREStereoDepth:
    def __init__(
        self,
        weights: Optional[str] = None,
        device: Optional[str] = None,
        n_iter: int = 20,
        max_disp: int = 256,
    ):
        _ensure_cre_path()
        from nets import Model

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.n_iter = n_iter
        path = Path(weights or DEFAULT_WEIGHTS)
        self.model = Model(max_disp=max_disp, mixed_precision=False, test_mode=True)
        state = torch.load(str(path), map_location=self.device)
        self.model.load_state_dict(state, strict=True)
        self.model.to(self.device)
        self.model.eval()

    @torch.inference_mode()
    def disparity(self, left_bgr: np.ndarray, right_bgr: np.ndarray) -> np.ndarray:
        in_h, in_w = left_bgr.shape[:2]
        left_p, (pad_h, pad_w) = _pad_to_multiple(left_bgr)
        right_p, _ = _pad_to_multiple(right_bgr)

        imgL = left_p.transpose(2, 0, 1)
        imgR = right_p.transpose(2, 0, 1)
        imgL = np.ascontiguousarray(imgL[None, :, :, :]).astype(np.float32)
        imgR = np.ascontiguousarray(imgR[None, :, :, :]).astype(np.float32)
        imgL = torch.tensor(imgL, device=self.device)
        imgR = torch.tensor(imgR, device=self.device)

        imgL_dw2 = F.interpolate(
            imgL,
            size=(imgL.shape[2] // 2, imgL.shape[3] // 2),
            mode="bilinear",
            align_corners=True,
        )
        imgR_dw2 = F.interpolate(
            imgR,
            size=(imgR.shape[2] // 2, imgR.shape[3] // 2),
            mode="bilinear",
            align_corners=True,
        )
        pred_flow_dw2 = self.model(imgL_dw2, imgR_dw2, iters=self.n_iter, flow_init=None)
        pred_flow = self.model(imgL, imgR, iters=self.n_iter, flow_init=pred_flow_dw2)
        pred_disp = torch.squeeze(pred_flow[:, 0, :, :]).detach().cpu().numpy()

        if pad_h or pad_w:
            pred_disp = pred_disp[:in_h, :in_w]
        return pred_disp.astype(np.float32)

    def depth(
        self,
        left_bgr: np.ndarray,
        right_bgr: np.ndarray,
        params: Dict[str, Any],
    ) -> Tuple[np.ndarray, np.ndarray]:
        disp = self.disparity(left_bgr, right_bgr)
        depth = disparity_to_depth(disp, params)
        return depth, disp
