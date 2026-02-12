#!/usr/bin/env python3
from __future__ import annotations

from typing import Dict, Iterable, Optional, Tuple

import cv2
import numpy as np


def build_ecc_mask(
    norm_wh: Tuple[int, int],
    icon_fields: Dict[str, object],
    icon_names: Iterable[str],
    *,
    dilate_ksize: int = 9,
    dilate_iter: int = 1,
) -> np.ndarray:
    """Build a binary ECC mask from icon ROIs (expects Field.roi = (x, y, w, h))."""
    w, h = norm_wh
    mask = np.zeros((h, w), dtype=np.uint8)
    for name in icon_names:
        field = icon_fields.get(name)
        if not field:
            continue
        x, y, rw, rh = field.roi
        cv2.rectangle(mask, (x, y), (x + rw, y + rh), 255, -1)
    if dilate_ksize and dilate_iter:
        kernel = np.ones((dilate_ksize, dilate_ksize), np.uint8)
        mask = cv2.dilate(mask, kernel, iterations=dilate_iter)
    return mask


def ecc_align(
    template_bgr: np.ndarray,
    image_bgr: np.ndarray,
    *,
    mask: Optional[np.ndarray] = None,
    motion: int = cv2.MOTION_AFFINE,
    max_iter: int = 120,
    eps: float = 1e-6,
    gauss: int = 5,
) -> Tuple[Optional[np.ndarray], float]:
    """Run ECC alignment on BGR images. Returns (warp_2x3, cc)."""
    tpl = cv2.cvtColor(template_bgr, cv2.COLOR_BGR2GRAY)
    img = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    warp = np.eye(2, 3, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, max_iter, eps)

    try:
        cc, warp = cv2.findTransformECC(
            tpl,
            img,
            warp,
            motionType=motion,
            criteria=criteria,
            inputMask=mask,
            gaussFiltSize=gauss,
        )
        return warp.astype(np.float32), float(cc)
    except cv2.error:
        return None, 0.0


def warp_affine_ecc(
    img: np.ndarray,
    warp: np.ndarray,
    out_wh: Tuple[int, int],
    *,
    border_mode: int = cv2.BORDER_REPLICATE,
    interpolation: int = cv2.INTER_LINEAR,
) -> np.ndarray:
    """Apply ECC warp consistently using WARP_INVERSE_MAP."""
    if warp is None:
        raise ValueError("warp must be a 2x3 matrix, got None")
    warp = np.asarray(warp, dtype=np.float32)
    if warp.shape != (2, 3):
        raise ValueError(f"warp must be shape (2, 3), got {warp.shape}")
    w, h = out_wh
    flags = interpolation | cv2.WARP_INVERSE_MAP
    return cv2.warpAffine(img, warp, (w, h), flags=flags, borderMode=border_mode)
