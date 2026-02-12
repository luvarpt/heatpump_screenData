#!/usr/bin/env python3
# 30_align_gif_ecc.py
#
# Align frames using ECC with a stability mask (no icon detection).
# IMPORTANT: warpAffine must use WARP_INVERSE_MAP for ECC warp matrix.
#
# Output:
#   outdir/frames_unaligned/*.png
#   outdir/frames_aligned/*.png
#
# Requires: opencv-python

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".heif", ".heic"}


@dataclass
class Roi:
    name: str
    x: int
    y: int
    w: int
    h: int
    type: str


def load_rois(path: str) -> Dict[str, Roi]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    fields = data.get("fields") or data.get("rois") or []
    out: Dict[str, Roi] = {}

    for it in fields:
        name = it.get("name") or it.get("field_name") or it.get("id")
        ftype = it.get("type") or it.get("field_type") or ""
        roi = it.get("roi_px") or it.get("roi") or it.get("rect")
        if not name or roi is None:
            continue

        if isinstance(roi, dict):
            x, y, w, h = roi["x"], roi["y"], roi["w"], roi["h"]
        else:
            x, y, w, h = roi

        out[str(name)] = Roi(str(name), int(x), int(y), int(w), int(h), str(ftype))

    return out


def imread_any(path: str) -> Optional[np.ndarray]:
    # Note: HEIF/HEIC may not load via cv2 by default; if you already converted to JPG/PNG it’s fine.
    return cv2.imread(path, cv2.IMREAD_COLOR)


def list_images(indir: str) -> List[str]:
    p = Path(indir)
    files = []
    for f in sorted(p.iterdir()):
        if f.is_file() and f.suffix.lower() in IMG_EXT:
            files.append(str(f))
    return files


def resize_to_width(img: np.ndarray, width: int) -> np.ndarray:
    h, w = img.shape[:2]
    if w == width:
        return img
    scale = width / float(w)
    nh = int(round(h * scale))
    return cv2.resize(img, (width, nh), interpolation=cv2.INTER_AREA)


def clamp(v: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, v))


def build_mask(
    W: int,
    H: int,
    rois: Dict[str, Roi],
    icons: List[str],
    roi_pad_px: int,
    left_bar_frac: float,
) -> np.ndarray:
    """
    Mask: 255 where ECC should care.
    """
    mask = np.zeros((H, W), dtype=np.uint8)

    # stable left sidebar (tabs) — always visible in your dataset
    lb_w = int(round(W * left_bar_frac))
    lb_w = clamp(lb_w, 1, W)
    mask[:, :lb_w] = 255

    # add selected icon ROIs
    for n in icons:
        r = rois.get(n)
        if not r:
            continue
        x0 = clamp(r.x - roi_pad_px, 0, W - 1)
        y0 = clamp(r.y - roi_pad_px, 0, H - 1)
        x1 = clamp(r.x + r.w + roi_pad_px, 0, W)
        y1 = clamp(r.y + r.h + roi_pad_px, 0, H)
        if x1 > x0 and y1 > y0:
            mask[y0:y1, x0:x1] = 255

    # thicken mask slightly (more tolerant)
    kernel = np.ones((7, 7), np.uint8)
    mask = cv2.dilate(mask, kernel, iterations=1)
    return mask


def ecc_align_affine(
    template_gray: np.ndarray,
    image_gray: np.ndarray,
    mask: Optional[np.ndarray],
    max_iters: int,
    eps: float,
    gauss: int,
) -> Tuple[Optional[np.ndarray], Optional[float]]:
    """
    Returns:
      warp_matrix (2x3 float32),
      cc (correlation coefficient)
    """
    warp_matrix = np.eye(2, 3, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, max_iters, eps)

    try:
        cc, warp_matrix = cv2.findTransformECC(
            template_gray,
            image_gray,
            warp_matrix,
            motionType=cv2.MOTION_AFFINE,
            criteria=criteria,
            inputMask=mask,
            gaussFiltSize=gauss,
        )
        return warp_matrix.astype(np.float32), float(cc)
    except cv2.error:
        return None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--indir", required=True)
    ap.add_argument("--template-image", required=True)
    ap.add_argument("--template-rois", required=True)
    ap.add_argument("--icons", nargs="+", required=True)
    ap.add_argument("--mode", choices=["sorted", "random"], default="sorted")
    ap.add_argument("--count", type=int, default=40)
    ap.add_argument("--frame-width", type=int, default=320)
    ap.add_argument("--outdir", default="gif_frames_ecc")

    ap.add_argument("--roi-pad-px", type=int, default=35)
    ap.add_argument("--left-bar-frac", type=float, default=0.22)

    ap.add_argument("--max-iters", type=int, default=400)
    ap.add_argument("--eps", type=float, default=1e-7)
    ap.add_argument("--gauss", type=int, default=5)
    ap.add_argument("--min-cc", type=float, default=0.85)

    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    outdir = Path(args.outdir)
    out_un = outdir / "frames_unaligned"
    out_al = outdir / "frames_aligned"
    out_un.mkdir(parents=True, exist_ok=True)
    out_al.mkdir(parents=True, exist_ok=True)

    rois = load_rois(args.template_rois)

    tpl = imread_any(args.template_image)
    if tpl is None:
        raise SystemExit(f"Cannot read template image: {args.template_image}")

    H, W = tpl.shape[:2]
    tpl_gray = cv2.cvtColor(tpl, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    tpl_gray = cv2.GaussianBlur(tpl_gray, (5, 5), 0)

    mask = build_mask(
        W=W, H=H,
        rois=rois,
        icons=args.icons,
        roi_pad_px=args.roi_pad_px,
        left_bar_frac=args.left_bar_frac,
    )

    files = list_images(args.indir)
    if not files:
        raise SystemExit("No images found.")

    if args.mode == "random":
        random.seed(args.seed)
        random.shuffle(files)

    files = files[: args.count]

    idx = 0
    for f in files:
        name = Path(f).name
        img = imread_any(f)
        if img is None:
            print(f"{name}: SKIP (cannot read)")
            continue

        # Always store unaligned preview
        cv2.imwrite(str(out_un / f"{idx:04d}_{name}.png"), resize_to_width(img, args.frame_width))

        # Normalize to template size for ECC + for consistent warp output
        img_rs = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)

        img_gray = cv2.cvtColor(img_rs, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        img_gray = cv2.GaussianBlur(img_gray, (5, 5), 0)

        M, cc = ecc_align_affine(
            template_gray=tpl_gray,
            image_gray=img_gray,
            mask=mask,
            max_iters=args.max_iters,
            eps=args.eps,
            gauss=args.gauss,
        )

        if M is None or cc is None or cc < args.min_cc:
            print(f"{name}: SKIP align (ECC cc={cc})")
            idx += 1
            continue

        # CRITICAL: apply ECC warp with WARP_INVERSE_MAP
        flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
        aligned = cv2.warpAffine(
            img_rs,
            M,
            (W, H),
            flags=flags,
            borderMode=cv2.BORDER_REPLICATE,
        )

        cv2.imwrite(str(out_al / f"{idx:04d}_{name}.png"), resize_to_width(aligned, args.frame_width))
        print(f"{name}: OK ECC cc={cc:.4f}")
        idx += 1

    print("Saved frames:")
    print(f" - {out_un}")
    print(f" - {out_al}")


if __name__ == "__main__":
    main()

