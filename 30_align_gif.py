#!/usr/bin/env python3
# 30_align_gif.py
#
# Build preview frames for GIF/video:
# - frames_unaligned: resized originals
# - frames_aligned: resized images warped to template using ORB matches + ROI-filtered anchors
#
# IMPORTANT: This uses GLOBAL ORB on whole images, then filters matches by template ROI icons.
# This matches how your working align scripts behave.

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

    def contains(self, px: float, py: float) -> bool:
        return (self.x <= px < self.x + self.w) and (self.y <= py < self.y + self.h)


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

        # Accept dict {"x","y","w","h"} or list [x,y,w,h]
        if isinstance(roi, dict):
            x, y, w, h = roi["x"], roi["y"], roi["w"], roi["h"]
        else:
            x, y, w, h = roi

        out[name] = Roi(name=str(name), x=int(x), y=int(y), w=int(w), h=int(h), type=str(ftype))

    return out


def imread_any(path: str) -> Optional[np.ndarray]:
    # NOTE: OpenCV may not read HEIF/HEIC unless built with support.
    # In your pipeline you already have JPGs, so OK.
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    return img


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


def orb_detect(gray: np.ndarray, nfeatures: int = 2000):
    orb = cv2.ORB_create(nfeatures=nfeatures)
    kp, des = orb.detectAndCompute(gray, None)
    return kp, des


def match_orb(des1, des2, ratio: float = 0.85):
    if des1 is None or des2 is None:
        return []
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    knn = bf.knnMatch(des1, des2, k=2)
    good = []
    for m, n in knn:
        if m.distance < ratio * n.distance:
            good.append(m)
    return good


def ensure_affine_matrix(M) -> Optional[np.ndarray]:
    if M is None:
        return None
    M = np.asarray(M)
    if M.shape != (2, 3):
        return None
    if M.dtype not in (np.float32, np.float64):
        M = M.astype(np.float32)
    return M


def estimate_affine_ransac(img_pts: np.ndarray, tpl_pts: np.ndarray):
    # src=image, dst=template
    M, inliers = cv2.estimateAffinePartial2D(
        img_pts, tpl_pts,
        method=cv2.RANSAC,
        ransacReprojThreshold=3.0,
        maxIters=5000,
        confidence=0.99,
        refineIters=10,
    )
    return M, inliers


def assign_matches_to_icons(
    kp_tpl, kp_img, matches, icon_rois: List[Roi]
) -> Tuple[List[Tuple[float, float]], List[Tuple[float, float]], Dict[str, int]]:
    """
    For every ORB match:
      - take template keypoint pt
      - if it lies inside one of icon_rois -> keep as anchor pair
    Returns:
      tpl_pts, img_pts, counts_per_icon
    """
    tpl_pts: List[Tuple[float, float]] = []
    img_pts: List[Tuple[float, float]] = []
    counts = {r.name: 0 for r in icon_rois}

    for m in matches:
        tpt = kp_tpl[m.queryIdx].pt
        ipt = kp_img[m.trainIdx].pt

        hit = None
        for r in icon_rois:
            if r.contains(tpt[0], tpt[1]):
                hit = r
                break
        if hit is None:
            continue

        tpl_pts.append((tpt[0], tpt[1]))
        img_pts.append((ipt[0], ipt[1]))
        counts[hit.name] += 1

    return tpl_pts, img_pts, counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--indir", required=True)
    ap.add_argument("--template-image", required=True)
    ap.add_argument("--template-rois", required=True)
    ap.add_argument("--icons", nargs="+", required=True)
    ap.add_argument("--mode", choices=["sorted", "random"], default="sorted")
    ap.add_argument("--count", type=int, default=40)
    ap.add_argument("--frame-width", type=int, default=320)
    ap.add_argument("--ratio", type=float, default=0.85)
    ap.add_argument("--min-total-pairs", type=int, default=120)
    ap.add_argument("--min-per-icon", type=int, default=8, help="warn/diagnose if icon has less pairs; not a hard filter")
    ap.add_argument("--nfeatures", type=int, default=2000)
    ap.add_argument("--outdir", default="gif_frames")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    outdir = Path(args.outdir)
    out_un = outdir / "frames_unaligned"
    out_al = outdir / "frames_aligned"
    out_un.mkdir(parents=True, exist_ok=True)
    out_al.mkdir(parents=True, exist_ok=True)

    rois = load_rois(args.template_rois)

    icon_rois: List[Roi] = []
    missing = []
    for n in args.icons:
        if n not in rois:
            missing.append(n)
        else:
            icon_rois.append(rois[n])

    if missing:
        print("[WARN] Missing icons in template_rois:", ", ".join(missing))

    tpl_img = imread_any(args.template_image)
    if tpl_img is None:
        raise SystemExit(f"Cannot read template image: {args.template_image}")

    tpl_gray = cv2.cvtColor(tpl_img, cv2.COLOR_BGR2GRAY)
    kp_tpl, des_tpl = orb_detect(tpl_gray, nfeatures=args.nfeatures)
    if des_tpl is None or len(kp_tpl) < 50:
        raise SystemExit("Template ORB has too few keypoints; template image/quality issue?")

    files = list_images(args.indir)
    if not files:
        raise SystemExit("No images found.")

    if args.mode == "random":
        random.seed(args.seed)
        random.shuffle(files)

    files = files[: args.count]

    idx_out = 0
    for f in files:
        name = Path(f).name
        img = imread_any(f)
        if img is None:
            print(f"{name}: SKIP (cannot read)")
            continue

        # always save unaligned frame
        un = resize_to_width(img, args.frame_width)
        cv2.imwrite(str(out_un / f"{idx_out:04d}_{name}.png"), un)

        img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        kp_img, des_img = orb_detect(img_gray, nfeatures=args.nfeatures)
        if des_img is None or len(kp_img) < 50:
            print(f"{name}: SKIP align (too few keypoints in image)")
            idx_out += 1
            continue

        good = match_orb(des_tpl, des_img, ratio=args.ratio)
        if len(good) < args.min_total_pairs:
            print(f"{name}: SKIP align (global matches={len(good)} < {args.min_total_pairs})")
            idx_out += 1
            continue

        tpl_pts, img_pts, per_icon = assign_matches_to_icons(kp_tpl, kp_img, good, icon_rois)

        total_pairs = len(tpl_pts)
        if total_pairs < args.min_total_pairs:
            # print diagnostics per icon (helps you see if we’re only matching tabs etc.)
            used_icons = sum(1 for k, v in per_icon.items() if v > 0)
            best = max(per_icon.values()) if per_icon else 0
            print(f"{name}: SKIP align (pairs={total_pairs} icons_used={used_icons} best_icon_pairs={best})")
            idx_out += 1
            continue

        img_pts_np = np.array(img_pts, dtype=np.float32)
        tpl_pts_np = np.array(tpl_pts, dtype=np.float32)

        M, inliers = estimate_affine_ransac(img_pts_np, tpl_pts_np)
        M = ensure_affine_matrix(M)
        if M is None:
            print(f"{name}: SKIP align (bad affine matrix)")
            idx_out += 1
            continue

        aligned = cv2.warpAffine(img, M, (tpl_img.shape[1], tpl_img.shape[0]), flags=cv2.INTER_LINEAR)
        aligned_small = resize_to_width(aligned, args.frame_width)
        cv2.imwrite(str(out_al / f"{idx_out:04d}_{name}.png"), aligned_small)

        inl = int(inliers.sum()) if inliers is not None else -1
        weak = [k for k, v in per_icon.items() if v < args.min_per_icon]
        if weak:
            print(f"{name}: OK align pairs={total_pairs} inliers={inl} (weak_icons={len(weak)})")
        else:
            print(f"{name}: OK align pairs={total_pairs} inliers={inl}")

        idx_out += 1

    print("Saved frames:")
    print(f" - {out_un}")
    print(f" - {out_al}")


if __name__ == "__main__":
    main()

