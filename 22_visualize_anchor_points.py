#!/usr/bin/env python3
import argparse
import json
import os
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import cv2
import numpy as np


@dataclass
class Roi:
    name: str
    x: int
    y: int
    w: int
    h: int
    field_type: str


def load_rois(path: str) -> Tuple[Dict[str, Roi], Tuple[int, int]]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    norm = data.get("normalized_size")
    if not norm or "w" not in norm or "h" not in norm:
        raise ValueError(f"{path}: missing normalized_size {{w,h}}")

    norm_w, norm_h = int(norm["w"]), int(norm["h"])

    fields = data.get("fields")
    if not isinstance(fields, list):
        raise ValueError(f"{path}: expected top-level 'fields' list")

    out: Dict[str, Roi] = {}
    for it in fields:
        name = it.get("name")
        roi_px = it.get("roi_px")
        ftype = it.get("type", "unknown")
        if not name or not roi_px:
            continue
        # roi_px may be dict {x,y,w,h}
        x = int(roi_px["x"])
        y = int(roi_px["y"])
        w = int(roi_px["w"])
        h = int(roi_px["h"])
        out[name] = Roi(name=name, x=x, y=y, w=w, h=h, field_type=ftype)

    return out, (norm_w, norm_h)


def resize_to(img: np.ndarray, size_wh: Tuple[int, int]) -> np.ndarray:
    w, h = size_wh
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)


def draw_marker(img: np.ndarray, pt: Tuple[int, int], label: str) -> None:
    x, y = pt
    # black circle with white border for contrast
    cv2.circle(img, (x, y), 10, (0, 0, 0), thickness=3, lineType=cv2.LINE_AA)
    cv2.circle(img, (x, y), 10, (255, 255, 255), thickness=1, lineType=cv2.LINE_AA)
    # label in yellow with black outline
    cv2.putText(img, label, (x + 12, y - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, label, (x + 12, y - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)


def match_icon_center(template_work: np.ndarray, image_work: np.ndarray, roi: Roi, search_pad: float = 2.0) -> Optional[Tuple[int, int, float]]:
    """
    Debug matching: template matching (TM_CCOEFF_NORMED).
    Searches in a padded window around the expected ROI location.
    Returns center + score.
    """
    tpl_patch = template_work[roi.y:roi.y + roi.h, roi.x:roi.x + roi.w]
    if tpl_patch.size == 0:
        return None

    H, W = image_work.shape[:2]

    pad_x = int(roi.w * search_pad)
    pad_y = int(roi.h * search_pad)

    x0 = max(0, roi.x - pad_x)
    y0 = max(0, roi.y - pad_y)
    x1 = min(W, roi.x + roi.w + pad_x)
    y1 = min(H, roi.y + roi.h + pad_y)

    win = image_work[y0:y1, x0:x1]
    if win.shape[0] < roi.h or win.shape[1] < roi.w:
        return None

    # Use grayscale for matching robustness
    tpl_g = cv2.cvtColor(tpl_patch, cv2.COLOR_BGR2GRAY)
    win_g = cv2.cvtColor(win, cv2.COLOR_BGR2GRAY)

    res = cv2.matchTemplate(win_g, tpl_g, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(res)

    cx = x0 + max_loc[0] + roi.w // 2
    cy = y0 + max_loc[1] + roi.h // 2
    return (cx, cy, float(max_val))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--template-image", required=True)
    ap.add_argument("--template-rois", required=True, help="icons_only.json (with normalized_size)")
    ap.add_argument("--image", required=True)
    ap.add_argument("--icons", nargs="+", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--search-pad", type=float, default=2.0, help="window pad multiplier around expected ROI")
    ap.add_argument("--min-score", type=float, default=0.60, help="min matchTemplate score to accept (debug)")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    rois, norm_wh = load_rois(args.template_rois)

    tpl = cv2.imread(args.template_image, cv2.IMREAD_COLOR)
    img = cv2.imread(args.image, cv2.IMREAD_COLOR)
    if tpl is None:
        raise RuntimeError(f"Cannot read template image: {args.template_image}")
    if img is None:
        raise RuntimeError(f"Cannot read image: {args.image}")

    # Critical: work in normalized space (same as ROI coords)
    tpl_w = resize_to(tpl, norm_wh)
    img_w = resize_to(img, norm_wh)

    tpl_out = tpl_w.copy()
    img_out = img_w.copy()

    kept = []
    for idx, name in enumerate(args.icons, start=1):
        r = rois.get(name)
        if not r:
            print(f"[WARN] missing ROI for icon: {name}")
            continue

        # draw expected center on template
        exp_c = (r.x + r.w // 2, r.y + r.h // 2)
        draw_marker(tpl_out, exp_c, str(idx))

        found = match_icon_center(tpl_w, img_w, r, search_pad=args.search_pad)
        if not found:
            print(f"[SKIP] {name}: no match")
            continue
        cx, cy, score = found
        if score < args.min_score:
            print(f"[SKIP] {name}: low score {score:.3f}")
            continue

        draw_marker(img_out, (cx, cy), str(idx))
        kept.append((name, score, cx, cy))

    cv2.imwrite(os.path.join(args.outdir, "template_anchors_norm.png"), tpl_out)
    cv2.imwrite(os.path.join(args.outdir, "image_anchors_norm.png"), img_out)

    # also dump summary
    with open(os.path.join(args.outdir, "anchors_found.txt"), "w", encoding="utf-8") as f:
        for name, score, cx, cy in kept:
            f.write(f"{name}\tscore={score:.3f}\tcx={cx}\tcy={cy}\n")

    print("Saved:")
    print(f" - {os.path.join(args.outdir, 'template_anchors_norm.png')}")
    print(f" - {os.path.join(args.outdir, 'image_anchors_norm.png')}")
    print(f" - {os.path.join(args.outdir, 'anchors_found.txt')}")


if __name__ == "__main__":
    main()

