#!/usr/bin/env python3
import argparse
import json
import cv2
import numpy as np
from pathlib import Path

# ----------------------------
# Utils
# ----------------------------

def load_image(p):
    img = cv2.imread(str(p), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"Cannot load image {p}")
    return img

def ensure_dir(p):
    p.mkdir(parents=True, exist_ok=True)

# ----------------------------
# ORB helpers
# ----------------------------

def orb_detect(img, max_kp=1200):
    orb = cv2.ORB_create(nfeatures=max_kp)
    kp, des = orb.detectAndCompute(img, None)
    return kp, des

def match_descriptors(des1, des2, ratio=0.85):
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    raw = bf.knnMatch(des1, des2, k=2)
    good = []
    for m, n in raw:
        if m.distance < ratio * n.distance:
            good.append(m)
    return good

def estimate_affine(src_pts, dst_pts):
    if len(src_pts) < 6:
        return None, None
    M, inliers = cv2.estimateAffinePartial2D(
        np.array(src_pts),
        np.array(dst_pts),
        method=cv2.RANSAC,
        ransacReprojThreshold=3.0,
        maxIters=5000,
        confidence=0.99
    )
    return M, inliers

# ----------------------------
# Main
# ----------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--template-image", required=True)
    ap.add_argument("--template-rois", required=True)
    ap.add_argument("--icons", nargs="+", required=True)
    ap.add_argument("--include", nargs="*", default=None)
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args()

    outdir = Path(args.outdir)
    ensure_dir(outdir)

    # Load template + image
    tpl_img = load_image(args.template_image)
    img = load_image(args.image)

    # Load ROIs
    with open(args.template_rois, "r") as f:
        tpl = json.load(f)

    all_fields = tpl["fields"]

    # Split namespaces
    icon_fields = {
        f["name"]: f
        for f in all_fields
        if f["type"] == "icon"
    }

    data_fields = [
        f for f in all_fields
        if f["type"] != "icon"
    ]

    if args.include:
        data_fields = [f for f in data_fields if f["name"] in args.include]

    print(f"Using {len(args.icons)} icon anchors")
    print(f"Debugging {len(data_fields)} data fields")

    # ORB on full images
    kp_tpl, des_tpl = orb_detect(tpl_img)
    kp_img, des_img = orb_detect(img)

    if des_tpl is None or des_img is None:
        raise RuntimeError("ORB failed")

    src_pts = []
    dst_pts = []

    used_icons = []

    for name in args.icons:
        if name not in icon_fields:
            print(f"[WARN] icon not found in template ROIs: {name}")
            continue

        roi = icon_fields[name]["roi_px"]
        x, y, w, h = roi

        tpl_crop = tpl_img[y:y+h, x:x+w]
        if tpl_crop.size == 0:
            continue

        kp_c, des_c = orb_detect(tpl_crop)
        if des_c is None:
            continue

        matches = match_descriptors(des_c, des_img)
        if len(matches) < 20:
            continue

        pts_tpl = []
        pts_img = []

        for m in matches:
            cx, cy = kp_c[m.queryIdx].pt
            ix, iy = kp_img[m.trainIdx].pt

            pts_tpl.append([x + cx, y + cy])
            pts_img.append([ix, iy])

        src_pts.extend(pts_tpl)
        dst_pts.extend(pts_img)
        used_icons.append(name)

    print(f"Collected {len(src_pts)} point pairs from icons:")
    for n in used_icons:
        print("  -", n)

    if len(src_pts) < 20:
        raise RuntimeError("Not enough anchor points")

    M, inl = estimate_affine(src_pts, dst_pts)
    if M is None:
        raise RuntimeError("Affine estimation failed")

    # Warp image
    h, w = tpl_img.shape[:2]
    aligned = cv2.warpAffine(img, M, (w, h))

    cv2.imwrite(str(outdir / "aligned.png"), aligned)

    # Debug data fields
    for f in data_fields:
        name = f["name"]
        x, y, w, h = f["roi_px"]
        crop = aligned[y:y+h, x:x+w]
        if crop.size == 0:
            continue
        cv2.imwrite(str(outdir / f"{name}.png"), crop)
        print(f"[FIELD] {name} -> saved crop")

    print("Done.")

if __name__ == "__main__":
    main()

