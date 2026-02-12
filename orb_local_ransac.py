#!/usr/bin/env python3
import argparse, json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

try:
    import pillow_heif
    pillow_heif.register_heif_opener()
except Exception:
    pass

def imread_any(path: Path):
    img = Image.open(path).convert("RGB")
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

def resize_to_width(bgr, target_w: int):
    h, w = bgr.shape[:2]
    if w == target_w:
        return bgr, 1.0
    s = target_w / float(w)
    nh = int(round(h * s))
    return cv2.resize(bgr, (target_w, nh), interpolation=cv2.INTER_AREA), s

def clamp(v, lo, hi): return max(lo, min(hi, v))

def crop(bgr, x, y, w, h):
    H, W = bgr.shape[:2]
    x = clamp(int(x), 0, W-1)
    y = clamp(int(y), 0, H-1)
    w = clamp(int(w), 1, W-x)
    h = clamp(int(h), 1, H-y)
    return bgr[y:y+h, x:x+w], (x,y,w,h)

def orb_create():
    return cv2.ORB_create(
        nfeatures=1200,
        scaleFactor=1.2,
        nlevels=8,
        edgeThreshold=15,
        fastThreshold=7
    )

def orb_detect(gray, orb):
    kp, des = orb.detectAndCompute(gray, None)
    return kp, des

def knn_ratio_matches(des1, des2, ratio=0.82):
    if des1 is None or des2 is None:
        return []
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    knn = bf.knnMatch(des1, des2, k=2)
    good = []
    for m, n in knn:
        if m.distance < ratio * n.distance:
            good.append(m)
    return good

def ransac_inliers(kp1, kp2, matches, min_inliers=10):
    if len(matches) < 8:
        return 0, None, None
    pts1 = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1,1,2)
    pts2 = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1,1,2)
    H, mask = cv2.findHomography(pts1, pts2, cv2.RANSAC, 5.0)
    if mask is None:
        return 0, None, None
    inliers = int(mask.sum())
    if inliers < min_inliers:
        return inliers, H, mask
    return inliers, H, mask

def draw_box(img, rect, color=(0,255,0), label=None):
    x,y,w,h = rect
    cv2.rectangle(img, (x,y), (x+w,y+h), color, 2)
    if label:
        cv2.putText(img, label, (x, max(14, y-6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--template-image", type=Path, required=True)
    ap.add_argument("--template-rois", type=Path, required=True)
    ap.add_argument("--test-images", type=Path, nargs="+", required=True)
    ap.add_argument("--only", nargs="*", default=None, help="Optional: only these icon names")
    ap.add_argument("--search-pad", type=float, default=2.0, help="Search window multiplier (2.0 = twice size around expected)")
    ap.add_argument("--ratio", type=float, default=0.82)
    ap.add_argument("--min-inliers", type=int, default=10)
    ap.add_argument("--out", type=Path, default=Path("./orb_out"))
    args = ap.parse_args()

    tpl_json = json.loads(args.template_rois.read_text(encoding="utf-8"))
    tpl_w = int(tpl_json["normalized_size"]["w"])
    icons = [f for f in tpl_json["fields"] if f["type"] == "icon"]
    if args.only:
        allow = set(args.only)
        icons = [f for f in icons if f["name"] in allow]

    if not icons:
        raise SystemExit("No icon fields selected.")

    args.out.mkdir(parents=True, exist_ok=True)
    vis_dir = args.out / "_vis"
    vis_dir.mkdir(parents=True, exist_ok=True)

    tpl_bgr0 = imread_any(args.template_image)
    tpl_bgr, _ = resize_to_width(tpl_bgr0, tpl_w)

    orb = orb_create()

    # Precompute ORB for template icon patches
    tpl_icons = []
    for f in icons:
        rp = f["roi_px"]
        patch, _ = crop(tpl_bgr, rp["x"], rp["y"], rp["w"], rp["h"])
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
        kp, des = orb_detect(gray, orb)
        tpl_icons.append((f["name"], rp, patch, kp, des))

    print(f"Template icons: {len(tpl_icons)} (width normalized to {tpl_w})")

    for img_path in args.test_images:
        img0 = imread_any(img_path)
        img, _ = resize_to_width(img0, tpl_w)
        H, W = img.shape[:2]

        report = []
        overlay = img.copy()

        for name, rp, patch, kp1, des1 in tpl_icons:
            # Build search window around expected position
            x, y, w, h = rp["x"], rp["y"], rp["w"], rp["h"]
            pad_x = int(round((args.search_pad - 1.0) * w / 2.0))
            pad_y = int(round((args.search_pad - 1.0) * h / 2.0))
            sx = x - pad_x
            sy = y - pad_y
            sw = w + 2*pad_x
            sh = h + 2*pad_y

            search, (sx,sy,sw,sh) = crop(img, sx, sy, sw, sh)
            search_gray = cv2.cvtColor(search, cv2.COLOR_BGR2GRAY)
            kp2, des2 = orb_detect(search_gray, orb)

            matches = knn_ratio_matches(des1, des2, ratio=args.ratio)
            inl, Hm, mask = ransac_inliers(kp1, kp2, matches, min_inliers=args.min_inliers)

            report.append((name, len(kp1) if kp1 else 0, len(kp2) if kp2 else 0, len(matches), inl))

            # visualize: expected box + search box
            draw_box(overlay, (x,y,w,h), color=(0,255,0), label=name)
            draw_box(overlay, (sx,sy,sw,sh), color=(255,200,0), label=None)

            # if good enough, estimate where icon landed (rough): use median of inlier matched kp2 points
            if mask is not None and inl >= args.min_inliers:
                inlier_matches = [m for m, keep in zip(matches, mask.ravel().tolist()) if keep]
                pts = np.float32([kp2[m.trainIdx].pt for m in inlier_matches])
                if len(pts) > 0:
                    cx, cy = np.median(pts[:,0]), np.median(pts[:,1])
                    # mark in overlay in absolute coords
                    cv2.circle(overlay, (int(sx+cx), int(sy+cy)), 6, (0,0,255), 2)

        # print concise report
        print(f"\n=== {img_path.name} ===")
        print("name\tkp_tpl\tkp_win\tmatches\tinliers")
        for row in report:
            print(f"{row[0]}\t{row[1]}\t{row[2]}\t{row[3]}\t{row[4]}")

        cv2.imwrite(str(vis_dir / f"{img_path.stem}_overlay.png"), overlay)

if __name__ == "__main__":
    main()

