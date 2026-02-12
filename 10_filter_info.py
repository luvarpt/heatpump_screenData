#!/usr/bin/env python3
import argparse, json, random, shutil
from pathlib import Path

import numpy as np
import cv2
from PIL import Image

try:
    import pillow_heif
    pillow_heif.register_heif_opener()
except Exception:
    pass

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".heif", ".heic"}

RECOMMENDED_ICONS = [
    "compressor_starts_and_runtime_icons_in_single_box_stable",
    "not_so_stable_3_phase_status_icon_with_boolean_icon_overlay",
    "tab_settings_bigger_box_stable_icon",
    "indoor_temperature_house_icon_with_boolean_icon_overlay_not_so_stable",
    "stable_icon_Internet_connectivity",
    "buffer_fire_stable_icon",
    "number_of_compresors_starts_stable_icon",
    "tab_all_four_icons_in_single_box_stable_icon",
]

def imread_any(path: Path):
    img = Image.open(path).convert("RGB")
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

def resize_to_width(bgr, target_w: int):
    h, w = bgr.shape[:2]
    if w == target_w:
        return bgr
    s = target_w / float(w)
    nh = int(round(h * s))
    return cv2.resize(bgr, (target_w, nh), interpolation=cv2.INTER_AREA)

def clamp(v, lo, hi):
    return max(lo, min(hi, v))

def crop(bgr, x, y, w, h):
    H, W = bgr.shape[:2]
    x = clamp(int(x), 0, W - 1)
    y = clamp(int(y), 0, H - 1)
    w = clamp(int(w), 1, W - x)
    h = clamp(int(h), 1, H - y)
    return bgr[y:y+h, x:x+w], (x, y, w, h)

def orb_create():
    return cv2.ORB_create(nfeatures=1500, scaleFactor=1.2, nlevels=8, edgeThreshold=15, fastThreshold=7)

def knn_ratio_matches(des1, des2, ratio=0.85):
    if des1 is None or des2 is None:
        return []
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    knn = bf.knnMatch(des1, des2, k=2)
    good = []
    for m, n in knn:
        if m.distance < ratio * n.distance:
            good.append(m)
    return good

def ransac_inliers(kp1, kp2, matches):
    if len(matches) < 10:
        return 0, None
    pts1 = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1,1,2)
    pts2 = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1,1,2)
    H, mask = cv2.findHomography(pts1, pts2, cv2.RANSAC, 5.0)
    if mask is None:
        return 0, None
    return int(mask.sum()), mask.ravel().astype(bool)

def icon_success(tpl_patch, img, expected_rp, orb, ratio, search_pad, min_inliers):
    # compute ORB on template patch
    g1 = cv2.cvtColor(tpl_patch, cv2.COLOR_BGR2GRAY)
    kp1, des1 = orb.detectAndCompute(g1, None)
    if des1 is None or kp1 is None or len(kp1) < 8:
        return False, 0

    x,y,w,h = expected_rp["x"], expected_rp["y"], expected_rp["w"], expected_rp["h"]
    pad_x = int(round((search_pad - 1.0) * w / 2.0))
    pad_y = int(round((search_pad - 1.0) * h / 2.0))
    sx, sy = x - pad_x, y - pad_y
    sw, sh = w + 2*pad_x, h + 2*pad_y

    win, _ = crop(img, sx, sy, sw, sh)
    g2 = cv2.cvtColor(win, cv2.COLOR_BGR2GRAY)
    kp2, des2 = orb.detectAndCompute(g2, None)
    if des2 is None or kp2 is None or len(kp2) < 8:
        return False, 0

    matches = knn_ratio_matches(des1, des2, ratio=ratio)
    inliers, _ = ransac_inliers(kp1, kp2, matches)
    return (inliers >= min_inliers), inliers

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--indir", type=Path, required=True)
    ap.add_argument("--template-image", type=Path, required=True)
    ap.add_argument("--template-rois", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--move", action="store_true")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--min-inliers", type=int, default=20)
    ap.add_argument("--search-pad", type=float, default=3.0)
    ap.add_argument("--ratio", type=float, default=0.85)
    ap.add_argument("--min-coverage", type=float, default=0.60)
    args = ap.parse_args()

    tpl = json.loads(args.template_rois.read_text(encoding="utf-8"))
    by_name = {f["name"]: f for f in tpl["fields"] if f["type"] == "icon"}

    # ensure icons exist
    icons = []
    for n in RECOMMENDED_ICONS:
        if n not in by_name:
            raise SystemExit(f"Missing icon in template JSON: {n}")
        icons.append((n, by_name[n]["roi_px"]))

    args.out.mkdir(parents=True, exist_ok=True)
    out_info = args.out / "hotovo_info"
    out_unknown = args.out / "unknown"
    out_debug = args.out / "_debug_filter_info"
    out_info.mkdir(parents=True, exist_ok=True)
    out_unknown.mkdir(parents=True, exist_ok=True)
    out_debug.mkdir(parents=True, exist_ok=True)

    tpl_bgr = resize_to_width(imread_any(args.template_image), args.width)

    # pre-crop template patches
    tpl_patches = {}
    for n, rp in icons:
        patch, _ = crop(tpl_bgr, rp["x"], rp["y"], rp["w"], rp["h"])
        tpl_patches[n] = patch

    orb = orb_create()

    imgs = [p for p in sorted(args.indir.rglob("*")) if p.suffix.lower() in IMG_EXT]
    if not imgs:
        raise SystemExit("No images found in indir")

    ok = 0
    for p in imgs:
        img = resize_to_width(imread_any(p), args.width)

        succ = 0
        inl_map = {}
        for n, rp in icons:
            s, inl = icon_success(tpl_patches[n], img, rp, orb, args.ratio, args.search_pad, args.min_inliers)
            inl_map[n] = inl
            if s:
                succ += 1

        coverage = succ / float(len(icons))
        is_info = coverage >= args.min_coverage

        target_dir = out_info if is_info else out_unknown
        if args.move:
            shutil.move(str(p), str(target_dir / p.name))
        else:
            shutil.copy2(str(p), str(target_dir / p.name))

        # one-line log
        tag = "INFO" if is_info else "unknown"
        print(f"{p.name} -> {tag} coverage={coverage:.2f} ok={succ}/{len(icons)} best_inliers={max(inl_map.values())}")

        ok += 1

    print("Hotovo.")
    print(f"- info: {out_info}")
    print(f"- unknown: {out_unknown}")
    print(f"Processed: {ok} images")

if __name__ == "__main__":
    main()

