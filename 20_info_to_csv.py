#!/usr/bin/env python3
import argparse, json, re, csv, shutil
from pathlib import Path

import numpy as np
import cv2
from PIL import Image

try:
    import pillow_heif
    pillow_heif.register_heif_opener()
except Exception:
    pass

try:
    import pytesseract
except Exception:
    pytesseract = None

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".heif", ".heic"}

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
    return bgr[y:y+h, x:x+w]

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

def gather_pairs_for_icon(tpl_patch, img, rp, orb, ratio, search_pad, min_inliers):
    g1 = cv2.cvtColor(tpl_patch, cv2.COLOR_BGR2GRAY)
    kp1, des1 = orb.detectAndCompute(g1, None)
    if des1 is None or kp1 is None or len(kp1) < 8:
        return None

    x,y,w,h = rp["x"], rp["y"], rp["w"], rp["h"]
    pad_x = int(round((search_pad - 1.0) * w / 2.0))
    pad_y = int(round((search_pad - 1.0) * h / 2.0))
    sx, sy = x - pad_x, y - pad_y
    sw, sh = w + 2*pad_x, h + 2*pad_y

    win = crop(img, sx, sy, sw, sh)
    g2 = cv2.cvtColor(win, cv2.COLOR_BGR2GRAY)
    kp2, des2 = orb.detectAndCompute(g2, None)
    if des2 is None or kp2 is None or len(kp2) < 8:
        return None

    matches = knn_ratio_matches(des1, des2, ratio=ratio)
    inliers, mask = ransac_inliers(kp1, kp2, matches)
    if mask is None or inliers < min_inliers:
        return None

    in_m = [m for m, keep in zip(matches, mask) if keep]
    in1 = np.float32([kp1[m.queryIdx].pt for m in in_m]) + np.array([[x,y]], dtype=np.float32)
    in2 = np.float32([kp2[m.trainIdx].pt for m in in_m]) + np.array([[sx,sy]], dtype=np.float32)
    return in1, in2, inliers

def estimate_affine(src_pts, dst_pts):
    M, inl = cv2.estimateAffinePartial2D(src_pts, dst_pts, method=cv2.RANSAC, ransacReprojThreshold=5.0)
    return M, inl

def rect_affine(M, x, y, w, h):
    pts = np.float32([[x,y],[x+w,y],[x,y+h],[x+w,y+h]]).reshape(-1,1,2)
    t = cv2.transform(pts, M).reshape(-1,2)
    xs, ys = t[:,0], t[:,1]
    x2, y2 = int(np.floor(xs.min())), int(np.floor(ys.min()))
    x3, y3 = int(np.ceil(xs.max())), int(np.ceil(ys.max()))
    return x2, y2, max(1, x3-x2), max(1, y3-y2)

def ocr_number(bgr, kind):
    if pytesseract is None:
        raise RuntimeError("pytesseract not installed. Install python package + system tesseract, or switch backend.")
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    g = cv2.GaussianBlur(g, (3,3), 0)
    _, th = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    config = "--psm 7 -c tessedit_char_whitelist=0123456789.-"
    txt = pytesseract.image_to_string(th, config=config).strip()
    txt = txt.replace(",", ".")
    m = re.search(r"-?\d+(\.\d+)?", txt)
    if not m:
        return None
    s = m.group(0)
    try:
        if kind == "int":
            return int(float(s))
        return float(s)
    except Exception:
        return None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--indir", type=Path, required=True)   # hotovo_info
    ap.add_argument("--template-image", type=Path, required=True)
    ap.add_argument("--template-rois", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--width", type=int, default=1280)

    ap.add_argument("--icons", nargs="+", required=True)  # use recommended icons
    ap.add_argument("--search-pad", type=float, default=3.0)
    ap.add_argument("--ratio", type=float, default=0.85)
    ap.add_argument("--min-inliers", type=int, default=20)
    ap.add_argument("--min-total-pairs", type=int, default=120)

    ap.add_argument("--move-processed-to", type=Path, default=None)  # e.g. ./triedene/hotovo_info_done
    args = ap.parse_args()

    tpl = json.loads(args.template_rois.read_text(encoding="utf-8"))
    tpl_w = int(tpl["normalized_size"]["w"])
    if args.width:
        tpl_w = args.width

    fields = tpl["fields"]
    by_name = {f["name"]: f for f in fields}

    # load template
    tpl_bgr, _ = resize_to_width(imread_any(args.template_image), tpl_w)

    # pre-crop icon patches
    icon_patches = []
    for n in args.icons:
        rp = by_name[n]["roi_px"]
        patch = crop(tpl_bgr, rp["x"], rp["y"], rp["w"], rp["h"])
        icon_patches.append((n, rp, patch))

    orb = orb_create()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    # choose which fields to export: numbers + bools (skip icons)
    export_fields = [f for f in fields if f["type"] in ("int","float","bool_dot","enum_hc_mode")]

    # csv header
    header = ["filename", "timestamp_utc"] + [f["name"] for f in export_fields] + ["align_pairs", "align_ok"]
    rows = []

    imgs = [p for p in sorted(args.indir.rglob("*")) if p.suffix.lower() in IMG_EXT]
    if not imgs:
        raise SystemExit("No images found in indir")

    for p in imgs:
        # timestamp from filename or EXIF later; for now just filename
        ts = p.stem

        img0 = imread_any(p)
        img, _ = resize_to_width(img0, tpl_w)

        all_src = []
        all_dst = []
        used = 0
        for _, rp, patch in icon_patches:
            res = gather_pairs_for_icon(patch, img, rp, orb, args.ratio, args.search_pad, args.min_inliers)
            if res is None:
                continue
            in1, in2, _ = res
            all_src.append(in1)
            all_dst.append(in2)
            used += 1

        if not all_src:
            print(f"{p.name}: SKIP (no icon pairs)")
            continue

        src = np.vstack(all_src)
        dst = np.vstack(all_dst)

        if len(src) < args.min_total_pairs:
            print(f"{p.name}: SKIP (too few pairs {len(src)})")
            continue

        M, inl = estimate_affine(src, dst)
        if M is None:
            print(f"{p.name}: SKIP (affine failed)")
            continue

        # extract values
        values = {}
        suspicious = False

        for f in export_fields:
            rp = f["roi_px"]
            tx, ty, tw, th = rect_affine(M, rp["x"], rp["y"], rp["w"], rp["h"])
            patch = crop(img, tx, ty, tw, th)

            if f["type"] == "int":
                v = ocr_number(patch, "int")
                values[f["name"]] = v
            elif f["type"] == "float":
                v = ocr_number(patch, "float")
                values[f["name"]] = v
            elif f["type"] == "bool_dot":
                # simple green dot detection (HSV)
                hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
                # broad green range
                mask = cv2.inRange(hsv, (35, 40, 40), (95, 255, 255))
                ratio = float(np.count_nonzero(mask)) / float(mask.size)
                values[f["name"]] = (ratio > 0.02)
            elif f["type"] == "enum_hc_mode":
                # placeholder: later
                values[f["name"]] = None

        # basic validation example: require starts + runtime to be not None if those fields exist
        # (adjust names to your real field set)
        # if values.get("compressor_starts") is None: suspicious = True

        row = [p.name, ts] + [values.get(f["name"]) for f in export_fields] + [len(src), True]
        rows.append(row)

        if args.move_processed_to:
            args.move_processed_to.mkdir(parents=True, exist_ok=True)
            shutil.move(str(p), str(args.move_processed_to / p.name))

        print(f"{p.name}: OK pairs={len(src)} icons_used={used}")

    # write CSV
    with args.out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)

    print(f"CSV saved: {args.out} rows={len(rows)}")

if __name__ == "__main__":
    main()

