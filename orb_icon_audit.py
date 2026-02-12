#!/usr/bin/env python3
import argparse
import json
import random
import math
from pathlib import Path

import numpy as np
import cv2
from PIL import Image

# Optional HEIF/HEIC support via pillow-heif
try:
    import pillow_heif
    pillow_heif.register_heif_opener()
except Exception:
    pass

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


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def crop(bgr, x, y, w, h):
    H, W = bgr.shape[:2]
    x = clamp(int(x), 0, W - 1)
    y = clamp(int(y), 0, H - 1)
    w = clamp(int(w), 1, W - x)
    h = clamp(int(h), 1, H - y)
    return bgr[y:y + h, x:x + w], (x, y, w, h)


def orb_create():
    # ORB tuned for UI icons + moire/noise
    return cv2.ORB_create(
        nfeatures=1500,
        scaleFactor=1.2,
        nlevels=8,
        edgeThreshold=15,
        fastThreshold=7,
    )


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
    # Homography RANSAC for "icon patch" -> "search window"
    if len(matches) < 10:
        return 0, None
    pts1 = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    pts2 = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
    H, mask = cv2.findHomography(pts1, pts2, cv2.RANSAC, 5.0)
    if mask is None:
        return 0, None
    inliers = int(mask.sum())
    return inliers, mask.ravel().astype(bool)


def audit_icon_on_image(tpl_patch_bgr, img_bgr, expected_rp, search_pad, orb, ratio, min_inliers):
    """
    Returns dict with kp counts, matches, inliers, and centroid (absolute coords) if success.
    """
    g1 = cv2.cvtColor(tpl_patch_bgr, cv2.COLOR_BGR2GRAY)
    kp1, des1 = orb.detectAndCompute(g1, None)
    if des1 is None or kp1 is None or len(kp1) < 8:
        return None

    x, y, w, h = expected_rp["x"], expected_rp["y"], expected_rp["w"], expected_rp["h"]
    pad_x = int(round((search_pad - 1.0) * w / 2.0))
    pad_y = int(round((search_pad - 1.0) * h / 2.0))
    sx, sy = x - pad_x, y - pad_y
    sw, sh = w + 2 * pad_x, h + 2 * pad_y

    win, (sx, sy, sw, sh) = crop(img_bgr, sx, sy, sw, sh)
    g2 = cv2.cvtColor(win, cv2.COLOR_BGR2GRAY)
    kp2, des2 = orb.detectAndCompute(g2, None)

    if des2 is None or kp2 is None or len(kp2) < 8:
        return {
            "kp_tpl": len(kp1),
            "kp_win": 0,
            "matches": 0,
            "inliers": 0,
            "success": False,
            "cx": None,
            "cy": None,
        }

    matches = knn_ratio_matches(des1, des2, ratio=ratio)
    inliers, mask = ransac_inliers(kp1, kp2, matches)

    cx = cy = None
    success = inliers >= min_inliers

    if mask is not None and success:
        pts = np.float32([kp2[m.trainIdx].pt for m, keep in zip(matches, mask) if keep])
        if len(pts) > 0:
            mx, my = np.median(pts[:, 0]), np.median(pts[:, 1])
            cx, cy = float(sx + mx), float(sy + my)

    return {
        "kp_tpl": len(kp1),
        "kp_win": len(kp2),
        "matches": len(matches),
        "inliers": int(inliers),
        "success": bool(success),
        "cx": cx,
        "cy": cy,
    }


def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--template-image", type=Path, required=True)
    ap.add_argument("--template-rois", type=Path, required=True)
    ap.add_argument("--indir", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("./orb_audit_out"))

    ap.add_argument("--sample", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)

    ap.add_argument("--only", nargs="*", default=None,
                    help="Optional list of icon field names to audit (otherwise all type=icon).")

    ap.add_argument("--search-pad", type=float, default=3.0)
    ap.add_argument("--ratio", type=float, default=0.85)

    ap.add_argument("--min-inliers", type=int, default=20)

    # coverage filter on image-level
    ap.add_argument("--min-image-coverage", type=float, default=0.60,
                    help="Keep image for audit only if >= this fraction of audited icons succeed.")

    # icon-level filter (after image filter)
    ap.add_argument("--min-success-rate", type=float, default=0.60,
                    help="Keep icon as 'good' only if it succeeds in >= this fraction of kept images.")

    ap.add_argument("--recommend", type=int, default=8,
                    help="How many icons to recommend for final alignment.")
    args = ap.parse_args()

    tpl = json.loads(args.template_rois.read_text(encoding="utf-8"))
    tpl_w = int(tpl["normalized_size"]["w"])
    all_fields = tpl["fields"]

    icons = [f for f in all_fields if f["type"] == "icon"]
    if args.only:
        allow = set(args.only)
        icons = [f for f in icons if f["name"] in allow]

    if not icons:
        raise SystemExit("No icons to audit. Check --only names or template JSON.")

    args.out.mkdir(parents=True, exist_ok=True)

    img_paths = [p for p in sorted(args.indir.rglob("*")) if p.suffix.lower() in IMG_EXT]
    if not img_paths:
        raise SystemExit("No images found in indir.")

    random.seed(args.seed)
    sample_paths = img_paths if len(img_paths) <= args.sample else random.sample(img_paths, args.sample)

    tpl_bgr0 = imread_any(args.template_image)
    tpl_bgr, _ = resize_to_width(tpl_bgr0, tpl_w)

    # Pre-crop template patches
    tpl_patches = {}
    expected = {}
    for f in icons:
        rp = f["roi_px"]
        patch, _ = crop(tpl_bgr, rp["x"], rp["y"], rp["w"], rp["h"])
        tpl_patches[f["name"]] = patch
        expected[f["name"]] = rp

    orb = orb_create()

    # Per-icon results, but only for images that pass coverage filter
    per_icon_results = {name: [] for name in tpl_patches.keys()}
    kept_images = []
    dropped_images = []

    for p in sample_paths:
        img0 = imread_any(p)
        img, _ = resize_to_width(img0, tpl_w)

        # evaluate coverage on this image
        per_img = {}
        success_count = 0
        for name in tpl_patches.keys():
            res = audit_icon_on_image(
                tpl_patches[name], img, expected[name],
                search_pad=args.search_pad, orb=orb,
                ratio=args.ratio, min_inliers=args.min_inliers
            )
            if res is None:
                res = {"success": False, "inliers": 0, "matches": 0, "kp_tpl": 0, "kp_win": 0, "cx": None, "cy": None}
            per_img[name] = res
            if res["success"]:
                success_count += 1

        coverage = success_count / float(len(tpl_patches))
        if coverage < args.min_image_coverage:
            dropped_images.append((p.name, coverage))
            continue

        kept_images.append((p.name, coverage))
        for name, res in per_img.items():
            res2 = dict(res)
            res2["image"] = p.name
            res2["coverage"] = coverage
            per_icon_results[name].append(res2)

    if len(kept_images) == 0:
        raise SystemExit(
            "No images passed coverage filter. "
            "Try lowering --min-image-coverage or using a smaller --only set of stable icons."
        )

    # Summarize per icon on kept images
    rows = []
    for name, results in per_icon_results.items():
        n = len(results)
        if n == 0:
            continue

        succ = np.array([1 if r["success"] else 0 for r in results], dtype=np.int32)
        success_rate = float(succ.mean())
        inliers = np.array([r["inliers"] for r in results], dtype=np.int32)

        med_inl = float(np.median(inliers))
        p90_inl = float(np.percentile(inliers, 90))

        # centroid stability for successful only
        cxs = [r["cx"] for r in results if r["cx"] is not None and r["success"]]
        cys = [r["cy"] for r in results if r["cy"] is not None and r["success"]]
        cx_std = float(np.std(np.array(cxs))) if len(cxs) >= 3 else None
        cy_std = float(np.std(np.array(cys))) if len(cys) >= 3 else None

        rp = expected[name]
        ex = rp["x"] + rp["w"] / 2.0
        ey = rp["y"] + rp["h"] / 2.0

        rows.append({
            "name": name,
            "kept_images": len(kept_images),
            "success_rate": success_rate,
            "median_inliers": med_inl,
            "p90_inliers": p90_inl,
            "cx_std": cx_std,
            "cy_std": cy_std,
            "expected_cx": ex,
            "expected_cy": ey,
            "w": rp["w"],
            "h": rp["h"],
        })

    # Save CSV
    csv_path = args.out / "icon_audit.csv"
    with csv_path.open("w", encoding="utf-8") as f:
        f.write("name,kept_images,success_rate,median_inliers,p90_inliers,cx_std,cy_std,expected_cx,expected_cy,w,h\n")
        for r in sorted(rows, key=lambda x: (-x["success_rate"], -x["median_inliers"])):
            cx_std = "" if r["cx_std"] is None else f"{r['cx_std']:.2f}"
            cy_std = "" if r["cy_std"] is None else f"{r['cy_std']:.2f}"
            
            f.write(
                f"{r['name']},{r['kept_images']},{r['success_rate']:.3f},{r['median_inliers']:.1f},"
                f"{r['p90_inliers']:.1f},{cx_std},{cy_std},"
                f"{r['expected_cx']:.1f},{r['expected_cy']:.1f},{r['w']},{r['h']}\n"
            )

    # Save kept/dropped image lists
    (args.out / "kept_images.txt").write_text(
        "\n".join([f"{n}\t{c:.3f}" for n, c in sorted(kept_images)]),
        encoding="utf-8",
    )
    (args.out / "dropped_images.txt").write_text(
        "\n".join([f"{n}\t{c:.3f}" for n, c in sorted(dropped_images)]),
        encoding="utf-8",
    )

    # Filter good icons by icon success_rate
    good = [r for r in rows if r["success_rate"] >= args.min_success_rate]
    if not good:
        raise SystemExit(
            "No icons passed icon success-rate filter. "
            "Lower --min-success-rate or lower --min-inliers."
        )

    # Recommend subset for alignment with spatial coverage
    good_sorted = sorted(good, key=lambda x: (x["success_rate"], x["median_inliers"]), reverse=True)
    chosen = [good_sorted[0]]
    remaining = good_sorted[1:]

    while len(chosen) < min(args.recommend, len(good_sorted)):
        best = None
        best_score = -1.0
        for cand in remaining:
            dmin = min(
                dist((cand["expected_cx"], cand["expected_cy"]), (c["expected_cx"], c["expected_cy"]))
                for c in chosen
            )
            # quality * coverage
            q = cand["success_rate"] * (1.0 + cand["median_inliers"] / 200.0)
            score = q * (1.0 + dmin / 500.0)
            if score > best_score:
                best_score = score
                best = cand
        chosen.append(best)
        remaining = [r for r in remaining if r["name"] != best["name"]]

    rec = {
        "template": str(args.template_rois),
        "template_image": str(args.template_image),
        "sample": args.sample,
        "seed": args.seed,
        "min_inliers": args.min_inliers,
        "min_image_coverage": args.min_image_coverage,
        "min_success_rate": args.min_success_rate,
        "kept_images": [n for n, _ in kept_images],
        "dropped_images": [n for n, _ in dropped_images],
        "recommended_icons": [c["name"] for c in chosen],
    }
    (args.out / "icon_audit_best.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")

    print(f"Kept images: {len(kept_images)} / {len(sample_paths)}  (coverage >= {args.min_image_coverage:.2f})")
    print(f"Saved: {csv_path}")
    print(f"Saved: {args.out / 'kept_images.txt'}")
    print(f"Saved: {args.out / 'dropped_images.txt'}")
    print(f"Saved: {args.out / 'icon_audit_best.json'}")
    print("Recommended icons:")
    for n in rec["recommended_icons"]:
        print(" -", n)


if __name__ == "__main__":
    main()

