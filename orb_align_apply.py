#!/usr/bin/env python3
import argparse, json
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

def gather_inlier_pairs(tpl_patch, img_win, orb, ratio, min_inliers):
    g1 = cv2.cvtColor(tpl_patch, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(img_win, cv2.COLOR_BGR2GRAY)
    kp1, des1 = orb.detectAndCompute(g1, None)
    kp2, des2 = orb.detectAndCompute(g2, None)
    matches = knn_ratio_matches(des1, des2, ratio=ratio)
    if len(matches) < 10:
        return None

    pts1 = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1,1,2)
    pts2 = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1,1,2)

    H, mask = cv2.findHomography(pts1, pts2, cv2.RANSAC, 5.0)
    if mask is None:
        return None
    inliers = int(mask.sum())
    if inliers < min_inliers:
        return None

    # keep only inliers
    in_m = [m for m, keep in zip(matches, mask.ravel().tolist()) if keep]
    in1 = np.float32([kp1[m.queryIdx].pt for m in in_m])
    in2 = np.float32([kp2[m.trainIdx].pt for m in in_m])
    return (inliers, in1, in2)

def transform_rect_affine(M, x, y, w, h):
    pts = np.float32([[x,y],[x+w,y],[x,y+h],[x+w,y+h]]).reshape(-1,1,2)
    t = cv2.transform(pts, M).reshape(-1,2)
    xs, ys = t[:,0], t[:,1]
    x2, y2 = int(np.floor(xs.min())), int(np.floor(ys.min()))
    x3, y3 = int(np.ceil(xs.max())), int(np.ceil(ys.max()))
    return x2, y2, max(1, x3-x2), max(1, y3-y2)

def draw_box(img, rect, color=(0,255,0), label=None):
    x,y,w,h = rect
    cv2.rectangle(img, (x,y), (x+w,y+h), color, 2)
    if label:
        cv2.putText(img, label, (x, max(14, y-6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--template-image", type=Path, required=True)
    ap.add_argument("--template-rois", type=Path, required=True)
    ap.add_argument("--indir", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("./orb_align_out"))
    ap.add_argument("--icons", nargs="+", required=True, help="icon field names to use for alignment")
    ap.add_argument("--search-pad", type=float, default=3.0)
    ap.add_argument("--ratio", type=float, default=0.85)
    ap.add_argument("--min-inliers", type=int, default=20)
    ap.add_argument("--min-total-pairs", type=int, default=80, help="minimum inlier point pairs overall")
    args = ap.parse_args()

    tpl_json = json.loads(args.template_rois.read_text(encoding="utf-8"))
    tpl_w = int(tpl_json["normalized_size"]["w"])
    fields = tpl_json["fields"]

    # index fields by name
    by_name = {f["name"]: f for f in fields}
    for n in args.icons:
        if n not in by_name:
            raise SystemExit(f"Icon '{n}' not found in template JSON")

    args.out.mkdir(parents=True, exist_ok=True)
    vis_dir = args.out / "_vis"
    vis_dir.mkdir(parents=True, exist_ok=True)

    tpl_bgr0 = imread_any(args.template_image)
    tpl_bgr, _ = resize_to_width(tpl_bgr0, tpl_w)
    orb = orb_create()

    # pre-crop template icon patches
    tpl_icons = []
    for n in args.icons:
        rp = by_name[n]["roi_px"]
        patch, _ = crop(tpl_bgr, rp["x"], rp["y"], rp["w"], rp["h"])
        tpl_icons.append((n, rp, patch))

    img_paths = [p for p in sorted(args.indir.rglob("*")) if p.suffix.lower() in IMG_EXT]
    if not img_paths:
        raise SystemExit("No images found in indir")

    for p in img_paths:
        img0 = imread_any(p)
        img, _ = resize_to_width(img0, tpl_w)
        H, W = img.shape[:2]

        all_src = []
        all_dst = []
        used = []

        for name, rp, tpl_patch in tpl_icons:
            x,y,w,h = rp["x"], rp["y"], rp["w"], rp["h"]
            pad_x = int(round((args.search_pad - 1.0) * w / 2.0))
            pad_y = int(round((args.search_pad - 1.0) * h / 2.0))
            sx, sy = x - pad_x, y - pad_y
            sw, sh = w + 2*pad_x, h + 2*pad_y

            win, (sx,sy,sw,sh) = crop(img, sx, sy, sw, sh)

            res = gather_inlier_pairs(tpl_patch, win, orb, args.ratio, args.min_inliers)
            if res is None:
                continue
            inliers, in1, in2 = res
            # shift coordinates: template patch coords -> template absolute
            # in1 is in template-patch coords (0..w,0..h) so add (x,y)
            src = in1 + np.array([[x,y]], dtype=np.float32)
            # in2 is in win coords, add (sx,sy) to get absolute image coords
            dst = in2 + np.array([[sx,sy]], dtype=np.float32)

            all_src.append(src)
            all_dst.append(dst)
            used.append((name, inliers))

        if not all_src:
            print(f"{p.name}: SKIP (no icons matched)")
            continue

        src_pts = np.vstack(all_src)
        dst_pts = np.vstack(all_dst)

        if len(src_pts) < args.min_total_pairs:
            print(f"{p.name}: SKIP (too few point pairs: {len(src_pts)} < {args.min_total_pairs})")
            continue

        # estimate affine from template -> image
        # M, inl = cv2.estimateAffinePartial2D(src_pts, dst_pts, method=cv2.RANSAC, ransacReprojThreshold=5.0)
        M, inl = cv2.findHomography(src_pts, dst_pts, method=cv2.RANSAC, ransacReprojThreshold=5.0)
        if M is None:
            print(f"{p.name}: SKIP (affine estimation failed)")
            continue

        # compute reprojection error on inlier set (if available)
        err = None
        if inl is not None:
            inl_mask = inl.ravel().astype(bool)
            sp = src_pts[inl_mask]
            dp = dst_pts[inl_mask]
            sp_h = np.hstack([sp, np.ones((len(sp),1), dtype=np.float32)])
            proj = (sp_h @ M.T).astype(np.float32)
            err = float(np.median(np.linalg.norm(proj - dp, axis=1)))

        # visualize: transform ALL rois
        overlay = img.copy()
        for f in fields:
            rp = f["roi_px"]
            tx, ty, tw, th = transform_rect_affine(M, rp["x"], rp["y"], rp["w"], rp["h"])
            tx = clamp(tx, 0, W-1); ty = clamp(ty, 0, H-1)
            tw = clamp(tw, 1, W-tx); th = clamp(th, 1, H-ty)
            draw_box(overlay, (tx,ty,tw,th), color=(0,255,0), label=None)

        txt = f"{p.name}  used_icons={len(used)}  pairs={len(src_pts)}  median_err={err:.2f}px" if err is not None else f"{p.name} used_icons={len(used)} pairs={len(src_pts)}"
        cv2.putText(overlay, txt, (10, H-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2, cv2.LINE_AA)
        cv2.imwrite(str(vis_dir / f"{p.stem}_aligned.png"), overlay)

        used_s = ", ".join([f"{n}:{k}" for n,k in sorted(used, key=lambda x: -x[1])])
        print(f"{p.name}: OK pairs={len(src_pts)} used=[{used_s}] median_err={err:.2f}px")

if __name__ == "__main__":
    main()

