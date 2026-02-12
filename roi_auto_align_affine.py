#!/usr/bin/env python3
import argparse
import json
from pathlib import Path
import numpy as np
import cv2

from PIL import Image

# HEIF/HEIC support (optional)
try:
    import pillow_heif
    pillow_heif.register_heif_opener()
except Exception:
    pillow_heif = None

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".heif", ".heic"}

# Default ROI expansion per field type (tune later)
EXPAND = {
    "int":      (1.40, 1.20),
    "float":    (1.50, 1.25),
    "bool_dot": (2.00, 2.00),
    "enum":     (1.10, 1.10),
    "icon":     (1.00, 1.00),
}

def imread_any(path: Path):
    img = Image.open(path).convert("RGB")
    arr = np.array(img)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)

def resize_to_width(bgr, target_w: int):
    h, w = bgr.shape[:2]
    if w == target_w:
        return bgr, 1.0
    scale = target_w / float(w)
    nh = int(round(h * scale))
    out = cv2.resize(bgr, (target_w, nh), interpolation=cv2.INTER_AREA)
    return out, scale

def clamp(v, lo, hi):
    return max(lo, min(hi, v))

def crop(gray, x, y, w, h):
    H, W = gray.shape[:2]
    x = clamp(int(x), 0, W - 1)
    y = clamp(int(y), 0, H - 1)
    w = clamp(int(w), 1, W - x)
    h = clamp(int(h), 1, H - y)
    return gray[y:y+h, x:x+w]

def to_rel(roi_px, H, W):
    x, y, w, h = roi_px
    return {"x": x / W, "y": y / H, "w": w / W, "h": h / H}

def edgeify(gray):
    # edges are more robust to lighting / color shifts
    return cv2.Canny(gray, 60, 140)

def match_anchor(edge_img, edge_tmpl, expected_xy, search_radius, min_score):
    ex, ey = expected_xy
    th, tw = edge_tmpl.shape[:2]
    H, W = edge_img.shape[:2]

    x0 = clamp(ex - search_radius, 0, W - 1)
    y0 = clamp(ey - search_radius, 0, H - 1)
    x1 = clamp(ex + search_radius + tw, 0, W)
    y1 = clamp(ey + search_radius + th, 0, H)

    win = edge_img[y0:y1, x0:x1]
    if win.shape[0] < th or win.shape[1] < tw:
        return None

    res = cv2.matchTemplate(win, edge_tmpl, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(res)
    if max_val < min_score:
        return None

    fx = x0 + max_loc[0]
    fy = y0 + max_loc[1]
    return float(max_val), (fx, fy)

def transform_rect_affine(M, x, y, w, h):
    # transform 4 corners -> axis-aligned bounding box
    pts = np.float32([
        [x,     y],
        [x+w,   y],
        [x,   y+h],
        [x+w, y+h],
    ]).reshape(-1,1,2)

    t = cv2.transform(pts, M).reshape(-1,2)
    xs = t[:,0]
    ys = t[:,1]
    x2 = int(np.floor(xs.min()))
    y2 = int(np.floor(ys.min()))
    x3 = int(np.ceil(xs.max()))
    y3 = int(np.ceil(ys.max()))
    return x2, y2, max(1, x3-x2), max(1, y3-y2)

def expand_rect(x, y, w, h, fx, fy, H, W):
    cx = x + w/2.0
    cy = y + h/2.0
    nw = w * fx
    nh = h * fy
    x2 = int(round(cx - nw/2.0))
    y2 = int(round(cy - nh/2.0))
    w2 = int(round(nw))
    h2 = int(round(nh))
    # clamp
    x2 = clamp(x2, 0, W-1)
    y2 = clamp(y2, 0, H-1)
    w2 = clamp(w2, 1, W-x2)
    h2 = clamp(h2, 1, H-y2)
    return x2, y2, w2, h2

def overlay_rois(img_bgr, fields, color=(0,255,0)):
    out = img_bgr.copy()
    for f in fields:
        rp = f["roi_px"]
        x, y, w, h = rp["x"], rp["y"], rp["w"], rp["h"]
        cv2.rectangle(out, (x, y), (x+w, y+h), color, 2)
        cv2.putText(out, f["name"], (x, max(12, y-6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--indir", type=Path, required=True)
    ap.add_argument("--template", type=Path, required=True)
    ap.add_argument("--template-image", type=Path, required=True)
    ap.add_argument("--outdir", type=Path, required=True)

    ap.add_argument("--anchors", nargs="*", default=None,
                    help="Anchor field names (default: all fields with type 'icon').")

    ap.add_argument("--search-radius", type=int, default=260)
    ap.add_argument("--min-score", type=float, default=0.45)
    ap.add_argument("--min-anchors", type=int, default=2)

    ap.add_argument("--review", action="store_true")
    ap.add_argument("--debug-overlay", action="store_true")
    args = ap.parse_args()

    tpl = json.loads(args.template.read_text(encoding="utf-8"))
    tpl_w = int(tpl["normalized_size"]["w"])
    fields = tpl["fields"]

    # anchors
    if args.anchors:
        anchor_fields = [f for f in fields if f["name"] in set(args.anchors)]
    else:
        anchor_fields = [f for f in fields if f["type"] == "icon"]
    if not anchor_fields:
        raise SystemExit("No anchors found (type='icon').")

    # load template image
    tpl_bgr0 = imread_any(args.template_image)
    tpl_bgr, _ = resize_to_width(tpl_bgr0, tpl_w)
    tpl_gray = cv2.cvtColor(tpl_bgr, cv2.COLOR_BGR2GRAY)
    tpl_edge = edgeify(tpl_gray)

    # pre-crop anchor templates (edge patches)
    anchor_templates = []
    for f in anchor_fields:
        rp = f["roi_px"]
        x, y, w, h = rp["x"], rp["y"], rp["w"], rp["h"]
        patch = crop(tpl_edge, x, y, w, h)
        anchor_templates.append((f["name"], patch, (x, y), (w, h)))

    args.outdir.mkdir(parents=True, exist_ok=True)
    overlay_dir = args.outdir / "_overlay"
    if args.debug_overlay:
        overlay_dir.mkdir(parents=True, exist_ok=True)

    img_paths = [p for p in sorted(args.indir.rglob("*")) if p.suffix.lower() in IMG_EXT]

    for p in img_paths:
        bgr0 = imread_any(p)
        bgr, _ = resize_to_width(bgr0, tpl_w)
        H, W = bgr.shape[:2]
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        edge = edgeify(gray)

        src_pts = []
        dst_pts = []
        anchor_debug = []

        for name, tmpl_patch, expected_xy, (aw, ah) in anchor_templates:
            ex, ey = expected_xy
            m = match_anchor(edge, tmpl_patch, (ex, ey), args.search_radius, args.min_score)
            if m is None:
                anchor_debug.append({"name": name, "match": None})
                continue
            score, (fx, fy) = m
            # Use top-left as point (consistent with template ROI)
            src_pts.append([ex, ey])
            dst_pts.append([fx, fy])
            anchor_debug.append({"name": name, "match": {"score": score, "found_xy": {"x": fx, "y": fy}}})

        if len(src_pts) < args.min_anchors:
            print(f"{p.name}: SKIP (anchors {len(src_pts)}/{len(anchor_templates)} below threshold)")
            continue

        src = np.float32(src_pts)
        dst = np.float32(dst_pts)

        # robust affine (scale+rot+trans) with RANSAC
        M, inliers = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=6.0)
        if M is None:
            print(f"{p.name}: SKIP (affine estimation failed)")
            continue

        # Apply transform + expand per type
        new_fields = []
        for f in fields:
            rp = f["roi_px"]
            x, y, w, h = rp["x"], rp["y"], rp["w"], rp["h"]

            # transform rectangle via affine
            tx, ty, tw, th = transform_rect_affine(M, x, y, w, h)

            # expansion by type
            t = f["type"]
            fx, fy = EXPAND.get(t, (1.20, 1.10))
            tx, ty, tw, th = expand_rect(tx, ty, tw, th, fx, fy, H, W)

            nf = dict(f)
            nf["roi_px"] = {"x": tx, "y": ty, "w": tw, "h": th}
            nf["roi_rel"] = to_rel((tx, ty, tw, th), H, W)
            new_fields.append(nf)

        out_obj = {
            "image": str(p),
            "screen": tpl.get("screen", "unknown"),
            "note": f"auto-align affine from template {args.template.name}",
            "normalized_size": {"w": W, "h": H},
            "align": {
                "min_score": args.min_score,
                "accepted_anchors": len(src_pts),
                "anchors_total": len(anchor_templates),
                "anchors": anchor_debug,
                "affine": {
                    "m00": float(M[0,0]), "m01": float(M[0,1]), "m02": float(M[0,2]),
                    "m10": float(M[1,0]), "m11": float(M[1,1]), "m12": float(M[1,2]),
                },
            },
            "fields": new_fields,
        }

        if args.review or args.debug_overlay:
            ov = overlay_rois(bgr, new_fields)
            cv2.putText(ov, f"{p.name}  Enter=save  Esc=skip",
                        (10, H-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2, cv2.LINE_AA)

            if args.debug_overlay:
                cv2.imwrite(str(overlay_dir / f"{p.stem}_overlay.png"), ov)

            if args.review:
                cv2.imshow("ROI affine auto-align review", ov)
                k = cv2.waitKey(0) & 0xFF
                cv2.destroyAllWindows()
                if k == 27:
                    print(f"{p.name}: SKIP (user)")
                    continue

        out_path = args.outdir / f"{p.stem}.json"
        out_path.write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
        print(f"{p.name}: OK -> {out_path.name}")

if __name__ == "__main__":
    main()

