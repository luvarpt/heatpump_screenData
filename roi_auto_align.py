#!/usr/bin/env python3
import argparse
import json
from pathlib import Path
import statistics

import cv2
import numpy as np
from PIL import Image
import pillow_heif
pillow_heif.register_heif_opener()

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".heif", ".heic"}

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

def crop(bgr, x, y, w, h):
    H, W = bgr.shape[:2]
    x = clamp(x, 0, W - 1)
    y = clamp(y, 0, H - 1)
    w = clamp(w, 1, W - x)
    h = clamp(h, 1, H - y)
    return bgr[y:y+h, x:x+w]

def to_rel(roi_px, shape_hw):
    x, y, w, h = roi_px
    H, W = shape_hw
    return {"x": x / W, "y": y / H, "w": w / W, "h": h / H}

def match_anchor(gray_img, gray_tmpl, expected_xy, search_radius, min_score):
    """
    Search for template in a window around expected_xy (top-left).
    Returns: (dx, dy, score, found_xy) or None
    """
    ex, ey = expected_xy
    th, tw = gray_tmpl.shape[:2]
    H, W = gray_img.shape[:2]

    # Define search window around expected position
    x0 = clamp(ex - search_radius, 0, W - 1)
    y0 = clamp(ey - search_radius, 0, H - 1)
    x1 = clamp(ex + search_radius + tw, 0, W)
    y1 = clamp(ey + search_radius + th, 0, H)

    win = gray_img[y0:y1, x0:x1]
    if win.shape[0] < th or win.shape[1] < tw:
        return None

    res = cv2.matchTemplate(win, gray_tmpl, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(res)

    if max_val < min_score:
        return None

    fx = x0 + max_loc[0]
    fy = y0 + max_loc[1]
    dx = fx - ex
    dy = fy - ey
    return dx, dy, float(max_val), (fx, fy)

def overlay_rois(img_bgr, fields, color=(0, 255, 0)):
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
    ap.add_argument("--outdir", type=Path, required=True)

    ap.add_argument("--template-image", type=Path, default=None,
                    help="Override template image path (if JSON 'image' is not valid).")

    ap.add_argument("--anchors", nargs="*", default=None,
                    help="Anchor field names (default: all fields of type 'icon').")

    ap.add_argument("--search-radius", type=int, default=120,
                    help="Search radius in px around expected anchor position.")
    ap.add_argument("--min-score", type=float, default=0.60,
                    help="Minimum matchTemplate score to accept an anchor.")
    ap.add_argument("--min-anchors", type=int, default=2,
                    help="Minimum number of accepted anchors to compute dx/dy.")

    ap.add_argument("--review", action="store_true",
                    help="Show overlay and require Enter/Esc per image.")
    ap.add_argument("--debug-overlay", action="store_true",
                    help="Save overlay PNGs to outdir/_overlay.")
    args = ap.parse_args()

    tpl = json.loads(args.template.read_text(encoding="utf-8"))
    tpl_w = int(tpl["normalized_size"]["w"])
    # template image path
    tpl_img_path = args.template_image or Path(tpl.get("image", ""))
    if not tpl_img_path or not tpl_img_path.exists():
        raise SystemExit(
            "Template image not found. Provide --template-image /path/to/template.jpg "
            "or ensure JSON 'image' points to an existing file."
        )

    tpl_bgr0 = imread_any(tpl_img_path)
    tpl_bgr, _ = resize_to_width(tpl_bgr0, tpl_w)
    tpl_gray = cv2.cvtColor(tpl_bgr, cv2.COLOR_BGR2GRAY)

    fields = tpl["fields"]
    # choose anchors
    if args.anchors:
        anchor_fields = [f for f in fields if f["name"] in set(args.anchors)]
    else:
        anchor_fields = [f for f in fields if f["type"] == "icon"]

    if not anchor_fields:
        raise SystemExit("No anchors found. Provide --anchors ... or include fields with type='icon' in template.")

    # pre-crop template anchor patches
    anchor_patches = []
    for f in anchor_fields:
        rp = f["roi_px"]
        x, y, w, h = int(rp["x"]), int(rp["y"]), int(rp["w"]), int(rp["h"])
        patch = crop(tpl_gray, x, y, w, h)
        anchor_patches.append((f["name"], patch, (x, y)))

    args.outdir.mkdir(parents=True, exist_ok=True)
    overlay_dir = args.outdir / "_overlay"
    if args.debug_overlay:
        overlay_dir.mkdir(parents=True, exist_ok=True)

    img_paths = [p for p in sorted(args.indir.rglob("*")) if p.suffix.lower() in IMG_EXT]

    for p in img_paths:
        bgr0 = imread_any(p)
        bgr, _ = resize_to_width(bgr0, tpl_w)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

        shifts = []
        debug_anchor = []

        for name, patch, expected_xy in anchor_patches:
            m = match_anchor(gray, patch, expected_xy, args.search_radius, args.min_score)
            if m is None:
                debug_anchor.append((name, None))
                continue
            dx, dy, score, found_xy = m
            shifts.append((dx, dy, score))
            debug_anchor.append((name, (dx, dy, score, expected_xy, found_xy)))

        if len(shifts) < args.min_anchors:
            # suspicious -> skip (or require manual later)
            print(f"{p.name}: SKIP (anchors {len(shifts)}/{len(anchor_patches)} below threshold)")
            continue

        # robust dx/dy: median of accepted anchors
        dx_med = int(round(statistics.median([s[0] for s in shifts])))
        dy_med = int(round(statistics.median([s[1] for s in shifts])))

        # build new fields with shifted roi_px
        H, W = bgr.shape[:2]
        new_fields = []
        for f in fields:
            rp = f["roi_px"]
            x = int(rp["x"]) + dx_med
            y = int(rp["y"]) + dy_med
            w = int(rp["w"])
            h = int(rp["h"])
            # clamp to image
            x = clamp(x, 0, W-1)
            y = clamp(y, 0, H-1)
            w = clamp(w, 1, W-x)
            h = clamp(h, 1, H-y)

            nf = dict(f)
            nf["roi_px"] = {"x": x, "y": y, "w": w, "h": h}
            nf["roi_rel"] = to_rel((x, y, w, h), (H, W))
            new_fields.append(nf)

        out_obj = {
            "image": str(p),
            "screen": tpl.get("screen", "unknown"),
            "note": f"auto-align from template {args.template.name}",
            "normalized_size": {"w": W, "h": H},
            "align": {
                "dx": dx_med,
                "dy": dy_med,
                "min_score": args.min_score,
                "accepted_anchors": len(shifts),
                "anchors_total": len(anchor_patches),
                "anchors": [
                    {"name": n, "match": (None if v is None else {
                        "dx": v[0], "dy": v[1], "score": v[2],
                        "expected_xy": {"x": v[3][0], "y": v[3][1]},
                        "found_xy": {"x": v[4][0], "y": v[4][1]},
                    })}
                    for (n, v) in debug_anchor
                ],
            },
            "fields": new_fields,
        }

        # review mode
        if args.review or args.debug_overlay:
            ov = overlay_rois(bgr, new_fields)
            # small footer with dx/dy
            cv2.putText(ov, f"{p.name}  dx={dx_med} dy={dy_med}  Enter=save  Esc=skip",
                        (10, H-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2, cv2.LINE_AA)

            if args.debug_overlay:
                cv2.imwrite(str(overlay_dir / f"{p.stem}_overlay.png"), ov)

            if args.review:
                cv2.imshow("ROI auto-align review", ov)
                k = cv2.waitKey(0) & 0xFF
                cv2.destroyAllWindows()
                if k == 27:  # ESC
                    print(f"{p.name}: SKIP (user)")
                    continue
                # Enter (10/13) => save; anything else => also save
                # (keeping it simple)

        out_path = args.outdir / f"{p.stem}.json"
        out_path.write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
        print(f"{p.name}: OK dx={dx_med} dy={dy_med} -> {out_path.name}")

if __name__ == "__main__":
    main()

