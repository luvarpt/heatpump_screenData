#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

# ---------- utils ----------

def imread_any(path: Path):
    img = Image.open(path).convert("RGB")
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

def crop(bgr, roi):
    x, y, w, h = roi
    return bgr[y:y+h, x:x+w]

def orb_detect(gray):
    orb = cv2.ORB_create(
        nfeatures=1000,
        scaleFactor=1.2,
        nlevels=8,
        edgeThreshold=15,
        fastThreshold=7
    )
    kp, des = orb.detectAndCompute(gray, None)
    return kp, des

def match_orb(des1, des2):
    if des1 is None or des2 is None:
        return []
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    matches = bf.knnMatch(des1, des2, k=2)

    good = []
    for m, n in matches:
        if m.distance < 0.75 * n.distance:
            good.append(m)
    return good

# ---------- main ----------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--template-image", type=Path, required=True)
    ap.add_argument("--template-rois", type=Path, required=True)
    ap.add_argument("--test-images", type=Path, nargs="+", required=True)
    ap.add_argument("--min-matches", type=int, default=8)
    args = ap.parse_args()

    tpl_img = imread_any(args.template_image)
    tpl_gray = cv2.cvtColor(tpl_img, cv2.COLOR_BGR2GRAY)

    tpl_json = json.loads(args.template_rois.read_text(encoding="utf-8"))
    tpl_fields = [f for f in tpl_json["fields"] if f["type"] == "icon"]

    print(f"Loaded {len(tpl_fields)} template icons")

    # extract template descriptors
    templates = []
    for f in tpl_fields:
        roi = f["roi_px"]
        icon = crop(tpl_img, (roi["x"], roi["y"], roi["w"], roi["h"]))
        gray = cv2.cvtColor(icon, cv2.COLOR_BGR2GRAY)
        kp, des = orb_detect(gray)
        templates.append({
            "name": f["name"],
            "kp": kp,
            "des": des,
            "img": icon
        })
        print(f"[TEMPLATE] {f['name']}: kp={0 if kp is None else len(kp)}")

    # test against other images
    for img_path in args.test_images:
        print("\n=== TEST:", img_path.name, "===")
        img = imread_any(img_path)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        kp_img, des_img = orb_detect(gray)
        print(f"[IMAGE] keypoints={0 if kp_img is None else len(kp_img)}")

        for tpl in templates:
            matches = match_orb(tpl["des"], des_img)
            print(f"  {tpl['name']}: matches={len(matches)}")

            if len(matches) >= args.min_matches:
                vis = cv2.drawMatches(
                    tpl["img"], tpl["kp"],
                    img, kp_img,
                    matches[:20], None,
                    flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
                )
                cv2.imshow(f"ORB match: {tpl['name']} -> {img_path.name}", vis)
                cv2.waitKey(0)
                cv2.destroyAllWindows()

if __name__ == "__main__":
    main()

