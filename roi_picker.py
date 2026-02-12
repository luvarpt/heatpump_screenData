#!/usr/bin/env python3
import argparse
from pathlib import Path
import json

import cv2
import numpy as np
from PIL import Image
import pillow_heif
pillow_heif.register_heif_opener()

def imread_any(path: Path):
    img = Image.open(path).convert("RGB")
    arr = np.array(img)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)

def resize_norm(bgr, target_w=1280):
    h, w = bgr.shape[:2]
    if w == target_w:
        return bgr, 1.0
    scale = target_w / float(w)
    nh = int(h * scale)
    return cv2.resize(bgr, (target_w, nh), interpolation=cv2.INTER_AREA), scale

def to_rel(roi_px, shape_hw):
    x, y, w, h = roi_px
    H, W = shape_hw
    return {
        "x": x / W,
        "y": y / H,
        "w": w / W,
        "h": h / H,
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image", type=Path)
    ap.add_argument("--out", type=Path, default=Path("rois.json"))
    args = ap.parse_args()

    bgr0 = imread_any(args.image)
    bgr, _ = resize_norm(bgr0, 1280)
    H, W = bgr.shape[:2]

    print("Vyklikaj ROI v tomto poradí:")
    print("1) INFO: compressor_starts (7143)")
    print("2) NASTAVENIA: setpoint (26/28)")
    print("3) NASTAVENIA: room temp (22.x °C)")
    print("Potom stlač ENTER v termináli (okno môže ostať otvorené).")

    rois = cv2.selectROIs("ROI picker (ENTER=ok, ESC=cancel)", bgr, showCrosshair=True, fromCenter=False)
    cv2.destroyAllWindows()

    if rois is None or len(rois) < 3:
        raise SystemExit(f"Potrebujem 3 ROI, dostal som: {0 if rois is None else len(rois)}")

    rois = rois.astype(int).tolist()
    out = {
        "image": str(args.image),
        "size": {"w": W, "h": H},
        "info_starts": to_rel(rois[0], (H, W)),
        "nast_setpoint": to_rel(rois[1], (H, W)),
        "nast_roomtemp": to_rel(rois[2], (H, W)),
    }

    args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Uložené: {args.out}")
    print(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()

