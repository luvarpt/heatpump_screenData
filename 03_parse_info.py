#!/usr/bin/env python3
import argparse
import csv
import shutil
from pathlib import Path
from datetime import datetime

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ExifTags
import pytesseract
import re

from PIL import Image
import pillow_heif
pillow_heif.register_heif_opener()

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".heif", ".heic"}

TESSERACT_CMD = None
if TESSERACT_CMD:
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD

EXIF_TAGS = {v: k for k, v in ExifTags.TAGS.items()}

def get_exif_datetime(path: Path):
    try:
        img = Image.open(path)
        exif = img.getexif()
        dt = exif.get(EXIF_TAGS.get("DateTimeOriginal")) or exif.get(EXIF_TAGS.get("DateTime"))
        if not dt:
            return None
        return datetime.strptime(dt, "%Y:%m:%d %H:%M:%S")
    except Exception:
        return None

def imread(path: Path):
    try:
        img = Image.open(path)
        img = img.convert("RGB")
        return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    except Exception:
        return None

def resize_norm(bgr, target_w=1280):
    h, w = bgr.shape[:2]
    if w == target_w:
        return bgr
    scale = target_w / float(w)
    nh = int(h * scale)
    return cv2.resize(bgr, (target_w, nh), interpolation=cv2.INTER_AREA)

def rel_roi(bgr, x, y, w, h):
    H, W = bgr.shape[:2]
    rx = int(W * x); ry = int(H * y)
    rw = int(W * w); rh = int(H * h)
    return (rx, ry, rw, rh)

def crop(bgr, roi):
    x, y, w, h = roi
    return bgr[y:y+h, x:x+w]

NUM_RE = re.compile(r"[-+]?\d+(?:[.,]\d+)?")

def ocr_number(roi_bgr, allow_minus=False, digits_only=False):
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3,3), 0)
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    whitelist = "0123456789"
    if not digits_only:
        whitelist += ".,"
        if allow_minus:
            whitelist += "-"

    config = f"--oem 3 --psm 7 -c tessedit_char_whitelist={whitelist}"
    txt = pytesseract.image_to_string(th, config=config).strip().replace(" ", "")
    m = NUM_RE.search(txt)
    if not m:
        return None
    s = m.group(0).replace(",", ".")
    try:
        val = float(s)
        if digits_only:
            return int(round(val))
        return val
    except ValueError:
        return None

def green_on(roi_bgr):
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([35, 60, 60], np.uint8), np.array([90, 255, 255], np.uint8))
    ratio = float(np.count_nonzero(mask)) / float(mask.size)
    return ratio > 0.03

def validate_B(starts, hours):
    if starts is None or not (0 <= starts <= 200000):
        return False, "starts_out_of_range"
    if hours is None or not (0 <= hours <= 200000):
        return False, "hours_out_of_range"
    # u teba to vyzerá, že starts sú ~7000 a hours ~4000 – ale necháme širšie
    return True, "ok"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("indir", type=Path, help="adresár s info fotkami")
    ap.add_argument("--csv", type=Path, default=Path("info.csv"))
    ap.add_argument("--hotovo", type=Path, default=Path("hotovo_info"))
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()

    args.hotovo.mkdir(parents=True, exist_ok=True)
    debug_dir = Path("debug_info")
    if args.debug:
        debug_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    skipped = []

    for p in sorted(args.indir.rglob("*")):
        if p.suffix.lower() not in IMG_EXT:
            continue

        bgr0 = imread(p)
        if bgr0 is None:
            skipped.append((str(p), "imread_failed"))
            continue
        bgr = resize_norm(bgr0, 1280)

        # --- ROI DEFAULTY pre obrazovku B ---
        # 4-ciferné štarty pri bojleri (stred dole)
        roi_starts = rel_roi(bgr, 0.54, 0.63, 0.12, 0.10)
        # motohodiny pod tým
        roi_hours  = rel_roi(bgr, 0.54, 0.72, 0.12, 0.10)

        # napr. teplota vľavo hore (okolo 30-50)
        roi_left_temp = rel_roi(bgr, 0.28, 0.30, 0.14, 0.10)
        # napr. teplota vpravo hore (okolo 30-36)
        roi_right_top = rel_roi(bgr, 0.84, 0.66, 0.14, 0.10)
        # napr. teplota vpravo dole
        roi_right_bot = rel_roi(bgr, 0.84, 0.76, 0.14, 0.10)

        # krúžok pri ľavom toku (hore pri ružovej šípke)
        roi_flow_left = rel_roi(bgr, 0.44, 0.56, 0.06, 0.10)
        # krúžok pri pravom toku (hore pri modrej šípke)
        roi_flow_right= rel_roi(bgr, 0.68, 0.56, 0.06, 0.10)

        if args.debug:
            cv2.imwrite(str(debug_dir / f"{p.stem}_starts.png"), crop(bgr, roi_starts))
            cv2.imwrite(str(debug_dir / f"{p.stem}_hours.png"), crop(bgr, roi_hours))
            cv2.imwrite(str(debug_dir / f"{p.stem}_left_temp.png"), crop(bgr, roi_left_temp))
            cv2.imwrite(str(debug_dir / f"{p.stem}_right_top.png"), crop(bgr, roi_right_top))
            cv2.imwrite(str(debug_dir / f"{p.stem}_right_bot.png"), crop(bgr, roi_right_bot))
            cv2.imwrite(str(debug_dir / f"{p.stem}_flow_left.png"), crop(bgr, roi_flow_left))
            cv2.imwrite(str(debug_dir / f"{p.stem}_flow_right.png"), crop(bgr, roi_flow_right))

        starts = ocr_number(crop(bgr, roi_starts), digits_only=True)
        hours  = ocr_number(crop(bgr, roi_hours),  digits_only=True)

        left_t = ocr_number(crop(bgr, roi_left_temp), allow_minus=True)
        rtop_t = ocr_number(crop(bgr, roi_right_top), allow_minus=True)
        rbot_t = ocr_number(crop(bgr, roi_right_bot), allow_minus=True)

        flow_left_on  = green_on(crop(bgr, roi_flow_left))
        flow_right_on = green_on(crop(bgr, roi_flow_right))

        ok, reason = validate_B(starts, hours)
        if not ok:
            skipped.append((str(p), reason))
            continue

        ts = get_exif_datetime(p)
        rows.append({
            "file": p.name,
            "captured_at": ts.isoformat() if ts else None,
            "compressor_starts": starts,
            "compressor_hours": hours,
            "left_temp": left_t,
            "right_top_temp": rtop_t,
            "right_bottom_temp": rbot_t,
            "flow_left_on": int(flow_left_on),
            "flow_right_on": int(flow_right_on),
        })

        shutil.move(str(p), str(args.hotovo / p.name))

    df = pd.DataFrame(rows).sort_values(["captured_at", "file"])
    df.to_csv(args.csv, index=False)

    if skipped:
        with open("info_skipped.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["file", "reason"])
            w.writerows(skipped)

    print(f"OK rows: {len(df)} -> {args.csv}")
    print(f"Skipped: {len(skipped)} -> info_skipped.csv")
    print(f"Moved OK images to: {args.hotovo}")
    if args.debug:
        print(f"Debug ROI crops: {debug_dir}")

if __name__ == "__main__":
    main()

