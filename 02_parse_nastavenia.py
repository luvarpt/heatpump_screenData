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

TESSERACT_CMD = None  # napr. "/usr/bin/tesseract"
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
        # formát "YYYY:MM:DD HH:MM:SS"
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

def ocr_number(roi_bgr, allow_minus=False):
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3,3), 0)
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    whitelist = "0123456789.,"
    if allow_minus:
        whitelist += "-"

    config = f"--oem 3 --psm 7 -c tessedit_char_whitelist={whitelist}"
    txt = pytesseract.image_to_string(th, config=config).strip().replace(" ", "")
    m = NUM_RE.search(txt)
    if not m:
        return None
    s = m.group(0).replace(",", ".")
    try:
        return float(s)
    except ValueError:
        return None

def green_on(roi_bgr):
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([35, 60, 60], np.uint8), np.array([90, 255, 255], np.uint8))
    ratio = float(np.count_nonzero(mask)) / float(mask.size)
    return ratio > 0.03  # prah doladiteľný

def validate_A(setpoint, room_temp, actual_temp):
    # setpoint typicky okolo 20-35 (podlahovka), ale necháme širšie
    if setpoint is None or not (5 <= setpoint <= 60):
        return False, "setpoint_out_of_range"
    if room_temp is None or not (-20 <= room_temp <= 60):
        return False, "room_temp_out_of_range"
    if actual_temp is None or not (-20 <= actual_temp <= 60):
        return False, "actual_temp_out_of_range"
    # sanity: room a actual sa nemajú líšiť o 20°C pri bežnej prevádzke
    if abs(room_temp - actual_temp) > 20:
        return False, "temps_inconsistent"
    return True, "ok"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("indir", type=Path, help="adresár s fotkami (ideálne už len nastavenia)")
    ap.add_argument("--csv", type=Path, default=Path("nastavenia.csv"))
    ap.add_argument("--hotovo", type=Path, default=Path("hotovo_nastavenia"))
    ap.add_argument("--debug", action="store_true", help="uložiť ROI výrezy do debug/")
    args = ap.parse_args()

    args.hotovo.mkdir(parents=True, exist_ok=True)
    debug_dir = Path("debug_nastavenia")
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

        # --- ROI DEFAULTY pre obrazovku A (relatívne) ---
        # veľké číslo "26/28" približne stred-vľavo
        roi_setpoint = rel_roi(bgr, 0.44, 0.42, 0.10, 0.12)
        # "22.3 °C" v pravej dlaždici hore
        roi_room     = rel_roi(bgr, 0.66, 0.39, 0.18, 0.10)
        # veľké číslo úplne vpravo
        roi_actual   = rel_roi(bgr, 0.86, 0.37, 0.13, 0.16)

        # krúžky v pravej spodnej časti dlaždice (zvyčajne 2–3)
        roi_p1       = rel_roi(bgr, 0.66, 0.53, 0.06, 0.10)
        roi_p2       = rel_roi(bgr, 0.72, 0.55, 0.06, 0.10)
        roi_p3       = rel_roi(bgr, 0.78, 0.55, 0.06, 0.10)

        if args.debug:
            cv2.imwrite(str(debug_dir / f"{p.stem}_setpoint.png"), crop(bgr, roi_setpoint))
            cv2.imwrite(str(debug_dir / f"{p.stem}_room.png"), crop(bgr, roi_room))
            cv2.imwrite(str(debug_dir / f"{p.stem}_actual.png"), crop(bgr, roi_actual))
            cv2.imwrite(str(debug_dir / f"{p.stem}_p1.png"), crop(bgr, roi_p1))
            cv2.imwrite(str(debug_dir / f"{p.stem}_p2.png"), crop(bgr, roi_p2))
            cv2.imwrite(str(debug_dir / f"{p.stem}_p3.png"), crop(bgr, roi_p3))

        setpoint = ocr_number(crop(bgr, roi_setpoint), allow_minus=False)
        room_t   = ocr_number(crop(bgr, roi_room), allow_minus=True)
        actual_t = ocr_number(crop(bgr, roi_actual), allow_minus=True)

        p1_on = green_on(crop(bgr, roi_p1))
        p2_on = green_on(crop(bgr, roi_p2))
        p3_on = green_on(crop(bgr, roi_p3))

        ok, reason = validate_A(setpoint, room_t, actual_t)
        if not ok:
            skipped.append((str(p), reason))
            continue

        ts = get_exif_datetime(p)
        rows.append({
            "file": p.name,
            "captured_at": ts.isoformat() if ts else None,
            "setpoint": setpoint,
            "room_temp": room_t,
            "actual_temp": actual_t,
            "pump1_on": int(p1_on),
            "pump2_on": int(p2_on),
            "pump3_on": int(p3_on),
        })

        # presun do hotovo
        shutil.move(str(p), str(args.hotovo / p.name))

    df = pd.DataFrame(rows).sort_values(["captured_at", "file"])
    df.to_csv(args.csv, index=False)

    if skipped:
        with open("nastavenia_skipped.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["file", "reason"])
            w.writerows(skipped)

    print(f"OK rows: {len(df)} -> {args.csv}")
    print(f"Skipped: {len(skipped)} -> nastavenia_skipped.csv")
    print(f"Moved OK images to: {args.hotovo}")
    if args.debug:
        print(f"Debug ROI crops: {debug_dir}")

if __name__ == "__main__":
    main()

