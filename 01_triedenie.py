#!/usr/bin/env python3
import argparse
import shutil
from pathlib import Path

import cv2
import numpy as np
import re
import pytesseract

from PIL import Image
import pillow_heif
pillow_heif.register_heif_opener()

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".heif", ".heic"}

NUM_RE = re.compile(r"\d+")
FLOAT_RE = re.compile(r"[-+]?\d+(?:[.,]\d+)?")

def imread_any(path: Path):
    """Reads JPG/PNG/WEBP/HEIF/HEIC via Pillow, returns BGR numpy array."""
    try:
        img = Image.open(path).convert("RGB")
        arr = np.array(img)
        return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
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

def ocr_digits(roi_bgr):
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3,3), 0)
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    config = "--oem 3 --psm 7 -c tessedit_char_whitelist=0123456789"
    txt = pytesseract.image_to_string(th, config=config).strip().replace(" ", "")
    m = NUM_RE.search(txt)
    if not m:
        return None
    try:
        return int(m.group(0))
    except ValueError:
        return None

def ocr_float(roi_bgr, allow_minus=False):
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3,3), 0)
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    wl = "0123456789.,"
    if allow_minus:
        wl += "-"

    config = f"--oem 3 --psm 7 -c tessedit_char_whitelist={wl}"
    txt = pytesseract.image_to_string(th, config=config).strip().replace(" ", "")
    m = FLOAT_RE.search(txt)
    if not m:
        return None
    s = m.group(0).replace(",", ".")
    try:
        return float(s)
    except ValueError:
        return None

def classify_screen(bgr, debug=False):
    bgr = resize_norm(bgr, 1280)
    H, W = bgr.shape[:2]

    # --- kandidáti ROI pre INFO "starts" (7143) ---
    info_candidates = [
        rel_roi(bgr, 0.48, 0.56, 0.24, 0.18),
        rel_roi(bgr, 0.50, 0.58, 0.22, 0.16),
        rel_roi(bgr, 0.46, 0.60, 0.26, 0.18),
        rel_roi(bgr, 0.52, 0.62, 0.22, 0.16),
    ]

    # --- kandidáti ROI pre NASTAVENIA "setpoint" (26/28) ---
    setpoint_candidates = [
        rel_roi(bgr, 0.32, 0.34, 0.28, 0.22),
        rel_roi(bgr, 0.34, 0.36, 0.26, 0.20),
        rel_roi(bgr, 0.30, 0.38, 0.30, 0.22),
    ]

    # --- kandidáti ROI pre NASTAVENIA "roomtemp" (22.x) ---
    roomtemp_candidates = [
        rel_roi(bgr, 0.60, 0.32, 0.28, 0.20),
        rel_roi(bgr, 0.62, 0.34, 0.26, 0.18),
        rel_roi(bgr, 0.58, 0.34, 0.30, 0.20),
    ]

    starts = None
    roi_info_starts = None
    for r in info_candidates:
        v = ocr_digits(crop(bgr, r))
        if v is not None and 1000 <= v <= 99999:
            starts = v
            roi_info_starts = r
            break

    setpoint = None
    roi_setpoint = None
    for r in setpoint_candidates:
        v = ocr_digits(crop(bgr, r))
        if v is not None and 10 <= v <= 60:
            setpoint = v
            roi_setpoint = r
            break

    roomtemp = None
    roi_roomtemp = None
    for r in roomtemp_candidates:
        v = ocr_float(crop(bgr, r), allow_minus=True)
        if v is not None and -20 <= v <= 60:
            roomtemp = v
            roi_roomtemp = r
            break

    dbg = {
        "starts": starts,
        "setpoint": setpoint,
        "roomtemp": roomtemp,
        "roi_info_starts": roi_info_starts or info_candidates[0],
        "roi_setpoint": roi_setpoint or setpoint_candidates[0],
        "roi_roomtemp": roi_roomtemp or roomtemp_candidates[0],
        "size": (H, W),
    }

    if starts is not None:
        return "info", dbg

    if setpoint is not None and roomtemp is not None:
        return "nastavenia", dbg

    return "unknown", dbg

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("indir", type=Path)
    ap.add_argument("--out", type=Path, default=Path("triedene"))
    ap.add_argument("--move", action="store_true")
    ap.add_argument("--debug", action="store_true", help="uloží ROI výrezy a vypíše hodnoty")
    args = ap.parse_args()

    out_info = args.out / "kandidati_info"
    out_nast = args.out / "kandidati_nastavenia"
    out_unk  = args.out / "unknown"
    out_info.mkdir(parents=True, exist_ok=True)
    out_nast.mkdir(parents=True, exist_ok=True)
    out_unk.mkdir(parents=True, exist_ok=True)

    debug_dir = args.out / "_debug_triedenie"
    if args.debug:
        debug_dir.mkdir(parents=True, exist_ok=True)

    for p in sorted(args.indir.rglob("*")):
        if p.suffix.lower() not in IMG_EXT:
            continue

        bgr = imread_any(p)
        if bgr is None:
            continue

        kind, dbg = classify_screen(bgr, debug=args.debug)

        if args.debug:
            bgrN = resize_norm(bgr, 1280)
            cv2.imwrite(str(debug_dir / f"{p.stem}_info_starts.png"), crop(bgrN, dbg["roi_info_starts"]))
            cv2.imwrite(str(debug_dir / f"{p.stem}_setpoint.png"), crop(bgrN, dbg["roi_setpoint"]))
            cv2.imwrite(str(debug_dir / f"{p.stem}_roomtemp.png"), crop(bgrN, dbg["roi_roomtemp"]))
            print(f"{p.name} -> {kind} | starts={dbg['starts']} setpoint={dbg['setpoint']} roomtemp={dbg['roomtemp']} size={dbg['size']}")

        if kind == "info":
            dst = out_info / p.name
        elif kind == "nastavenia":
            dst = out_nast / p.name
        else:
            dst = out_unk / p.name

        if args.move:
            shutil.move(str(p), str(dst))
        else:
            shutil.copy2(str(p), str(dst))

    print("Hotovo.")
    print(f"- info: {out_info}")
    print(f"- nastavenia: {out_nast}")
    print(f"- unknown: {out_unk}")
    if args.debug:
        print(f"- debug ROI: {debug_dir}")

if __name__ == "__main__":
    main()

