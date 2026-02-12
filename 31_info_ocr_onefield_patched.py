#!/usr/bin/env python3
import argparse
import json
import os
import re
import subprocess
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


# -----------------------------
# Data model / JSON loading
# -----------------------------

@dataclass
class Field:
    name: str
    ftype: str
    roi: Tuple[int, int, int, int]  # x,y,w,h


def _read_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_fields(path: str) -> Tuple[Dict[str, Field], Tuple[int, int]]:
    """
    Expects:
      {
        "normalized_size": {"w": 1280, "h": 758},
        "fields": [
          {"name":"compressor_starts","type":"int","roi_px":{"x":...,"y":...,"w":...,"h":...}},
          ...
        ]
      }
    Returns dict[name]=Field and (norm_w, norm_h)
    """
    data = _read_json(path)
    ns = data.get("normalized_size")
    if not ns or "w" not in ns or "h" not in ns:
        raise ValueError(f"{path}: missing normalized_size {{w,h}}")

    norm_w, norm_h = int(ns["w"]), int(ns["h"])

    fields_list = data.get("fields")
    if not isinstance(fields_list, list):
        raise ValueError(f"{path}: expected 'fields' list")

    out: Dict[str, Field] = {}
    for it in fields_list:
        name = it.get("name")
        roi_px = it.get("roi_px")
        ftype = it.get("type", "unknown")
        if not name or not roi_px:
            continue
        x = int(roi_px["x"]); y = int(roi_px["y"]); w = int(roi_px["w"]); h = int(roi_px["h"])
        out[name] = Field(name=name, ftype=ftype, roi=(x, y, w, h))

    return out, (norm_w, norm_h)


# -----------------------------
# Image helpers
# -----------------------------

def imread(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"Cannot read image: {path}")
    return img


def resize_to(img: np.ndarray, size_wh: Tuple[int, int]) -> np.ndarray:
    w, h = size_wh
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)


def crop(img: np.ndarray, roi: Tuple[int, int, int, int]) -> np.ndarray:
    x, y, w, h = roi
    return img[y:y+h, x:x+w]



def pad_roi_px(roi_px: dict, img_w: int, img_h: int, *,
               pad_pct: float,
               pad_left_extra_pct: float = 0.0,
               pad_right_extra_pct: float = 0.0,
               pad_top_extra_pct: float = 0.0,
               pad_bot_extra_pct: float = 0.0) -> dict:
    """Expand ROI while staying within image bounds."""
    x = int(roi_px["x"]); y = int(roi_px["y"]); w = int(roi_px["w"]); h = int(roi_px["h"])
    dx = int(round(w * pad_pct))
    dy = int(round(h * pad_pct))

    left  = dx + int(round(w * pad_left_extra_pct))
    right = dx + int(round(w * pad_right_extra_pct))
    top   = dy + int(round(h * pad_top_extra_pct))
    bot   = dy + int(round(h * pad_bot_extra_pct))

    x2 = max(0, x - left)
    y2 = max(0, y - top)
    x3 = min(img_w, x + w + right)
    y3 = min(img_h, y + h + bot)
    return {"x": x2, "y": y2, "w": max(1, x3 - x2), "h": max(1, y3 - y2)}

def draw_roi(img: np.ndarray, roi: Tuple[int, int, int, int], label: str, idx: int) -> None:
    x, y, w, h = roi
    # Black rectangle with white border for contrast
    cv2.rectangle(img, (x, y), (x+w, y+h), (0, 0, 0), 3, cv2.LINE_AA)
    cv2.rectangle(img, (x, y), (x+w, y+h), (255, 255, 255), 1, cv2.LINE_AA)
    # Label in yellow
    txt = f"{idx}:{label}"
    cv2.putText(img, txt, (x, y-8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, txt, (x, y-8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)


# -----------------------------
# ECC alignment
# -----------------------------

def build_ecc_mask(norm_wh: Tuple[int, int], icon_fields: Dict[str, Field], icon_names: List[str]) -> np.ndarray:
    """
    White where ECC should care. Here: union of icon ROIs.
    """
    w, h = norm_wh
    mask = np.zeros((h, w), dtype=np.uint8)
    for n in icon_names:
        f = icon_fields.get(n)
        if not f:
            continue
        x, y, rw, rh = f.roi
        cv2.rectangle(mask, (x, y), (x+rw, y+rh), 255, -1)
    # slight dilation so ECC isn't too brittle
    mask = cv2.dilate(mask, np.ones((9, 9), np.uint8), iterations=1)
    return mask


def ecc_align(template_bgr: np.ndarray, image_bgr: np.ndarray, mask: Optional[np.ndarray], motion=cv2.MOTION_AFFINE,
              max_iter: int = 120, eps: float = 1e-6) -> Tuple[Optional[np.ndarray], float]:
    """
    Returns (warp_matrix 2x3, cc). If fails: (None, 0.0)
    """
    tpl = cv2.cvtColor(template_bgr, cv2.COLOR_BGR2GRAY)
    img = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    # init warp as identity
    warp = np.eye(2, 3, dtype=np.float32)

    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, max_iter, eps)

    try:
        cc, warp = cv2.findTransformECC(
            tpl, img, warp, motionType=motion, criteria=criteria,
            inputMask=mask, gaussFiltSize=5
        )
        return warp, float(cc)
    except cv2.error:
        return None, 0.0


def warp_affine(img: np.ndarray, warp: np.ndarray, out_wh: Tuple[int, int]) -> np.ndarray:
    w, h = out_wh
    return cv2.warpAffine(img, warp, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


# -----------------------------
# OCR (Tesseract CLI)
# -----------------------------

def tesseract_ocr_digits(img_gray: np.ndarray, psm: int = 7) -> str:
    """
    Uses tesseract CLI. Returns stripped text.
    """
    # write temp png to outdir caller (we'll pass via a path)
    raise RuntimeError("Use tesseract_ocr_digits_file()")


def tesseract_ocr_digits_file(img_path: str, psm: int = 7) -> str:
    """
    Run tesseract on a file. Returns recognized text.
    """
    # -l eng is fine for digits, but can omit. We'll keep it explicit.
    # whitelist digits only
    cmd = [
        "tesseract", img_path, "stdout",
        "-l", "eng",
        "--psm", str(psm),
        "-c", "tessedit_char_whitelist=0123456789",
        "-c", "classify_bln_numeric_mode=1",
    ]
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL)
        txt = out.decode("utf-8", errors="ignore").strip()
        return txt
    except Exception:
        return ""


def prep_for_digits(bgr_crop: np.ndarray) -> np.ndarray:
    """Preprocess ROI for numeric OCR (digits / '.' / '-')."""
    if bgr_crop is None or bgr_crop.size == 0:
        return bgr_crop

    gray = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2GRAY)

    # Upscale early to help OCR (small font + moiré)
    scale = 3.0 if max(gray.shape[:2]) < 120 else 2.0
    gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    # Denoise a bit (LCD moiré)
    gray = cv2.medianBlur(gray, 3)

    # Contrast boost
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)

    # Threshold -> black text on white background (Tesseract-friendly)
    th = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 7
    )

    # Cleanup: remove tiny speckles, close small gaps in digits
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8), iterations=1)
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8), iterations=1)

    return th

def parse_4digits(s: str) -> Optional[int]:
    """Parse a 4-digit counter. If OCR returns more digits, take last 4."""
    if not s:
        return None
    digits = "".join(ch for ch in s if ch.isdigit())
    if len(digits) < 4:
        return None
    digits = digits[-4:]
    try:
        return int(digits)
    except ValueError:
        return None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--template-image", required=True)
    ap.add_argument("--template-rois", required=True, help="data fields JSON (e.g. 151906.json)")
    ap.add_argument("--icon-rois", required=True, help="icon ROIs JSON (icons_only.json)")
    ap.add_argument("--icons", nargs="+", required=True, help="icons to use for ECC mask")
    ap.add_argument("--include", nargs="*", default=None, help="optional list of field names to OCR (default: all)")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--min-cc", type=float, default=0.85)
    # ROI padding (helps prevent cutting minus sign / tight boxes)
    ap.add_argument("--roi-pad-pct", type=float, default=0.06, help="Pad ROIs by this fraction of ROI size (all sides).")
    ap.add_argument("--roi-pad-left-extra-pct", type=float, default=0.18, help="Extra LEFT padding for numeric fields (fraction of ROI width), helps capture '-'.")
    ap.add_argument("--roi-pad-right-extra-pct", type=float, default=0.06, help="Extra RIGHT padding for numeric fields (fraction of ROI width).")
    ap.add_argument("--roi-pad-top-extra-pct", type=float, default=0.04, help="Extra TOP padding for numeric fields (fraction of ROI height).")
    ap.add_argument("--roi-pad-bot-extra-pct", type=float, default=0.10, help="Extra BOTTOM padding for numeric fields (fraction of ROI height).")
    # Debug helpers
    ap.add_argument("--debug-save-overlays", action="store_true", help="Save extra overlay images for warp/ROI verification.")
    ap.add_argument("--debug-dump-sizes", action="store_true", help="Print key image sizes (template/input/normalized).")
    ap.add_argument("--debug-save-warp", action="store_true", help="Save ECC warp matrix to outdir/warp.json.")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    # Load fields
    data_fields, norm_wh1 = load_fields(args.template_rois)
    icon_fields, norm_wh2 = load_fields(args.icon_rois)

    if norm_wh1 != norm_wh2:
        raise RuntimeError(f"normalized_size mismatch: template-rois={norm_wh1} icon-rois={norm_wh2}")
    norm_wh = norm_wh1  # (w,h)

    # Filter which data fields to OCR
    if args.include is None or len(args.include) == 0:
        selected_names = [k for k, f in data_fields.items() if f.ftype in ("int", "float", "unknown")]
    else:
        selected_names = []
        for n in args.include:
            if n not in data_fields:
                raise RuntimeError(f"Unknown field in --include: {n}")
            selected_names.append(n)

    # Read & normalize images
    tpl = resize_to(imread(args.template_image), norm_wh)
    img = resize_to(imread(args.image), norm_wh)

    # ECC mask from icons (in normalized space)
    mask = build_ecc_mask(norm_wh, icon_fields, args.icons)
    cv2.imwrite(os.path.join(args.outdir, "ecc_mask.png"), mask)

    warp, cc = ecc_align(tpl, img, mask=mask, motion=cv2.MOTION_AFFINE)
    if warp is None or cc < args.min_cc:
        raise RuntimeError(f"ECC failed or cc too low: cc={cc:.4f} (min {args.min_cc})")

    aligned = warp_affine(img, warp, norm_wh)
    cv2.imwrite(os.path.join(args.outdir, "aligned_norm.png"), aligned)
    print(f"[OK] ECC cc={cc:.4f} aligned -> {os.path.join(args.outdir, 'aligned_norm.png')}")

    if args.debug_dump_sizes:
        print(f"[DBG] template_norm={tpl_norm.shape[1]}x{tpl_norm.shape[0]}  image_norm={img_norm.shape[1]}x{img_norm.shape[0]}")

    if args.debug_save_warp:
        warp_path = os.path.join(args.outdir, "warp.json")
        with open(warp_path, "w", encoding="utf-8") as f:
            json.dump({"ecc_cc": float(cc), "warp": warp.tolist()}, f, indent=2)
        print(f"[DBG] saved warp -> {warp_path}")

        # Debug overlay: show icon ROIs + data ROIs on aligned image
        dbg = aligned.copy()
        idx = 1
        for n in args.icons:
            f = icon_fields.get(n)
            if not f:
                continue
            draw_roi(dbg, f.roi, f"ICON:{n}", idx)
            idx += 1
        for n in selected_names:
            f = data_fields[n]
            draw_roi(dbg, f.roi, f"DATA:{n}", idx)
            idx += 1
        cv2.imwrite(os.path.join(args.outdir, "aligned_rois_overlay.png"), dbg)

    if args.debug_save_overlays:
        # Sanity-check overlay in the opposite direction: warp the template into the input image space.
        try:
            inv = cv2.invertAffineTransform(warp.astype(np.float32))
            tpl_into_img = cv2.warpAffine(tpl_norm, inv, (img_norm.shape[1], img_norm.shape[0]))
            dbg2 = tpl_into_img.copy()
            for f in list(fields.values()) + list(icon_fields.values()):
                x,y,w,h = f.roi
                cv2.rectangle(dbg2, (x,y), (x+w, y+h), (0,0,0), 2)
                cv2.putText(dbg2, f.name, (x, max(0,y-5)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,0), 2, cv2.LINE_AA)
            cv2.imwrite(os.path.join(args.outdir, "template_into_image_overlay.png"), dbg2)
        except Exception as e:
            print(f"[WARN] debug_save_overlays failed: {e}")

    # OCR each selected field (right now tuned for compressor_starts)
    results = {
        "image": os.path.basename(args.image),
        "ecc_cc": cc,
        "normalized_size": {"w": norm_wh[0], "h": norm_wh[1]},
        "fields": {}
    }

    for name in selected_names:
        f = data_fields[name]

        # Slightly expand ROI to avoid cutting characters (e.g. '-' sign on the left)
        roi_base = {"x": f.roi[0], "y": f.roi[1], "w": f.roi[2], "h": f.roi[3]}
        if f.ftype in ("int", "float", "number"):
            roi_pad = pad_roi_px(
                roi_base,
                img_w=aligned.shape[1], img_h=aligned.shape[0],
                pad_pct=args.roi_pad_pct,
                pad_left_extra_pct=args.roi_pad_left_extra_pct,
                pad_right_extra_pct=args.roi_pad_right_extra_pct,
                pad_top_extra_pct=args.roi_pad_top_extra_pct,
                pad_bot_extra_pct=args.roi_pad_bot_extra_pct,
            )
        else:
            roi_pad = pad_roi_px(
                roi_base,
                img_w=aligned.shape[1], img_h=aligned.shape[0],
                pad_pct=args.roi_pad_pct,
            )
        roi_tuple = (roi_pad["x"], roi_pad["y"], roi_pad["w"], roi_pad["h"])
        roi_img = crop(aligned, roi_tuple)
        raw_path = os.path.join(args.outdir, f"roi_{name}_raw.png")
        cv2.imwrite(raw_path, roi_img)

        # For now: digit preprocessing (works for compressor_starts)
        prep = prep_for_digits(roi_img)
        prep_path = os.path.join(args.outdir, f"roi_{name}_prep.png")
        cv2.imwrite(prep_path, prep)

        txt = tesseract_ocr_digits_file(prep_path, psm=7)
        val = parse_4digits(txt) if name == "compressor_starts" else None

        results["fields"][name] = {
            "type": f.ftype,
            "roi_px": {"x": f.roi[0], "y": f.roi[1], "w": f.roi[2], "h": f.roi[3]},
            "tesseract_raw": txt,
            "value": val,
            "paths": {
                "raw": os.path.basename(raw_path),
                "prep": os.path.basename(prep_path),
            }
        }

        print(f"  {name}: (raw='{txt}') value={val}")

    out_json = os.path.join(args.outdir, "result.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"Saved: {out_json}")


if __name__ == "__main__":
    main()
