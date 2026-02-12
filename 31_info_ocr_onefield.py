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


def clamp_roi(x: int, y: int, w: int, h: int, img_w: int, img_h: int) -> Tuple[int, int, int, int]:
    x = max(0, min(x, img_w - 1))
    y = max(0, min(y, img_h - 1))
    w = max(1, min(w, img_w - x))
    h = max(1, min(h, img_h - y))
    return x, y, w, h


def expand_roi(
    roi: Tuple[int, int, int, int],
    img_wh: Tuple[int, int],
    pad_ltrb_px: Tuple[int, int, int, int],
    pad_pct: float = 0.0,
    extra_left_px: int = 0,
) -> Tuple[int, int, int, int]:
    """
    Expand ROI by pixels and/or percent (relative to ROI size), then clamp.
    pad_pct applies to both x and y dimensions (e.g., 0.08 => 8% of w/h).
    """
    x, y, w, h = roi
    img_w, img_h = img_wh

    add_x = int(round(w * pad_pct))
    add_y = int(round(h * pad_pct))

    l, t, r, b = pad_ltrb_px
    l += add_x + extra_left_px
    r += add_x
    t += add_y
    b += add_y

    x2 = x - l
    y2 = y - t
    w2 = w + l + r
    h2 = h + t + b

    return clamp_roi(x2, y2, w2, h2, img_w, img_h)


def crop(img: np.ndarray, roi: Tuple[int, int, int, int]) -> np.ndarray:
    x, y, w, h = roi
    return img[y:y+h, x:x+w]


def draw_roi(img: np.ndarray, roi: Tuple[int, int, int, int], label: str, idx: int) -> None:
    x, y, w, h = roi
    # black rectangle with white border for contrast
    cv2.rectangle(img, (x, y), (x+w, y+h), (0, 0, 0), 3, cv2.LINE_AA)
    cv2.rectangle(img, (x, y), (x+w, y+h), (255, 255, 255), 1, cv2.LINE_AA)
    # label in yellow with black shadow
    txt = f"{idx}:{label}"
    cv2.putText(img, txt, (x, max(0, y-8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, txt, (x, max(0, y-8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)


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


def ecc_align(template_bgr: np.ndarray, image_bgr: np.ndarray, mask: Optional[np.ndarray],
              motion=cv2.MOTION_AFFINE, max_iter: int = 160, eps: float = 1e-6) -> Tuple[Optional[np.ndarray], float]:
    """
    Returns (warp_matrix 2x3, cc). If fails: (None, 0.0)
    """
    tpl = cv2.cvtColor(template_bgr, cv2.COLOR_BGR2GRAY)
    img = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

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

def tesseract_ocr_file(img_path: str, whitelist: str, psm: int = 7) -> str:
    """
    Run tesseract on a file. Returns recognized text.
    """
    cmd = [
        "tesseract", img_path, "stdout",
        "-l", "eng",
        "--oem", "1",
        "--psm", str(psm),
        "-c", f"tessedit_char_whitelist={whitelist}",
    ]
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL)
        return out.decode("utf-8", errors="ignore").strip()
    except Exception:
        return ""


def prep_for_text(bgr_crop: np.ndarray, invert_to_black_on_white: bool = True) -> np.ndarray:
    """
    Preprocess to a clean binary image for Tesseract.
    Ensures black text on white background (if invert_to_black_on_white=True).
    """
    g = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2GRAY)

    # local contrast (helps with moire / non-uniform lighting)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    g = clahe.apply(g)

    # denoise while keeping edges
    g = cv2.bilateralFilter(g, 7, 50, 50)

    # upscale for OCR
    g = cv2.resize(g, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)

    # adaptive threshold (text vs bright background)
    bw = cv2.adaptiveThreshold(
        g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY,
        41, 9
    )

    # remove tiny noise
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=1)

    if invert_to_black_on_white:
        # Ensure black text on white:
        # If most pixels are black, invert; if most are white, keep.
        mean_val = float(np.mean(bw))
        # In THRESH_BINARY, white background => mean high (~200+).
        # If mean is low, we likely have white text on black background.
        if mean_val < 127.0:
            bw = cv2.bitwise_not(bw)

    return bw


def parse_int(s: str) -> Optional[int]:
    s = s.strip()
    m = re.search(r"-?\d+", s)
    if not m:
        return None
    try:
        return int(m.group(0))
    except ValueError:
        return None


def parse_float(s: str) -> Optional[float]:
    s = s.strip().replace(",", ".")
    m = re.search(r"-?\d+(?:\.\d+)?", s)
    if not m:
        return None
    try:
        return float(m.group(0))
    except ValueError:
        return None


def parse_4digits(s: str) -> Optional[int]:
    s = re.sub(r"\D+", "", s)
    if len(s) < 4:
        return None
    s = s[-4:]
    try:
        return int(s)
    except ValueError:
        return None


def whitelist_for_field(ftype: str, field_name: str) -> str:
    # compressor_starts: digits only
    if field_name == "compressor_starts":
        return "0123456789"
    # generic
    if ftype == "float":
        return "-0123456789."
    if ftype == "int":
        return "-0123456789"
    return "-0123456789."


# -----------------------------
# Main
# -----------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--template-image", required=True)
    ap.add_argument("--template-rois", required=True, help="data fields JSON (e.g. 151906.json)")
    ap.add_argument("--icon-rois", required=True, help="icon ROIs JSON (icons_only.json)")
    ap.add_argument("--icons", nargs="+", required=True, help="icons to use for ECC mask")
    ap.add_argument("--include", nargs="*", default=None, help="optional list of field names to OCR (default: all numeric-like)")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--min-cc", type=float, default=0.85)

    # ROI padding options
    ap.add_argument("--roi-pad-pct", type=float, default=0.08,
                    help="expand each ROI by this percent of its own w/h (default 0.08 = 8%%)")
    ap.add_argument("--roi-pad-px", type=int, nargs=4, default=[2, 2, 2, 2],
                    metavar=("L", "T", "R", "B"),
                    help="expand each ROI by these pixels (in normalized space). default: 2 2 2 2")
    ap.add_argument("--signed-left-extra-px", type=int, default=10,
                    help="extra left padding for signed numeric fields (to keep '-' visible). default 10")

    # debug artifacts (always safe; no behavior change)
    ap.add_argument("--save-warp", action="store_true", help="save warp matrix to warp.json")
    ap.add_argument("--save-ecc-mask", action="store_true", help="save ecc_mask.png")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    # Load fields
    data_fields, norm_wh1 = load_fields(args.template_rois)
    icon_fields, norm_wh2 = load_fields(args.icon_rois)
    if norm_wh1 != norm_wh2:
        raise RuntimeError(f"normalized_size mismatch: template-rois={norm_wh1} icon-rois={norm_wh2}")
    norm_wh = norm_wh1  # (w,h)

    # Filter fields to OCR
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

    # ECC mask from icons
    mask = build_ecc_mask(norm_wh, icon_fields, args.icons)
    if args.save_ecc_mask:
        cv2.imwrite(os.path.join(args.outdir, "ecc_mask.png"), mask)

    warp, cc = ecc_align(tpl, img, mask=mask, motion=cv2.MOTION_AFFINE)
    if warp is None or cc < args.min_cc:
        raise RuntimeError(f"ECC failed or cc too low: cc={cc:.4f} (min {args.min_cc})")

    if args.save_warp:
        with open(os.path.join(args.outdir, "warp.json"), "w", encoding="utf-8") as f:
            json.dump({"cc": cc, "warp_2x3": warp.tolist()}, f, indent=2)

    aligned = warp_affine(img, warp, norm_wh)
    aligned_path = os.path.join(args.outdir, "aligned_norm.png")
    cv2.imwrite(aligned_path, aligned)
    print(f"[OK] ECC cc={cc:.4f} aligned -> {aligned_path}")

    # Debug overlay: icon ROIs + data ROIs (expanded)
    dbg = aligned.copy()
    idx = 1
    for n in args.icons:
        f = icon_fields.get(n)
        if not f:
            continue
        draw_roi(dbg, f.roi, f"ICON:{n}", idx)
        idx += 1

    img_w, img_h = norm_wh[0], norm_wh[1]
    for n in selected_names:
        f = data_fields[n]
        roi_exp = expand_roi(
            f.roi, (img_w, img_h),
            pad_ltrb_px=tuple(args.roi_pad_px),
            pad_pct=args.roi_pad_pct,
            extra_left_px=(args.signed_left_extra_px if f.ftype in ("int", "float") and n != "compressor_starts" else 0),
        )
        draw_roi(dbg, roi_exp, f"DATA:{n}", idx)
        idx += 1
    cv2.imwrite(os.path.join(args.outdir, "aligned_rois_overlay.png"), dbg)

    results = {
        "image": os.path.basename(args.image),
        "ecc_cc": cc,
        "normalized_size": {"w": norm_wh[0], "h": norm_wh[1]},
        "roi_padding": {
            "roi_pad_pct": args.roi_pad_pct,
            "roi_pad_px": {"l": args.roi_pad_px[0], "t": args.roi_pad_px[1], "r": args.roi_pad_px[2], "b": args.roi_pad_px[3]},
            "signed_left_extra_px": args.signed_left_extra_px,
        },
        "fields": {}
    }

    for name in selected_names:
        f = data_fields[name]

        extra_left = 0
        if f.ftype in ("int", "float") and name != "compressor_starts":
            extra_left = args.signed_left_extra_px

        roi_exp = expand_roi(
            f.roi, (img_w, img_h),
            pad_ltrb_px=tuple(args.roi_pad_px),
            pad_pct=args.roi_pad_pct,
            extra_left_px=extra_left,
        )

        roi_img = crop(aligned, roi_exp)
        raw_path = os.path.join(args.outdir, f"roi_{name}_raw.png")
        cv2.imwrite(raw_path, roi_img)

        bw = prep_for_text(roi_img, invert_to_black_on_white=True)
        prep_path = os.path.join(args.outdir, f"roi_{name}_prep.png")
        cv2.imwrite(prep_path, bw)

        wl = whitelist_for_field(f.ftype, name)
        txt = tesseract_ocr_file(prep_path, whitelist=wl, psm=7)

        if name == "compressor_starts":
            val = parse_4digits(txt)
        else:
            # basic generic parsing (we’ll refine per field later)
            val = parse_int(txt) if f.ftype == "int" else parse_float(txt)

        results["fields"][name] = {
            "type": f.ftype,
            "roi_px": {"x": f.roi[0], "y": f.roi[1], "w": f.roi[2], "h": f.roi[3]},
            "roi_px_expanded": {"x": roi_exp[0], "y": roi_exp[1], "w": roi_exp[2], "h": roi_exp[3]},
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

