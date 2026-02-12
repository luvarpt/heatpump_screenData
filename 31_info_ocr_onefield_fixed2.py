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


def clamp_roi(roi: Tuple[int, int, int, int], W: int, H: int) -> Tuple[int, int, int, int]:
    """Clamp ROI to image bounds."""
    x, y, w, h = roi
    x = max(0, min(x, W - 1))
    y = max(0, min(y, H - 1))
    w = max(1, min(w, W - x))
    h = max(1, min(h, H - y))
    return x, y, w, h


def expand_numeric_roi(roi: Tuple[int, int, int, int], W: int, H: int) -> Tuple[int, int, int, int]:
    """Expand ROI so OCR doesn't lose minus signs / edge pixels.

    Heuristic based on ROI height (works well for these UI fonts).
    """
    x, y, w, h = roi
    pad_l = int(round(h * 0.40))
    pad_r = int(round(h * 0.15))
    pad_t = int(round(h * 0.25))
    pad_b = int(round(h * 0.25))
    return clamp_roi((x - pad_l, y - pad_t, w + pad_l + pad_r, h + pad_t + pad_b), W, H)


def expand_roi_by_height(
    roi: Tuple[int, int, int, int],
    W: int,
    H: int,
    *,
    left_h: float = 0.35,
    right_h: float = 0.12,
    top_h: float = 0.25,
    bottom_h: float = 0.25,
) -> Tuple[int, int, int, int]:
    """Expand ROI by fractions of its height.

    This is robust across font sizes and helps prevent cropping of minus signs
    and tight right edges.
    """
    x, y, w, h = roi
    pad_l = int(round(h * left_h))
    pad_r = int(round(h * right_h))
    pad_t = int(round(h * top_h))
    pad_b = int(round(h * bottom_h))
    return clamp_roi((x - pad_l, y - pad_t, w + pad_l + pad_r, h + pad_t + pad_b), W, H)


def draw_roi(img: np.ndarray, roi: Tuple[int, int, int, int], label: str, idx: int) -> None:
    x, y, w, h = roi
    # Black rectangle with white border for contrast
    cv2.rectangle(img, (x, y), (x+w, y+h), (0, 0, 0), 3, cv2.LINE_AA)
    cv2.rectangle(img, (x, y), (x+w, y+h), (255, 255, 255), 1, cv2.LINE_AA)
    # Label in yellow
    txt = f"{idx}:{label}"
    cv2.putText(img, txt, (x, y-8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, txt, (x, y-8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)


def affine_rect_to_bbox(roi: Tuple[int, int, int, int], M: np.ndarray) -> Tuple[int, int, int, int]:
    """Transform an axis-aligned rect by affine matrix and return axis-aligned bbox."""
    x, y, w, h = roi
    pts = np.array([
        [x, y],
        [x + w, y],
        [x + w, y + h],
        [x, y + h],
    ], dtype=np.float32)
    pts = pts.reshape((-1, 1, 2))
    dst = cv2.transform(pts, M).reshape((-1, 2))
    xs = dst[:, 0]
    ys = dst[:, 1]
    min_x = int(np.floor(xs.min()))
    max_x = int(np.ceil(xs.max()))
    min_y = int(np.floor(ys.min()))
    max_y = int(np.ceil(ys.max()))
    return min_x, min_y, max_x - min_x, max_y - min_y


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
    # IMPORTANT:
    # OpenCV's findTransformECC returns a warp that is typically applied with the
    # WARP_INVERSE_MAP flag (see OpenCV docs/examples). Without this, you'll often
    # see a systematic drift in overlays/ROIs (especially toward image corners).
    return cv2.warpAffine(
        img,
        warp,
        (w, h),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )


# -----------------------------
# OCR (Tesseract CLI)
# -----------------------------

def tesseract_ocr_digits(img_gray: np.ndarray, psm: int = 7) -> str:
    """
    Uses tesseract CLI. Returns stripped text.
    """
    # write temp png to outdir caller (we'll pass via a path)
    raise RuntimeError("Use tesseract_ocr_digits_file()")


def tesseract_ocr_digits_file(img_path: str, psm: int = 7, whitelist: str = "0123456789-.") -> str:
    """
    Run tesseract on a file. Returns recognized text.
    """
    # -l eng is fine for digits, but can omit. We'll keep it explicit.
    # whitelist
    cmd = [
        "tesseract", img_path, "stdout",
        "-l", "eng",
        "--psm", str(psm),
        "-c", f"tessedit_char_whitelist={whitelist}",
        "-c", "classify_bln_numeric_mode=1",
    ]
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL)
        txt = out.decode("utf-8", errors="ignore").strip()
        return txt
    except Exception:
        return ""


def prep_for_digits(bgr_crop: np.ndarray) -> np.ndarray:
    """
    Reasonably robust preprocessing for 4-digit dark text on bright background.
    """
    g = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2GRAY)

    # contrast normalize
    g = cv2.normalize(g, None, 0, 255, cv2.NORM_MINMAX)

    # denoise while keeping edges
    g = cv2.bilateralFilter(g, 7, 50, 50)

    # upscale for tesseract
    g = cv2.resize(g, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)

    # adaptive threshold tends to beat global due to moire / uneven light
    th = cv2.adaptiveThreshold(
        g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV,
        41, 9
    )

    # small morph cleanup
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=1)

    return th


def parse_4digits(s: str) -> Optional[int]:
    # keep only digits
    s = re.sub(r"\D+", "", s)
    if len(s) < 4:
        return None
    # if tesseract returns more, take last 4 (often has junk prefix)
    s = s[-4:]
    try:
        return int(s)
    except ValueError:
        return None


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
    ap.add_argument("--include", nargs="*", default=None, help="optional list of field names to OCR (default: all)")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--min-cc", type=float, default=0.85)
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

    # Optional debug: overlay template ROIs back onto the *input* image.
    # Since we warp the input image with WARP_INVERSE_MAP, the warp matrix itself
    # maps template -> image coordinates.
    overlay_on_input = img.copy()
    idx = 1
    for icon_name, icon_roi in icon_fields.items():
        bbox = affine_rect_to_bbox(icon_roi, warp)
        draw_roi(overlay_on_input, bbox, f"ICON:{icon_name}", idx)
        idx += 1
    for n in selected_names:
        bbox = affine_rect_to_bbox(data_fields[n].roi, warp)
        draw_roi(overlay_on_input, bbox, f"DATA:{n}", idx)
        idx += 1
    cv2.imwrite(os.path.join(args.outdir, "overlay_on_input.png"), overlay_on_input)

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
        roi_dbg = expand_roi_by_height(f.roi, dbg.shape[1], dbg.shape[0])
        draw_roi(dbg, roi_dbg, f"DATA:{n}", idx)
        idx += 1
    cv2.imwrite(os.path.join(args.outdir, "aligned_rois_overlay.png"), dbg)

    # OCR each selected field (right now tuned for compressor_starts)
    results = {
        "image": os.path.basename(args.image),
        "ecc_cc": cc,
        "normalized_size": {"w": norm_wh[0], "h": norm_wh[1]},
        "fields": {}
    }

    for name in selected_names:
        f = data_fields[name]
        # Expand ROI slightly to avoid losing edge pixels (e.g., minus sign or rightmost digit)
        roi = expand_roi_by_height(f.roi, aligned.shape[1], aligned.shape[0])
        roi_img = crop(aligned, roi)
        raw_path = os.path.join(args.outdir, f"roi_{name}_raw.png")
        cv2.imwrite(raw_path, roi_img)

        # For now: digit preprocessing (works for compressor_starts)
        prep = prep_for_digits(roi_img)
        prep_path = os.path.join(args.outdir, f"roi_{name}_prep.png")
        cv2.imwrite(prep_path, prep)

        # compressor_starts is always 4 digits; other numeric fields may include '-' or '.'
        wl = "0123456789" if name == "compressor_starts" else "0123456789-."
        txt = tesseract_ocr_digits_file(prep_path, psm=7, whitelist=wl)
        val = parse_4digits(txt) if name == "compressor_starts" else None

        results["fields"][name] = {
            "type": f.ftype,
            "roi_px": {"x": roi[0], "y": roi[1], "w": roi[2], "h": roi[3]},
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

