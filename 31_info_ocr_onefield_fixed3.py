#!/usr/bin/env python3
import argparse
import json
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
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
    # 1) gray
    g = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2GRAY)

    # 2) (voliteľné) CLAHE – často pomôže na fotkách displeja
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    g = clahe.apply(g)

    # 3) denoise (jemne)
    g = cv2.medianBlur(g, 3)

    # 4) adaptive threshold helps with uneven illumination on screen photos
    bw = cv2.adaptiveThreshold(
        g,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        5,
    )

    # 5) normalizuj polaritu: chceme čierne čísla na bielom pozadí
    # (ak je väčšina pixlov čierna, invertni)
    if np.mean(bw) < 127:
        bw = cv2.bitwise_not(bw)

    # 6) light close – reconnect thin strokes without over-filling holes
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, k, iterations=1)

    # 7) padding (biely)
    bw = cv2.copyMakeBorder(bw, 8, 8, 8, 8, cv2.BORDER_CONSTANT, value=255)

    return bw


def prep_for_float(bgr_crop: np.ndarray) -> np.ndarray:
    """
    Lighter preprocessing for decimal values (preserve dots and thin strokes).
    """
    g = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2GRAY)
    g = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(g)
    # Start with Otsu for cleaner digits; adaptive often over-fragments dots.
    _, bw = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if np.mean(bw) < 127:
        bw = cv2.bitwise_not(bw)
    bw = cv2.copyMakeBorder(bw, 8, 8, 8, 8, cv2.BORDER_CONSTANT, value=255)
    return bw


def strip_leading_border_artifacts(bw: np.ndarray, *, max_cols: int = 6) -> np.ndarray:
    """
    Remove any left-edge vertical artifacts (caused by ROI expansion)
    so tesseract doesn't confuse them with a digit.
    """
    if bw is None or bw.size == 0:
        return bw
    h, w = bw.shape[:2]
    if w <= max_cols:
        return bw
    inv = (bw < 128).astype(np.uint8)
    cols_to_clear = 0
    for i in range(min(max_cols, w)):
        col_black = int(inv[:, i].sum())
        if col_black >= int(0.55 * h):
            cols_to_clear = i + 1
        else:
            break
    if cols_to_clear > 0:
        bw = bw.copy()
        bw[:, :cols_to_clear] = 255
    return bw


def _bw_from_bgr(bgr_crop: np.ndarray) -> np.ndarray:
    g = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2GRAY)
    _, bw = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if np.mean(bw) < 127:
        bw = cv2.bitwise_not(bw)
    return bw


def left_edge_black_ratio(bgr_crop: np.ndarray, cols: int = 2) -> float:
    bw = _bw_from_bgr(bgr_crop)
    black = bw < 128
    h, w = black.shape[:2]
    if w <= 0 or h <= 0:
        return 0.0
    cols = max(1, min(cols, w))
    left = int(black[:, :cols].sum())
    return float(left) / float(h * cols)


def right_edge_black_ratio(bgr_crop: np.ndarray, cols: int = 2) -> float:
    bw = _bw_from_bgr(bgr_crop)
    black = bw < 128
    h, w = black.shape[:2]
    if w <= 0 or h <= 0:
        return 0.0
    cols = max(1, min(cols, w))
    right = int(black[:, w - cols:w].sum())
    return float(right) / float(h * cols)


def looks_like_missing(bgr_crop: np.ndarray) -> bool:
    """
    Detect a '--' placeholder (two short horizontal dashes).
    """
    bw = _bw_from_bgr(bgr_crop)
    inv = (bw < 128).astype(np.uint8)
    num, _, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=8)

    comps = []
    for i in range(1, num):
        x, y, w, h, area = stats[i]
        if area < 20:
            continue
        comps.append((w, h, area))

    black_ratio = float(inv.sum()) / float(inv.size)
    if not comps:
        return True
    if len(comps) <= 2:
        h_img = bw.shape[0]
        dash_like = 0
        for w, h, _ in comps:
            if w >= h * 2.0 and h <= 0.45 * h_img:
                dash_like += 1
        if dash_like >= 2:
            return True
        if dash_like >= 1 and black_ratio < 0.08:
            return True
    return False


def decimal_digits(s: str) -> int:
    s = s or ""
    if "." not in s:
        return 0
    parts = s.split(".", 1)
    return len(re.sub(r"\D+", "", parts[1]))


def detect_minus_sign(bgr_crop: np.ndarray) -> bool:
    bw = _bw_from_bgr(bgr_crop)
    inv = (bw < 128).astype(np.uint8)
    num, _, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=8)
    h_img, w_img = bw.shape[:2]
    heights = [stats[i][3] for i in range(1, num) if stats[i][4] >= 50]
    digit_min_x = None
    if heights:
        med_h = float(np.median(heights))
        if med_h > 0:
            for i in range(1, num):
                x, y, w, h, area = stats[i]
                if area < 50:
                    continue
                if h >= 0.55 * med_h:
                    digit_min_x = x if digit_min_x is None else min(digit_min_x, x)
    if digit_min_x is None:
        digit_min_x = 0
    for i in range(1, num):
        x, y, w, h, area = stats[i]
        if area < 12:
            continue
        # short, wide-ish component on the left side
        min_w = int(round(w_img * 0.08))
        if h <= 0.45 * h_img and w >= max(h * 1.4, min_w) and x <= 0.6 * w_img:
            if digit_min_x <= 0:
                continue
            if (x + w) >= (digit_min_x - 1):
                continue
            cy = y + (h * 0.5)
            if abs(cy - (h_img * 0.5)) > (h_img * 0.25):
                continue
            return True
    return False


def digit_count(s: str) -> int:
    return len(re.findall(r"\d", s or ""))


def allow_scale_from_text(s: str) -> bool:
    s = s or ""
    return "." not in s and " " not in s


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


def parse_float_value(s: str) -> Optional[float]:
    if not s:
        return None
    s = s.strip().replace(",", ".")
    if not re.search(r"\d", s):
        return None

    # keep digits, minus, dot, spaces
    s = re.sub(r"[^0-9\-\.\s]", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"-\s+", "-", s)

    if not s:
        return None

    m = re.search(r"-?\d+\.\d+", s)
    if m:
        try:
            return float(m.group(0))
        except ValueError:
            pass

    m = re.search(r"-?\d+\s+\d+", s)
    if m:
        try:
            return float(m.group(0).replace(" ", "."))
        except ValueError:
            pass

    m = re.search(r"-?\d+", s)
    if m:
        try:
            return float(m.group(0))
        except ValueError:
            pass

    return None


def parse_float_candidates(s: str) -> List[float]:
    """
    Extract all possible float candidates from a tesseract string.
    """
    if not s:
        return []
    s = s.strip().replace(",", ".")
    if not re.search(r"\d", s):
        return []
    s = re.sub(r"[^0-9\-\.\s]", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"-\s+", "-", s)
    if not s:
        return []

    out: List[float] = []
    for m in re.findall(r"-?\d+\.\d+", s):
        try:
            out.append(float(m))
        except ValueError:
            continue
    if out:
        return out

    for m in re.findall(r"-?\d+\s+\d+", s):
        try:
            out.append(float(m.replace(" ", ".")))
        except ValueError:
            continue
    if out:
        return out

    for m in re.findall(r"-?\d+", s):
        try:
            out.append(float(m))
        except ValueError:
            continue
    return out


def parse_float_from_raw_and_prep(
    raw_txt: str,
    prep_txt: str,
    name: str,
    *,
    prefer_prep: bool = False,
) -> Optional[float]:
    """
    Prefer raw OCR if it yields a plausible temperature; otherwise fall back to prep.
    """
    cands_raw = parse_float_candidates(raw_txt)
    val_raw = float_from_candidates(cands_raw, name, allow_scale=allow_scale_from_text(raw_txt))
    cands_prep = parse_float_candidates(prep_txt)
    val_prep = float_from_candidates(cands_prep, name, allow_scale=allow_scale_from_text(prep_txt))

    if prefer_prep and val_prep is not None and is_plausible_temp(val_prep, name):
        return val_prep

    if val_raw is not None and is_plausible_temp(val_raw, name):
        return val_raw

    if val_prep is not None:
        return val_prep
    return val_raw


def temp_limits(name: str) -> Tuple[float, float]:
    outdoor_fields = {"outdoor_current_c", "outdoor_avg24h_c"}
    if name in outdoor_fields:
        return -30.0, 40.0
    return -30.0, 90.0


def is_plausible_temp(v: float, name: str) -> bool:
    temp_fields = {
        "buffer_temp_c",
        "dhw_temp_c",
        "outdoor_current_c",
        "outdoor_avg24h_c",
        "indoor_current_c",
        "indoor_avg24h_c",
        "primary_in_c",
        "primary_out_c",
        "secondary_in_c",
        "secondary_out_c",
    }
    if name not in temp_fields:
        return True
    lo, hi = temp_limits(name)
    return lo <= v <= hi


def float_from_candidates(cands: List[float], name: str, *, allow_scale: bool = True) -> Optional[float]:
    if not cands:
        return None

    # Typical temperature range for these fields.
    temp_fields = {
        "buffer_temp_c",
        "dhw_temp_c",
        "outdoor_current_c",
        "outdoor_avg24h_c",
        "indoor_current_c",
        "indoor_avg24h_c",
        "primary_in_c",
        "primary_out_c",
        "secondary_in_c",
        "secondary_out_c",
    }

    def temp_score(v: float) -> int:
        lo, hi = temp_limits(name)
        if v < lo or v > hi:
            return 0
        return 2 if -15 <= v <= 60 else 1

    if name in temp_fields:
        scored = [(temp_score(v), v) for v in cands]
        scored.sort(reverse=True)
        best = scored[0][1]
        if scored[0][0] > 0:
            return best

        if allow_scale:
            # Heuristic: missing decimal point (e.g., 448 -> 44.8, 76 -> 7.6)
            alt = []
            for v in cands:
                if abs(v) >= 100:
                    alt.append(v / 10.0)
                elif abs(v) >= 20:
                    alt.append(v / 10.0)
            if alt:
                alt_scored = [(temp_score(v), v) for v in alt]
                alt_scored.sort(reverse=True)
                if alt_scored[0][0] > 0:
                    return alt_scored[0][1]

    # Fallback: only allow out-of-range for non-temp fields.
    if name in temp_fields:
        return None
    return cands[0]


def digit_hole_counts_from_bw(bw: np.ndarray, expected_digits: Optional[int] = None) -> List[int]:
    """
    Estimate number of holes per digit (left-to-right) from a binary image.
    Expects black digits on white background.
    """
    if bw is None or bw.size == 0:
        return []

    inv = cv2.threshold(bw, 127, 255, cv2.THRESH_BINARY_INV)[1]
    num, _, stats, _ = cv2.connectedComponentsWithStats(inv)

    comps = []
    for i in range(1, num):
        x, y, w, h, area = stats[i]
        if area < 50:
            continue
        comps.append((x, y, w, h, area))

    if not comps:
        return []

    heights = [h for _, _, _, h, _ in comps]
    med_h = float(np.median(heights)) if heights else 0.0
    if med_h <= 0:
        return []

    digit_comps = [c for c in comps if c[3] >= 0.5 * med_h]
    digit_comps.sort(key=lambda c: c[0])
    if expected_digits and len(digit_comps) > expected_digits:
        digit_comps = sorted(digit_comps, key=lambda c: c[4], reverse=True)[:expected_digits]
        digit_comps.sort(key=lambda c: c[0])

    holes = []
    for x, y, w, h, _ in digit_comps:
        digit = inv[y:y+h, x:x+w]
        contours, hierarchy = cv2.findContours(digit, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        hole_count = 0
        if hierarchy is not None:
            for hinfo in hierarchy[0]:
                if hinfo[3] != -1:
                    hole_count += 1
        holes.append(hole_count)
    return holes


def correct_digits_by_holes(raw: str, holes: List[int], *, allow_zero: bool = True) -> str:
    if not raw or not holes:
        return raw
    digits = [ch for ch in raw if ch.isdigit()]
    if len(digits) != len(holes):
        return raw

    corrected = []
    for d, h in zip(digits, holes):
        if h >= 2 and (d in ("3", "2") or (allow_zero and d == "0")):
            corrected.append("8")
        else:
            corrected.append(d)

    it = iter(corrected)
    out = []
    for ch in raw:
        if ch.isdigit():
            out.append(next(it, ch))
        else:
            out.append(ch)
    return "".join(out)


def classify_hc_mode(bgr_crop: np.ndarray) -> Tuple[Optional[str], Dict[str, float]]:
    """
    Rough heating/cooling classifier based on dominant icon color.
    Returns (label, stats) where label is 'cooling', 'heating', or None.
    """
    hsv = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2HSV)
    h = hsv[:, :, 0]
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]

    mask = (s > 40) & (v > 40)
    mask_count = float(np.count_nonzero(mask))
    if mask_count < 50:
        return None, {"mask_px": mask_count, "blue_ratio": 0.0, "warm_ratio": 0.0}

    blue = mask & (h >= 90) & (h <= 140)
    warm = mask & ((h <= 25) | (h >= 160))

    blue_ratio = float(np.count_nonzero(blue)) / mask_count
    warm_ratio = float(np.count_nonzero(warm)) / mask_count

    label = None
    if blue_ratio > 0.15 and blue_ratio > warm_ratio * 1.2:
        label = "cooling"
    elif warm_ratio > 0.15 and warm_ratio > blue_ratio * 1.2:
        label = "heating"

    return label, {
        "mask_px": mask_count,
        "blue_ratio": blue_ratio,
        "warm_ratio": warm_ratio,
    }


def load_hc_mode_icons(path: str) -> List[Tuple[str, np.ndarray]]:
    data = _read_json(path)
    img_path = data.get("image")
    if not img_path:
        raise ValueError(f"{path}: missing 'image' for hc mode icons")

    if os.path.isabs(img_path):
        icon_img_path = Path(img_path)
    else:
        cand = Path(img_path)
        if cand.exists():
            icon_img_path = cand
        else:
            icon_img_path = Path(path).parent / img_path
    icon_img = imread(str(icon_img_path))

    ns = data.get("normalized_size")
    if not ns or "w" not in ns or "h" not in ns:
        raise ValueError(f"{path}: missing normalized_size for hc mode icons")

    icon_img = resize_to(icon_img, (int(ns["w"]), int(ns["h"])))

    out = []
    fields = data.get("fields", [])
    for f in fields:
        name = f.get("name")
        roi_px = f.get("roi_px")
        if not name or not roi_px:
            continue
        roi = (int(roi_px["x"]), int(roi_px["y"]), int(roi_px["w"]), int(roi_px["h"]))
        patch = crop(icon_img, roi)
        out.append((name, patch))

    if not out:
        raise ValueError(f"{path}: no icon patches loaded")
    return out


def _sat_mask(bgr: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]
    m = (s > 50) & (v > 50)
    return (m.astype(np.uint8) * 255)


def classify_hc_mode_templates(bgr_crop: np.ndarray, icon_patches: List[Tuple[str, np.ndarray]]) -> Tuple[Optional[str], Dict[str, float]]:
    if not icon_patches:
        return None, {"best_score": 0.0}

    color_label, color_stats = classify_hc_mode(bgr_crop)
    patches = icon_patches
    if color_label == "cooling":
        patches = [p for p in icon_patches if p[0].startswith("hc_cool")]
    elif color_label == "heating":
        patches = [p for p in icon_patches if p[0].startswith("hc_heat") or p[0] == "hc_off"]
    if not patches:
        patches = icon_patches

    crop_mask = _sat_mask(bgr_crop)
    h, w = crop_mask.shape[:2]

    best_name = None
    best_score = -1.0
    scores = {}

    for name, patch in patches:
        patch_r = cv2.resize(patch, (w, h), interpolation=cv2.INTER_AREA)
        patch_mask = _sat_mask(patch_r)
        score = float(cv2.matchTemplate(crop_mask, patch_mask, cv2.TM_CCOEFF_NORMED)[0][0])
        scores[name] = score
        if score > best_score:
            best_score = score
            best_name = name

    return best_name, {
        "best_score": best_score,
        "scores": scores,
        "color_label": color_label,
        "color_stats": color_stats,
    }


def bool_dot_on(bgr_crop: np.ndarray) -> Tuple[bool, float]:
    """
    Detect green status dot.
    Returns (is_on, green_ratio).
    """
    hsv = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([35, 40, 40], np.uint8), np.array([95, 255, 255], np.uint8))
    ratio = float(np.count_nonzero(mask)) / float(mask.size)
    return ratio > 0.02, ratio


# -----------------------------
# Main
# -----------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--template-image", required=True)
    ap.add_argument("--template-rois", required=True, help="data fields JSON (e.g. 151906.json)")
    ap.add_argument("--icon-rois", required=True, help="icon ROIs JSON (icons_only.json)")
    ap.add_argument("--hc-mode-icons", default=None, help="hc mode icons JSON (e.g. hc_mode_icons.json)")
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
    for icon_name, icon_field in icon_fields.items():
        # icon_fields maps name -> Field; affine_rect_to_bbox expects a raw (x,y,w,h) tuple
        bbox = affine_rect_to_bbox(icon_field.roi, warp)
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

    # Optional: load hc mode icon patches
    hc_mode_icons = None
    if args.hc_mode_icons:
        hc_mode_icons = load_hc_mode_icons(args.hc_mode_icons)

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

        # For now: digit preprocessing
        prep = prep_for_digits(roi_img) if f.ftype == "int" else prep_for_float(roi_img)
        prep_path = os.path.join(args.outdir, f"roi_{name}_prep.png")
        cv2.imwrite(prep_path, prep)

        # compressor_starts/hrs are 4-digit integers; other numeric fields may include '-' or '.'
        if f.ftype == "int":
            wl = "0123456789"
            prep = strip_leading_border_artifacts(prep)
            cv2.imwrite(prep_path, prep)
            txt = tesseract_ocr_digits_file(prep_path, psm=7, whitelist=wl)
            holes = digit_hole_counts_from_bw(prep, expected_digits=4)
            txt_corr = correct_digits_by_holes(txt, holes, allow_zero=False)
            val_prep = parse_4digits(txt_corr)
            val = val_prep
            txt_sign = ""
            raw_txt_plain = tesseract_ocr_digits_file(raw_path, psm=7, whitelist=wl)
            raw_txt_plain = correct_digits_by_holes(raw_txt_plain, holes, allow_zero=False)
            val_raw_plain = parse_4digits(raw_txt_plain)
            raw_digits_plain = digit_count(raw_txt_plain)
            raw_pad = cv2.copyMakeBorder(roi_img, 8, 8, 12, 8, cv2.BORDER_CONSTANT, value=255)
            raw_pad_path = os.path.join(args.outdir, f"roi_{name}_raw_pad.png")
            cv2.imwrite(raw_pad_path, raw_pad)
            raw_txt_pad = tesseract_ocr_digits_file(raw_pad_path, psm=7, whitelist=wl)
            raw_txt_pad = correct_digits_by_holes(raw_txt_pad, holes, allow_zero=False)
            val_raw_pad = parse_4digits(raw_txt_pad)
            raw_digits_pad = digit_count(raw_txt_pad)

            # Prefer raw OCR if available; fall back to padded raw, then prep.
            if val_raw_plain is not None:
                val = val_raw_plain
            elif val_raw_pad is not None:
                val = val_raw_pad
            elif val_prep is not None:
                val = val_prep

            if val_raw_plain is not None and val_prep is not None and val_raw_plain != val_prep:
                if str(val_raw_plain).endswith("3") and str(val_prep).endswith("8"):
                    val = val_prep
                elif raw_digits_plain > 4 and digit_count(str(val_prep)) == 4:
                    val = val_prep
            if val_raw_plain is None and val_raw_pad is not None and val_prep is not None and val_raw_pad != val_prep:
                if str(val_raw_pad).endswith("3") and str(val_prep).endswith("8"):
                    val = val_prep
                else:
                    raw_digits_str = re.sub(r"\D+", "", raw_txt_pad or "")
                    prep_digits_str = re.sub(r"\D+", "", str(val_prep))
                    if len(raw_digits_str) == 5 and len(prep_digits_str) == 4:
                        for i in range(len(raw_digits_str)):
                            if raw_digits_str[:i] + raw_digits_str[i+1:] == prep_digits_str:
                                val = val_prep
                                break
        elif f.ftype == "float":
            wl = "0123456789-.,"
            if looks_like_missing(roi_img):
                txt = ""
                txt_sign = ""
                txt_corr = ""
                val = None
            else:
                has_minus = detect_minus_sign(roi_img)
                prep_clean = strip_leading_border_artifacts(prep)
                cv2.imwrite(prep_path, prep_clean)
                txt = tesseract_ocr_digits_file(prep_path, psm=8, whitelist=wl)
                txt_sign = tesseract_ocr_digits_file(prep_path, psm=11, whitelist=wl)
                holes = digit_hole_counts_from_bw(prep_clean)
                txt_corr = correct_digits_by_holes(txt, holes, allow_zero=False)
                txt_sign_corr = correct_digits_by_holes(txt_sign, holes, allow_zero=False)
                holes_last = None
                digit_len = len([ch for ch in txt if ch.isdigit()])
                if holes and digit_len == len(holes):
                    holes_last = holes[-1]

                # OCR raw ROI (plain + padded) and prefer the most plausible one.
                raw_txt_plain = tesseract_ocr_digits_file(raw_path, psm=7, whitelist=wl)
                raw_txt_plain = correct_digits_by_holes(raw_txt_plain, holes, allow_zero=False)
                val_raw_plain = float_from_candidates(
                    parse_float_candidates(raw_txt_plain),
                    f.name,
                    allow_scale=allow_scale_from_text(raw_txt_plain),
                )
                raw_txt_plain8 = tesseract_ocr_digits_file(raw_path, psm=8, whitelist=wl)
                raw_txt_plain8 = correct_digits_by_holes(raw_txt_plain8, holes, allow_zero=False)
                val_raw_plain8 = float_from_candidates(
                    parse_float_candidates(raw_txt_plain8),
                    f.name,
                    allow_scale=allow_scale_from_text(raw_txt_plain8),
                )
                # If either candidate is plausible, prefer the plausible one.
                if val_raw_plain8 is not None and is_plausible_temp(val_raw_plain8, f.name) and (
                    val_raw_plain is None or not is_plausible_temp(val_raw_plain, f.name)
                ):
                    raw_txt_plain = raw_txt_plain8
                    val_raw_plain = val_raw_plain8
                raw_digits_plain = digit_count(raw_txt_plain)

                raw_pad = cv2.copyMakeBorder(roi_img, 8, 8, 12, 8, cv2.BORDER_CONSTANT, value=255)
                raw_pad_path = os.path.join(args.outdir, f"roi_{name}_raw_pad.png")
                cv2.imwrite(raw_pad_path, raw_pad)
                raw_txt_pad = tesseract_ocr_digits_file(raw_pad_path, psm=7, whitelist=wl)
                raw_txt_pad = correct_digits_by_holes(raw_txt_pad, holes, allow_zero=False)
                raw_txt_pad7 = raw_txt_pad
                val_raw_pad = float_from_candidates(
                    parse_float_candidates(raw_txt_pad),
                    f.name,
                    allow_scale=allow_scale_from_text(raw_txt_pad),
                )
                val_raw_pad7 = val_raw_pad
                if (raw_txt_pad7 or "").strip().startswith("-"):
                    has_minus = True
                raw_txt_pad8 = tesseract_ocr_digits_file(raw_pad_path, psm=8, whitelist=wl)
                raw_txt_pad8 = correct_digits_by_holes(raw_txt_pad8, holes, allow_zero=False)
                val_raw_pad8 = float_from_candidates(
                    parse_float_candidates(raw_txt_pad8),
                    f.name,
                    allow_scale=allow_scale_from_text(raw_txt_pad8),
                )
                if val_raw_pad8 is not None and is_plausible_temp(val_raw_pad8, f.name):
                    if val_raw_pad is None or not is_plausible_temp(val_raw_pad, f.name):
                        raw_txt_pad = raw_txt_pad8
                        val_raw_pad = val_raw_pad8
                    else:
                        if digit_count(raw_txt_pad8) > digit_count(raw_txt_pad) and decimal_digits(raw_txt_pad) == 0:
                            raw_txt_pad = raw_txt_pad8
                            val_raw_pad = val_raw_pad8
                        elif decimal_digits(raw_txt_pad8) > decimal_digits(raw_txt_pad):
                            raw_txt_pad = raw_txt_pad8
                            val_raw_pad = val_raw_pad8
                raw_digits_pad = digit_count(raw_txt_pad)
                raw_plain_dec = decimal_digits(raw_txt_plain)
                raw_pad_dec = decimal_digits(raw_txt_pad)

                if not has_minus:
                    txt_sign_corr = txt_sign_corr.lstrip("-")

                raw_txt = raw_txt_plain
                raw_val = val_raw_plain
                raw_digits = raw_digits_plain

                if raw_val is None and val_raw_pad is not None:
                    raw_txt = raw_txt_pad
                    raw_val = val_raw_pad
                    raw_digits = raw_digits_pad
                elif raw_val is not None and val_raw_pad is not None:
                    if raw_pad_dec == 1 and raw_plain_dec != 1 and is_plausible_temp(val_raw_pad, f.name):
                        raw_txt = raw_txt_pad
                        raw_val = val_raw_pad
                        raw_digits = raw_digits_pad

                # If digits touch the left edge, try a wider crop for raw OCR.
                left_ratio = left_edge_black_ratio(roi_img)
                right_ratio = right_edge_black_ratio(roi_img)
                if left_ratio > 0.25 or right_ratio > 0.25:
                    roi_wide = expand_roi_by_height(
                        f.roi,
                        aligned.shape[1],
                        aligned.shape[0],
                        left_h=0.70 if left_ratio > 0.25 else 0.35,
                        right_h=0.70 if right_ratio > 0.25 else 0.12,
                        top_h=0.25,
                        bottom_h=0.25,
                    )
                    roi_img_wide = crop(aligned, roi_wide)
                    raw_wide_path = os.path.join(args.outdir, f"roi_{name}_raw_wide.png")
                    cv2.imwrite(raw_wide_path, roi_img_wide)
                    raw_wide_pad = cv2.copyMakeBorder(roi_img_wide, 8, 8, 12, 8, cv2.BORDER_CONSTANT, value=255)
                    raw_wide_pad_path = os.path.join(args.outdir, f"roi_{name}_raw_wide_pad.png")
                    cv2.imwrite(raw_wide_pad_path, raw_wide_pad)
                    raw_wide_txt_pad = tesseract_ocr_digits_file(raw_wide_pad_path, psm=7, whitelist=wl)
                    raw_wide_txt_pad = correct_digits_by_holes(raw_wide_txt_pad, holes, allow_zero=False)

                    # Also try wide crop without extra padding (often cleaner).
                    raw_wide_txt_plain = tesseract_ocr_digits_file(raw_wide_path, psm=7, whitelist=wl)
                    raw_wide_txt_plain = correct_digits_by_holes(raw_wide_txt_plain, holes, allow_zero=False)
                    raw_wide_txt_plain8 = tesseract_ocr_digits_file(raw_wide_path, psm=8, whitelist=wl)
                    raw_wide_txt_plain8 = correct_digits_by_holes(raw_wide_txt_plain8, holes, allow_zero=False)

                    candidates = [
                        raw_wide_txt_pad,
                        raw_wide_txt_plain,
                        raw_wide_txt_plain8,
                    ]
                    best_txt = None
                    best_val = None
                    best_digits = -1
                    best_dec = -1
                    for cand in candidates:
                        cand_val = float_from_candidates(
                            parse_float_candidates(cand),
                            f.name,
                            allow_scale=allow_scale_from_text(cand),
                        )
                        cand_digits = digit_count(cand)
                        cand_dec = decimal_digits(cand)
                        if cand_val is None:
                            continue
                        if cand_digits > best_digits or (cand_digits == best_digits and cand_dec > best_dec):
                            best_txt = cand
                            best_val = cand_val
                            best_digits = cand_digits
                            best_dec = cand_dec

                    edge_override = left_ratio > 0.25 or right_ratio > 0.25
                    if best_val is not None and (
                        (edge_override and best_val != raw_val) or
                        raw_val is None or
                        best_digits > raw_digits or
                        best_dec > decimal_digits(raw_txt or "")
                    ):
                        raw_txt = best_txt
                        raw_val = best_val
                        raw_digits = best_digits

                # Use sign OCR as a stronger hint when it provides a clean decimal.
                prep_txt = txt_corr
                prep_from_sign = False
                if re.search(r"\d+\.\d$", txt_sign_corr or ""):
                    if not re.search(r"\.\d", txt_corr or ""):
                        prep_txt = txt_sign_corr
                        prep_from_sign = True
                    elif re.search(r"\.\d$", txt_corr or "") and re.search(r"\.8$", txt_sign_corr or ""):
                        prep_txt = txt_sign_corr
                        prep_from_sign = True
                prep_txt = re.sub(r"[^0-9\.\-]+$", "", prep_txt or "")

                outdoor_fields = {"outdoor_current_c", "outdoor_avg24h_c"}
                if prep_from_sign and re.search(r"\.\d", raw_txt or "") and f.name not in outdoor_fields:
                    prep_from_sign = False
                if f.name in outdoor_fields and raw_txt_plain and raw_txt_pad:
                    if decimal_digits(raw_txt_plain) == 1 and decimal_digits(raw_txt_pad) == 1:
                        prep_digits = re.sub(r"\D+", "", prep_txt or "")
                        if prep_digits and "." not in (prep_txt or ""):
                            plain_digits = re.sub(r"\D+", "", raw_txt_plain or "")
                            pad_digits = re.sub(r"\D+", "", raw_txt_pad or "")
                            if pad_digits.startswith(prep_digits[0]) and not plain_digits.startswith(prep_digits[0]):
                                raw_txt = raw_txt_pad
                                raw_val = val_raw_pad
                                raw_digits = raw_digits_pad
                if f.name in outdoor_fields and raw_txt_pad7 and raw_txt_pad8:
                    if decimal_digits(raw_txt_pad7) == 1 and decimal_digits(raw_txt_pad8) == 1:
                        pad7_int = (raw_txt_pad7.split(".", 1)[0] or "").lstrip("-")
                        pad8_int = (raw_txt_pad8.split(".", 1)[0] or "").lstrip("-")
                        if len(pad7_int) == 2 and len(pad8_int) == 1 and pad7_int[0] == pad8_int[0]:
                            dup_txt = pad8_int[0] + raw_txt_pad8.lstrip("-")
                            dup_val = parse_float_value(dup_txt)
                            if dup_val is not None and is_plausible_temp(dup_val, f.name):
                                raw_txt = dup_txt
                                raw_val = dup_val
                                raw_digits = digit_count(dup_txt)
                        if len(pad8_int) == 2 and len(pad7_int) == 1 and digit_count(raw_txt_plain) <= 1:
                            if val_raw_pad8 is not None and is_plausible_temp(val_raw_pad8, f.name):
                                raw_txt = raw_txt_pad8
                                raw_val = val_raw_pad8
                                raw_digits = digit_count(raw_txt_pad8)
                if f.name not in outdoor_fields and raw_txt_pad7 and raw_txt_pad and raw_txt_pad != raw_txt_pad7:
                    prep_digits = re.sub(r"\D+", "", prep_txt or "")
                    pad7_digits = re.sub(r"\D+", "", raw_txt_pad7 or "")
                    if prep_digits and pad7_digits and prep_digits == pad7_digits and left_ratio < 0.2 and right_ratio < 0.2:
                        if raw_txt == raw_txt_pad:
                            raw_txt = raw_txt_pad7
                            raw_val = val_raw_pad7
                            raw_digits = digit_count(raw_txt_pad7)

                if not has_minus:
                    raw_txt = (raw_txt or "").replace("-", "")
                    prep_txt = (prep_txt or "").replace("-", "")
                    txt_sign_corr = (txt_sign_corr or "").replace("-", "")

                prefer_prep = False
                if prep_from_sign and re.search(r"\.\d", prep_txt or ""):
                    if f.name in outdoor_fields:
                        raw_digits = re.sub(r"\D+", "", raw_txt or "")
                        prep_digits = re.sub(r"\D+", "", prep_txt or "")
                        if prep_digits and raw_digits and raw_digits[0] != prep_digits[0]:
                            prefer_prep = True
                    else:
                        prefer_prep = True
                if has_minus and (prep_txt or "").startswith("-") and not (raw_txt or "").startswith("-"):
                    prefer_prep = True
                if has_minus and (prep_txt or "").startswith("-") and (raw_txt or "").startswith("-"):
                    prefer_prep = True
                if re.search(r"\.\d\d", raw_txt or "") and re.search(r"\.\d", prep_txt or ""):
                    prefer_prep = True
                if re.search(r"\.3$", raw_txt or "") and re.search(r"\.8$", prep_txt or ""):
                    prefer_prep = True
                if holes_last is not None and holes_last >= 2:
                    if re.search(r"\.3$", raw_txt or "") and re.search(r"\.8$", prep_txt or ""):
                        prefer_prep = True
                if not re.search(r"\.\d", raw_txt or "") and re.search(r"\.\d", prep_txt or ""):
                    prefer_prep = True
                if prep_from_sign and f.name in outdoor_fields and digit_count(raw_txt or "") > digit_count(prep_txt or ""):
                    prefer_prep = True

                val = parse_float_from_raw_and_prep(raw_txt, prep_txt, f.name, prefer_prep=prefer_prep)
                if val is not None and has_minus:
                    val = -abs(val)
        elif f.ftype == "enum_hc_mode":
            txt = ""
            txt_sign = ""
            if hc_mode_icons:
                txt_corr, stats = classify_hc_mode_templates(roi_img, hc_mode_icons)
                stats["method"] = "template"
            else:
                txt_corr, stats = classify_hc_mode(roi_img)
                stats["method"] = "color"
            val = txt_corr
        elif f.ftype == "bool_dot":
            txt = ""
            txt_sign = ""
            val, ratio = bool_dot_on(roi_img)
            txt_corr = "1" if val else "0"
        else:
            wl = "0123456789-.,"
            txt = tesseract_ocr_digits_file(prep_path, psm=7, whitelist=wl)
            txt_corr = txt
            txt_sign = ""
            val = None

        field_out = {
            "type": f.ftype,
            "roi_px": {"x": roi[0], "y": roi[1], "w": roi[2], "h": roi[3]},
            "raw": txt_corr if txt_corr is not None else "",
            "tesseract_raw": txt,
            "tesseract_sign": txt_sign,
            "value": val,
            "paths": {
                "raw": os.path.basename(raw_path),
                "prep": os.path.basename(prep_path),
            }
        }
        if f.ftype == "enum_hc_mode":
            field_out["meta"] = stats
        if f.ftype == "bool_dot":
            field_out["meta"] = {"green_ratio": ratio}
        results["fields"][name] = field_out

        print(f"  {name}: (raw='{txt}') value={val}")

    out_json = os.path.join(args.outdir, "result.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"Saved: {out_json}")


if __name__ == "__main__":
    main()
