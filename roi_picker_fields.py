#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import pillow_heif
pillow_heif.register_heif_opener()

FIELD_TYPES = [
    "int",
    "float",
    "bool_dot",
    "enum_hc_mode",
    "screen_id",
    "icon",
]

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

def choose_type():
    print("Vyber field_type:")
    for i, t in enumerate(FIELD_TYPES, start=1):
        print(f"  {i}) {t}")
    while True:
        s = input("Zadaj číslo (1..{}): ".format(len(FIELD_TYPES))).strip()
        if not s:
            return None
        try:
            idx = int(s)
            if 1 <= idx <= len(FIELD_TYPES):
                return FIELD_TYPES[idx - 1]
        except ValueError:
            pass
        print("Neplatná voľba, skús znovu.")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--screen", choices=["heating_settings", "system_info", "unknown"], default="unknown")
    ap.add_argument("--note", default="")
    args = ap.parse_args()

    bgr0 = imread_any(args.image)
    bgr, _ = resize_norm(bgr0, 1280)
    H, W = bgr.shape[:2]

    print("\nOvladanie:")
    print("- Vyber ROI myšou, potom potvrď ENTER.")
    print("- Zrušenie výberu: ESC.")
    print("- Keď dáš nulový výber alebo ESC, skončíš.\n")

    fields = []

    # Loop: select ROI one-by-one
    while True:
        roi = cv2.selectROI("ROI picker", bgr, showCrosshair=True, fromCenter=False)
        x, y, w, h = [int(v) for v in roi]
        cv2.destroyAllWindows()

        if w <= 0 or h <= 0:
            break

        # ask metadata
        name = input("field_name (napr. compressor_starts): ").strip()
        if not name:
            print("field_name je povinné. Skús znova.")
            continue

        ftype = choose_type()
        if not ftype:
            print("field_type je povinný. Skús znova.")
            continue

        fields.append({
            "name": name,
            "type": ftype,
            "roi_rel": to_rel((x, y, w, h), (H, W)),
            "roi_px": {"x": x, "y": y, "w": w, "h": h},  # pre kontrolu na tomto konkrétnom obrázku
        })

        print(f"OK: {name} [{ftype}]")

        more = input("Pridať ďalší field? [Y/n]: ").strip().lower()
        if more == "n":
            break

    out = {
        "image": str(args.image),
        "screen": args.screen,
        "note": args.note,
        "normalized_size": {"w": W, "h": H},
        "fields": fields,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nUložené: {args.out}")
    print(f"Počet fields: {len(fields)}")

if __name__ == "__main__":
    main()

