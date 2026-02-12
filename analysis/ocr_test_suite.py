#!/usr/bin/env python3
import argparse
import csv
import json
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


DEFAULT_ICONS = [
    "compressor_starts_and_runtime_icons_in_single_box_stable",
    "not_so_stable_3_phase_status_icon_with_boolean_icon_overlay",
    "tab_settings_bigger_box_stable_icon",
    "indoor_temperature_house_icon_with_boolean_icon_overlay_not_so_stable",
    "stable_icon_Internet_connectivity",
    "buffer_fire_stable_icon",
    "number_of_compresors_starts_stable_icon",
    "tab_all_four_icons_in_single_box_stable_icon",
]


def load_field_types(path: Path) -> Dict[str, str]:
    data = json.loads(path.read_text(encoding="utf-8"))
    fields = data.get("fields", [])
    out = {}
    for f in fields:
        name = f.get("name")
        ftype = f.get("type")
        if name and ftype:
            out[name] = ftype
    return out


def tesseract_ocr(img_path: Path, psm: int, whitelist: str) -> str:
    cmd = [
        "tesseract", str(img_path), "stdout",
        "-l", "eng",
        "--psm", str(psm),
        "-c", f"tessedit_char_whitelist={whitelist}",
    ]
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL)
        return out.decode("utf-8", errors="ignore").strip()
    except Exception:
        return ""


def parse_4digits(s: str) -> Optional[int]:
    import re
    s = re.sub(r"\D+", "", s)
    if len(s) < 4:
        return None
    s = s[-4:]
    try:
        return int(s)
    except Exception:
        return None


def parse_float_value(s: str) -> Optional[float]:
    import re
    if not s:
        return None
    s = s.strip().replace(",", ".")
    if not re.search(r"\d", s):
        return None
    s = re.sub(r"[^0-9\-\.\s]", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"-\s+", "-", s)
    if not s:
        return None
    m = re.search(r"-?\d+\.\d+", s)
    if m:
        try:
            return float(m.group(0))
        except Exception:
            pass
    m = re.search(r"-?\d+\s+\d+", s)
    if m:
        try:
            return float(m.group(0).replace(" ", "."))
        except Exception:
            pass
    m = re.search(r"-?\d+", s)
    if m:
        try:
            return float(m.group(0))
        except Exception:
            pass
    return None


MISSING_SENTINEL = "__MISSING__"


def parse_expected(raw: str) -> List[str]:
    if raw is None:
        return []
    raw = str(raw).strip()
    if not raw or raw.lower() in ("na", "none", "null"):
        return []
    if raw.replace("-", "") == "":
        return [MISSING_SENTINEL]
    return [s.strip() for s in raw.split("|") if s.strip()]


def expected_match_int(expected: List[str], val: Optional[int]) -> bool:
    if expected == [MISSING_SENTINEL]:
        return val is None
    if val is None:
        return False
    for e in expected:
        try:
            if int(float(e)) == val:
                return True
        except Exception:
            continue
    return False


def expected_match_float(expected: List[str], val: Optional[float], tol: float) -> bool:
    if expected == [MISSING_SENTINEL]:
        return val is None
    if val is None:
        return False
    for e in expected:
        try:
            ev = float(e)
        except Exception:
            continue
        if abs(ev - float(val)) <= tol:
            return True
    return False


def expected_match_bool(expected: List[str], val: Optional[bool]) -> bool:
    if expected == [MISSING_SENTINEL]:
        return val is None
    if val is None:
        return False
    for e in expected:
        if e.lower() in ("1", "true", "yes", "on") and val is True:
            return True
        if e.lower() in ("0", "false", "no", "off") and val is False:
            return True
    return False


def expected_match_enum(expected: List[str], val: Optional[str]) -> bool:
    if expected == [MISSING_SENTINEL]:
        return val is None
    if val is None:
        return False
    for e in expected:
        if e.lower() == str(val).lower():
            return True
    return False


def pass_cell(val: Any) -> Any:
    if val == "":
        return ""
    return int(bool(val))


def should_skip_row(note: Optional[str]) -> bool:
    if not note:
        return False
    lowered = str(note).strip().lower()
    if not lowered:
        return False
    skip_tokens = ("zošikma", "skew", "exclude", "skip", "ignore")
    return any(tok in lowered for tok in skip_tokens)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, required=True)
    ap.add_argument("--images-dir", type=Path, default=Path("."))
    ap.add_argument("--template-image", type=Path, required=True)
    ap.add_argument("--template-rois", type=Path, required=True)
    ap.add_argument("--icon-rois", type=Path, required=True)
    ap.add_argument("--outdir", type=Path, required=True)
    ap.add_argument("--min-cc", type=float, default=0.85)
    ap.add_argument("--float-tol", type=float, default=0.2)
    ap.add_argument("--reuse", action="store_true", help="reuse existing per-image results if present")
    ap.add_argument("--icons", nargs="+", default=None)
    ap.add_argument("--hc-mode-icons", type=Path, default=None)
    ap.add_argument("--ocr-script", type=Path, default=Path("31_info_ocr_onefield_fixed3.py"))
    args = ap.parse_args()

    field_types = load_field_types(args.template_rois)
    if not field_types:
        raise SystemExit("No fields loaded from template_rois.")

    icons = args.icons if args.icons else DEFAULT_ICONS

    outdir = args.outdir
    per_image = outdir / "per_image"
    per_image.mkdir(parents=True, exist_ok=True)

    report_rows = []

    with args.csv.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            filename = (row.get("filename") or row.get("image") or "").strip()
            if not filename:
                continue
            if should_skip_row(row.get("note")):
                print(f"Skipping {filename} due to note")
                continue

            img_path = Path(filename)
            if not img_path.is_absolute():
                img_path = args.images_dir / img_path

            stem = img_path.stem
            out_img_dir = per_image / stem
            out_img_dir.mkdir(parents=True, exist_ok=True)

            fields_to_check = []
            for k in field_types.keys():
                if k not in row:
                    continue
                expected_vals = parse_expected(row.get(k))
                if expected_vals:
                    fields_to_check.append(k)
            if not fields_to_check:
                continue

            result_path = out_img_dir / "result.json"
            if not (args.reuse and result_path.exists()):
                cmd = [
                    "python", str(args.ocr_script),
                    "--image", str(img_path),
                    "--template-image", str(args.template_image),
                    "--template-rois", str(args.template_rois),
                    "--icon-rois", str(args.icon_rois),
                    "--outdir", str(out_img_dir),
                    "--min-cc", str(args.min_cc),
                    "--include", *fields_to_check,
                    "--icons", *icons,
                ]
                if args.hc_mode_icons:
                    cmd += ["--hc-mode-icons", str(args.hc_mode_icons)]
                proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                rc = proc.returncode
                stdout_tail = proc.stdout[-500:]
                stderr_tail = proc.stderr[-500:]
            else:
                rc = 0
                stdout_tail = ""
                stderr_tail = ""

            result = {}
            if result_path.exists():
                result = json.loads(result_path.read_text(encoding="utf-8"))

            ecc_cc = result.get("ecc_cc")
            fields = result.get("fields", {})

            for field in fields_to_check:
                ftype = field_types.get(field)
                expected_raw = row.get(field, "")
                expected_vals = parse_expected(expected_raw)

                raw_path = out_img_dir / f"roi_{field}_raw.png"
                prep_path = out_img_dir / f"roi_{field}_prep.png"
                raw_exists = raw_path.exists()
                prep_exists = prep_path.exists()

                raw_ocr = ""
                prep_ocr = ""
                raw_val = None
                prep_val = None

                if ftype == "int":
                    if raw_exists:
                        raw_ocr = tesseract_ocr(raw_path, psm=7, whitelist="0123456789")
                        raw_val = parse_4digits(raw_ocr)
                    if prep_exists:
                        prep_ocr = tesseract_ocr(prep_path, psm=7, whitelist="0123456789")
                        prep_val = parse_4digits(prep_ocr)
                elif ftype == "float":
                    if raw_exists:
                        raw_ocr = tesseract_ocr(raw_path, psm=8, whitelist="0123456789-.,")
                        raw_val = parse_float_value(raw_ocr)
                    if prep_exists:
                        prep_ocr = tesseract_ocr(prep_path, psm=8, whitelist="0123456789-.,")
                        prep_val = parse_float_value(prep_ocr)

                field_result = fields.get(field, {})
                value = field_result.get("value")

                pass_raw = False
                pass_prep = False
                pass_value = False

                if expected_vals:
                    if ftype == "int":
                        pass_raw = expected_match_int(expected_vals, raw_val)
                        pass_prep = expected_match_int(expected_vals, prep_val)
                        pass_value = expected_match_int(expected_vals, value)
                    elif ftype == "float":
                        pass_raw = expected_match_float(expected_vals, raw_val, args.float_tol)
                        pass_prep = expected_match_float(expected_vals, prep_val, args.float_tol)
                        pass_value = expected_match_float(expected_vals, value, args.float_tol)
                    elif ftype == "bool_dot":
                        pass_value = expected_match_bool(expected_vals, value)
                    elif ftype == "enum_hc_mode":
                        pass_value = expected_match_enum(expected_vals, value)
                else:
                    pass_raw = ""
                    pass_prep = ""
                    pass_value = ""

                report_rows.append({
                    "image": str(img_path),
                    "stem": stem,
                    "field": field,
                    "type": ftype,
                    "expected": expected_raw,
                    "raw_exists": int(raw_exists),
                    "prep_exists": int(prep_exists),
                    "raw_ocr": raw_ocr,
                    "prep_ocr": prep_ocr,
                    "raw_val": raw_val,
                    "prep_val": prep_val,
                    "value": value,
                    "pass_raw": pass_cell(pass_raw),
                    "pass_prep": pass_cell(pass_prep),
                    "pass_value": pass_cell(pass_value),
                    "rc": rc,
                    "ecc_cc": ecc_cc,
                    "stdout_tail": stdout_tail,
                    "stderr_tail": stderr_tail,
                })

    outdir.mkdir(parents=True, exist_ok=True)
    report_csv = outdir / "report.csv"
    if report_rows:
        with report_csv.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(report_rows[0].keys()))
            w.writeheader()
            w.writerows(report_rows)
    print(f"Wrote {report_csv} rows={len(report_rows)}")


if __name__ == "__main__":
    main()
