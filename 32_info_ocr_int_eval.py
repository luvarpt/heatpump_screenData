#!/usr/bin/env python3
import argparse
import csv
import json
import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from glob import glob
from pathlib import Path
from typing import Dict, Any, Tuple, Optional

def run_one(cmd: list[str], workdir: Optional[str] = None) -> Tuple[int, str, str]:
    p = subprocess.run(
        cmd,
        cwd=workdir,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    return p.returncode, p.stdout, p.stderr

def safe_read_json(p: Path) -> Optional[Dict[str, Any]]:
    try:
        with p.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None

def is_ok_int(value: Any) -> bool:
    # ak chceš neskôr povoliť aj 3/5 číslic, upravíš tu
    return isinstance(value, int)


def is_ok_number(value: Any) -> bool:
    return isinstance(value, (int, float))


def raw_has_digit(raw: Any) -> bool:
    return any(ch.isdigit() for ch in str(raw))


def is_ok_field(field: Dict[str, Any]) -> bool:
    ftype = field.get("type")
    raw = field.get("raw", "")
    val = field.get("value", None)

    if ftype == "int":
        return is_ok_int(val)
    if ftype == "float":
        if is_ok_number(val):
            return True
        # allow missing UI values like "--"
        return not raw_has_digit(raw)
    if ftype == "bool_dot":
        return isinstance(val, bool)
    # fallback: accept numbers
    return is_ok_number(val)

def pick_field(fields: Dict[str, Any], name: str) -> Dict[str, Any]:
    return fields.get(name, {}) if isinstance(fields, dict) else {}

def copy_if_exists(src: Path, dst: Path) -> bool:
    if src.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        return True
    return False

def copy_artifacts_if_any(pairs: list[tuple[Path, Path]]) -> bool:
    copied_any = False
    for src, dst in pairs:
        if copy_if_exists(src, dst):
            copied_any = True
    return copied_any

def eval_image(args, image_path: Path) -> Dict[str, Any]:
    outdir = Path(args.outdir) / "per_image" / image_path.stem
    outdir.mkdir(parents=True, exist_ok=True)

    cmd = [
        "python", args.ocr_script,
        "--image", str(image_path),
        "--template-image", args.template_image,
        "--template-rois", args.template_rois,
        "--icon-rois", args.icon_rois,
        "--outdir", str(outdir),
        "--min-cc", str(args.min_cc),
        "--include", *args.include,
        "--icons", *args.icons,
    ]

    rc, out, err = run_one(cmd)

    result_path = outdir / "result.json"
    result = safe_read_json(result_path)

    # default status
    row: Dict[str, Any] = {
        "image": str(image_path),
        "stem": image_path.stem,
        "rc": rc,
        "ecc_cc": None,
        "ok_all": False,
        "stdout_tail": out[-500:],
        "stderr_tail": err[-500:],
    }

    # priprava fail dump folderu
    fail_dir = Path(args.outdir) / "fails" / image_path.stem

    if rc != 0 or not result:
        # skús zachrániť aspoň aligned overlay ak existuje
        copy_artifacts_if_any([
            (outdir / "aligned_norm.png", fail_dir / "aligned_norm.png"),
            (outdir / "aligned_rois_overlay.png", fail_dir / "aligned_rois_overlay.png"),
        ])
        row["fail_reason"] = "script_failed_or_no_result_json"
        return row

    row["ecc_cc"] = result.get("ecc_cc")
    fields = result.get("fields", {})

    ok = True
    for name in args.include:
        f = pick_field(fields, name)
        raw = f.get("raw", "")
        val = f.get("value", None)
        row[f"{name}_raw"] = raw
        row[f"{name}_value"] = val
        row[f"{name}_ok"] = is_ok_field(f)

        if not row[f"{name}_ok"]:
            ok = False

    row["ok_all"] = ok
    row["fail_reason"] = "" if ok else "ocr_missing_or_not_int"

    if not ok:
        # uložiť najdôležitejšie debug artefakty, ktoré 31_* už generuje
        pairs: list[tuple[Path, Path]] = [
            (outdir / "aligned_norm.png", fail_dir / "aligned_norm.png"),
            (outdir / "aligned_rois_overlay.png", fail_dir / "aligned_rois_overlay.png"),
        ]
        for name in args.include:
            pairs.append((outdir / f"roi_{name}_raw.png", fail_dir / f"roi_{name}_raw.png"))
            pairs.append((outdir / f"roi_{name}_prep.png", fail_dir / f"roi_{name}_prep.png"))
        copy_artifacts_if_any(pairs)

    return row

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--indir", required=True, help="Folder with images")
    ap.add_argument("--glob", default="*.jpg", help="Glob pattern, default *.jpg")
    ap.add_argument("--limit", type=int, default=0, help="0 = no limit")
    ap.add_argument("--jobs", type=int, default=8, help="Parallel jobs (threads)")
    ap.add_argument("--outdir", required=True)

    ap.add_argument("--ocr-script", default="31_info_ocr_onefield_fixed3.py")

    ap.add_argument("--template-image", required=True)
    ap.add_argument("--template-rois", required=True)
    ap.add_argument("--icon-rois", required=True)
    ap.add_argument("--min-cc", type=float, default=0.85)

    ap.add_argument("--include", nargs="+", required=True)
    ap.add_argument("--icons", nargs="+", required=True)

    args = ap.parse_args()

    indir = Path(args.indir)
    paths = [Path(p) for p in glob(str(indir / args.glob))]
    paths.sort()

    if args.limit and args.limit > 0:
        paths = paths[: args.limit]

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    rows = []
    with ThreadPoolExecutor(max_workers=args.jobs) as ex:
        futs = {ex.submit(eval_image, args, p): p for p in paths}
        for fut in as_completed(futs):
            rows.append(fut.result())

    # stabilné zoradenie v reporte
    rows.sort(key=lambda r: r["stem"])

    report_csv = outdir / "report.csv"
    # header dynamicky podľa include
    fieldnames = [
        "image", "stem", "rc", "ecc_cc", "ok_all", "fail_reason",
        "stdout_tail", "stderr_tail",
    ]
    for name in args.include:
        fieldnames += [f"{name}_ok", f"{name}_value", f"{name}_raw"]

    with report_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})

    total = len(rows)
    ok = sum(1 for r in rows if r.get("ok_all"))
    print(f"[DONE] total={total} ok_all={ok} fail={total-ok}")
    print(f"Report: {report_csv}")
    print(f"Fails:  {outdir / 'fails'}")

if __name__ == "__main__":
    main()
