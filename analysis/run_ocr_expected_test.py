#!/usr/bin/env python3
import subprocess
import sys
from pathlib import Path


def require_path(path: Path, label: str) -> None:
    if not path.exists():
        raise SystemExit(f"Missing {label}: {path}")


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]

    csv_path = repo_root / "analysis" / "ocr_expected.csv"
    images_dir = repo_root / "triedene" / "hotovo_info"
    template_image = repo_root / "test1" / "20250409_151906.jpg"
    template_rois = repo_root / "rois" / "151906.json"
    icon_rois = repo_root / "rois" / "icons_only.json"
    hc_mode_icons = repo_root / "rois" / "hc_mode_icons.json"
    outdir = repo_root / "out" / "ocr_tests_refactor"
    ocr_script = repo_root / "31_info_ocr_onefield_fixed3.py"

    require_path(csv_path, "expected CSV")
    require_path(images_dir, "images directory")
    require_path(template_image, "template image")
    require_path(template_rois, "template ROIs")
    require_path(icon_rois, "icon ROIs")
    require_path(hc_mode_icons, "hc mode icons")
    require_path(ocr_script, "OCR script")

    cmd = [
        sys.executable,
        str(repo_root / "analysis" / "ocr_test_suite.py"),
        "--csv", str(csv_path),
        "--images-dir", str(images_dir),
        "--template-image", str(template_image),
        "--template-rois", str(template_rois),
        "--icon-rois", str(icon_rois),
        "--hc-mode-icons", str(hc_mode_icons),
        "--outdir", str(outdir),
        "--min-cc", "0.85",
        "--ocr-script", str(ocr_script),
    ]

    print("Running OCR expected-data test...")
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
