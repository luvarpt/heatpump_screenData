# Python Script Code Review - Proposed Improvements

## Critical / High
- 31_info_ocr_onefield_fixed.py: `icon_rois` is undefined in the overlay loop, which raises `NameError` before OCR runs. Use `icon_fields` and pass `.roi` to `affine_rect_to_bbox`. (31_info_ocr_onefield_fixed.py:353)
- 31_info_ocr_onefield_fixed2.py: `affine_rect_to_bbox` receives a `Field` object instead of a `(x,y,w,h)` tuple, which raises `TypeError`. Pass `icon_field.roi`. (31_info_ocr_onefield_fixed2.py:353-355)
- 31_info_ocr_onefield_patched.py: ECC warp is applied without `WARP_INVERSE_MAP`, so aligned images drift and ROI crops are wrong. Use inverse warp as in the fixed3 script. (31_info_ocr_onefield_patched.py:165-167)
- 31_info_ocr_onefield_patched.py: debug flags reference undefined variables (`tpl_norm`, `img_norm`, `fields`), which crashes debug runs. (31_info_ocr_onefield_patched.py:303-335)
- 02_parse_nastavenia.py and 03_parse_info.py: `pd.DataFrame(rows).sort_values(...)` raises `KeyError` when `rows` is empty; add empty handling and still write an empty CSV. (02_parse_nastavenia.py:181, 03_parse_info.py:188)

## Medium
- 31_info_ocr_onefield.py: ECC warp is applied without `WARP_INVERSE_MAP`, which can misalign ROIs and OCR values. (31_info_ocr_onefield.py:179-181)
- orb_align_apply.py: a 3x3 homography is computed but then treated as affine for `transform_rect_affine` and reprojection error; perspective effects are ignored. Use `estimateAffinePartial2D` or apply `cv2.perspectiveTransform` with normalization. (orb_align_apply.py:176-198)
- 20_info_to_csv.py: `--width` overrides the normalized width but ROI coordinates are not rescaled when width differs from template JSON size. Either scale ROIs or validate width matches normalized_size. (20_info_to_csv.py:147-163)
- 32_info_ocr_int_eval.py and analysis/ocr_test_suite.py: subprocesses call `"python"` instead of `sys.executable`, which can use the wrong interpreter in virtualenvs. (32_info_ocr_int_eval.py:72-82, analysis/ocr_test_suite.py:234-244)

## Low / Reliability
- 10_filter_info.py (and similar helpers): `imread_any` does not handle corrupt images and does not apply EXIF orientation; a single bad file can crash a batch or rotate ROIs. Add `ImageOps.exif_transpose` and error handling. (10_filter_info.py:28-30, 01_triedenie.py:20-25)
- Multiple near-duplicate OCR scripts (`31_info_ocr_onefield*.py`) include partially broken variants; consider deprecating or consolidating to reduce accidental use of stale versions.

## Suggested Tests / Checks
- Add a smoke test that runs `02_parse_nastavenia.py` and `03_parse_info.py` on an empty input directory and verifies the CSVs are created without crashing.
- Add an ECC alignment test that verifies the warp direction (with `WARP_INVERSE_MAP`) against a known template/image pair.
- Add a regression test for `orb_align_apply.py` that compares ROI overlays using affine vs homography to avoid silent misalignment.
