# Heatpump Screen OCR

Tools to align and OCR smartphone photos of a Mygren heat pump display.
The repo contains scripts, ROI definitions, and a small set of sample images.
Large datasets and generated outputs are intentionally excluded from git.

## What’s included
- OCR + alignment scripts (`31_info_ocr_onefield_fixed3.py`, `32_info_ocr_int_eval.py`, etc.)
- ROI definitions in `rois/` (INFO screen + icons + hc_mode icons)
- Template INFO screen image in `test1/20250409_151906.jpg`
- Reference screenshots in `etalóny/` (see `etalóny/README.md`)
- OCR test harness in `analysis/ocr_test_suite.py`
- LLM-oriented workflow notes in `llm/README_LLM.md`

## Quick sanity run (single image)
```bash
python 31_info_ocr_onefield_fixed3.py \
  --image test1/20250409_151906.jpg \
  --template-image test1/20250409_151906.jpg \
  --template-rois rois/151906.json \
  --icon-rois rois/icons_only.json \
  --outdir out/debug_one \
  --min-cc 0.85 \
  --include buffer_temp_c dhw_temp_c outdoor_current_c outdoor_avg24h_c indoor_current_c indoor_avg24h_c primary_in_c primary_out_c secondary_in_c secondary_out_c compressor_starts compressor_hours \
  --icons \
    compressor_starts_and_runtime_icons_in_single_box_stable \
    not_so_stable_3_phase_status_icon_with_boolean_icon_overlay \
    tab_settings_bigger_box_stable_icon \
    indoor_temperature_house_icon_with_boolean_icon_overlay_not_so_stable \
    stable_icon_Internet_connectivity \
    buffer_fire_stable_icon \
    number_of_compresors_starts_stable_icon \
    tab_all_four_icons_in_single_box_stable_icon
```

## Notes
- `analysis/ocr_expected.csv` references a private dataset; it is kept for documentation but won’t run without those images.
- See `llm/README_LLM.md` for the full workflow, tuning notes, and batch extraction commands.
