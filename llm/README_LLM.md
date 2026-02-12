# CODEX_CONTEXT.md
## Heatpump Screen OCR (Mygren) — Context for ChatGPT/Codex

This repository contains a practical pipeline to:
1) sort smartphone photos of a Mygren heat pump display into screen types,
2) align photos to a single template,
3) extract numeric + icon/boolean data using OCR,
4) export time-series snapshots to CSV (UTC timestamps derived from filenames).

The photos are mostly “document-scanned” by the phone camera app (roughly aligned to the display frame),
but still contain small translations/rotations, occasional cropping, moiré, glare, and UI state changes
(e.g., values shown as `--`, or boolean status dots switching color).

The project is deliberately “real-world” and debug-heavy: many steps exist to visualize alignment quality,
ROI placement, and failure cases.

---

## Key idea / what made it work

**Direct icon matching / anchor detection (template matching, ORB-only) was unreliable** due to UI noise and
subpixel differences.

A stable solution was:
- normalize image size,
- use **ECC (Enhanced Correlation Coefficient)** image registration against a template,
- use a **mask** so ECC focuses on stable UI areas,
- apply ECC warp correctly (**warp direction matters**),
- then use ROIs in template coordinates to crop and OCR.

---

## Data model

### Screens
- **INFO screen** (tab with blue “i”): used for snapshot CSV of temperatures, compressor starts/runtime,
  primary/secondary circuit temps, status dots etc.
- **SETTINGS screen** (tab with flame): separate pipeline later (not fully covered yet).
- **Other** (summer/off variants etc.): currently treated as unknown/ignored.

### ROI templates
- `rois/151906.json` — full ROI set for INFO screen (numeric fields + icons + screen identifiers).
- `rois/icons_only.json` — icon ROIs only (used primarily for audit/coverage experiments and ORB anchoring tests).

---

## Current “latest pipeline” (INFO screen)

### Stage 0 — ROI authoring
1) pick a good template image (INFO screen),
2) click ROIs for fields (numbers, bool dots, mode icons, screen identifiers),
3) store ROIs as JSON.

Scripts used:
- `roi_picker_fields.py` → produces ROI JSONs (`151906.json`, `icons_only.json`).

### Stage 1 — Sorting into INFO vs unknown
Goal: separate INFO screen photos from the rest, before OCR.

Approach:
- run a detection/coverage step (ORB icon coverage) or other heuristics,
- move files into `hotovo_info` vs `unknown`.

Script(s) used:
- `01_triedenie.py` — early heuristic sorter (settings/info/unknown); later replaced/augmented by ORB-based methods.
- ORB coverage-based sorter (built during the project) — used to produce:
    - `triedene/hotovo_info` (~1021)
    - `triedene/unknown` (~385)

### Stage 2 — Batch CSV “metadata-only” (alignment success)
Goal: create a first CSV with filenames + timestamp + alignment OK flags (no OCR yet).
This validates sorting/alignment quality at scale.

Output example columns:
- `filename`
- `timestamp_utc` (parsed from filename like `YYYYMMDD_HHMMSS`)
- `align_pairs`, `align_ok` (counts/flags from alignment stage)

### Stage 3 — Single-image OCR debug (one field)
Goal: iterate quickly on:
- ECC alignment correctness (warp direction, mask focus),
- ROI overlay correctness,
- OCR preprocess + tesseract config,
- ROI padding (avoid clipping minus sign / last digit).

Script used:
- `31_info_ocr_onefield.py` (and later patched/fixed versions)
    - inputs: image, template image, template ROIs, icon ROIs, selected icons, include list
    - outputs: aligned image, overlay debug images, ROI crops, OCR result JSON

**This stage is the reference for further batch OCR.**

### Stage 4 — Batch OCR (INFO screen, current)
Goal: run OCR for all INFO images and write a full report CSV (per-image, per-field).
Parallelization is done per-image.

Command (full INFO extraction):
```bash
python 32_info_ocr_int_eval.py \
  --indir triedene/hotovo_info \
  --glob "*.jpg" \
  --jobs 10 \
  --outdir eval_info_all \
  --template-image test1/20250409_151906.jpg \
  --template-rois rois/151906.json \
  --icon-rois rois/icons_only.json \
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

Output:
- `eval_info_all/report.csv`
- `eval_info_all/per_image/<stem>/` (aligned image, ROI crops, per-image `result.json`)

Observed runtime: ~3.5 hours for ~1019 images on a 12-core CPU with `--jobs 10` (Feb 12, 2026 run).

---

## Script inventory (what each script does)

> Note: some scripts are “experiments” that informed the final approach. Keep them for reproducibility.

### ROI and template tools
- `roi_picker_fields.py`
    - interactive ROI picker
    - assign `field_name` + `field_type` (int/float/bool_dot/enum/screen_id/icon)
    - outputs JSON with ROI definitions

### Sorting / triage
- `01_triedenie.py`
    - initial image sorter into:
        - `kandidati_info`
        - `kandidati_nastavenia`
        - `unknown`
    - used early; later INFO sorting was mostly done via ORB coverage-based filtering.

### ORB experiments (anchoring attempts)
- `orb_icon_experiment.py`
    - loads template icon ROIs
    - prints ORB keypoints and raw match counts
    - visualization showed chaotic matches for some icons

- `orb_local_ransac.py`
    - local-window ORB matching around each icon ROI
    - RANSAC inlier counts per icon
    - used to quantify stability and tune `ratio`, `min-inliers`, search padding

- `orb_align_apply.py`
    - tries to align images using ORB matches across selected icons
    - prints total pairs, per-icon used pairs, median error
    - useful for diagnostics but not final alignment method for OCR

- `orb_icon_audit.py`
    - samples N images
    - computes per-icon success rate + coverage + center variability
    - outputs:
        - `icon_audit.csv`
        - `kept_images.txt` / `dropped_images.txt`
        - `icon_audit_best.json` (recommended icons list)
    - used to pick a stable subset of icons

### Visualization / debug
- `22_visualize_anchor_points.py`
    - meant to show anchor points / matches visually
    - used during debugging; can be adapted for ECC overlays too

- ECC warp debug helper(s) (created during debugging)
    - produce:
        - `overlay_direct.png`, `overlay_inverse.png`
        - `ecc_aligned_direct.png`, `ecc_aligned_inverse.png`
    - helps validate warp direction and ROI projection correctness

### Alignment preview GIF
- `30_align_gif.py`
    - generates frames to compare unaligned vs aligned stability (visual jitter)
    - used during ORB alignment attempts

- `30_align_gif_ecc.py`
    - ECC-based alignment for preview GIFs
    - parameter `--min-cc` controls acceptance threshold
    - was a key step to confirm ECC alignment quality visually

### OCR
- `31_info_ocr_onefield.py`
    - align one image to template via ECC + mask
    - overlay ROIs
    - crop selected field ROI(s)
    - preprocess and OCR with Tesseract
    - outputs:
        - `aligned*.png`
        - `mask.png` (if saved)
        - `aligned_rois_overlay.png` / `image_rois_overlay.png`
        - `roi_<field>_raw.png`, `roi_<field>_prep.png`
        - `result.json`

---

## OCR Validation Workflow (Expected CSV)

Goal: keep OCR deterministic and measurable against a small, hand‑verified dataset.
We validate both raw/processed ROIs and final OCR values.

### Inputs
- `analysis/ocr_expected.csv`
    - Each row is a hand‑verified image.
    - Columns are field names from `rois/151906.json`.
    - Use `--` to mark expected missing value.
    - Use `|` to list multiple acceptable values if needed.
    - Put a human note in `note`. If it contains `zošikma`, `skip`, `exclude`, `ignore`, the row is skipped.
- `rois/151906.json` (INFO fields)
- `rois/icons_only.json` (INFO icon ROIs)
- `rois/hc_mode_icons.json` (enum icon templates)

### Run the test suite
Command:
```bash
python analysis/ocr_test_suite.py \
  --csv analysis/ocr_expected.csv \
  --images-dir triedene/hotovo_info \
  --template-image test1/20250409_151906.jpg \
  --template-rois rois/151906.json \
  --icon-rois rois/icons_only.json \
  --hc-mode-icons rois/hc_mode_icons.json \
  --outdir out/ocr_tests_latest
```

Output:
- `out/ocr_tests_latest/report.csv` — per‑field results
- `out/ocr_tests_latest/per_image/<stem>/` — aligned image + ROI crops + `result.json`

### Evaluate failures
Quick failure scan:
```bash
python - <<'PY'
import csv
from pathlib import Path
rows = list(csv.DictReader(Path('out/ocr_tests_latest/report.csv').open()))
fails = [r for r in rows if r.get('pass_value') == '0']
print('fails', len(fails))
for r in fails:
    print(r['image'], r['field'], 'exp', r['expected'], 'val', r['value'])
PY
```

### Tuning loop (when OCR fails)
1) Open the failing `per_image/<stem>/` directory.
2) Inspect:
    - `roi_<field>_raw.png`
    - `roi_<field>_prep.png`
    - `result.json` (see `value`, `tesseract_raw`, `tesseract_sign`)
3) Adjust OCR logic in `31_info_ocr_onefield_fixed3.py`:
    - float/int preprocessing
    - edge‑padding and wide‑crop logic
    - minus detection (`detect_minus_sign`)
    - temperature plausibility bounds
    - float candidate selection
4) Re‑run the test suite.

### Success criteria
- All rows in `analysis/ocr_expected.csv` pass.
- The skewed photo (note contains “zošikma”) is excluded from scoring.

### Current status (as of last run)
`out/ocr_tests_latest15/report.csv` had **0 failures** (skewed photo skipped).
Runtime note: 356 rows total (1 skipped), ~157s real time on 12-core CPU.

---

## Important gotchas (Codex should know)

1) **ECC warp direction matters**
    - Wrong application produces systematic ROI drift (especially toward corners).
    - Always validate using overlay images.

2) **Mask quality matters**
    - If ECC “looks” at unstable places, cc may be high but warp is wrong.
    - Mask must cover stable UI areas.

3) **ROIs need padding**
    - Tight ROIs can clip:
        - minus sign,
        - last digit,
        - decimals.
    - Expand ROIs (percent of ROI height works well).

4) **UI state changes**
    - Some values can be `--` and shift slightly.
    - Boolean dots can move/overlap icons.
    - OCR must handle empty/invalid results, and pipeline should skip/signal suspicious frames.

5) **Performance**
    - Batch OCR should parallelize per-image (process pool preferred).
    - Keep debug output optional to avoid IO bottlenecks.

---

## Current outputs of interest

- `triedene/hotovo_info/` — INFO screen photos (sorted)
- `triedene/unknown/` — other photos (not processed yet)
- `out/info_snapshots.csv` — initial CSV with alignment status (metadata-only)
- `debug_onefield*/` — single-image OCR debug artifacts

---

## Dense pump runs (INFO OCR post-processing)

**Purpose:** visualize and analyze individual pump runs using dense photo sequences. The main goal is to study
capacity dynamics of the primary circuit (`primary_in_c` vs `primary_out_c`) over the course of a run.

### Inputs
- `eval_info_all/report.csv` (full INFO OCR report; must include timestamp in `stem` or `image` filename)

### Selection logic (dense sequences)
We detect dense sequences by grouping consecutive INFO images with small time gaps:
- sort by timestamp
- compute `dt_min` between consecutive frames
- start a new sequence if `dt_min > 3.0` minutes
- keep sequences where:
  - `median_dt_min` is in **[1.5, 2.7]** minutes
  - duration is **>= 15 minutes**
  - (optionally) at least 6 frames
- pick top N sequences by frame count (default N=5)

### Start time heuristic
We use a simple heuristic for the start of the pump run:
- **secondary temps missing** (`secondary_in_c` and `secondary_out_c` are both NaN), or
- **primary delta < 1.0** (absolute value of `primary_in_c - primary_out_c`)

If none match, the first frame in the sequence is used as t=0.

### What gets plotted
For each selected sequence we generate a plot with:
- x-axis: minutes from start
- y-axis: temperature deltas
  - `primary_delta = primary_in_c - primary_out_c`
  - `secondary_delta = secondary_out_c - secondary_in_c`
- fixed y-axis range: **0..5 degC** (stable across plots)

### How to reproduce
Run the following from repo root:

```bash
python3 - <<'PY'
import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path
import matplotlib.pyplot as plt

CSV_PATH = Path('eval_info_all/report.csv')
OUT_DIR = Path('analysis/dense_pump_runs')
OUT_MD = Path('analysis/dense_pump_runs.md')

THRESH = 3.0  # max gap (min) within a dense sequence
MIN_LEN = 6
MEDIAN_MIN = 1.5
MEDIAN_MAX = 2.7
MIN_DURATION = 15.0
TOP_N = 5

def parse_ts(s: str):
    try:
        return datetime.strptime(s, '%Y%m%d_%H%M%S')
    except Exception:
        return pd.NaT

df = pd.read_csv(CSV_PATH)
if 'stem' in df.columns:
    df['ts'] = df['stem'].apply(parse_ts)
else:
    df['ts'] = df['image'].str.extract(r'(\\d{8}_\\d{6})')[0].apply(parse_ts)

for col in ['primary_in_c_value','primary_out_c_value','secondary_in_c_value','secondary_out_c_value']:
    df[col] = pd.to_numeric(df[col], errors='coerce')

df = df.sort_values('ts').reset_index(drop=True)
df['dt_min'] = df['ts'].diff().dt.total_seconds() / 60.0
breaks = df['dt_min'].isna() | (df['dt_min'] > THRESH)
df['seq_id'] = breaks.cumsum()

seqs = []
for sid, g in df.groupby('seq_id'):
    if len(g) < MIN_LEN:
        continue
    duration_min = (g['ts'].iloc[-1] - g['ts'].iloc[0]).total_seconds() / 60.0
    median_dt = g['dt_min'].iloc[1:].median() if len(g) > 1 else np.nan
    seqs.append({
        'seq_id': sid,
        'count': len(g),
        'duration_min': duration_min,
        'median_dt': median_dt,
        'start': g['ts'].iloc[0],
        'end': g['ts'].iloc[-1],
    })

seqs = pd.DataFrame(seqs)

candidates = seqs[
    (seqs['median_dt'] >= MEDIAN_MIN) &
    (seqs['median_dt'] <= MEDIAN_MAX) &
    (seqs['duration_min'] >= MIN_DURATION)
].copy()

candidates = candidates.sort_values(['count','median_dt'], ascending=[False, True])
selected = candidates.head(TOP_N)

OUT_DIR.mkdir(parents=True, exist_ok=True)

md_lines = []
md_lines.append('# Dense pump run sequences (from INFO OCR)')
md_lines.append('')
md_lines.append('Selection: sequences with consecutive photos at <= {:.1f} min gaps, median interval in [{:.1f}, {:.1f}] min, duration >= {:.1f} min. Top {} by count.'.format(
    THRESH, MEDIAN_MIN, MEDIAN_MAX, MIN_DURATION, TOP_N
))
md_lines.append('')
md_lines.append('Delta definitions:')
md_lines.append('- primary_delta = primary_in_c - primary_out_c')
md_lines.append('- secondary_delta = secondary_out_c - secondary_in_c')
md_lines.append('Plots use a fixed y-axis range of 0..5 degC.')
md_lines.append('')

for _, row in selected.iterrows():
    sid = int(row['seq_id'])
    g = df[df['seq_id'] == sid].copy().reset_index(drop=True)
    g['d_primary'] = g['primary_in_c_value'] - g['primary_out_c_value']
    g['d_secondary'] = g['secondary_out_c_value'] - g['secondary_in_c_value']

    cond_secondary_off = g['secondary_in_c_value'].isna() & g['secondary_out_c_value'].isna()
    cond_primary_near = g['d_primary'].abs() < 1.0
    cond_any = cond_secondary_off | cond_primary_near

    if cond_any.any():
        start_idx = int(cond_any.idxmax())
        reasons = []
        if cond_secondary_off.iloc[start_idx]:
            reasons.append('secondary temps missing')
        if cond_primary_near.iloc[start_idx]:
            reasons.append('primary delta < 1.0')
        start_reason = ', '.join(reasons)
    else:
        start_idx = 0
        start_reason = 'no heuristic match; using first frame'

    t0 = g.loc[start_idx, 'ts']
    g['t_from_start_min'] = (g['ts'] - t0).dt.total_seconds() / 60.0

    start_image = g.loc[start_idx, 'image']
    seq_start = g['ts'].iloc[0]
    seq_end = g['ts'].iloc[-1]
    duration_min = (seq_end - seq_start).total_seconds() / 60.0
    median_dt = g['dt_min'].iloc[1:].median() if len(g) > 1 else np.nan

    plot_name = f'seq_{seq_start.strftime(\"%Y%m%d_%H%M%S\")}.png'
    plot_path = OUT_DIR / plot_name

    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    ax.plot(g['t_from_start_min'].to_numpy(), g['d_primary'].to_numpy(), marker='o', linewidth=1.5, label='primary delta')
    ax.plot(g['t_from_start_min'].to_numpy(), g['d_secondary'].to_numpy(), marker='s', linewidth=1.5, label='secondary delta')
    ax.set_xlabel('minutes from start')
    ax.set_ylabel('delta C')
    ax.set_ylim(0, 5)
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper right')
    ax.set_title(f'{seq_start.strftime(\"%Y-%m-%d %H:%M:%S\")} -> {seq_end.strftime(\"%H:%M:%S\")} (n={len(g)})')
    fig.tight_layout()
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)

    md_lines.append('## {}'.format(seq_start.strftime('%Y-%m-%d %H:%M:%S')))
    md_lines.append('- seq_id: {}'.format(sid))
    md_lines.append('- start: {} (image: {})'.format(t0.strftime('%Y-%m-%d %H:%M:%S'), start_image))
    md_lines.append('- start_heuristic: {}'.format(start_reason))
    md_lines.append('- end: {}'.format(seq_end.strftime('%Y-%m-%d %H:%M:%S')))
    md_lines.append('- count: {}, duration_min: {:.1f}, median_dt_min: {:.2f}'.format(len(g), duration_min, median_dt))
    md_lines.append('')
    md_lines.append('![]({})'.format(plot_path.as_posix()))
    md_lines.append('')

OUT_MD.write_text('\\n'.join(md_lines), encoding='utf-8')
print('Wrote', OUT_MD)
print('Plots in', OUT_DIR)
PY
```

### Output
- `analysis/dense_pump_runs.md` — list of selected sequences with plots
- `analysis/dense_pump_runs/` — PNG plots for each run

Last run (Feb 12, 2026) wrote `analysis/dense_pump_runs.md` based on `eval_info_all/report.csv`.

---

## What Codex can do next (expected work)
1) finalize ECC alignment + ROI projection (verified by overlays)
2) implement robust OCR for all INFO fields:
    - ints, floats, negative values,
    - bool_dot detection,
    - enum hc_mode detection (later)
3) implement `32_info_batch_ocr.py`:
    - read all images in `hotovo_info`
    - align via ECC
    - crop and OCR all selected fields
    - write `out/info_snapshots_full.csv`
    - log / skip suspicious frames
    - parallel per-image

4) later: build the SETTINGS screen pipeline similarly

---
