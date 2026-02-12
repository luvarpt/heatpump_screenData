# Dense pump run sequences (from INFO OCR)

Selection: sequences with consecutive photos at <= 3.0 min gaps, median interval in [1.5, 2.7] min, duration >= 15.0 min. Top 5 by count.

Delta definitions:
- primary_delta = primary_in_c - primary_out_c
- secondary_delta = secondary_out_c - secondary_in_c
Plots use a fixed y-axis range of 0..5 degC.

## 2025-10-08 14:32:45
- seq_id: 262
- start: 2025-10-08 14:32:45 (image: triedene/hotovo_info/20251008_143245.jpg)
- start_heuristic: primary delta < 1.0
- end: 2025-10-08 15:42:57
- count: 38, duration_min: 70.2, median_dt_min: 2.10

![](analysis/dense_pump_runs/seq_20251008_143245.png)

## 2025-10-15 19:07:45
- seq_id: 263
- start: 2025-10-15 19:07:45 (image: triedene/hotovo_info/20251015_190745.jpg)
- start_heuristic: secondary temps missing
- end: 2025-10-15 20:08:17
- count: 29, duration_min: 60.5, median_dt_min: 2.16

![](analysis/dense_pump_runs/seq_20251015_190745.png)

## 2025-10-30 07:03:41
- seq_id: 280
- start: 2025-10-30 07:03:41 (image: triedene/hotovo_info/20251030_070341.jpg)
- start_heuristic: no heuristic match; using first frame
- end: 2025-10-30 07:42:57
- count: 18, duration_min: 39.3, median_dt_min: 2.28

![](analysis/dense_pump_runs/seq_20251030_070341.png)

## 2026-01-20 06:56:30
- seq_id: 490
- start: 2026-01-20 06:56:30 (image: triedene/hotovo_info/20260120_065630.jpg)
- start_heuristic: secondary temps missing
- end: 2026-01-20 07:16:11
- count: 16, duration_min: 19.7, median_dt_min: 1.62

![](analysis/dense_pump_runs/seq_20260120_065630.png)

## 2025-10-30 07:46:01
- seq_id: 281
- start: 2025-10-30 07:46:01 (image: triedene/hotovo_info/20251030_074601.jpg)
- start_heuristic: no heuristic match; using first frame
- end: 2025-10-30 08:03:59
- count: 10, duration_min: 18.0, median_dt_min: 2.28

![](analysis/dense_pump_runs/seq_20251030_074601.png)
