#!/usr/bin/env python3
import argparse
import csv
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple


def parse_ts_from_stem(stem: str) -> Optional[datetime]:
    try:
        return datetime.strptime(stem, "%Y%m%d_%H%M%S")
    except ValueError:
        return None


def to_int(val: Any) -> Optional[int]:
    try:
        return int(float(val))
    except Exception:
        return None


def linear_pred(points: List[Tuple[datetime, float]], target_ts: datetime) -> Tuple[Optional[float], int, float]:
    if len(points) < 2:
        return None, len(points), 0.0

    xs = [(p[0] - target_ts).total_seconds() for p in points]
    ys = [p[1] for p in points]

    x_mean = sum(xs) / len(xs)
    y_mean = sum(ys) / len(ys)

    var = sum((x - x_mean) ** 2 for x in xs)
    if var == 0:
        slope = 0.0
    else:
        cov = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys))
        slope = cov / var

    intercept = y_mean - slope * x_mean
    pred = intercept  # x=0 at target_ts
    span_hours = (max(xs) - min(xs)) / 3600.0
    return pred, len(points), round(span_hours, 2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    rows: List[Dict[str, Any]] = []
    with args.report.open("r", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            if row.get("ok_all") not in ("True", "true", "1"):
                continue
            stem = row.get("stem") or Path(row.get("image", "")).stem
            ts = parse_ts_from_stem(stem)
            if not ts:
                continue
            starts = to_int(row.get("compressor_starts_value"))
            hours = to_int(row.get("compressor_hours_value"))
            if starts is None or hours is None:
                continue
            rows.append({"ts": ts, "starts": starts, "hours": hours})

    by_date: Dict[datetime.date, List[Dict[str, Any]]] = {}
    for row in rows:
        d = row["ts"].date()
        by_date.setdefault(d, []).append(row)

    out_rows = []
    monday_dates = sorted([d for d in by_date.keys() if d.weekday() == 0])
    for monday in monday_dates:
        sun_before = monday - timedelta(days=1)
        sun_of_week = monday + timedelta(days=6)
        mon_after = monday + timedelta(days=7)

        missing = []
        for d, tag in [
            (sun_before, "sun_before"),
            (monday, "mon_start"),
            (sun_of_week, "sun_week"),
            (mon_after, "mon_after"),
        ]:
            if d not in by_date:
                missing.append(tag)

        valid = len(missing) == 0
        reasons = []
        if missing:
            reasons.append("missing_days:" + "|".join(missing))

        start_rows = (by_date.get(sun_before, []) + by_date.get(monday, []))
        end_rows = (by_date.get(sun_of_week, []) + by_date.get(mon_after, []))

        start_ts = datetime.combine(monday, datetime.min.time())
        end_ts = datetime.combine(mon_after, datetime.min.time())

        starts_start, start_n, start_span = linear_pred(
            [(r["ts"], float(r["starts"])) for r in start_rows], start_ts
        )
        starts_end, end_n, end_span = linear_pred(
            [(r["ts"], float(r["starts"])) for r in end_rows], end_ts
        )
        hours_start, _, _ = linear_pred(
            [(r["ts"], float(r["hours"])) for r in start_rows], start_ts
        )
        hours_end, _, _ = linear_pred(
            [(r["ts"], float(r["hours"])) for r in end_rows], end_ts
        )

        if starts_start is None or starts_end is None or hours_start is None or hours_end is None:
            valid = False
            reasons.append("regression_fail")

        starts_delta = None if starts_start is None or starts_end is None else (starts_end - starts_start)
        hours_delta = None if hours_start is None or hours_end is None else (hours_end - hours_start)

        starts_negative = int(starts_delta is not None and starts_delta < 0)
        hours_negative = int(hours_delta is not None and hours_delta < 0)
        usable = valid and not (starts_negative or hours_negative)
        if (starts_negative or hours_negative) and "negative_delta" not in reasons:
            reasons.append("negative_delta")

        iso = monday.isocalendar()
        out_rows.append({
            "iso_year": int(iso[0]),
            "iso_week": int(iso[1]),
            "week_start": start_ts.isoformat(),
            "week_end": end_ts.isoformat(),
            "start_samples": start_n,
            "end_samples": end_n,
            "start_span_hours": start_span,
            "end_span_hours": end_span,
            "starts_start": None if starts_start is None else round(starts_start, 2),
            "starts_end": None if starts_end is None else round(starts_end, 2),
            "hours_start": None if hours_start is None else round(hours_start, 2),
            "hours_end": None if hours_end is None else round(hours_end, 2),
            "starts_delta": None if starts_delta is None else round(starts_delta, 2),
            "hours_delta": None if hours_delta is None else round(hours_delta, 2),
            "starts_negative": starts_negative,
            "hours_negative": hours_negative,
            "valid": int(valid),
            "usable": int(usable),
            "invalid_reason": ",".join(reasons),
        })

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()) if out_rows else [])
        if out_rows:
            w.writeheader()
            w.writerows(out_rows)

    print(f"Wrote {args.out} rows={len(out_rows)}")


if __name__ == "__main__":
    main()
