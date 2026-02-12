#!/usr/bin/env python3
import argparse
import csv
from datetime import datetime, timedelta, date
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
    pred = intercept
    span_hours = (max(xs) - min(xs)) / 3600.0
    return pred, len(points), round(span_hours, 2)


def monday_from_iso(iso_year: int, iso_week: int) -> date:
    return date.fromisocalendar(iso_year, iso_week, 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--weekly", type=Path, required=True)
    ap.add_argument("--out-summary", type=Path, required=True)
    ap.add_argument("--out-points", type=Path, required=True)
    args = ap.parse_args()

    # load report rows
    rows = []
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
            rows.append({
                "ts": ts,
                "starts": starts,
                "hours": hours,
                "stem": stem,
                "image": row.get("image", ""),
            })

    by_date: Dict[date, List[Dict[str, Any]]] = {}
    for row in rows:
        d = row["ts"].date()
        by_date.setdefault(d, []).append(row)

    # find negative weeks
    neg_weeks = []
    with args.weekly.open("r", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            if row.get("starts_negative") == "1" or row.get("hours_negative") == "1":
                neg_weeks.append((int(row["iso_year"]), int(row["iso_week"])))

    summary_rows = []
    point_rows = []

    for iso_year, iso_week in neg_weeks:
        monday = monday_from_iso(iso_year, iso_week)
        sun_before = monday - timedelta(days=1)
        sun_of_week = monday + timedelta(days=6)
        mon_after = monday + timedelta(days=7)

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

        summary_rows.append({
            "iso_year": iso_year,
            "iso_week": iso_week,
            "monday": monday.isoformat(),
            "sun_before": sun_before.isoformat(),
            "sun_of_week": sun_of_week.isoformat(),
            "mon_after": mon_after.isoformat(),
            "start_samples": start_n,
            "end_samples": end_n,
            "start_span_hours": start_span,
            "end_span_hours": end_span,
            "starts_start": None if starts_start is None else round(starts_start, 2),
            "starts_end": None if starts_end is None else round(starts_end, 2),
            "hours_start": None if hours_start is None else round(hours_start, 2),
            "hours_end": None if hours_end is None else round(hours_end, 2),
            "starts_delta": None if starts_start is None or starts_end is None else round(starts_end - starts_start, 2),
            "hours_delta": None if hours_start is None or hours_end is None else round(hours_end - hours_start, 2),
        })

        for label, items in [("start", start_rows), ("end", end_rows)]:
            for r in sorted(items, key=lambda x: x["ts"]):
                point_rows.append({
                    "iso_year": iso_year,
                    "iso_week": iso_week,
                    "window": label,
                    "ts": r["ts"].isoformat(),
                    "starts": r["starts"],
                    "hours": r["hours"],
                    "stem": r["stem"],
                    "image": r["image"],
                })

    args.out_summary.parent.mkdir(parents=True, exist_ok=True)
    with args.out_summary.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()) if summary_rows else [])
        if summary_rows:
            w.writeheader()
            w.writerows(summary_rows)

    with args.out_points.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(point_rows[0].keys()) if point_rows else [])
        if point_rows:
            w.writeheader()
            w.writerows(point_rows)

    print(f"Wrote {args.out_summary}")
    print(f"Wrote {args.out_points}")


if __name__ == "__main__":
    main()
