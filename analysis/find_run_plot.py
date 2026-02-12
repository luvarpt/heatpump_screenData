#!/usr/bin/env python3
import argparse
import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt


FIELDS = ["primary_in_c", "primary_out_c", "secondary_in_c", "secondary_out_c"]


def parse_ts(stem: str) -> Optional[datetime]:
    try:
        return datetime.strptime(stem, "%Y%m%d_%H%M%S")
    except ValueError:
        return None


def load_rows(per_image: Path) -> List[Dict[str, Any]]:
    rows = []
    for p in per_image.glob("*/result.json"):
        stem = p.parent.name
        ts = parse_ts(stem)
        if not ts:
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        fields = data.get("fields", {})
        row = {"ts": ts, "stem": stem}
        for f in FIELDS:
            row[f] = fields.get(f, {}).get("value")
            row[f + "_raw"] = fields.get(f, {}).get("raw", "")
        row["compressor_on"] = fields.get("compressor_on", {}).get("value")
        rows.append(row)
    rows.sort(key=lambda r: r["ts"])
    return rows


def split_segments(rows: List[Dict[str, Any]], max_gap: timedelta) -> List[List[Dict[str, Any]]]:
    segments = []
    current = []
    for row in rows:
        on = row.get("compressor_on") is True
        if on:
            if not current:
                current = [row]
            else:
                if row["ts"] - current[-1]["ts"] <= max_gap:
                    current.append(row)
                else:
                    segments.append(current)
                    current = [row]
        else:
            if current:
                segments.append(current)
                current = []
    if current:
        segments.append(current)
    return segments


def find_run(rows: List[Dict[str, Any]], max_gap_min: int) -> List[Dict[str, Any]]:
    if not rows:
        return []

    segments = split_segments(rows, timedelta(minutes=max_gap_min))
    if not segments:
        return []

    segments.sort(key=len, reverse=True)
    seg = segments[0]
    start_ts = seg[0]["ts"]
    end_ts = seg[-1]["ts"]

    idx_by_ts = {r["ts"]: i for i, r in enumerate(rows)}
    start_idx = idx_by_ts[start_ts]
    end_idx = idx_by_ts[end_ts]

    # include one frame before start, if available
    from_idx = max(0, start_idx - 1)

    # include one frame after end, prefer one with missing temps if available
    to_idx = min(len(rows) - 1, end_idx + 1)
    for j in range(end_idx + 1, len(rows)):
        r = rows[j]
        missing = any(r.get(f) is None for f in FIELDS)
        if missing:
            to_idx = j
            break

    return rows[from_idx : to_idx + 1]


def write_csv(rows: List[Dict[str, Any]], out_csv: Path) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8") as f:
        f.write("timestamp,stem,compressor_on," + ",".join(FIELDS) + "\n")
        for r in rows:
            vals = [r.get(f) if r.get(f) is not None else "" for f in FIELDS]
            f.write(
                f"{r['ts'].isoformat()},{r['stem']},{r.get('compressor_on')},"
                + ",".join(str(v) for v in vals)
                + "\n"
            )


def plot_run(rows: List[Dict[str, Any]], out_png: Path) -> None:
    if not rows:
        return

    out_png.parent.mkdir(parents=True, exist_ok=True)

    ts = [r["ts"] for r in rows]
    for f in FIELDS:
        vals = [r.get(f) for r in rows]
        plt.plot(ts, vals, marker="o", label=f)

    # highlight compressor_on periods
    on_ts = [r["ts"] for r in rows if r.get("compressor_on") is True]
    on_vals = [r.get("primary_out_c") for r in rows if r.get("compressor_on") is True]
    if on_ts:
        plt.scatter(on_ts, on_vals, marker="s", s=30, label="compressor_on")

    plt.title("Heat pump run (sample segment)")
    plt.xlabel("Time")
    plt.ylabel("Temperature (C)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_png, dpi=160)
    plt.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-image", type=Path, required=True)
    ap.add_argument("--out-csv", type=Path, required=True)
    ap.add_argument("--out-png", type=Path, required=True)
    ap.add_argument("--max-gap-min", type=int, default=30)
    args = ap.parse_args()

    rows = load_rows(args.per_image)
    run_rows = find_run(rows, args.max_gap_min)

    if not run_rows:
        raise SystemExit("No run segment found (compressor_on not detected).")

    write_csv(run_rows, args.out_csv)
    plot_run(run_rows, args.out_png)
    print(f"Saved: {args.out_csv}")
    print(f"Saved: {args.out_png}")


if __name__ == "__main__":
    main()
