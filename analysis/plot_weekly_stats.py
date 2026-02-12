#!/usr/bin/env python3
import argparse
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    if df.empty:
        raise SystemExit("No rows to plot.")

    df["week"] = df["iso_year"].astype(str) + "-W" + df["iso_week"].astype(str).str.zfill(2)
    if "usable" in df.columns:
        df = df[df["usable"] == 1].copy()
    else:
        df = df[df["valid"] == 1].copy()
    if df.empty:
        raise SystemExit("No valid rows to plot.")

    df = df.sort_values(["iso_year", "iso_week"])

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    ax1.plot(df["week"].to_numpy(), df["starts_delta"].to_numpy(), marker="o")
    ax1.set_ylabel("Starts per week")
    ax1.grid(True, alpha=0.3)

    ax2.plot(df["week"].to_numpy(), df["hours_delta"].to_numpy(), marker="o", color="#c44e52")
    ax2.set_ylabel("Runtime hours per week")
    ax2.grid(True, alpha=0.3)

    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(args.out, dpi=160)
    plt.close()
    print(f"Saved: {args.out}")


if __name__ == "__main__":
    main()
