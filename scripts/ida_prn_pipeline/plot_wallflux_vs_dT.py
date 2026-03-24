#!/usr/bin/env python3
"""
Quick diagnostic plots for 3-zone coupling:
  1) Qwall_L_IDA vs (TiL - Ti)
  2) Qwall_R_IDA vs (TiR - Ti)

Usage:
  python plot_wallflux_vs_dT.py --csv "three_zone_master.csv" --outdir "plots"

Notes:
- Expects columns:
    Ti, TiL, TiR, Qwall_L_IDA, Qwall_R_IDA
- Ignores NaNs automatically.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _safe_series(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        raise KeyError(f"Missing column '{col}'. Available: {list(df.columns)}")
    return pd.to_numeric(df[col], errors="coerce")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="Path to three_zone_master.csv")
    ap.add_argument("--outdir", default="plots", help="Output folder for PNGs")
    ap.add_argument("--max_points", type=int, default=20000, help="Max points to plot (downsample for speed)")
    args = ap.parse_args()

    csv_path = Path(args.csv)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(csv_path)

    Ti = _safe_series(df, "Ti")
    TiL = _safe_series(df, "TiL")
    TiR = _safe_series(df, "TiR")
    QL = _safe_series(df, "Qwall_L_IDA")
    QR = _safe_series(df, "Qwall_R_IDA")

    dTL = (TiL - Ti).rename("dT_L")
    dTR = (TiR - Ti).rename("dT_R")

    left = pd.concat([dTL, QL.rename("Qwall_L_IDA")], axis=1).dropna()
    right = pd.concat([dTR, QR.rename("Qwall_R_IDA")], axis=1).dropna()

    def downsample(frame: pd.DataFrame, nmax: int) -> pd.DataFrame:
        if len(frame) <= nmax:
            return frame
        stride = int(np.ceil(len(frame) / nmax))
        return frame.iloc[::stride, :]

    left_p = downsample(left, args.max_points)
    right_p = downsample(right, args.max_points)

    corr_L = float(left["dT_L"].corr(left["Qwall_L_IDA"]))
    corr_R = float(right["dT_R"].corr(right["Qwall_R_IDA"]))

    plt.figure()
    plt.scatter(left_p["dT_L"], left_p["Qwall_L_IDA"], s=6)
    plt.xlabel("TiL - Ti [degC]")
    plt.ylabel("Qwall_L_IDA [W]")
    plt.title(f"Left wall: Qwall_L_IDA vs (TiL - Ti)  (corr={corr_L:.3f})")
    plt.tight_layout()
    out1 = outdir / "Qwall_L_vs_dT_L.png"
    plt.savefig(out1, dpi=200)
    plt.close()

    plt.figure()
    plt.scatter(right_p["dT_R"], right_p["Qwall_R_IDA"], s=6)
    plt.xlabel("TiR - Ti [degC]")
    plt.ylabel("Qwall_R_IDA [W]")
    plt.title(f"Right wall: Qwall_R_IDA vs (TiR - Ti)  (corr={corr_R:.3f})")
    plt.tight_layout()
    out2 = outdir / "Qwall_R_vs_dT_R.png"
    plt.savefig(out2, dpi=200)
    plt.close()

    t = pd.to_numeric(df["time"], errors="coerce") if "time" in df.columns else pd.Series(np.arange(len(df)) / 12.0)
    mask_10d = (t >= t.min()) & (t <= t.min() + 24 * 10)
    df10 = pd.DataFrame(
        {
            "time": t[mask_10d],
            "dT_L": dTL[mask_10d],
            "Qwall_L_IDA": QL[mask_10d],
            "dT_R": dTR[mask_10d],
            "Qwall_R_IDA": QR[mask_10d],
        }
    ).dropna()

    if len(df10) > 0:
        plt.figure()
        plt.plot(df10["time"], df10["dT_L"], label="dT_L (TiL-Ti) [degC]")
        plt.plot(df10["time"], df10["Qwall_L_IDA"], label="Qwall_L_IDA [W]")
        plt.xlabel("time [h]")
        plt.title("Left: dT_L and Qwall_L_IDA (first 10 days)")
        plt.legend()
        plt.tight_layout()
        out3 = outdir / "Left_timeseries_10days.png"
        plt.savefig(out3, dpi=200)
        plt.close()

        plt.figure()
        plt.plot(df10["time"], df10["dT_R"], label="dT_R (TiR-Ti) [degC]")
        plt.plot(df10["time"], df10["Qwall_R_IDA"], label="Qwall_R_IDA [W]")
        plt.xlabel("time [h]")
        plt.title("Right: dT_R and Qwall_R_IDA (first 10 days)")
        plt.legend()
        plt.tight_layout()
        out4 = outdir / "Right_timeseries_10days.png"
        plt.savefig(out4, dpi=200)
        plt.close()

    print("Saved:")
    print(f"  {out1}")
    print(f"  {out2}")
    if len(df10) > 0:
        print(f"  {out3}")
        print(f"  {out4}")
    print(f"Pearson corr: left={corr_L:.4f}, right={corr_R:.4f}")


if __name__ == "__main__":
    main()
