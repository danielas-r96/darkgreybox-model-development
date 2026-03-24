#!/usr/bin/env python3
"""
Add hourly EPW-derived solar channels to a 5-minute three-zone master table.

The script expects:
- a master CSV containing a numeric `time` column in hours from start
- three 8760-row single-column CSV files for `GHI`, `DNI`, and `DHI`

Those hourly weather channels are interpolated onto the master time base and
written back out as a new CSV.

Example:
  python master_csv_builder_updated.py \
    --in_master path/to/three_zone_master_v3.csv \
    --ghi_hourly path/to/ghi.csv \
    --dni_hourly path/to/dni.csv \
    --dhi_hourly path/to/dhi.csv \
    --out_master path/to/three_zone_master_final.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent


def _read_single_col_csv(path: Path, colname: str) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {path}")
    df = pd.read_csv(path)
    if len(df.columns) != 1:
        raise ValueError(f"Expected exactly 1 column in {path.name}, got {list(df.columns)}")
    series = pd.to_numeric(df.iloc[:, 0], errors="coerce")
    if series.isna().any():
        bad = int(series.isna().sum())
        raise ValueError(f"{path.name}: found {bad} non-numeric values")
    arr = series.to_numpy()
    if arr.shape[0] != 8760:
        raise ValueError(f"{path.name}: expected 8760 rows (hourly), got {arr.shape[0]}")
    return arr


def hourly_to_5min_on_master_time(hourly_8760: np.ndarray, master_time_h: np.ndarray) -> np.ndarray:
    """
    Convert 8760 hourly values to 5-minute values at the master time points via linear interpolation.

    Assumptions:
      - master_time_h is in hours from start, typically 0..8760 in 5-minute steps
      - Hourly values correspond to hours 0..8759.
    """
    hourly_ext = np.concatenate([hourly_8760, [hourly_8760[-1]]])
    hours = np.arange(hourly_ext.shape[0])
    t_index_hourly = hours * 12
    s = pd.Series(hourly_ext, index=t_index_hourly)

    t_index_master = np.round(master_time_h.astype(float) * 12.0).astype(int)
    idx = pd.Index(t_index_master, name="t_index")

    out = (
        s.reindex(idx)
        .interpolate(method="index", limit_direction="both")
        .to_numpy()
    )
    return out


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Add hourly GHI/DNI/DHI channels to a 5-minute three-zone master CSV."
    )
    ap.add_argument("--in_master", default=str(ROOT_DIR / "three_zone_master_v3.csv"))
    ap.add_argument("--out_master", default=str(ROOT_DIR / "three_zone_master_final.csv"))
    ap.add_argument("--ghi_hourly", default=str(ROOT_DIR / "ghi.csv"))
    ap.add_argument("--dni_hourly", default=str(ROOT_DIR / "dni.csv"))
    ap.add_argument("--dhi_hourly", default=str(ROOT_DIR / "dhi.csv"))
    args = ap.parse_args()

    in_master = Path(args.in_master)
    out_master = Path(args.out_master)
    ghi_hourly = Path(args.ghi_hourly)
    dni_hourly = Path(args.dni_hourly)
    dhi_hourly = Path(args.dhi_hourly)

    if not in_master.exists():
        raise FileNotFoundError(f"Missing input master: {in_master}")

    master = pd.read_csv(in_master)
    if "time" not in master.columns:
        raise KeyError(f"{in_master.name} must contain a 'time' column in hours")

    time_h = pd.to_numeric(master["time"], errors="coerce")
    if time_h.isna().any():
        raise ValueError(f"{in_master.name}: 'time' has non-numeric values")

    ghi_hour = _read_single_col_csv(ghi_hourly, "GHI")
    dni_hour = _read_single_col_csv(dni_hourly, "DNI")
    dhi_hour = _read_single_col_csv(dhi_hourly, "DHI")

    master["GHI"] = hourly_to_5min_on_master_time(ghi_hour, time_h.to_numpy())
    master["DNI"] = hourly_to_5min_on_master_time(dni_hour, time_h.to_numpy())
    master["DHI"] = hourly_to_5min_on_master_time(dhi_hour, time_h.to_numpy())

    out_master.parent.mkdir(parents=True, exist_ok=True)
    master.to_csv(out_master, index=False)

    print(f"Wrote: {out_master}")
    print(f"rows: {len(master):,}")
    print(f"cols: {len(master.columns)}")
    print(f"time range (h): {float(time_h.min())} -> {float(time_h.max())}")


if __name__ == "__main__":
    main()
