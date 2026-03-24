#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def build_master(prn_csv_path: Path, other_inputs_csv: Path, out_csv: Path, solar_col: str = "qdaylite") -> None:
    prn_df = pd.read_csv(prn_csv_path)
    if solar_col not in prn_df.columns:
        raise ValueError(
            f"{solar_col} not found in HEAT_BALANCE export. Available columns: {list(prn_df.columns)}"
        )

    prn_df["Qsolar_IDA"] = pd.to_numeric(prn_df[solar_col], errors="coerce")
    other_df = pd.read_csv(other_inputs_csv)
    master = pd.concat(
        [other_df.reset_index(drop=True), prn_df["Qsolar_IDA"].reset_index(drop=True)],
        axis=1,
    )
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    master.to_csv(out_csv, index=False)
    print(f"Master CSV written to {out_csv}")


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Append IDA solar gains from a PRN-derived CSV to an existing 5-minute master table."
    )
    ap.add_argument(
        "--prn_csv",
        required=True,
        help="CSV exported from IDA HEAT_BALANCE (or equivalent) containing qdaylite.",
    )
    ap.add_argument(
        "--other_inputs_csv",
        required=True,
        help="Existing 5-minute master table without Qsolar_IDA.",
    )
    ap.add_argument("--out_csv", required=True, help="Output path for the merged master CSV.")
    ap.add_argument(
        "--solar_col",
        default="qdaylite",
        help="Column name in the PRN-derived CSV that contains zone solar gains.",
    )
    args = ap.parse_args()
    build_master(Path(args.prn_csv), Path(args.other_inputs_csv), Path(args.out_csv), solar_col=args.solar_col)


if __name__ == "__main__":
    main()
