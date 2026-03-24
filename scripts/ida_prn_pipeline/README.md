# IDA PRN to Master CSV Pipeline

This is the top-level, public-facing copy of the pipeline used to assemble a report-ready master CSV from IDA ICE exports and hourly EPW-derived solar channels.

Use this folder if you want to reproduce the curated data-preparation workflow
without digging through the rest of the repository.

## What this pipeline does

The intended workflow is:

1. Export the central-zone thermal signals you need from IDA ICE.
2. Export or derive a PRN-to-CSV table containing the zone solar gain column (`qdaylite` by default).
3. Merge that solar signal into an existing 5-minute master table.
4. Add hourly weather-derived `GHI`, `DNI`, and `DHI` and interpolate them onto the same 5-minute grid.
5. Optionally generate quick wall-flux sanity plots before fitting any models.

## Scripts

- `prn_to_csv_build_3zone_master_v3.py`
  - Appends `Qsolar_IDA` from a PRN-derived CSV to an existing 5-minute master table.
- `master_csv_builder_updated.py`
  - Adds hourly `GHI`, `DNI`, and `DHI` to the master table by interpolating them onto the master time base.
- `plot_wallflux_vs_dT.py`
  - Makes quick scatter and time-series checks for shared-wall sign conventions and dynamic coupling.

## Recommended usage

### Step 1: add `Qsolar_IDA` to an existing 5-minute table

```bash
python scripts/ida_prn_pipeline/prn_to_csv_build_3zone_master_v3.py \
  --prn_csv path/to/heat_balance_export.csv \
  --other_inputs_csv path/to/three_zone_master_v2.csv \
  --out_csv path/to/three_zone_master_v3.csv
```

Expected inputs:

- `--prn_csv`
  - CSV containing the solar-gain export from IDA ICE.
  - Default required column: `qdaylite`
- `--other_inputs_csv`
  - Existing 5-minute master table without `Qsolar_IDA`
- `--out_csv`
  - Output table with `Qsolar_IDA` added

### Step 2: add weather-derived solar channels

```bash
python scripts/ida_prn_pipeline/master_csv_builder_updated.py \
  --in_master path/to/three_zone_master_v3.csv \
  --ghi_hourly path/to/ghi.csv \
  --dni_hourly path/to/dni.csv \
  --dhi_hourly path/to/dhi.csv \
  --out_master path/to/three_zone_master_final.csv
```

Expected inputs:

- `--in_master`
  - 5-minute master CSV with a numeric `time` column in hours from start
- `--ghi_hourly`, `--dni_hourly`, `--dhi_hourly`
  - hourly 8760-row single-column CSV files derived from the EPW weather file
- `--out_master`
  - final output path

### Step 3: optional wall-flux diagnostic

```bash
python scripts/ida_prn_pipeline/plot_wallflux_vs_dT.py \
  --csv path/to/three_zone_master_final.csv \
  --outdir path/to/wallflux_checks
```

## Required columns in the final master CSV

At minimum, the curated shared-wall and six-state workflows expect the final master table to contain:

- `time`
- `Ti`, `TiL`, `TiR`
- `Ta`
- `Qhc`
- `Qequip`, `Qocc`
- `Qsolar_IDA`
- `GHI`, `DNI`, `DHI`
- `Qwall_L_IDA`, `Qwall_R_IDA`
- central and/or total supply-flow signals used to reconstruct ventilation forcing

The curated reference file is:

- `data/csv files/3 zone - dynamic/three_zone_master_final.csv`

## Important note

This pipeline is reproducible as a workflow, not as a bit-for-bit checksum of the bundled master CSV.

Exact output depends on:

- the chosen IDA ICE exports
- unit handling during export
- the selected weather file
- any manual preprocessing decisions taken before the merge

The purpose of this folder is to make the workflow auditable and reusable for future contributors.
