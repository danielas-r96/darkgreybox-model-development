# 03 Shared-Wall RC

## Purpose

Introduce explicit neighboring-apartment/shared-wall coupling, validate wall-flux behavior, and compare solar-input formulations before the mature implemented six-state tradeoff family.

## Notebook roles

- `notebooks/shared_wall_strict_qsolar_ida_baseline_365days.ipynb`
  - Canonical shared-wall Qsolar baseline.
  - This is the cleanest fixed-parameter notebook in this family and the best default artifact to review first.
  - Use it to show the core shared-wall RC structure with `Qsolar_IDA` forcing and wall-flux diagnostics.

- `notebooks/shared_wall_strict_ghi_parameter_matched_to_qsolar_365days.ipynb`
  - Solar-source comparator.
  - This notebook keeps the shared-wall structure aligned with the Qsolar baseline but switches the forcing to `GHI`.
  - Use it as the apples-to-apples notebook for the `Qsolar_IDA` versus `GHI` comparison.

- `notebooks/shared_wall_qsolar_ida_q0_tuning_diagnostics.ipynb`
  - Diagnostic/refit notebook for the Qsolar shared-wall branch.
  - This notebook is not the canonical baseline. It adds a constant indoor heat-input term `q0` and includes a `q0` tuning workflow.
  - Use it to show that the branch was examined beyond a single frozen replay, but do not treat it as the main representative shared-wall result.

- `outputs/`
  - Exported figures and auxiliary notebook outputs for this family.

## Recommended review order

1. Start with `shared_wall_strict_qsolar_ida_baseline_365days.ipynb`.
2. Then review `shared_wall_strict_ghi_parameter_matched_to_qsolar_365days.ipynb`.
3. Use `shared_wall_qsolar_ida_q0_tuning_diagnostics.ipynb` only as a secondary diagnostic notebook.

## Why it matters

This is the strongest pre-final family and the clearest evidence that the project explored structure progression seriously rather than only tuning parameters.
