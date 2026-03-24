#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ast
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import nbformat
import numpy as np
import pandas as pd


ROOT = Path("/Users/danielsalinas/Desktop/DTU/TimeSeries_SpecialCourse")
SOURCE_NOTEBOOK = ROOT / "final experiment/post grand moonshot confirmation/Final Experiment - post_grand_moonshot_confirmation.ipynb"
SOURCE_MASTER_CSV = ROOT / "final experiment/post grand moonshot confirmation/post_grand_moonshot_confirmation_master_summary.csv"
SOURCE_MATRIX_CSV = ROOT / "final experiment/post grand moonshot confirmation/post_grand_moonshot_confirmation_experiment_matrix.csv"

OUTPUT_ROOT = ROOT / "final experiment/multi-horizon validation experiment"
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

ENRICHED_CSV = OUTPUT_ROOT / "post_grand_moonshot_confirmation_master_summary_multihorizon.csv"
TOP_CANDIDATES_CSV = OUTPUT_ROOT / "multihorizon_top_candidates.csv"

MULTIHORIZON_EVAL_VERSION = "multihorizon_v1"
WINDOW_DAYS = [14, 30, 90, 365]
ROLLING_WINDOW_DAYS = 30
ROLLING_STEP_DAYS = 1


@dataclass
class RuntimeContext:
    ns: dict[str, Any]
    df: pd.DataFrame
    X: dict[str, np.ndarray]
    Ti: np.ndarray
    train_idx: np.ndarray
    test_idx: np.ndarray
    config_map: dict[str, dict[str, Any]]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Replay and multi-horizon validation for post-grand-moonshot results.")
    parser.add_argument("--resume", action="store_true", help="Resume from an existing enriched CSV if present.")
    parser.add_argument("--force", action="store_true", help="Recompute rows even if they already succeeded.")
    parser.add_argument("--limit", type=int, default=None, help="Optional limit on number of rows to process.")
    parser.add_argument("--row-index", type=int, default=None, help="Process only this source row index from the master summary.")
    parser.add_argument("--timestamp", type=str, default=None, help="Process only rows matching this timestamp.")
    return parser.parse_args()


def _compile_filtered_module(cell_source: str, filename: str, keep_if: bool = False) -> Any:
    tree = ast.parse(cell_source, filename=filename)
    keep_types = (ast.Import, ast.ImportFrom, ast.Assign, ast.FunctionDef, ast.ClassDef)
    body = []
    for node in tree.body:
        if isinstance(node, keep_types):
            body.append(node)
        elif keep_if and isinstance(node, ast.If):
            body.append(node)
    module = ast.Module(body=body, type_ignores=[])
    ast.fix_missing_locations(module)
    return compile(module, filename=filename, mode="exec")


def _load_notebook_cells() -> dict[int, str]:
    nb = nbformat.read(SOURCE_NOTEBOOK, as_version=4)
    cells: dict[int, str] = {}
    for idx in [2, 3, 4, 5, 6, 8, 9]:
        cells[idx] = "".join(nb.cells[idx].source)
    return cells


def load_runtime_context(window_mode: str = "full", quiet: bool = False) -> RuntimeContext:
    cells = _load_notebook_cells()
    ns: dict[str, Any] = {"__name__": "__multihorizon_runtime__"}
    mpl_dir = OUTPUT_ROOT / ".matplotlib"
    mpl_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(mpl_dir))

    safe_cell2 = "\n".join(cells[2].splitlines()[:220]) + "\n"
    exec(compile(safe_cell2, f"{SOURCE_NOTEBOOK}::cell2_safe_setup", "exec"), ns)

    ns["WINDOW_MODE"] = window_mode
    ns["N_DAYS"] = 365
    ns["START_OFFSET_DAYS"] = 2
    ns["DAY_WINDOW_START_OFFSET_DAYS"] = 2
    ns["TRAIN_FRAC"] = float(ns.get("TRAIN_FRAC", 0.7))
    ns["OUTPUT_ROOT"] = OUTPUT_ROOT
    ns["OUTDIR"] = OUTPUT_ROOT

    for idx in [3, 4, 5, 6]:
        exec(compile(cells[idx], f"{SOURCE_NOTEBOOK}::cell{idx}", "exec"), ns)

    exec(_compile_filtered_module(cells[8], f"{SOURCE_NOTEBOOK}::cell8"), ns)
    exec(_compile_filtered_module(cells[9], f"{SOURCE_NOTEBOOK}::cell9"), ns)

    config_map = load_config_map()
    if not quiet:
        print(f"Loaded runtime from {SOURCE_NOTEBOOK}")
        print(f"Dataset rows: {len(ns['df'])} | train rows: {int(ns['train_idx'].sum())} | test rows: {int(ns['test_idx'].sum())}")

    return RuntimeContext(
        ns=ns,
        df=ns["df"].copy(),
        X=ns["X"],
        Ti=np.asarray(ns["Ti"], dtype=float),
        train_idx=np.asarray(ns["train_idx"], dtype=bool),
        test_idx=np.asarray(ns["test_idx"], dtype=bool),
        config_map=config_map,
    )


def load_config_map() -> dict[str, dict[str, Any]]:
    if not SOURCE_MATRIX_CSV.exists():
        return {}
    df = pd.read_csv(SOURCE_MATRIX_CSV)
    out: dict[str, dict[str, Any]] = {}
    for _, row in df.iterrows():
        name = str(row.get("name", "")).strip()
        if not name:
            continue
        bounds_summary = row.get("bounds_summary", {})
        if isinstance(bounds_summary, str):
            try:
                bounds_summary = ast.literal_eval(bounds_summary)
            except Exception:
                bounds_summary = {}
        out[name] = {
            "phase": row.get("phase"),
            "lane": row.get("lane"),
            "model": row.get("model"),
            "enabled": bool(row.get("enabled", True)),
            "use_solar_split": bool(row.get("use_solar_split", False)),
            "use_qint_split": bool(row.get("use_qint_split", False)),
            "use_q_bg_air": bool(row.get("use_q_bg_air", False)),
            "nonlinear_solar_mode": row.get("nonlinear_solar_mode", "none") or "none",
            "bounds_summary": bounds_summary if isinstance(bounds_summary, dict) else {},
        }
    return out


def load_master_summary() -> pd.DataFrame:
    df = pd.read_csv(SOURCE_MASTER_CSV)
    if "source_row_index" not in df.columns:
        df.insert(0, "source_row_index", np.arange(len(df), dtype=int))
    return df


def merge_existing_progress(base_df: pd.DataFrame, enriched_path: Path) -> pd.DataFrame:
    if not enriched_path.exists():
        return base_df.copy()
    prev = pd.read_csv(enriched_path)
    if "source_row_index" not in prev.columns:
        prev.insert(0, "source_row_index", np.arange(len(prev), dtype=int))
    extra_cols = [c for c in prev.columns if c not in base_df.columns]
    if not extra_cols:
        return base_df.copy()
    merged = base_df.merge(prev[["source_row_index"] + extra_cols], on="source_row_index", how="left")
    return merged


def atomic_write_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp_path, index=False)
    tmp_path.replace(path)


def as_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, str):
        vv = value.strip().lower()
        if vv in {"true", "1", "yes", "y"}:
            return True
        if vv in {"false", "0", "no", "n", "", "nan", "none"}:
            return False
        return default
    if pd.isna(value):
        return default
    try:
        return bool(value)
    except Exception:
        return default


def row_is_relevant_final(row: pd.Series) -> bool:
    stage = str(row.get("row_type", "")).strip().lower()
    is_final = stage == "final"
    if not is_final and "is_final_run" in row.index:
        is_final = as_bool(row.get("is_final_run", False))
    if not is_final:
        return False
    if "valid" in row.index:
        return as_bool(row.get("valid", False))
    if "success_stage2" in row.index and not as_bool(row.get("success_stage2", False), default=True):
        return False
    return np.isfinite(pd.to_numeric(row.get("rmse_test", np.nan), errors="coerce"))


def mask_for_last_n_days(index: pd.DatetimeIndex, base_mask: np.ndarray, n_days: int) -> tuple[np.ndarray, float]:
    m = np.asarray(base_mask, dtype=bool)
    if not m.any():
        return np.zeros(len(index), dtype=bool), 0.0
    idx = index[m]
    end = idx.max()
    start = end - pd.Timedelta(days=n_days)
    window_mask = m & (index > start) & (index <= end)
    coverage = (end - idx.min()).total_seconds() / 86400.0
    return window_mask, float(coverage)


def mask_for_first_n_days(index: pd.DatetimeIndex, base_mask: np.ndarray, n_days: int) -> tuple[np.ndarray, float]:
    m = np.asarray(base_mask, dtype=bool)
    if not m.any():
        return np.zeros(len(index), dtype=bool), 0.0
    idx = index[m]
    start = idx.min()
    end = start + pd.Timedelta(days=n_days)
    window_mask = m & (index >= start) & (index < end)
    coverage = (idx.max() - start).total_seconds() / 86400.0
    return window_mask, float(coverage)


def _window_available(base_mask: np.ndarray, actual_mask: np.ndarray, n_days: int, available_days: float) -> bool:
    if not np.asarray(base_mask, dtype=bool).any():
        return False
    if not np.asarray(actual_mask, dtype=bool).any():
        return False
    return available_days + 1e-9 >= float(n_days)


def _rmse(pred: np.ndarray, obs: np.ndarray, mask: np.ndarray) -> float:
    m = np.asarray(mask, dtype=bool) & np.isfinite(pred) & np.isfinite(obs)
    if m.sum() == 0:
        return np.nan
    return float(np.sqrt(np.mean((pred[m] - obs[m]) ** 2)))


def _mae(pred: np.ndarray, obs: np.ndarray, mask: np.ndarray) -> float:
    m = np.asarray(mask, dtype=bool) & np.isfinite(pred) & np.isfinite(obs)
    if m.sum() == 0:
        return np.nan
    return float(np.mean(np.abs(pred[m] - obs[m])))


def _bias(pred: np.ndarray, obs: np.ndarray, mask: np.ndarray) -> float:
    m = np.asarray(mask, dtype=bool) & np.isfinite(pred) & np.isfinite(obs)
    if m.sum() == 0:
        return np.nan
    return float(np.mean(pred[m] - obs[m]))


def _abs_corr(ns: dict[str, Any], x: np.ndarray, resid: np.ndarray, mask: np.ndarray) -> float:
    corr, _ = ns["safe_corr_with_flag"](x, resid, mask)
    return float(abs(corr)) if np.isfinite(corr) else np.nan


def _daily_amp_summary(ns: dict[str, Any], time_index: pd.DatetimeIndex, y_true: np.ndarray, y_pred: np.ndarray, mask: np.ndarray) -> dict[str, Any]:
    daily_df = ns["daily_amplitude_dataframe"](time_index, y_true, y_pred, mask)
    return ns["summarize_daily_amplitude"](daily_df)


def compute_window_metrics(ctx: RuntimeContext, sim: dict[str, Any], mask: np.ndarray) -> dict[str, Any]:
    ns = ctx.ns
    y_pred = np.asarray(sim["Ti"], dtype=float)
    y_true = ctx.Ti
    resid = y_pred - y_true

    out: dict[str, Any] = {}
    out["rmse"] = _rmse(y_pred, y_true, mask)
    out["mae"] = _mae(y_pred, y_true, mask)
    out["bias"] = _bias(y_pred, y_true, mask)
    out["daytime_var_ratio"], _ = ns["daytime_variance_ratio"](y_pred, y_true, mask)

    amp_summary = _daily_amp_summary(ns, ctx.df.index, y_true, y_pred, mask)
    out["daily_amp_ratio_mean"] = amp_summary["daily_amp_ratio_mean"]
    out["daily_amp_bias_mean"] = amp_summary["daily_amp_bias_mean"]
    out["n_days"] = amp_summary["n_days"]

    out["abs_corr_qsolar"] = _abs_corr(ns, ctx.X["Qsolar"], resid, mask)
    out["abs_corr_qint"] = _abs_corr(ns, ctx.X["Qint"], resid, mask)
    out["abs_corr_ta"] = _abs_corr(ns, ctx.X["Ta"], resid, mask)
    out["abs_corr_qhc"] = _abs_corr(ns, ctx.X["Qhc"], resid, mask)

    osc = ns["compute_oscillation_metrics"](y_pred, mask=mask)
    out["osc_ms2_norm"] = float(osc["osc_ms2_norm"]) if np.isfinite(osc["osc_ms2_norm"]) else np.nan
    return out


def compute_full_replay_metrics(ctx: RuntimeContext, sim: dict[str, Any]) -> dict[str, Any]:
    mask = np.isfinite(np.asarray(sim["Ti"], dtype=float)) & np.isfinite(ctx.Ti)
    out = compute_window_metrics(ctx, sim, mask)
    return {
        "rmse_full_replay": out["rmse"],
        "mae_full_replay": out["mae"],
        "bias_full_replay": out["bias"],
        "abs_corr_qsolar_full_replay": out["abs_corr_qsolar"],
        "abs_corr_qint_full_replay": out["abs_corr_qint"],
        "abs_corr_ta_full_replay": out["abs_corr_ta"],
        "abs_corr_qhc_full_replay": out["abs_corr_qhc"],
        "daily_amp_ratio_mean_full_replay": out["daily_amp_ratio_mean"],
        "daily_amp_bias_mean_full_replay": out["daily_amp_bias_mean"],
        "osc_full_replay_ms2_norm": out["osc_ms2_norm"],
    }


def compute_rolling_test_metrics(ctx: RuntimeContext, sim: dict[str, Any]) -> dict[str, Any]:
    idx = ctx.df.index
    if not ctx.test_idx.any():
        return {
            "rolling_30d_window_count": 0,
            "max_30d_rmse_test_rolling": np.nan,
            "p95_30d_rmse_test_rolling": np.nan,
            "max_30d_amp_ratio_rolling": np.nan,
            "p95_30d_amp_ratio_rolling": np.nan,
        }

    test_index = idx[ctx.test_idx]
    test_start = test_index.min()
    test_end = test_index.max()
    window_span = pd.Timedelta(days=ROLLING_WINDOW_DAYS)
    step_span = pd.Timedelta(days=ROLLING_STEP_DAYS)

    if test_end - test_start < window_span:
        return {
            "rolling_30d_window_count": 0,
            "max_30d_rmse_test_rolling": np.nan,
            "p95_30d_rmse_test_rolling": np.nan,
            "max_30d_amp_ratio_rolling": np.nan,
            "p95_30d_amp_ratio_rolling": np.nan,
        }

    rmse_vals: list[float] = []
    amp_vals: list[float] = []
    current = test_start
    while current + window_span <= test_end + pd.Timedelta(minutes=5):
        mask = ctx.test_idx & (idx >= current) & (idx < current + window_span)
        metrics = compute_window_metrics(ctx, sim, mask)
        if np.isfinite(metrics["rmse"]):
            rmse_vals.append(float(metrics["rmse"]))
        if np.isfinite(metrics["daily_amp_ratio_mean"]):
            amp_vals.append(float(metrics["daily_amp_ratio_mean"]))
        current += step_span

    return {
        "rolling_30d_window_count": int(len(rmse_vals)),
        "max_30d_rmse_test_rolling": float(np.nanmax(rmse_vals)) if rmse_vals else np.nan,
        "p95_30d_rmse_test_rolling": float(np.nanpercentile(rmse_vals, 95)) if rmse_vals else np.nan,
        "max_30d_amp_ratio_rolling": float(np.nanmax(amp_vals)) if amp_vals else np.nan,
        "p95_30d_amp_ratio_rolling": float(np.nanpercentile(amp_vals, 95)) if amp_vals else np.nan,
    }


def row_to_param_dict(row: pd.Series, ns: dict[str, Any]) -> dict[str, float]:
    pp: dict[str, float] = {}
    for key in ns["PARAM_EXPORT_KEYS"]:
        col = f"p_{key}"
        if col in row.index and pd.notna(row[col]):
            pp[key] = float(row[col])
    if row.get("model") in ["B_6state", "C_6state_lag"] and ns.get("FIX_CS_RSI", False):
        pp["Cs"] = float(ns["CS_FIXED"])
        pp["Rsi"] = float(ns["RSI_FIXED"])
    return pp


def expected_output_columns() -> tuple[list[str], list[str], list[str]]:
    object_cols = [
        "multihorizon_eval_status",
        "multihorizon_eval_timestamp",
        "multihorizon_eval_version",
        "source_master_csv",
        "multihorizon_missing_params",
        "multihorizon_error",
    ]
    bool_cols: list[str] = []
    numeric_cols = [
        "rmse_full_replay",
        "mae_full_replay",
        "bias_full_replay",
        "abs_corr_qsolar_full_replay",
        "abs_corr_qint_full_replay",
        "abs_corr_ta_full_replay",
        "abs_corr_qhc_full_replay",
        "daily_amp_ratio_mean_full_replay",
        "daily_amp_bias_mean_full_replay",
        "osc_full_replay_ms2_norm",
        "rolling_30d_window_count",
        "max_30d_rmse_test_rolling",
        "p95_30d_rmse_test_rolling",
        "max_30d_amp_ratio_rolling",
        "p95_30d_amp_ratio_rolling",
    ]
    for days in WINDOW_DAYS:
        bool_cols.extend(
            [
                f"train_window_available_{days}d",
                f"test_window_available_{days}d",
            ]
        )
        numeric_cols.extend(
            [
                f"train_window_available_days_{days}d",
                f"test_window_available_days_{days}d",
                f"rmse_train_{days}d",
                f"mae_train_{days}d",
                f"bias_train_{days}d",
                f"rmse_test_{days}d",
                f"mae_test_{days}d",
                f"bias_test_{days}d",
                f"daily_amp_ratio_mean_test_{days}d",
                f"daily_amp_bias_mean_test_{days}d",
                f"daytime_var_ratio_test_{days}d",
                f"abs_corr_qsolar_test_{days}d",
                f"abs_corr_qint_test_{days}d",
                f"abs_corr_ta_test_{days}d",
                f"abs_corr_qhc_test_{days}d",
                f"osc_test_ms2_norm_{days}d",
                f"delta_rmse_row_vs_{days}d",
            ]
        )
    return object_cols, bool_cols, numeric_cols


def initialize_output_columns(df: pd.DataFrame) -> pd.DataFrame:
    object_cols, bool_cols, numeric_cols = expected_output_columns()
    missing: dict[str, pd.Series] = {}
    for col in object_cols:
        if col not in df.columns:
            missing[col] = pd.Series([None] * len(df), index=df.index, dtype=object)
    for col in bool_cols:
        if col not in df.columns:
            missing[col] = pd.Series(pd.array([pd.NA] * len(df), dtype="boolean"), index=df.index)
    for col in numeric_cols:
        if col not in df.columns:
            missing[col] = pd.Series(np.nan, index=df.index, dtype=float)
    if missing:
        df = pd.concat([df, pd.DataFrame(missing)], axis=1)
    for col in object_cols:
        if col in df.columns:
            df[col] = df[col].astype(object)
    for col in bool_cols:
        if col in df.columns:
            try:
                df[col] = df[col].astype("boolean")
            except Exception:
                pass
    return df


def config_for_row(row: pd.Series, ctx: RuntimeContext) -> dict[str, Any]:
    name = str(row.get("config_name", "")).strip()
    cfg = dict(ctx.config_map.get(name, {}))
    if not cfg:
        cfg = {}
    if "use_solar_split" not in cfg:
        cfg["use_solar_split"] = as_bool(row.get("solar_split_enabled", False)) or pd.notna(row.get("p_f_solar_air", np.nan))
    if "use_qint_split" not in cfg:
        cfg["use_qint_split"] = as_bool(row.get("qint_split_enabled", False)) or pd.notna(row.get("p_f_qint_air", np.nan))
    if "use_q_bg_air" not in cfg:
        cfg["use_q_bg_air"] = pd.notna(row.get("p_q_bg_air", np.nan))
    nonlinear = row.get("nonlinear_solar_mode", cfg.get("nonlinear_solar_mode", "none"))
    if pd.notna(row.get("p_solar_knee_w", np.nan)) and pd.notna(row.get("p_solar_high_gain", np.nan)) and str(nonlinear).strip().lower() in {"", "none", "nan"}:
        nonlinear = "knee"
    cfg["nonlinear_solar_mode"] = nonlinear or "none"
    return cfg


def required_param_keys(row: pd.Series, ctx: RuntimeContext, cfg: dict[str, Any]) -> list[str]:
    model_name = str(row.get("model", ""))
    use_solar_lag = model_name == "C_6state_lag"
    keys = ctx.ns["canonical_param_keys"](model_name, use_solar_lag=use_solar_lag, cfg=cfg)
    return list(keys)


def evaluate_row(row: pd.Series, ctx: RuntimeContext) -> dict[str, Any]:
    out: dict[str, Any] = {
        "multihorizon_eval_status": "success",
        "multihorizon_eval_timestamp": utc_now_iso(),
        "multihorizon_eval_version": MULTIHORIZON_EVAL_VERSION,
        "source_master_csv": str(SOURCE_MASTER_CSV),
    }

    model_name = str(row.get("model", ""))
    cfg = config_for_row(row, ctx)
    params = row_to_param_dict(row, ctx.ns)
    req_keys = required_param_keys(row, ctx, cfg)
    missing = [k for k in req_keys if k not in params or not np.isfinite(params[k])]
    if missing:
        out["multihorizon_eval_status"] = "missing_params"
        out["multihorizon_missing_params"] = ", ".join(missing)
        return out

    try:
        sim = ctx.ns["run_simulation"](model_name, params, use_solar_lag=(model_name == "C_6state_lag"), cfg=cfg)
    except Exception as exc:
        out["multihorizon_eval_status"] = "replay_failed"
        out["multihorizon_error"] = f"{type(exc).__name__}: {exc}"
        return out

    if not np.isfinite(np.asarray(sim["Ti"], dtype=float)).any():
        out["multihorizon_eval_status"] = "replay_failed"
        out["multihorizon_error"] = "Simulation returned no finite Ti values."
        return out

    for days in WINDOW_DAYS:
        train_mask, train_available_days = mask_for_last_n_days(ctx.df.index, ctx.train_idx, days)
        test_mask, test_available_days = mask_for_first_n_days(ctx.df.index, ctx.test_idx, days)

        out[f"train_window_available_{days}d"] = _window_available(ctx.train_idx, train_mask, days, train_available_days)
        out[f"test_window_available_{days}d"] = _window_available(ctx.test_idx, test_mask, days, test_available_days)
        out[f"train_window_available_days_{days}d"] = min(float(days), train_available_days)
        out[f"test_window_available_days_{days}d"] = min(float(days), test_available_days)

        if out[f"train_window_available_{days}d"]:
            train_metrics = compute_window_metrics(ctx, sim, train_mask)
            out[f"rmse_train_{days}d"] = train_metrics["rmse"]
            out[f"mae_train_{days}d"] = train_metrics["mae"]
            out[f"bias_train_{days}d"] = train_metrics["bias"]
        else:
            out[f"rmse_train_{days}d"] = np.nan
            out[f"mae_train_{days}d"] = np.nan
            out[f"bias_train_{days}d"] = np.nan

        if out[f"test_window_available_{days}d"]:
            test_metrics = compute_window_metrics(ctx, sim, test_mask)
            out[f"rmse_test_{days}d"] = test_metrics["rmse"]
            out[f"mae_test_{days}d"] = test_metrics["mae"]
            out[f"bias_test_{days}d"] = test_metrics["bias"]
            out[f"daily_amp_ratio_mean_test_{days}d"] = test_metrics["daily_amp_ratio_mean"]
            out[f"daily_amp_bias_mean_test_{days}d"] = test_metrics["daily_amp_bias_mean"]
            out[f"daytime_var_ratio_test_{days}d"] = test_metrics["daytime_var_ratio"]
            out[f"abs_corr_qsolar_test_{days}d"] = test_metrics["abs_corr_qsolar"]
            out[f"abs_corr_qint_test_{days}d"] = test_metrics["abs_corr_qint"]
            out[f"abs_corr_ta_test_{days}d"] = test_metrics["abs_corr_ta"]
            out[f"abs_corr_qhc_test_{days}d"] = test_metrics["abs_corr_qhc"]
            out[f"osc_test_ms2_norm_{days}d"] = test_metrics["osc_ms2_norm"]
        else:
            for metric_name in [
                f"rmse_test_{days}d",
                f"mae_test_{days}d",
                f"bias_test_{days}d",
                f"daily_amp_ratio_mean_test_{days}d",
                f"daily_amp_bias_mean_test_{days}d",
                f"daytime_var_ratio_test_{days}d",
                f"abs_corr_qsolar_test_{days}d",
                f"abs_corr_qint_test_{days}d",
                f"abs_corr_ta_test_{days}d",
                f"abs_corr_qhc_test_{days}d",
                f"osc_test_ms2_norm_{days}d",
            ]:
                out[metric_name] = np.nan

    out.update(compute_full_replay_metrics(ctx, sim))
    out.update(compute_rolling_test_metrics(ctx, sim))

    stored_rmse = pd.to_numeric(row.get("rmse_test", np.nan), errors="coerce")
    for days in WINDOW_DAYS:
        recomputed = out.get(f"rmse_test_{days}d", np.nan)
        out[f"delta_rmse_row_vs_{days}d"] = float(stored_rmse - recomputed) if np.isfinite(stored_rmse) and np.isfinite(recomputed) else np.nan

    out["multihorizon_missing_params"] = ""
    out["multihorizon_error"] = ""
    return out


def build_local_global_tradeoff(df: pd.DataFrame) -> pd.Series:
    dd = df.copy()
    dd["abs_daily_amp_ratio_365d_or_full"] = np.where(
        np.isfinite(pd.to_numeric(dd.get("daily_amp_ratio_mean_test_365d"), errors="coerce")),
        np.abs(pd.to_numeric(dd.get("daily_amp_ratio_mean_test_365d"), errors="coerce") - 1.0),
        np.abs(pd.to_numeric(dd.get("daily_amp_ratio_mean_full_replay"), errors="coerce") - 1.0),
    )
    dd["rmse_365d_or_full"] = pd.to_numeric(dd.get("rmse_test_365d"), errors="coerce").where(
        np.isfinite(pd.to_numeric(dd.get("rmse_test_365d"), errors="coerce")),
        pd.to_numeric(dd.get("rmse_full_replay"), errors="coerce"),
    )
    dd["abs_corr_qsolar_365d_or_full"] = pd.to_numeric(dd.get("abs_corr_qsolar_test_365d"), errors="coerce").where(
        np.isfinite(pd.to_numeric(dd.get("abs_corr_qsolar_test_365d"), errors="coerce")),
        pd.to_numeric(dd.get("abs_corr_qsolar_full_replay"), errors="coerce"),
    )

    metrics = {
        "rmse_test_30d": 0.20,
        "rmse_test_90d": 0.25,
        "rmse_365d_or_full": 0.30,
        "abs_daily_amp_ratio_365d_or_full": 0.15,
        "abs_corr_qsolar_365d_or_full": 0.10,
    }
    norm_parts = {}
    for col in metrics:
        vals = pd.to_numeric(dd[col], errors="coerce")
        finite = np.isfinite(vals)
        if finite.sum() == 0:
            norm_parts[col] = pd.Series(np.nan, index=dd.index)
            continue
        lo = float(vals[finite].min())
        hi = float(vals[finite].max())
        if hi - lo < 1e-12:
            norm_parts[col] = pd.Series(0.0, index=dd.index)
        else:
            norm_parts[col] = (vals - lo) / (hi - lo)
    score = pd.Series(0.0, index=dd.index, dtype=float)
    weight_sum = pd.Series(0.0, index=dd.index, dtype=float)
    for col, weight in metrics.items():
        vals = norm_parts[col]
        mask = np.isfinite(vals)
        score.loc[mask] += weight * vals.loc[mask]
        weight_sum.loc[mask] += weight
    score = score / weight_sum.replace(0.0, np.nan)
    return score


def build_top_candidates(enriched_df: pd.DataFrame) -> pd.DataFrame:
    df = enriched_df.copy()
    df = df[df.get("multihorizon_eval_status", "") == "success"].copy()
    if len(df) == 0:
        out = pd.DataFrame(
            [
                {
                    "rank_category": "no_successful_rows",
                    "selection_status": "unavailable",
                    "notes": "No rows completed successfully in the multihorizon batch.",
                }
            ]
        )
        atomic_write_csv(out, TOP_CANDIDATES_CSV)
        return out

    df["local_global_tradeoff_score"] = build_local_global_tradeoff(df)
    selections: list[dict[str, Any]] = []

    def add_best(category: str, column: str) -> None:
        vals = pd.to_numeric(df.get(column), errors="coerce")
        eligible = df[np.isfinite(vals)].copy()
        if len(eligible) == 0:
            selections.append(
                {
                    "rank_category": category,
                    "selection_status": "unavailable",
                    "metric_column": column,
                    "notes": f"No finite rows for {column}. This is expected for 365d anchored test metrics under the 70/30 split.",
                }
            )
            return
        row = eligible.loc[vals.loc[eligible.index].idxmin()].copy()
        entry = row.to_dict()
        entry.update(
            {
                "rank_category": category,
                "selection_status": "selected",
                "metric_column": column,
            }
        )
        selections.append(entry)

    add_best("best_by_original_rmse_test", "rmse_test")
    add_best("best_by_rmse_test_14d", "rmse_test_14d")
    add_best("best_by_rmse_test_30d", "rmse_test_30d")
    add_best("best_by_rmse_test_90d", "rmse_test_90d")
    add_best("best_by_rmse_test_365d", "rmse_test_365d")
    add_best("best_by_rmse_full_replay", "rmse_full_replay")
    add_best("best_by_local_global_tradeoff", "local_global_tradeoff_score")

    out = pd.DataFrame(selections)
    atomic_write_csv(out, TOP_CANDIDATES_CSV)
    return out


def filter_requested_rows(df: pd.DataFrame, row_index: int | None, timestamp: str | None) -> pd.DataFrame:
    out = df.copy()
    if row_index is not None:
        out = out[out["source_row_index"] == int(row_index)].copy()
    if timestamp is not None:
        out = out[out["timestamp"].astype(str) == str(timestamp)].copy()
    return out


def update_row_result(df: pd.DataFrame, source_row_index: int, result: dict[str, Any]) -> None:
    mask = df["source_row_index"] == int(source_row_index)
    for key, value in result.items():
        if key not in df.columns:
            if isinstance(value, str) or isinstance(value, (bool, np.bool_)) or value is None:
                df[key] = pd.Series([None] * len(df), dtype=object)
            else:
                df[key] = np.nan
        df.loc[mask, key] = value


def run_batch(
    *,
    resume: bool = False,
    force: bool = False,
    limit: int | None = None,
    row_index: int | None = None,
    timestamp: str | None = None,
    quiet: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    ctx = load_runtime_context(window_mode="full", quiet=quiet)
    base_df = load_master_summary()
    if resume:
        base_df = merge_existing_progress(base_df, ENRICHED_CSV)
    base_df = initialize_output_columns(base_df)

    requested_df = filter_requested_rows(base_df, row_index=row_index, timestamp=timestamp)
    if len(requested_df) == 0:
        print("No rows matched the requested filters.")
        atomic_write_csv(base_df, ENRICHED_CSV)
        top_df = build_top_candidates(base_df)
        return base_df, top_df

    processed = 0
    for _, row in requested_df.iterrows():
        src_idx = int(row["source_row_index"])
        existing_status = str(base_df.loc[base_df["source_row_index"] == src_idx, "multihorizon_eval_status"].iloc[0]) if "multihorizon_eval_status" in base_df.columns else ""

        if not row_is_relevant_final(row):
            result = {
                "multihorizon_eval_status": "skipped_invalid",
                "multihorizon_eval_timestamp": utc_now_iso(),
                "multihorizon_eval_version": MULTIHORIZON_EVAL_VERSION,
                "source_master_csv": str(SOURCE_MASTER_CSV),
                "multihorizon_missing_params": "",
                "multihorizon_error": "",
            }
            update_row_result(base_df, src_idx, result)
            atomic_write_csv(base_df, ENRICHED_CSV)
            print(f"[skip] row {src_idx}: not a relevant final/valid row")
            continue

        if resume and (not force) and existing_status == "success":
            print(f"[resume-skip] row {src_idx}: already success")
            continue

        if limit is not None and processed >= limit:
            break

        print(f"[run] row {src_idx}: {row.get('timestamp')} | {row.get('config_name')} | {row.get('model')}")
        result = evaluate_row(row, ctx)
        update_row_result(base_df, src_idx, result)
        atomic_write_csv(base_df, ENRICHED_CSV)
        print(f"[done] row {src_idx}: status={result.get('multihorizon_eval_status')}")
        processed += 1

    top_df = build_top_candidates(base_df)
    return base_df, top_df


def load_enriched_results() -> pd.DataFrame:
    if ENRICHED_CSV.exists():
        return pd.read_csv(ENRICHED_CSV)
    return load_master_summary()


def isolate_target_rows(df: pd.DataFrame, row_index: int | None = None, timestamp: str | None = None) -> pd.DataFrame:
    frames = []
    if row_index is not None:
        frames.append(df[df["source_row_index"] == int(row_index)].copy())
    if timestamp is not None and "timestamp" in df.columns:
        frames.append(df[df["timestamp"].astype(str) == str(timestamp)].copy())
    if not frames:
        return pd.DataFrame(columns=df.columns)
    out = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["source_row_index"], keep="first")
    return out


def replay_row_detail(source_row_index: int, quiet: bool = True) -> dict[str, Any]:
    ctx = load_runtime_context(window_mode="full", quiet=quiet)
    df = load_enriched_results()
    match = df[df["source_row_index"] == int(source_row_index)].copy()
    if len(match) == 0:
        raise KeyError(f"No row found for source_row_index={source_row_index}")
    row = match.iloc[0]
    cfg = config_for_row(row, ctx)
    params = row_to_param_dict(row, ctx.ns)
    sim = ctx.ns["run_simulation"](str(row.get("model")), params, use_solar_lag=(str(row.get("model")) == "C_6state_lag"), cfg=cfg)
    detail_df = pd.DataFrame(
        {
            "time": ctx.df.index,
            "Ta": ctx.X["Ta"],
            "Ti_measured": ctx.Ti,
            "Ti_model": np.asarray(sim["Ti"], dtype=float),
            "Te_model": np.asarray(sim.get("Te", np.full(len(ctx.df), np.nan)), dtype=float),
            "Tm_model": np.asarray(sim.get("Tm", np.full(len(ctx.df), np.nan)), dtype=float),
            "Ts_model": np.asarray(sim.get("Ts", np.full(len(ctx.df), np.nan)), dtype=float),
            "Qsolar_in": ctx.X["Qsolar"],
            "Qint": ctx.X["Qint"],
            "Qhc": ctx.X["Qhc"],
            "resid": np.asarray(sim["Ti"], dtype=float) - ctx.Ti,
            "train_mask": ctx.train_idx.astype(bool),
            "test_mask": ctx.test_idx.astype(bool),
            "day_mask": np.asarray(ctx.ns["day_mask"], dtype=bool),
            "Qsol_air": np.asarray(sim.get("Qsol_air", np.full(len(ctx.df), np.nan)), dtype=float),
            "Qsol_mass": np.asarray(sim.get("Qsol_mass", np.full(len(ctx.df), np.nan)), dtype=float),
            "Qint_air": np.asarray(sim.get("Qint_air", np.full(len(ctx.df), np.nan)), dtype=float),
            "Qint_mass": np.asarray(sim.get("Qint_mass", np.full(len(ctx.df), np.nan)), dtype=float),
        }
    )
    metrics = evaluate_row(row, ctx)
    return {
        "row": row,
        "cfg": cfg,
        "params": params,
        "sim": sim,
        "detail_df": detail_df,
        "metrics": metrics,
    }


def main() -> None:
    args = parse_args()
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    print("=== Multi-horizon validation batch ===")
    print(f"Source notebook: {SOURCE_NOTEBOOK}")
    print(f"Source master CSV: {SOURCE_MASTER_CSV}")
    print(f"Output root: {OUTPUT_ROOT}")
    print(f"Eval version: {MULTIHORIZON_EVAL_VERSION}")
    print(f"Requested row_index: {args.row_index} | timestamp: {args.timestamp} | limit: {args.limit}")
    print(f"Resume: {args.resume} | Force: {args.force}")
    print()

    enriched_df, top_df = run_batch(
        resume=args.resume,
        force=args.force,
        limit=args.limit,
        row_index=args.row_index,
        timestamp=args.timestamp,
        quiet=False,
    )
    success_count = int((enriched_df.get("multihorizon_eval_status", "") == "success").sum()) if "multihorizon_eval_status" in enriched_df.columns else 0
    print()
    print(f"Enriched CSV: {ENRICHED_CSV}")
    print(f"Top candidates CSV: {TOP_CANDIDATES_CSV}")
    print(f"Successful replay rows: {success_count}")
    if len(top_df):
        print("Top candidate summary:")
        print(top_df[[c for c in ["rank_category", "selection_status", "source_row_index", "config_name", "model", "rmse_test", "rmse_test_30d", "rmse_test_90d", "rmse_full_replay", "local_global_tradeoff_score"] if c in top_df.columns]].to_string(index=False))


if __name__ == "__main__":
    main()
