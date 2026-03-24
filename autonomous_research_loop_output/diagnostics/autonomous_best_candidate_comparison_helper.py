from __future__ import annotations

import importlib.util
import io
import logging
from dataclasses import dataclass
from functools import lru_cache
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd


def _detect_root() -> Path:
    env_root = os.environ.get("DARKGREYBOX_CURATED_ROOT")
    if env_root:
        return Path(env_root).expanduser().resolve()
    file_here = Path(__file__).resolve()
    for candidate in [file_here.parent, *file_here.parents]:
        if (candidate / "autonomous_research_loop").exists() and (candidate / "data").exists():
            return candidate
    cwd = Path.cwd().resolve()
    for candidate in [cwd, *cwd.parents]:
        if (candidate / "autonomous_research_loop").exists() and (candidate / "data").exists():
            return candidate
    raise FileNotFoundError("Could not detect curated repo root.")

ROOT = _detect_root()
AUTONOMOUS_ROOT = ROOT / "autonomous_research_loop_output"
DIAGNOSTICS_ROOT = AUTONOMOUS_ROOT / "diagnostics"
ANNUAL_DATA_CSV_DEFAULT = ROOT / "data/csv files/3 zone - dynamic/three_zone_master_final.csv"

AUTO_RESEARCH_LOOP_PY = ROOT / "autonomous_research_loop/auto_research_loop.py"
MULTIHORIZON_VALIDATE_PY = ROOT / "final experiment/multi-horizon validation experiment/multi_horizon_validate.py"

DEFAULT_WINDOW_DAYS = [14, 30, 90, 365]
PLOT_DPI = 140

MPLCONFIGDIR = DIAGNOSTICS_ROOT / ".matplotlib"
MPLCONFIGDIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPLCONFIGDIR))

import matplotlib.pyplot as plt


@dataclass
class CandidateReplay:
    label: str
    row: pd.Series
    replay: dict[str, Any]
    full_metrics: dict[str, Any]
    window_metrics: pd.DataFrame
    seasonal_metrics: pd.DataFrame
    stored_vs_recomputed: pd.DataFrame
    parameter_table: pd.DataFrame
    display_title: str
    full_days_available: float
    full_rows_available: int
    window_mode: str
    dataset_info: dict[str, Any]


def _load_module(path: Path, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def resolve_output_root(output_branch: str | None = None) -> Path:
    branch = (output_branch or "").strip()
    return AUTONOMOUS_ROOT / branch if branch else AUTONOMOUS_ROOT


def resolve_summary_paths(output_branch: str | None = None) -> dict[str, Path]:
    output_root = resolve_output_root(output_branch)
    summaries_dir = output_root / "summaries"
    return {
        "output_root": output_root,
        "candidate_registry": summaries_dir / "autonomous_candidate_registry.csv",
        "multihorizon_score": summaries_dir / "autonomous_multihorizon_score.csv",
        "master_summary": summaries_dir / "autonomous_master_summary.csv",
        "pareto": summaries_dir / "autonomous_pareto_candidates.csv",
    }


@lru_cache(maxsize=1)
def auto_module():
    return _load_module(AUTO_RESEARCH_LOOP_PY, "autonomous_research_loop_runtime")


@lru_cache(maxsize=1)
def multihorizon_module():
    return _load_module(MULTIHORIZON_VALIDATE_PY, "multihorizon_validation_runtime")


@lru_cache(maxsize=1)
def get_adapter():
    auto = auto_module()
    logger = logging.getLogger("autonomous_best_candidate_comparison")
    if not logger.handlers:
        handler = logging.StreamHandler(io.StringIO())
        logger.addHandler(handler)
    logger.setLevel(logging.WARNING)
    logger.propagate = False
    return auto.NotebookRunnerAdapter(
        logger=logger,
        maxiter_stage1=140,
        maxiter_stage2=180,
        n_starts=12,
    )


def _strip_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = out.columns.str.strip()
    return out


def read_csv_safe(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def is_final_row(df: pd.DataFrame) -> pd.Series:
    if len(df) == 0:
        return pd.Series(dtype=bool)
    mask = pd.Series(False, index=df.index)
    if "row_type" in df.columns:
        mask = mask | df["row_type"].astype(str).str.lower().eq("final")
    if "is_final_run" in df.columns:
        mask = mask | df["is_final_run"].fillna(False).astype(bool)
    return mask


def _safe_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def _row_key(row: pd.Series) -> tuple[Any, ...]:
    return (
        row.get("config_name", ""),
        row.get("model", ""),
        row.get("start", np.nan),
        row.get("timestamp", ""),
    )


def load_autonomous_outputs(output_branch: str | None = None) -> dict[str, pd.DataFrame]:
    paths = resolve_summary_paths(output_branch)
    master = read_csv_safe(paths["master_summary"])
    candidates = read_csv_safe(paths["candidate_registry"])
    mh = read_csv_safe(paths["multihorizon_score"])
    pareto = read_csv_safe(paths["pareto"])

    if len(master):
        master = master[is_final_row(master)].copy()
        if "rmse_test" in master.columns:
            master = master[_safe_numeric(master["rmse_test"]).notna()].copy()
    if len(candidates):
        if "rmse_test" in candidates.columns:
            candidates = candidates[_safe_numeric(candidates["rmse_test"]).notna()].copy()
    if len(mh):
        if "multihorizon_eval_status" in mh.columns:
            mh = mh[mh["multihorizon_eval_status"].fillna("").eq("success")].copy()
        if "multihorizon_score" in mh.columns:
            mh = mh[_safe_numeric(mh["multihorizon_score"]).notna()].copy()

    return {
        "master": master,
        "candidate_registry": candidates,
        "multihorizon_score": mh,
        "pareto": pareto,
        "output_branch": (output_branch or "").strip(),
        "output_root": str(paths["output_root"]),
        "master_summary_csv": str(paths["master_summary"]),
        "candidate_registry_csv": str(paths["candidate_registry"]),
        "multihorizon_score_csv": str(paths["multihorizon_score"]),
        "pareto_csv": str(paths["pareto"]),
    }


def identify_top_candidates(outputs: dict[str, pd.DataFrame]) -> dict[str, pd.Series]:
    master = outputs["master"]
    mh = outputs["multihorizon_score"]
    candidates = outputs["candidate_registry"]
    master_summary_csv = outputs.get("master_summary_csv", "autonomous_master_summary.csv")

    if len(master) == 0:
        raise ValueError(f"No usable final rows found in {master_summary_csv}")

    best_rmse = master.sort_values("rmse_test", ascending=True).iloc[0].copy()

    if len(mh):
        best_multihorizon = mh.sort_values("multihorizon_score", ascending=True).iloc[0].copy()
    elif len(candidates) and "multihorizon_score" in candidates.columns:
        best_multihorizon = candidates.sort_values("multihorizon_score", ascending=True).iloc[0].copy()
    else:
        best_multihorizon = best_rmse.copy()

    enriched_master = master.set_index(pd.Index([_row_key(r) for _, r in master.iterrows()]))
    for key_name, row in [("best_rmse", best_rmse), ("best_multihorizon", best_multihorizon)]:
        key = _row_key(row)
        if key in enriched_master.index:
            merged = enriched_master.loc[key].copy()
            if isinstance(merged, pd.DataFrame):
                merged = merged.iloc[0]
            merged = merged.combine_first(row)
            if key_name == "best_rmse":
                best_rmse = merged
            else:
                best_multihorizon = merged

    return {
        "best_rmse": best_rmse,
        "best_multihorizon": best_multihorizon,
    }


def select_candidate_rows(
    selection_mode: str,
    outputs: dict[str, pd.DataFrame],
    manual_config_name: str | None = None,
    manual_start: int | None = None,
) -> list[tuple[str, pd.Series]]:
    winners = identify_top_candidates(outputs)
    if selection_mode == "best_rmse":
        return [("Candidate A", winners["best_rmse"])]
    if selection_mode == "best_multihorizon":
        return [("Candidate B", winners["best_multihorizon"])]
    if selection_mode == "compare_both":
        first = winners["best_rmse"]
        second = winners["best_multihorizon"]
        if _row_key(first) == _row_key(second):
            return [("Candidate A / B", first)]
        return [("Candidate A", first), ("Candidate B", second)]
    if selection_mode == "manual":
        if not manual_config_name:
            raise ValueError("MANUAL_CONFIG_NAME must be set when SELECTION_MODE='manual'.")
        candidates = []
        for name, df_name in [("candidate_registry", outputs["candidate_registry"]), ("master", outputs["master"]), ("multihorizon", outputs["multihorizon_score"])]:
            df = df_name
            if len(df) == 0 or "config_name" not in df.columns:
                continue
            sub = df[df["config_name"].astype(str).eq(str(manual_config_name))].copy()
            if manual_start is not None and "start" in sub.columns:
                sub = sub[_safe_numeric(sub["start"]).eq(float(manual_start))]
            if len(sub):
                candidates.append(sub.iloc[0].copy())
                break
        if not candidates:
            raise ValueError(f"No row found for config={manual_config_name} start={manual_start}")
        return [("Manual Candidate", candidates[0])]
    raise ValueError(f"Unknown SELECTION_MODE={selection_mode}")


def _full_replay_mask(index: pd.DatetimeIndex) -> np.ndarray:
    return np.ones(len(index), dtype=bool)


def _last_n_day_mask(index: pd.DatetimeIndex, n_days: int) -> tuple[np.ndarray, float]:
    if len(index) == 0:
        return np.zeros(0, dtype=bool), 0.0
    end = index.max()
    start = end - pd.Timedelta(days=int(n_days))
    mask = (index > start) & (index <= end)
    available_days = (end - index.min()).total_seconds() / 86400.0
    return np.asarray(mask, dtype=bool), min(float(n_days), float(available_days))


def _window_label(window_days: int, effective_days: float, total_days: float) -> str:
    if window_days >= 365 and total_days < 365.0:
        return f"full replay ({effective_days:.1f}d available)"
    if effective_days + 1e-9 < float(window_days):
        return f"last {window_days}d request -> full available {effective_days:.1f}d"
    return f"last {window_days}d"


def _rmse(pred: np.ndarray, obs: np.ndarray, mask: np.ndarray) -> float:
    m = np.asarray(mask, dtype=bool) & np.isfinite(pred) & np.isfinite(obs)
    if m.sum() == 0:
        return np.nan
    return float(np.sqrt(np.mean((pred[m] - obs[m]) ** 2)))


def _rolling_rmse(index: pd.DatetimeIndex, y_true: np.ndarray, y_pred: np.ndarray, window_days: int = 30) -> pd.DataFrame:
    if len(index) == 0:
        return pd.DataFrame(columns=["window_end", "rmse"])
    start = index.min()
    end = index.max()
    if end - start < pd.Timedelta(days=window_days):
        return pd.DataFrame(
            [{"window_end": end, "rmse": _rmse(y_pred, y_true, np.ones(len(index), dtype=bool))}]
        )
    rows: list[dict[str, Any]] = []
    current = start + pd.Timedelta(days=window_days)
    while current <= end + pd.Timedelta(minutes=5):
        mask = (index > current - pd.Timedelta(days=window_days)) & (index <= current)
        rows.append({"window_end": current, "rmse": _rmse(y_pred, y_true, mask)})
        current += pd.Timedelta(days=1)
    return pd.DataFrame(rows)


def _state_keys(sim: dict[str, Any], y_true_len: int) -> list[str]:
    keys: list[str] = []
    for key, value in sim.items():
        arr = np.asarray(value)
        if arr.ndim == 1 and len(arr) == y_true_len and key not in {"Ti"}:
            if np.issubdtype(arr.dtype, np.number):
                keys.append(key)
    return sorted(keys)


def _parameter_table(row: pd.Series) -> pd.DataFrame:
    keys = [
        "Ci",
        "Cm",
        "Rmi",
        "Rsm",
        "tau_solar_h",
        "f_solar_air",
        "f_qint_air",
        "q0",
        "q_bg_air",
        "gamma_oa",
        "gamma_infil",
        "sensor_lag_steps",
        "solar_input_shift_steps",
        "qint_input_shift_steps",
        "hvac_lag_h",
        "solar_knee_w",
        "solar_high_gain",
    ]
    rows = []
    for key in keys:
        col = f"p_{key}"
        rows.append({"parameter": key, "value": row.get(col, np.nan)})
    return pd.DataFrame(rows)

SEASON_MONTHS = {
    "winter": {12, 1, 2},
    "spring": {3, 4, 5},
    "summer": {6, 7, 8},
    "autumn": {9, 10, 11},
}


def _build_annual_runtime(annual_data_csv: str | Path | None = None) -> dict[str, Any]:
    adapter = get_adapter()
    ns = adapter.ns
    annual_csv = Path(annual_data_csv or ANNUAL_DATA_CSV_DEFAULT)
    if not annual_csv.exists():
        raise FileNotFoundError(f"Annual replay CSV not found: {annual_csv}")

    df = _strip_columns(pd.read_csv(annual_csv))
    required = ["time", "Ti", "TiL", "TiR", "Ta", "Qhc", "Qocc", "Qequip", "sf_volflow_central"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Annual replay CSV is missing required columns: {missing}")

    df = df.copy()
    df["time"] = pd.to_numeric(df["time"], errors="coerce")
    if df["time"].isna().any():
        raise ValueError("Annual replay CSV contains non-numeric values in 'time'.")

    t0 = pd.Timestamp("2024-01-01")
    t = t0 + pd.to_timedelta(df["time"] - df["time"].min(), unit="h")
    df.index = pd.DatetimeIndex(t)

    t_grid = pd.date_range(
        start=df.index.min().floor("5min"),
        end=df.index.max().ceil("5min"),
        freq="5min",
    )
    df = df.reindex(t_grid)

    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    df[num_cols] = df[num_cols].interpolate(method="time").ffill().bfill()
    df["time"] = (df.index - df.index.min()).total_seconds() / 3600.0

    dt_minutes = (df.index[1] - df.index[0]).total_seconds() / 60.0 if len(df) > 1 else np.nan
    if np.isfinite(dt_minutes) and abs(dt_minutes - 5.0) > 1e-9:
        raise AssertionError(f"Expected 5-minute timestep from annual replay CSV, got {dt_minutes} min")

    has_qida = ("Qsolar_IDA" in df.columns) and np.isfinite(df["Qsolar_IDA"].to_numpy()).any()
    if ns.get("USE_QSOLAR_IDA_IF_AVAILABLE", True) and has_qida:
        df["Qsolar_in"] = df["Qsolar_IDA"].astype(float)
        solar_mode = "Qsolar_IDA"
    else:
        if "GHI" not in df.columns:
            raise ValueError("Annual replay CSV has no Qsolar_IDA and no GHI column; cannot build solar input.")
        df["Qsolar_in"] = float(ns.get("BETA_SOLAR_INIT", 0.5)) * df["GHI"].astype(float)
        solar_mode = "beta_solar * GHI"

    X = ns["build_inputs"](df)
    Ti = np.asarray(X["Ti_meas"], dtype=float)
    qsol = np.asarray(X["Qsolar"], dtype=float)
    night_mask = qsol <= float(ns.get("SOLAR_NIGHT_THRESH_W", 5.0))
    day_mask = qsol >= float(ns.get("SOLAR_DAY_THRESH_W", 20.0))

    n = len(df)
    n_train = int(round(float(ns.get("TRAIN_FRAC", 0.7)) * n))
    train_idx = np.arange(n) < n_train
    test_idx = ~train_idx

    return {
        "csv_path": str(annual_csv),
        "df": df,
        "X": X,
        "Ti": Ti,
        "train_idx": train_idx,
        "test_idx": test_idx,
        "night_mask": night_mask,
        "day_mask": day_mask,
        "night_train": night_mask & train_idx,
        "day_train": day_mask & train_idx,
        "solar_mode": solar_mode,
        "dt_minutes": dt_minutes,
    }


def _apply_runtime_cfg(runtime: dict[str, Any], row: pd.Series) -> dict[str, Any]:
    auto = auto_module()
    adapter = get_adapter()
    cfg = adapter.row_to_runtime_cfg(row)

    df = runtime["df"].copy(deep=True)
    X = {k: np.asarray(v).copy() for k, v in runtime["X"].items()}
    Ti = np.asarray(runtime["Ti"], dtype=float).copy()
    train_idx = np.asarray(runtime["train_idx"], dtype=bool).copy()
    test_idx = np.asarray(runtime["test_idx"], dtype=bool).copy()

    def clean_int(value: Any) -> int:
        try:
            vv = float(value)
            return int(vv) if np.isfinite(vv) else 0
        except Exception:
            return 0

    solar_shift = clean_int(cfg.get("solar_input_shift_steps", 0))
    qint_shift = clean_int(cfg.get("qint_input_shift_steps", 0))
    sensor_lag_steps = clean_int(cfg.get("sensor_lag_steps", 0))
    hvac_lag_h = pd.to_numeric(pd.Series([cfg.get("hvac_lag_h", np.nan)]), errors="coerce").iloc[0]
    dt_seconds = float(adapter.dt_seconds)

    if solar_shift != 0:
        X["Qsolar"] = auto.shift_array(X["Qsolar"], solar_shift)
        df["Qsolar_in"] = X["Qsolar"]
    if qint_shift != 0:
        X["Qint"] = auto.shift_array(X["Qint"], qint_shift)
    if sensor_lag_steps != 0:
        Ti = auto.shift_array(Ti, -sensor_lag_steps)
        X["Ti_meas"] = Ti.copy()
    if np.isfinite(hvac_lag_h) and hvac_lag_h > 0.0:
        X["Qhc"] = auto.first_order_lag(X["Qhc"], hvac_lag_h, dt_seconds)

    qsol = np.asarray(X["Qsolar"], dtype=float)
    night_mask = qsol <= float(adapter.ns.get("SOLAR_NIGHT_THRESH_W", 5.0))
    day_mask = qsol >= float(adapter.ns.get("SOLAR_DAY_THRESH_W", 20.0))

    return {
        "cfg": cfg,
        "csv_path": runtime["csv_path"],
        "df": df,
        "X": X,
        "Ti": Ti,
        "train_idx": train_idx,
        "test_idx": test_idx,
        "night_mask": night_mask,
        "day_mask": day_mask,
        "night_train": night_mask & train_idx,
        "day_train": day_mask & train_idx,
        "solar_mode": runtime["solar_mode"],
        "dt_minutes": runtime["dt_minutes"],
    }


def load_full_dataset_info(annual_data_csv: str | Path | None = None) -> dict[str, Any]:
    runtime = _build_annual_runtime(annual_data_csv=annual_data_csv)
    df = runtime["df"]
    index = df.index
    total_days = float((index.max() - index.min()).total_seconds() / 86400.0) if len(index) > 1 else 0.0
    train_days = float((index[runtime["train_idx"]].max() - index[runtime["train_idx"]].min()).total_seconds() / 86400.0) if np.any(runtime["train_idx"]) else 0.0
    test_days = float((index[runtime["test_idx"]].max() - index[runtime["test_idx"]].min()).total_seconds() / 86400.0) if np.any(runtime["test_idx"]) else 0.0
    return {
        "validation_source": "annual_csv",
        "annual_csv_path": runtime["csv_path"],
        "rows_available": int(len(df)),
        "full_days_available": total_days,
        "start_timestamp": str(index.min()) if len(index) else "",
        "end_timestamp": str(index.max()) if len(index) else "",
        "dt_minutes": runtime["dt_minutes"],
        "solar_mode": runtime["solar_mode"],
        "train_rows": int(np.sum(runtime["train_idx"])),
        "test_rows": int(np.sum(runtime["test_idx"])),
        "train_days_available": train_days,
        "test_days_available": test_days,
        "true_14d_available": bool(total_days + 1e-9 >= 14.0),
        "true_30d_available": bool(total_days + 1e-9 >= 30.0),
        "true_90d_available": bool(total_days + 1e-9 >= 90.0),
        "true_365d_available": bool(total_days + 1e-9 >= 365.0),
        "appears_full_year": bool(total_days + 1e-9 >= 365.0),
        "using_fallback_subset": False,
    }


def _first_n_day_mask(index: pd.DatetimeIndex, base_mask: np.ndarray, n_days: int) -> tuple[np.ndarray, float]:
    m = np.asarray(base_mask, dtype=bool)
    if not np.any(m):
        return np.zeros(len(index), dtype=bool), 0.0
    idx = index[m]
    start = idx.min()
    end = start + pd.Timedelta(days=int(n_days))
    mask = m & (index >= start) & (index < end)
    available_days = float((idx.max() - start).total_seconds() / 86400.0) if len(idx) > 1 else 0.0
    return np.asarray(mask, dtype=bool), min(float(n_days), available_days)


def _window_request(item_index: pd.DatetimeIndex, base_mask: np.ndarray | None, days: int, window_mode: str) -> tuple[np.ndarray, float, bool]:
    if window_mode == "anchored_to_test_split":
        mask, effective_days = _first_n_day_mask(item_index, np.asarray(base_mask, dtype=bool), days)
        idx = item_index[np.asarray(base_mask, dtype=bool)]
        available_days = float((idx.max() - idx.min()).total_seconds() / 86400.0) if len(idx) > 1 else 0.0
        return mask, effective_days, bool(available_days + 1e-9 >= float(days))
    mask, effective_days = _last_n_day_mask(item_index, days)
    total_days = float((item_index.max() - item_index.min()).total_seconds() / 86400.0) if len(item_index) > 1 else 0.0
    return mask, effective_days, bool(total_days + 1e-9 >= float(days))


def _window_label_with_mode(window_days: int, effective_days: float, total_days: float, window_mode: str, true_available: bool) -> str:
    anchor = "from end" if window_mode == "anchored_from_end" else "from test split"
    if true_available:
        return f"{anchor} | true {window_days}d"
    if window_days >= 365 and total_days < 365.0:
        return f"{anchor} | requested 365d -> full available {effective_days:.1f}d"
    return f"{anchor} | requested {window_days}d -> fallback {effective_days:.1f}d"


def _daily_amp_dataframe(item: CandidateReplay | None, frame: pd.DataFrame, ns: dict[str, Any]) -> pd.DataFrame:
    return ns["daily_amplitude_dataframe"](
        frame.index,
        frame["Ti_measured"].to_numpy(),
        frame["Ti_model"].to_numpy(),
        np.ones(len(frame), dtype=bool),
    )


def _rolling_daily_metrics(daily_df: pd.DataFrame, window_days: int = 30) -> pd.DataFrame:
    if len(daily_df) == 0:
        return pd.DataFrame(columns=["date", "rolling_amp_ratio", "rolling_amp_bias"])
    out = daily_df.copy()
    out["date"] = pd.to_datetime(out["date"])
    window = max(1, min(window_days, len(out)))
    min_periods = max(1, min(7, window))
    out["rolling_amp_ratio"] = pd.to_numeric(out["amp_ratio_pred_meas"], errors="coerce").rolling(window=window, min_periods=min_periods).mean()
    out["rolling_amp_bias"] = pd.to_numeric(out["amp_diff_pred_minus_meas"], errors="coerce").rolling(window=window, min_periods=min_periods).mean()
    return out


def _rolling_bias(index: pd.DatetimeIndex, residual: np.ndarray, window_days: int = 30) -> pd.DataFrame:
    if len(index) == 0:
        return pd.DataFrame(columns=["window_end", "bias"])
    start = index.min()
    end = index.max()
    if end - start < pd.Timedelta(days=window_days):
        return pd.DataFrame([{"window_end": end, "bias": float(np.nanmean(residual))}])
    rows: list[dict[str, Any]] = []
    current = start + pd.Timedelta(days=window_days)
    while current <= end + pd.Timedelta(minutes=5):
        mask = (index > current - pd.Timedelta(days=window_days)) & (index <= current)
        vals = residual[mask]
        rows.append({"window_end": current, "bias": float(np.nanmean(vals)) if len(vals) else np.nan})
        current += pd.Timedelta(days=1)
    return pd.DataFrame(rows)


def _season_mask(index: pd.DatetimeIndex, season: str) -> np.ndarray:
    months = SEASON_MONTHS[season]
    return np.asarray(index.month.isin(months), dtype=bool)


def _available_seasons(index: pd.DatetimeIndex) -> list[str]:
    return [season for season in SEASON_MONTHS if np.any(_season_mask(index, season))]


def replay_candidate(
    row: pd.Series,
    label: str,
    window_days_list: list[int],
    window_mode: str = "anchored_from_end",
    annual_data_csv: str | Path | None = None,
) -> CandidateReplay:
    adapter = get_adapter()
    mh = multihorizon_module()

    runtime = _apply_runtime_cfg(_build_annual_runtime(annual_data_csv=annual_data_csv), row)
    params = {}
    for key, value in row.items():
        if str(key).startswith("p_") and pd.notna(value):
            params[str(key)[2:]] = float(value)
    model = str(row.get("model", ""))
    use_solar_lag = model == "C_6state_lag"

    preserved = {}
    for key in ["df", "X", "Ti", "train_idx", "test_idx", "night_mask", "day_mask", "night_train", "day_train", "study_start_time"]:
        if key in adapter.ns:
            preserved[key] = adapter.ns[key]
    adapter.ns["df"] = runtime["df"]
    adapter.ns["X"] = runtime["X"]
    adapter.ns["Ti"] = runtime["Ti"]
    adapter.ns["train_idx"] = runtime["train_idx"]
    adapter.ns["test_idx"] = runtime["test_idx"]
    adapter.ns["night_mask"] = runtime["night_mask"]
    adapter.ns["day_mask"] = runtime["day_mask"]
    adapter.ns["night_train"] = runtime["night_train"]
    adapter.ns["day_train"] = runtime["day_train"]
    adapter.ns["study_start_time"] = 0.0
    sim = adapter.ns["run_simulation"](model, params, use_solar_lag=use_solar_lag, cfg=runtime["cfg"])

    replay = {
        "cfg": runtime["cfg"],
        "params": params,
        "model": model,
        "sim": sim,
        "df": runtime["df"],
        "Ti": runtime["Ti"],
        "X": runtime["X"],
        "train_idx": runtime["train_idx"],
        "test_idx": runtime["test_idx"],
        "annual_csv_path": runtime.get("csv_path", str(annual_data_csv or ANNUAL_DATA_CSV_DEFAULT)),
    }
    index = runtime["df"].index
    y_true = np.asarray(runtime["Ti"], dtype=float)
    y_pred = np.asarray(sim["Ti"], dtype=float)
    total_days = float((index.max() - index.min()).total_seconds() / 86400.0) if len(index) > 1 else 0.0
    total_rows = int(len(index))

    class RuntimeContextLike:
        pass

    ctx = RuntimeContextLike()
    ctx.ns = adapter.ns
    ctx.df = replay["df"]
    ctx.X = replay["X"]
    ctx.Ti = y_true
    ctx.train_idx = replay["train_idx"]
    ctx.test_idx = replay["test_idx"]

    full_mask = np.isfinite(y_true) & np.isfinite(y_pred)
    full_metrics = mh.compute_full_replay_metrics(ctx, sim)
    full_window_metrics = mh.compute_window_metrics(ctx, sim, full_mask)
    full_metrics["daytime_var_ratio_full_replay"] = full_window_metrics["daytime_var_ratio"]
    full_metrics["full_days_available"] = total_days
    full_metrics["full_rows_available"] = total_rows
    full_metrics["true_365d_available"] = bool(total_days + 1e-9 >= 365.0)

    dataset_info = {
        "validation_source": "annual_csv",
        "annual_csv_path": str(runtime.get("csv_path", annual_data_csv or ANNUAL_DATA_CSV_DEFAULT)),
        "using_fallback_subset": False,
        "rows_available": total_rows,
        "full_days_available": total_days,
        "start_timestamp": str(index.min()) if len(index) else "",
        "end_timestamp": str(index.max()) if len(index) else "",
        "dt_minutes": runtime.get("dt_minutes", np.nan),
        "solar_mode": runtime.get("solar_mode", ""),
        "train_rows": int(np.sum(replay["train_idx"])),
        "test_rows": int(np.sum(replay["test_idx"])),
        "train_days_available": float((index[replay["train_idx"]].max() - index[replay["train_idx"]].min()).total_seconds() / 86400.0) if np.any(replay["train_idx"]) and np.sum(replay["train_idx"]) > 1 else 0.0,
        "test_days_available": float((index[replay["test_idx"]].max() - index[replay["test_idx"]].min()).total_seconds() / 86400.0) if np.any(replay["test_idx"]) and np.sum(replay["test_idx"]) > 1 else 0.0,
        "true_14d_available": bool(total_days + 1e-9 >= 14.0),
        "true_30d_available": bool(total_days + 1e-9 >= 30.0),
        "true_90d_available": bool(total_days + 1e-9 >= 90.0),
        "true_365d_available": bool(total_days + 1e-9 >= 365.0),
        "appears_full_year": bool(total_days + 1e-9 >= 365.0),
        "window_mode": window_mode,
    }

    window_rows = []
    for days in window_days_list:
        base_mask = replay["test_idx"] if window_mode == "anchored_to_test_split" else None
        mask, effective_days, true_available = _window_request(index, base_mask, days, window_mode)
        if np.any(mask):
            metrics = mh.compute_window_metrics(ctx, sim, mask)
        else:
            metrics = {k: np.nan for k in ["rmse", "mae", "bias", "abs_corr_qsolar", "abs_corr_qint", "abs_corr_ta", "abs_corr_qhc", "daily_amp_ratio_mean", "daily_amp_bias_mean", "daytime_var_ratio", "osc_ms2_norm"]}
        window_rows.append(
            {
                "window_days_requested": days,
                "window_mode": window_mode,
                "window_label": _window_label_with_mode(days, effective_days, total_days, window_mode, true_available),
                "effective_days": effective_days,
                "true_window_available": bool(true_available),
                f"true_{days}d_available": bool(true_available),
                "rmse": metrics["rmse"],
                "mae": metrics["mae"],
                "bias": metrics["bias"],
                "abs_corr_qsolar": metrics["abs_corr_qsolar"],
                "abs_corr_qint": metrics["abs_corr_qint"],
                "abs_corr_ta": metrics["abs_corr_ta"],
                "abs_corr_qhc": metrics["abs_corr_qhc"],
                "daily_amp_ratio_mean": metrics["daily_amp_ratio_mean"],
                "daily_amp_bias_mean": metrics["daily_amp_bias_mean"],
                "daytime_var_ratio": metrics["daytime_var_ratio"],
                "osc_ms2_norm": metrics["osc_ms2_norm"],
            }
        )
    window_metrics = pd.DataFrame(window_rows)

    seasonal_rows = []
    for season in _available_seasons(index):
        mask = _season_mask(index, season)
        metrics = mh.compute_window_metrics(ctx, sim, mask)
        seasonal_rows.append(
            {
                "season": season,
                "rows": int(np.sum(mask)),
                "days_covered": float(np.sum(mask) * 5.0 / 60.0 / 24.0),
                "start": str(index[mask].min()) if np.any(mask) else "",
                "end": str(index[mask].max()) if np.any(mask) else "",
                "rmse": metrics["rmse"],
                "mae": metrics["mae"],
                "bias": metrics["bias"],
                "abs_corr_qsolar": metrics["abs_corr_qsolar"],
                "abs_corr_qint": metrics["abs_corr_qint"],
                "abs_corr_ta": metrics["abs_corr_ta"],
                "abs_corr_qhc": metrics["abs_corr_qhc"],
                "daily_amp_ratio_mean": metrics["daily_amp_ratio_mean"],
                "daily_amp_bias_mean": metrics["daily_amp_bias_mean"],
                "daytime_var_ratio": metrics["daytime_var_ratio"],
            }
        )
    seasonal_metrics = pd.DataFrame(seasonal_rows)

    stored_vs = pd.DataFrame(
        [
            {"metric": "rmse_test (stored row)", "stored_value": row.get("rmse_test", np.nan), "recomputed_value": np.nan},
            {"metric": "rmse_full_replay", "stored_value": row.get("rmse_full_replay", np.nan), "recomputed_value": full_metrics.get("rmse_full_replay", np.nan)},
            {"metric": "mae_full_replay", "stored_value": row.get("mae_full_replay", np.nan), "recomputed_value": full_metrics.get("mae_full_replay", np.nan)},
            {"metric": "bias_full_replay", "stored_value": row.get("bias_full_replay", np.nan), "recomputed_value": full_metrics.get("bias_full_replay", np.nan)},
            {"metric": "abs_corr_qsolar_full_replay", "stored_value": row.get("abs_corr_qsolar_full_replay", np.nan), "recomputed_value": full_metrics.get("abs_corr_qsolar_full_replay", np.nan)},
            {"metric": "daily_amp_ratio_mean_full_replay", "stored_value": row.get("daily_amp_ratio_mean_full_replay", np.nan), "recomputed_value": full_metrics.get("daily_amp_ratio_mean_full_replay", np.nan)},
            {"metric": "daytime_var_ratio_full_replay", "stored_value": row.get("daytime_var_ratio_full_replay", np.nan), "recomputed_value": full_metrics.get("daytime_var_ratio_full_replay", np.nan)},
        ]
    )
    for days in window_days_list:
        wr = window_metrics.loc[window_metrics["window_days_requested"].eq(days)].iloc[0]
        stored_vs.loc[len(stored_vs)] = {
            "metric": f"rmse_window_{days}d",
            "stored_value": row.get(f"rmse_test_{days}d", np.nan),
            "recomputed_value": wr["rmse"],
        }

    stored_rmse = pd.to_numeric(pd.Series([row.get("rmse_test", np.nan)]), errors="coerce").iloc[0]
    display_title = (
        f"{label}: {row.get('config_name', '')} | start={row.get('start', np.nan)} | "
        f"model={row.get('model', '')} | stored rmse_test={stored_rmse:.3f}"
    )

    result = CandidateReplay(
        label=label,
        row=row,
        replay=replay,
        full_metrics=full_metrics,
        window_metrics=window_metrics,
        seasonal_metrics=seasonal_metrics,
        stored_vs_recomputed=stored_vs,
        parameter_table=_parameter_table(row),
        display_title=display_title,
        full_days_available=total_days,
        full_rows_available=total_rows,
        window_mode=window_mode,
        dataset_info=dataset_info,
    )
    for key, value in preserved.items():
        adapter.ns[key] = value
    return result


def evaluate_selection(
    selection_mode: str = "compare_both",
    manual_config_name: str | None = None,
    manual_start: int | None = None,
    window_days_list: list[int] | None = None,
    window_mode: str = "anchored_from_end",
    annual_data_csv: str | Path | None = None,
    output_branch: str | None = None,
) -> dict[str, Any]:
    outputs = load_autonomous_outputs(output_branch=output_branch)
    winners = identify_top_candidates(outputs)
    selected = select_candidate_rows(selection_mode, outputs, manual_config_name=manual_config_name, manual_start=manual_start)
    window_days_list = window_days_list or DEFAULT_WINDOW_DAYS
    replays = [
        replay_candidate(row, label, window_days_list, window_mode=window_mode, annual_data_csv=annual_data_csv)
        for label, row in selected
    ]
    return {
        "outputs": outputs,
        "winners": winners,
        "selected": selected,
        "replays": replays,
        "dataset_info": load_full_dataset_info(annual_data_csv=annual_data_csv),
        "window_mode": window_mode,
    }


def comparison_table(replays: list[CandidateReplay]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for item in replays:
        row = {
            "label": item.label,
            "config_name": item.row.get("config_name", ""),
            "start": item.row.get("start", np.nan),
            "model": item.row.get("model", ""),
            "stored_rmse_test": item.row.get("rmse_test", np.nan),
            "stored_multihorizon_score": item.row.get("multihorizon_score", np.nan),
            "full_rows_available": item.full_rows_available,
            "full_days_available": item.full_days_available,
            "true_365d_available": item.dataset_info.get("true_365d_available", False),
            "rmse_full_replay": item.full_metrics.get("rmse_full_replay", np.nan),
            "mae_full_replay": item.full_metrics.get("mae_full_replay", np.nan),
            "bias_full_replay": item.full_metrics.get("bias_full_replay", np.nan),
            "abs_corr_qsolar_full_replay": item.full_metrics.get("abs_corr_qsolar_full_replay", np.nan),
            "abs_corr_qint_full_replay": item.full_metrics.get("abs_corr_qint_full_replay", np.nan),
            "abs_corr_ta_full_replay": item.full_metrics.get("abs_corr_ta_full_replay", np.nan),
            "abs_corr_qhc_full_replay": item.full_metrics.get("abs_corr_qhc_full_replay", np.nan),
            "daily_amp_ratio_mean_full_replay": item.full_metrics.get("daily_amp_ratio_mean_full_replay", np.nan),
            "daily_amp_bias_mean_full_replay": item.full_metrics.get("daily_amp_bias_mean_full_replay", np.nan),
            "daytime_var_ratio_full_replay": item.full_metrics.get("daytime_var_ratio_full_replay", np.nan),
        }
        for _, wr in item.window_metrics.iterrows():
            days = int(wr["window_days_requested"])
            row[f"rmse_window_{days}d"] = wr["rmse"]
            row[f"abs_corr_qsolar_window_{days}d"] = wr["abs_corr_qsolar"]
            row[f"daily_amp_ratio_mean_window_{days}d"] = wr["daily_amp_ratio_mean"]
            row[f"true_{days}d_available"] = wr["true_window_available"]
        rows.append(row)
    return pd.DataFrame(rows)


def parameter_comparison_table(replays: list[CandidateReplay]) -> pd.DataFrame:
    if not replays:
        return pd.DataFrame()
    merged = replays[0].parameter_table.rename(columns={"value": replays[0].label})
    for item in replays[1:]:
        merged = merged.merge(
            item.parameter_table.rename(columns={"value": item.label}),
            on="parameter",
            how="outer",
        )
    return merged


def window_comparison_long_table(replays: list[CandidateReplay]) -> pd.DataFrame:
    frames = []
    for item in replays:
        df = item.window_metrics.copy()
        df.insert(0, "label", item.label)
        df.insert(1, "config_name", item.row.get("config_name", ""))
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def seasonal_comparison_long_table(replays: list[CandidateReplay]) -> pd.DataFrame:
    frames = []
    for item in replays:
        if len(item.seasonal_metrics) == 0:
            continue
        df = item.seasonal_metrics.copy()
        df.insert(0, "label", item.label)
        df.insert(1, "config_name", item.row.get("config_name", ""))
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def _series_frame(item: CandidateReplay) -> pd.DataFrame:
    replay = item.replay
    sim = replay["sim"]
    df = replay["df"].copy()
    out = pd.DataFrame(index=df.index)
    out["Ta"] = np.asarray(replay["X"].get("Ta"), dtype=float)
    out["Ti_measured"] = np.asarray(replay["Ti"], dtype=float)
    out["Ti_model"] = np.asarray(sim["Ti"], dtype=float)
    if "Te" in sim:
        out["Te_model"] = np.asarray(sim["Te"], dtype=float)
    out["Qsolar"] = np.asarray(replay["X"].get("Qsolar"), dtype=float)
    out["Qint"] = np.asarray(replay["X"].get("Qint"), dtype=float)
    out["Qhc"] = np.asarray(replay["X"].get("Qhc"), dtype=float)
    out["residual"] = out["Ti_model"] - out["Ti_measured"]
    return out


def _mask_for_requested_window(item: CandidateReplay, days: int) -> tuple[np.ndarray, str]:
    frame = _series_frame(item)
    base_mask = item.replay["test_idx"] if item.window_mode == "anchored_to_test_split" else None
    mask, effective_days, true_available = _window_request(frame.index, base_mask, days, item.window_mode)
    return mask, _window_label_with_mode(days, effective_days, item.full_days_available, item.window_mode, true_available)


def _season_slice(item: CandidateReplay, season: str) -> tuple[pd.DataFrame, str]:
    frame = _series_frame(item)
    mask = _season_mask(frame.index, season)
    sub = frame.loc[mask]
    label = f"{season} ({len(sub)} rows)"
    return sub, label


def plot_timeseries(item: CandidateReplay, days: int | None = None):
    frame = _series_frame(item)
    if days is None:
        mask = _full_replay_mask(frame.index)
        label = f"full replay ({item.full_days_available:.1f}d)"
    else:
        mask, label = _mask_for_requested_window(item, days)
    sub = frame.loc[mask]
    fig, ax = plt.subplots(figsize=(14, 4.5), dpi=PLOT_DPI)
    ax.plot(sub.index, sub["Ti_measured"], label="Ti_measured", linewidth=1.2)
    ax.plot(sub.index, sub["Ti_model"], label="Ti_model", linewidth=1.2)
    if "Te_model" in sub.columns:
        ax.plot(sub.index, sub["Te_model"], label="Te_model", linewidth=0.9, alpha=0.9)
    ax.plot(sub.index, sub["Ta"], label="Ta", linewidth=0.8, alpha=0.8)
    rmse = _rmse(sub["Ti_model"].to_numpy(), sub["Ti_measured"].to_numpy(), np.ones(len(sub), dtype=bool))
    ax.set_title(f"{item.display_title}\nTimeseries: {label} | recomputed rmse={rmse:.3f}")
    ax.legend(loc="upper right", ncol=4)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    return fig


def plot_season_timeseries(item: CandidateReplay, season: str):
    sub, label = _season_slice(item, season)
    fig, ax = plt.subplots(figsize=(14, 4.2), dpi=PLOT_DPI)
    if len(sub):
        ax.plot(sub.index, sub["Ti_measured"], label="Ti_measured", linewidth=1.1)
        ax.plot(sub.index, sub["Ti_model"], label="Ti_model", linewidth=1.1)
        ax.plot(sub.index, sub["Ta"], label="Ta", linewidth=0.8, alpha=0.7)
    rmse = _rmse(sub["Ti_model"].to_numpy(), sub["Ti_measured"].to_numpy(), np.ones(len(sub), dtype=bool)) if len(sub) else np.nan
    ax.set_title(f"{item.display_title}\nSeasonal timeseries: {label} | recomputed rmse={rmse:.3f}")
    ax.legend(loc="upper right", ncol=3)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    return fig


def plot_residual_timeseries(item: CandidateReplay, days: int | None = None):
    frame = _series_frame(item)
    if days is None:
        mask = _full_replay_mask(frame.index)
        label = f"full replay ({item.full_days_available:.1f}d)"
    else:
        mask, label = _mask_for_requested_window(item, days)
    sub = frame.loc[mask]
    fig, ax = plt.subplots(figsize=(14, 3.2), dpi=PLOT_DPI)
    ax.plot(sub.index, sub["residual"], linewidth=0.9)
    ax.axhline(0.0, color="black", linewidth=0.8, alpha=0.7)
    ax.set_title(f"{item.display_title}\nResidual timeseries: {label}")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    return fig


def plot_full_residual_side_by_side(replays: list[CandidateReplay]):
    fig, axes = plt.subplots(len(replays), 1, figsize=(14, 3.2 * len(replays)), dpi=PLOT_DPI, sharex=False)
    if len(replays) == 1:
        axes = [axes]
    for ax, item in zip(axes, replays):
        frame = _series_frame(item)
        ax.plot(frame.index, frame["residual"], linewidth=0.9)
        ax.axhline(0.0, color="black", linewidth=0.8, alpha=0.7)
        ax.set_title(f"{item.label}: {item.row.get('config_name', '')} | full replay residual")
        ax.grid(alpha=0.2)
    fig.tight_layout()
    return fig


def plot_residual_histogram(item: CandidateReplay):
    frame = _series_frame(item)
    fig, ax = plt.subplots(figsize=(6.5, 4.2), dpi=PLOT_DPI)
    ax.hist(frame["residual"].dropna(), bins=40, alpha=0.85)
    ax.set_title(f"{item.display_title}\nResidual histogram")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    return fig


def plot_driver_scatter(item: CandidateReplay, driver: str):
    frame = _series_frame(item)
    fig, ax = plt.subplots(figsize=(5.6, 4.6), dpi=PLOT_DPI)
    ax.scatter(frame[driver], frame["residual"], s=8, alpha=0.35)
    ax.axhline(0.0, color="black", linewidth=0.8, alpha=0.7)
    ax.set_xlabel(driver)
    ax.set_ylabel("residual")
    ax.set_title(f"{item.display_title}\nResidual vs {driver}")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    return fig


def plot_daily_amplitude_scatter(item: CandidateReplay):
    ns = get_adapter().ns
    frame = _series_frame(item)
    daily_df = ns["daily_amplitude_dataframe"](
        frame.index,
        frame["Ti_measured"].to_numpy(),
        frame["Ti_model"].to_numpy(),
        np.ones(len(frame), dtype=bool),
    )
    fig, ax = plt.subplots(figsize=(5.5, 5.0), dpi=PLOT_DPI)
    if len(daily_df):
        ax.scatter(daily_df["amp_meas"], daily_df["amp_pred"], s=18, alpha=0.6)
        lo = float(np.nanmin([daily_df["amp_meas"].min(), daily_df["amp_pred"].min()]))
        hi = float(np.nanmax([daily_df["amp_meas"].max(), daily_df["amp_pred"].max()]))
        ax.plot([lo, hi], [lo, hi], color="black", linestyle="--", linewidth=1.0)
    ax.set_xlabel("daily amplitude measured")
    ax.set_ylabel("daily amplitude model")
    ax.set_title(f"{item.display_title}\nDaily amplitude scatter")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    return fig


def plot_daily_amplitude_ratio_hist(item: CandidateReplay):
    ns = get_adapter().ns
    frame = _series_frame(item)
    daily_df = ns["daily_amplitude_dataframe"](
        frame.index,
        frame["Ti_measured"].to_numpy(),
        frame["Ti_model"].to_numpy(),
        np.ones(len(frame), dtype=bool),
    )
    fig, ax = plt.subplots(figsize=(6.0, 4.2), dpi=PLOT_DPI)
    if len(daily_df):
        ratios = pd.to_numeric(daily_df["amp_ratio_pred_meas"], errors="coerce").dropna()
        if len(ratios):
            ax.hist(ratios, bins=30, alpha=0.85)
    ax.axvline(1.0, color="black", linestyle="--", linewidth=1.0)
    ax.set_title(f"{item.display_title}\nDaily amplitude ratio histogram")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    return fig


def plot_daily_amplitude_over_time(item: CandidateReplay):
    ns = get_adapter().ns
    frame = _series_frame(item)
    daily_df = ns["daily_amplitude_dataframe"](
        frame.index,
        frame["Ti_measured"].to_numpy(),
        frame["Ti_model"].to_numpy(),
        np.ones(len(frame), dtype=bool),
    )
    fig, ax = plt.subplots(figsize=(13, 4), dpi=PLOT_DPI)
    if len(daily_df):
        ax.plot(pd.to_datetime(daily_df["date"]), daily_df["amp_meas"], label="measured", linewidth=1.1)
        ax.plot(pd.to_datetime(daily_df["date"]), daily_df["amp_pred"], label="model", linewidth=1.1)
    ax.set_title(f"{item.display_title}\nDaily amplitude over time")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    return fig


def plot_rolling_rmse(item: CandidateReplay, window_days: int = 30):
    frame = _series_frame(item)
    rolling = _rolling_rmse(frame.index, frame["Ti_measured"].to_numpy(), frame["Ti_model"].to_numpy(), window_days=window_days)
    fig, ax = plt.subplots(figsize=(13, 4), dpi=PLOT_DPI)
    if len(rolling):
        ax.plot(rolling["window_end"], rolling["rmse"], linewidth=1.1)
    ax.set_title(f"{item.display_title}\nRolling {window_days}d RMSE")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    return fig


def plot_rolling_amplitude_ratio(item: CandidateReplay, window_days: int = 30):
    frame = _series_frame(item)
    daily_df = _daily_amp_dataframe(item, frame, get_adapter().ns)
    rolling = _rolling_daily_metrics(daily_df, window_days=window_days)
    fig, ax = plt.subplots(figsize=(13, 4), dpi=PLOT_DPI)
    if len(rolling):
        ax.plot(rolling["date"], rolling["rolling_amp_ratio"], linewidth=1.1)
    ax.axhline(1.0, color="black", linestyle="--", linewidth=0.9)
    ax.set_title(f"{item.display_title}\nRolling {window_days}d amplitude ratio")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    return fig


def plot_rolling_bias(item: CandidateReplay, window_days: int = 30):
    frame = _series_frame(item)
    rolling = _rolling_bias(frame.index, frame["residual"].to_numpy(), window_days=window_days)
    fig, ax = plt.subplots(figsize=(13, 4), dpi=PLOT_DPI)
    if len(rolling):
        ax.plot(rolling["window_end"], rolling["bias"], linewidth=1.1)
    ax.axhline(0.0, color="black", linestyle="--", linewidth=0.9)
    ax.set_title(f"{item.display_title}\nRolling {window_days}d bias")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    return fig


def plot_gain_split_summary(item: CandidateReplay):
    solar_air = pd.to_numeric(pd.Series([item.row.get("p_f_solar_air", np.nan)]), errors="coerce").iloc[0]
    qint_air = pd.to_numeric(pd.Series([item.row.get("p_f_qint_air", np.nan)]), errors="coerce").iloc[0]
    labels = ["solar->air", "solar->mass", "qint->air", "qint->mass"]
    values = [
        solar_air,
        np.nan if not np.isfinite(solar_air) else 1.0 - solar_air,
        qint_air,
        np.nan if not np.isfinite(qint_air) else 1.0 - qint_air,
    ]
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=PLOT_DPI)
    ax.bar(labels, values)
    ax.set_ylim(0.0, 1.0)
    ax.set_title(f"{item.display_title}\nGain split summary")
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    return fig


def plot_state_trajectories(item: CandidateReplay):
    sim = item.replay["sim"]
    frame = _series_frame(item)
    state_keys = _state_keys(sim, len(frame))
    if not state_keys:
        return None
    fig, ax = plt.subplots(figsize=(14, 4.2), dpi=PLOT_DPI)
    for key in state_keys:
        ax.plot(frame.index, np.asarray(sim[key], dtype=float), label=key, linewidth=1.0)
    ax.set_title(f"{item.display_title}\nState trajectories")
    ax.legend(loc="upper right", ncol=min(4, len(state_keys)))
    ax.grid(alpha=0.2)
    fig.tight_layout()
    return fig


def plot_solar_response_window(item: CandidateReplay):
    frame = _series_frame(item)
    center = int(np.nanargmax(frame["Qsolar"].to_numpy()))
    half_width = min(24 * 12, max(24, len(frame) // 20))
    lo = max(0, center - half_width)
    hi = min(len(frame), center + half_width)
    sub = frame.iloc[lo:hi]
    fig, ax1 = plt.subplots(figsize=(14, 4.2), dpi=PLOT_DPI)
    ax1.plot(sub.index, sub["Ti_measured"], label="Ti_measured", linewidth=1.1)
    ax1.plot(sub.index, sub["Ti_model"], label="Ti_model", linewidth=1.1)
    ax1.set_ylabel("temperature")
    ax2 = ax1.twinx()
    ax2.plot(sub.index, sub["Qsolar"], color="tab:orange", label="Qsolar", linewidth=1.0, alpha=0.7)
    ax2.set_ylabel("Qsolar")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right", ncol=3)
    ax1.set_title(f"{item.display_title}\nSolar spike vs temperature response window")
    ax1.grid(alpha=0.2)
    fig.tight_layout()
    return fig


def plot_side_by_side_timeseries(replays: list[CandidateReplay], days: int | None = None):
    fig, axes = plt.subplots(len(replays), 1, figsize=(14, 4.2 * len(replays)), dpi=PLOT_DPI, sharex=False)
    if len(replays) == 1:
        axes = [axes]
    for ax, item in zip(axes, replays):
        frame = _series_frame(item)
        if days is None:
            mask = _full_replay_mask(frame.index)
            label = f"full replay ({item.full_days_available:.1f}d)"
        else:
            mask, label = _mask_for_requested_window(item, days)
        sub = frame.loc[mask]
        rmse = _rmse(sub["Ti_model"].to_numpy(), sub["Ti_measured"].to_numpy(), np.ones(len(sub), dtype=bool))
        ax.plot(sub.index, sub["Ti_measured"], label="Ti_measured", linewidth=1.1)
        ax.plot(sub.index, sub["Ti_model"], label="Ti_model", linewidth=1.1)
        ax.plot(sub.index, sub["Ta"], label="Ta", linewidth=0.8, alpha=0.7)
        ax.set_title(f"{item.label}: {item.row.get('config_name', '')} | {label} | rmse={rmse:.3f}")
        ax.legend(loc="upper right", ncol=3)
        ax.grid(alpha=0.2)
    fig.tight_layout()
    return fig


def plot_side_by_side_season_timeseries(replays: list[CandidateReplay], season: str):
    fig, axes = plt.subplots(len(replays), 1, figsize=(14, 4.0 * len(replays)), dpi=PLOT_DPI, sharex=False)
    if len(replays) == 1:
        axes = [axes]
    for ax, item in zip(axes, replays):
        sub, label = _season_slice(item, season)
        if len(sub):
            ax.plot(sub.index, sub["Ti_measured"], label="Ti_measured", linewidth=1.1)
            ax.plot(sub.index, sub["Ti_model"], label="Ti_model", linewidth=1.1)
            ax.plot(sub.index, sub["Ta"], label="Ta", linewidth=0.8, alpha=0.7)
        rmse = _rmse(sub["Ti_model"].to_numpy(), sub["Ti_measured"].to_numpy(), np.ones(len(sub), dtype=bool)) if len(sub) else np.nan
        ax.set_title(f"{item.label}: {item.row.get('config_name', '')} | {label} | rmse={rmse:.3f}")
        ax.legend(loc="upper right", ncol=3)
        ax.grid(alpha=0.2)
    fig.tight_layout()
    return fig


def plot_side_by_side_scatter(replays: list[CandidateReplay], driver: str):
    fig, axes = plt.subplots(1, len(replays), figsize=(6.0 * len(replays), 4.8), dpi=PLOT_DPI, sharey=True)
    if len(replays) == 1:
        axes = [axes]
    for ax, item in zip(axes, replays):
        frame = _series_frame(item)
        ax.scatter(frame[driver], frame["residual"], s=8, alpha=0.35)
        ax.axhline(0.0, color="black", linewidth=0.8, alpha=0.7)
        ax.set_title(f"{item.label}: {item.row.get('config_name', '')}")
        ax.set_xlabel(driver)
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("residual")
    fig.tight_layout()
    return fig


def plot_side_by_side_daily_amplitude(replays: list[CandidateReplay]):
    fig, axes = plt.subplots(1, len(replays), figsize=(6.0 * len(replays), 5.0), dpi=PLOT_DPI, sharex=False, sharey=False)
    if len(replays) == 1:
        axes = [axes]
    ns = get_adapter().ns
    for ax, item in zip(axes, replays):
        frame = _series_frame(item)
        daily_df = ns["daily_amplitude_dataframe"](
            frame.index,
            frame["Ti_measured"].to_numpy(),
            frame["Ti_model"].to_numpy(),
            np.ones(len(frame), dtype=bool),
        )
        if len(daily_df):
            ax.scatter(daily_df["amp_meas"], daily_df["amp_pred"], s=18, alpha=0.6)
            lo = float(np.nanmin([daily_df["amp_meas"].min(), daily_df["amp_pred"].min()]))
            hi = float(np.nanmax([daily_df["amp_meas"].max(), daily_df["amp_pred"].max()]))
            ax.plot([lo, hi], [lo, hi], color="black", linestyle="--", linewidth=1.0)
        ax.set_title(f"{item.label}: {item.row.get('config_name', '')}")
        ax.set_xlabel("measured")
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("model")
    fig.suptitle("Daily amplitude scatter comparison", y=1.02)
    fig.tight_layout()
    return fig


def plot_side_by_side_rolling_rmse(replays: list[CandidateReplay], window_days: int = 30):
    fig, axes = plt.subplots(len(replays), 1, figsize=(14, 3.6 * len(replays)), dpi=PLOT_DPI, sharex=False)
    if len(replays) == 1:
        axes = [axes]
    for ax, item in zip(axes, replays):
        frame = _series_frame(item)
        rolling = _rolling_rmse(frame.index, frame["Ti_measured"].to_numpy(), frame["Ti_model"].to_numpy(), window_days=window_days)
        if len(rolling):
            ax.plot(rolling["window_end"], rolling["rmse"], linewidth=1.1)
        ax.set_title(f"{item.label}: {item.row.get('config_name', '')}")
        ax.grid(alpha=0.2)
    fig.suptitle(f"Rolling {window_days}d RMSE comparison", y=1.01)
    fig.tight_layout()
    return fig


def plot_side_by_side_rolling_amplitude_ratio(replays: list[CandidateReplay], window_days: int = 30):
    fig, axes = plt.subplots(len(replays), 1, figsize=(14, 3.6 * len(replays)), dpi=PLOT_DPI, sharex=False)
    if len(replays) == 1:
        axes = [axes]
    for ax, item in zip(axes, replays):
        frame = _series_frame(item)
        daily_df = _daily_amp_dataframe(item, frame, get_adapter().ns)
        rolling = _rolling_daily_metrics(daily_df, window_days=window_days)
        if len(rolling):
            ax.plot(rolling["date"], rolling["rolling_amp_ratio"], linewidth=1.1)
        ax.axhline(1.0, color="black", linestyle="--", linewidth=0.9)
        ax.set_title(f"{item.label}: {item.row.get('config_name', '')}")
        ax.grid(alpha=0.2)
    fig.suptitle(f"Rolling {window_days}d amplitude ratio comparison", y=1.01)
    fig.tight_layout()
    return fig


def summary_interpretation(replays: list[CandidateReplay], winners: dict[str, pd.Series]) -> pd.DataFrame:
    best_rmse_row = winners["best_rmse"]
    best_mh_row = winners["best_multihorizon"]
    rows = [
        {"question": "best short-window candidate", "answer": f"{best_rmse_row.get('config_name', '')} start={best_rmse_row.get('start', np.nan)}"},
        {"question": "best multihorizon candidate", "answer": f"{best_mh_row.get('config_name', '')} start={best_mh_row.get('start', np.nan)}"},
        {"question": "same candidate?", "answer": str(_row_key(best_rmse_row) == _row_key(best_mh_row))},
    ]
    if replays:
        by_full = sorted(replays, key=lambda x: pd.to_numeric(pd.Series([x.full_metrics.get("rmse_full_replay", np.nan)]), errors="coerce").iloc[0])
        by_solar = sorted(replays, key=lambda x: pd.to_numeric(pd.Series([x.full_metrics.get("abs_corr_qsolar_full_replay", np.nan)]), errors="coerce").iloc[0])
        by_amp = sorted(replays, key=lambda x: abs(pd.to_numeric(pd.Series([x.full_metrics.get("daily_amp_ratio_mean_full_replay", np.nan)]), errors="coerce").iloc[0] - 1.0))
        seasonal_scores = []
        for item in replays:
            if len(item.seasonal_metrics):
                seasonal_scores.append((item, float(pd.to_numeric(item.seasonal_metrics["rmse"], errors="coerce").mean())))
        by_seasonal = sorted(seasonal_scores, key=lambda pair: pair[1]) if seasonal_scores else []
        rows.extend(
            [
                {"question": "better full-replay generalization", "answer": f"{by_full[0].label}: {by_full[0].row.get('config_name', '')}"},
                {"question": "better seasonal robustness", "answer": f"{by_seasonal[0][0].label}: {by_seasonal[0][0].row.get('config_name', '')}" if by_seasonal else "not enough seasonal coverage"},
                {"question": "better solar residual behavior", "answer": f"{by_solar[0].label}: {by_solar[0].row.get('config_name', '')}"},
                {"question": "better amplitude behavior", "answer": f"{by_amp[0].label}: {by_amp[0].row.get('config_name', '')}"},
                {"question": "recommended current best", "answer": f"{by_full[0].label}: {by_full[0].row.get('config_name', '')}"},
                {"question": "true annual validation available?", "answer": str(any(item.dataset_info.get('true_365d_available', False) for item in replays))},
            ]
        )
    return pd.DataFrame(rows)
