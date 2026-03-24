#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ast
import contextlib
import hashlib
import importlib.util
import io
import json
import logging
import math
import os
import re
import shutil
import sys
import textwrap
import time
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd


ROOT = Path("/Users/danielsalinas/Desktop/DTU/TimeSeries_SpecialCourse")
SCRIPT_ROOT = ROOT / "autonomous_research_loop"
BASE_OUTPUT_ROOT = ROOT / "autonomous_research_loop_output"
OUTPUT_ROOT = BASE_OUTPUT_ROOT
REFERENCE_NOTEBOOK = ROOT / "final experiment/post grand moonshot confirmation/Final Experiment - post_grand_moonshot_confirmation.ipynb"
ANNUAL_VALIDATION_CSV = ROOT / "data/csv files/3 zone - dynamic/three_zone_master_final.csv"
ANNUAL_VALIDATION_HELPER_PY = ROOT / "autonomous_research_loop_output/diagnostics/autonomous_best_candidate_comparison_helper.py"
PRIMARY_HISTORY_ROOT = ROOT / "final experiment/combined multi-horizon validation experiment"
PRIMARY_COMBINED_HISTORY_CSV = PRIMARY_HISTORY_ROOT / "final_experiment_history_multihorizon.csv"
PRIMARY_COMBINED_SOURCE_REGISTRY_CSV = PRIMARY_HISTORY_ROOT / "final_experiment_source_registry.csv"
PRIMARY_COMBINED_DEDUP_CSV = PRIMARY_HISTORY_ROOT / "final_experiment_dedup_registry.csv"
PRIMARY_COMBINED_TOP_CANDIDATES_CSV = PRIMARY_HISTORY_ROOT / "combined_multihorizon_top_candidates.csv"
REFERENCE_AUTONOMOUS_OUTPUT_ROOT = BASE_OUTPUT_ROOT
REFERENCE_AUTONOMOUS_CANDIDATE_REGISTRY_CSV = REFERENCE_AUTONOMOUS_OUTPUT_ROOT / "summaries" / "autonomous_candidate_registry.csv"
REFERENCE_AUTONOMOUS_MULTIHORIZON_SCORE_CSV = REFERENCE_AUTONOMOUS_OUTPUT_ROOT / "summaries" / "autonomous_multihorizon_score.csv"
REFERENCE_AUTONOMOUS_BEST_RUN_REPORT_CSV = REFERENCE_AUTONOMOUS_OUTPUT_ROOT / "reports" / "autonomous_best_run_report.csv"
HISTORY_ROOTS = [
    ROOT / "final experiment",
    ROOT / "experiments",
    ROOT / "notebooks",
]

DIRS = {
    "history": OUTPUT_ROOT / "history",
    "state": OUTPUT_ROOT / "state",
    "configs": OUTPUT_ROOT / "configs",
    "runs": OUTPUT_ROOT / "runs",
    "summaries": OUTPUT_ROOT / "summaries",
    "reports": OUTPUT_ROOT / "reports",
    "logs": OUTPUT_ROOT / "logs",
    "artifacts": OUTPUT_ROOT / "artifacts",
}

HISTORY_INDEX_CSV = DIRS["history"] / "history_index.csv"
COMBINED_HISTORY_SNAPSHOT_CSV = DIRS["history"] / "combined_history_snapshot.csv"
HISTORY_HYPOTHESIS_CSV = DIRS["history"] / "history_hypothesis_registry.csv"
HISTORY_PARAM_SPACE_CSV = DIRS["history"] / "history_parameter_space_registry.csv"
HISTORY_DEDUP_CSV = DIRS["history"] / "history_dedup_registry.csv"
HISTORY_SUMMARY_MD = DIRS["history"] / "history_summary.md"
LEARNED_CONCLUSIONS_JSON = DIRS["history"] / "learned_conclusions.json"
LEARNED_CONCLUSIONS_MD = DIRS["history"] / "learned_conclusions.md"

LOOP_STATE_JSON = DIRS["state"] / "loop_state.json"
RUN_QUEUE_JSON = DIRS["state"] / "run_queue.json"
CURRENT_BEST_JSON = DIRS["state"] / "current_best.json"
EXPERIMENT_REGISTRY_CSV = DIRS["state"] / "experiment_registry.csv"

AUTONOMOUS_MASTER_SUMMARY_CSV = DIRS["summaries"] / "autonomous_master_summary.csv"
AUTONOMOUS_CANDIDATE_REGISTRY_CSV = DIRS["summaries"] / "autonomous_candidate_registry.csv"
AUTONOMOUS_MULTIHORIZON_SCORE_CSV = DIRS["summaries"] / "autonomous_multihorizon_score.csv"
AUTONOMOUS_WEIGHTED_SCORE_CSV = AUTONOMOUS_MULTIHORIZON_SCORE_CSV
AUTONOMOUS_PARETO_CSV = DIRS["summaries"] / "autonomous_pareto_candidates.csv"
PROPOSED_VS_HISTORY_CSV = DIRS["summaries"] / "proposed_vs_history_similarity.csv"
REJECTED_DUPLICATES_CSV = DIRS["summaries"] / "rejected_duplicate_configs.csv"

AUTONOMOUS_BEST_RUN_REPORT_CSV = DIRS["reports"] / "autonomous_best_run_report.csv"
AUTONOMOUS_CYCLE_SUMMARY_CSV = DIRS["reports"] / "autonomous_cycle_summary.csv"
AUTONOMOUS_HYPOTHESIS_LOG_CSV = DIRS["reports"] / "autonomous_hypothesis_log.csv"
ATTAINABILITY_REPORT_CSV = DIRS["reports"] / "attainability_report.csv"
ATTAINABILITY_REPORT_MD = DIRS["reports"] / "attainability_report.md"
DATA_SANITY_REPORT_MD = DIRS["reports"] / "data_sanity_check.md"

AUTONOMOUS_PROGRESS_LOG = DIRS["logs"] / "autonomous_progress.log"
RUNNER_MANIFEST_JSON = DIRS["artifacts"] / "notebook_runner_manifest.json"
PLOTS_ROOT = DIRS["reports"] / "plots"
PLOT_MANIFEST_CSV = DIRS["reports"] / "plot_manifest.csv"
BEST_PLOT_STATE_JSON = DIRS["state"] / "best_plot_state.json"

RESULT_FILE_PREFIX = "autonomous_results"
TARGET_COLUMNS = [
    "rmse_train",
    "rmse_test",
    "corr_resid_qsolar",
    "abs_corr_qsolar",
    "corr_resid_ta",
    "corr_resid_qhc",
    "corr_resid_qint",
    "daytime_var_ratio_test",
    "daily_amp_ratio_mean_test",
    "daily_amp_bias_mean_test",
    "osc_test_ms2_norm",
    "tau_min_ratio",
    "admissible",
    "solar_pathway_flag",
]

EXTRA_STRUCTURAL_COLUMNS = [
    "p_sensor_lag_steps",
    "p_solar_input_shift_steps",
    "p_qint_input_shift_steps",
    "p_hvac_lag_h",
]

MULTIHORIZON_WINDOW_DAYS = [14, 30, 90, 365]
MULTIHORIZON_SCORE_WEIGHTS = {
    "rmse_test_14d": 0.10,
    "rmse_test_30d": 0.15,
    "rmse_test_90d": 0.20,
    "rmse_test_365d": 0.10,
    "rmse_full_replay": 0.20,
    "abs_amp_error_30d": 0.05,
    "abs_amp_error_90d": 0.05,
    "abs_amp_error_365d_or_full": 0.05,
    "abs_corr_qsolar_90d": 0.05,
    "abs_corr_qsolar_long_proxy": 0.05,
    "rolling_penalty": 0.10,
}
MULTIHORIZON_SCORE_VERSION = "autonomous_multihorizon_v2"

DEFAULT_MAX_CYCLES = 20
DEFAULT_TARGET_RMSE = 0.35
DEFAULT_TAU_THRESHOLD = 1.05
DEFAULT_DRY_RUN = False
DUPLICATE_NOVELTY_THRESHOLD = 0.12
DUPLICATE_SIMILARITY_THRESHOLD = 0.88
MAX_NOTEBOOK_TEXT_CHARS = 250000
MAX_SCRIPT_TEXT_CHARS = 250000
ATTAINABILITY_IMPROVEMENT_EPS = 0.02
ATTAINABILITY_STAGNATION_CYCLES = 4
DEFAULT_RESEARCH_BRANCH = "core"
CONTROL_AWARE_RESEARCH_BRANCH = "control_aware"
CONTROL_CE_RESEARCH_BRANCH = "control_ce_cap"
CONTROL_CE_HUMP_RESEARCH_BRANCH = "control_ce_hump"
CONTROL_CE_SWEETSPOT_RESEARCH_BRANCH = "control_ce_sweetspot"
CONTROL_CE_MOONSHOT_80K_RESEARCH_BRANCH = "control_ce_moonshot_80k"
CONTROL_CE_MOONSHOT_55K_RESEARCH_BRANCH = "control_ce_moonshot_55k"
CONTROL_CE_MOONSHOT_80K_GUARDED_RESEARCH_BRANCH = "control_ce_moonshot_80k_guarded"
CONTROL_CE_GRAND_TIMING_55K_RESEARCH_BRANCH = "control_ce_grand_timing_55k"
CONTROL_CE_GRAND_SOLAR_55K_RESEARCH_BRANCH = "control_ce_grand_solar_55k"
CONTROL_CE_GRAND_ROBUST_80K_RESEARCH_BRANCH = "control_ce_grand_robust_80k"
CONTROL_PARAM_KEYS = ["k_ctrl_err", "k_ctrl_int", "k_ctrl_err_lag", "Kp_ctrl", "Ki_ctrl"]
CONTROL_SCORE_VERSION = "control_branch_score_v1"
CONTROL_AWARE_ANNUAL_REPLAY_VERSION = "control_aware_fullyear_replay_v1"
CONTROL_CE_ANNUAL_REPLAY_VERSION = "control_ce_annual_replay_v1"
CONTROL_PROXY_PARAM_BOUNDS = {
    "k_ctrl_err": (0.0, 180.0),
    "k_ctrl_int": (0.0, 18.0),
    "k_ctrl_err_lag": (0.0, 120.0),
}
CONTROL_PI_PARAM_BOUNDS = {
    "Kp_ctrl": (0.0, 220.0),
    "Ki_ctrl": (0.0, 12.0),
}
CONTROL_PROXY_DEFAULTS = {
    "enabled": True,
    "control_stage": "proxy",
    "variant_name": "proxy",
    "setpoint_mode": "seasonal_schedule",
    "left_heat_setpoint_c": 22.0,
    "left_cool_setpoint_c": 28.0,
    "central_heat_setpoint_c": 19.0,
    "central_cool_setpoint_c": 26.0,
    "right_heat_day_setpoint_c": 18.0,
    "right_heat_night_setpoint_c": 16.0,
    "right_cool_day_setpoint_c": 25.0,
    "right_cool_night_setpoint_c": 23.0,
    "right_schedule_start_hour": 6.0,
    "right_schedule_end_hour": 23.0,
    "right_schedule_weekday_only": False,
    "occ_setpoint_heat_c": 21.0,
    "unocc_setpoint_heat_c": 19.5,
    "occ_setpoint_cool_c": 24.0,
    "unocc_setpoint_cool_c": 26.0,
    "season_balance_temp_c": 18.0,
    "occ_start_hour": 7.0,
    "occ_end_hour": 18.0,
    "weekday_only": True,
    "use_occupancy_gate": True,
    "occ_qint_threshold_w": 120.0,
    "use_qhc_activity_gate": True,
    "qhc_activity_threshold_w": 60.0,
    "use_qhc_sign_gate": False,
    "use_error_term": True,
    "use_integral_term": False,
    "use_deadband": False,
    "deadband_c": 0.25,
    "use_lagged_error": False,
    "error_lag_h": 0.5,
    "integral_leak_per_h": 0.06,
    "integral_clip_kh": 8.0,
    "use_embedded_pi": False,
    "pi_measured_qhc_mix": 0.50,
    "pi_heat_limit_w": 3500.0,
    "pi_cool_limit_w": 3500.0,
    "pi_antiwindup": True,
    "regularization_weight": 0.03,
    "dominance_penalty_weight": 0.10,
    "ce_cap_mode": "none",
    "max_Ce_override": np.nan,
    "env_tau_cap_mode": "none",
    "max_tau_env_override": np.nan,
    "env_tau_penalty_weight": 0.0,
    "tm_shift_mode": "none",
    "tm_shift_ratio_min": np.nan,
    "tm_shift_penalty_weight": 0.0,
    "tm_distinct_mode": "none",
    "tm_distinct_rmi_floor": np.nan,
    "tm_distinct_rsm_floor": np.nan,
    "anti_comp_mode": "none",
    "tau_solar_floor_target": np.nan,
    "tau_solar_floor_penalty_weight": 0.0,
    "f_qint_air_ceiling_target": np.nan,
    "f_qint_air_ceiling_penalty_weight": 0.0,
    "q0_floor_target": np.nan,
    "q0_floor_penalty_weight": 0.0,
    "late_year_bias_penalty_weight": 0.0,
    "reference_p_Ce": np.nan,
    "reference_p_Cm": np.nan,
}
CONTROL_SCHEDULE_EXPORT_FIELDS = {
    "control_setpoint_mode": "setpoint_mode",
    "control_left_heat_setpoint_c": "left_heat_setpoint_c",
    "control_left_cool_setpoint_c": "left_cool_setpoint_c",
    "control_central_heat_setpoint_c": "central_heat_setpoint_c",
    "control_central_cool_setpoint_c": "central_cool_setpoint_c",
    "control_right_heat_day_setpoint_c": "right_heat_day_setpoint_c",
    "control_right_heat_night_setpoint_c": "right_heat_night_setpoint_c",
    "control_right_cool_day_setpoint_c": "right_cool_day_setpoint_c",
    "control_right_cool_night_setpoint_c": "right_cool_night_setpoint_c",
    "control_right_schedule_start_hour": "right_schedule_start_hour",
    "control_right_schedule_end_hour": "right_schedule_end_hour",
    "control_right_schedule_weekday_only": "right_schedule_weekday_only",
    "ce_cap_mode": "ce_cap_mode",
    "ce_cap_value": "max_Ce_override",
    "env_tau_cap_mode": "env_tau_cap_mode",
    "env_tau_cap_value": "max_tau_env_override",
    "tm_shift_mode": "tm_shift_mode",
    "tm_shift_ratio_min": "tm_shift_ratio_min",
    "tm_distinct_mode": "tm_distinct_mode",
    "tm_distinct_rmi_floor": "tm_distinct_rmi_floor",
    "tm_distinct_rsm_floor": "tm_distinct_rsm_floor",
    "anti_comp_mode": "anti_comp_mode",
    "tau_solar_floor_target": "tau_solar_floor_target",
    "f_qint_air_ceiling_target": "f_qint_air_ceiling_target",
    "q0_floor_target": "q0_floor_target",
    "reference_p_Ce": "reference_p_Ce",
    "reference_p_Cm": "reference_p_Cm",
}
CONTROL_EXPORT_STRING_FIELDS = {
    "setpoint_mode",
    "ce_cap_mode",
    "env_tau_cap_mode",
    "tm_shift_mode",
    "tm_distinct_mode",
    "anti_comp_mode",
}

REFERENCE_CONTROL_AWARE_OUTPUT_ROOT = BASE_OUTPUT_ROOT / CONTROL_AWARE_RESEARCH_BRANCH
REFERENCE_CONTROL_AWARE_CANDIDATE_REGISTRY_CSV = REFERENCE_CONTROL_AWARE_OUTPUT_ROOT / "summaries" / "autonomous_candidate_registry.csv"
REFERENCE_CONTROL_AWARE_MULTIHORIZON_SCORE_CSV = REFERENCE_CONTROL_AWARE_OUTPUT_ROOT / "summaries" / "autonomous_multihorizon_score.csv"
REFERENCE_CONTROL_AWARE_BEST_RUN_REPORT_CSV = REFERENCE_CONTROL_AWARE_OUTPUT_ROOT / "reports" / "autonomous_best_run_report.csv"
REFERENCE_CONTROL_CE_OUTPUT_ROOT = BASE_OUTPUT_ROOT / CONTROL_CE_RESEARCH_BRANCH
REFERENCE_CONTROL_CE_CANDIDATE_REGISTRY_CSV = REFERENCE_CONTROL_CE_OUTPUT_ROOT / "summaries" / "autonomous_candidate_registry.csv"
REFERENCE_CONTROL_CE_MULTIHORIZON_SCORE_CSV = REFERENCE_CONTROL_CE_OUTPUT_ROOT / "summaries" / "autonomous_multihorizon_score.csv"
REFERENCE_CONTROL_CE_BEST_RUN_REPORT_CSV = REFERENCE_CONTROL_CE_OUTPUT_ROOT / "reports" / "autonomous_best_run_report.csv"
REFERENCE_CONTROL_CE_HUMP_OUTPUT_ROOT = BASE_OUTPUT_ROOT / CONTROL_CE_HUMP_RESEARCH_BRANCH
REFERENCE_CONTROL_CE_HUMP_CANDIDATE_REGISTRY_CSV = REFERENCE_CONTROL_CE_HUMP_OUTPUT_ROOT / "summaries" / "autonomous_candidate_registry.csv"
REFERENCE_CONTROL_CE_HUMP_MULTIHORIZON_SCORE_CSV = REFERENCE_CONTROL_CE_HUMP_OUTPUT_ROOT / "summaries" / "autonomous_multihorizon_score.csv"
REFERENCE_CONTROL_CE_HUMP_BEST_RUN_REPORT_CSV = REFERENCE_CONTROL_CE_HUMP_OUTPUT_ROOT / "reports" / "autonomous_best_run_report.csv"
REFERENCE_CONTROL_CE_SWEETSPOT_OUTPUT_ROOT = BASE_OUTPUT_ROOT / CONTROL_CE_SWEETSPOT_RESEARCH_BRANCH
REFERENCE_CONTROL_CE_SWEETSPOT_CANDIDATE_REGISTRY_CSV = REFERENCE_CONTROL_CE_SWEETSPOT_OUTPUT_ROOT / "summaries" / "autonomous_candidate_registry.csv"
REFERENCE_CONTROL_CE_SWEETSPOT_MULTIHORIZON_SCORE_CSV = REFERENCE_CONTROL_CE_SWEETSPOT_OUTPUT_ROOT / "summaries" / "autonomous_multihorizon_score.csv"
REFERENCE_CONTROL_CE_SWEETSPOT_BEST_RUN_REPORT_CSV = REFERENCE_CONTROL_CE_SWEETSPOT_OUTPUT_ROOT / "reports" / "autonomous_best_run_report.csv"
REFERENCE_CONTROL_CE_MOONSHOT_55K_OUTPUT_ROOT = BASE_OUTPUT_ROOT / CONTROL_CE_MOONSHOT_55K_RESEARCH_BRANCH
REFERENCE_CONTROL_CE_MOONSHOT_55K_CANDIDATE_REGISTRY_CSV = REFERENCE_CONTROL_CE_MOONSHOT_55K_OUTPUT_ROOT / "summaries" / "autonomous_candidate_registry.csv"
REFERENCE_CONTROL_CE_MOONSHOT_55K_MULTIHORIZON_SCORE_CSV = REFERENCE_CONTROL_CE_MOONSHOT_55K_OUTPUT_ROOT / "summaries" / "autonomous_multihorizon_score.csv"
REFERENCE_CONTROL_CE_MOONSHOT_55K_BEST_RUN_REPORT_CSV = REFERENCE_CONTROL_CE_MOONSHOT_55K_OUTPUT_ROOT / "reports" / "autonomous_best_run_report.csv"
REFERENCE_CONTROL_CE_MOONSHOT_80K_OUTPUT_ROOT = BASE_OUTPUT_ROOT / CONTROL_CE_MOONSHOT_80K_RESEARCH_BRANCH
REFERENCE_CONTROL_CE_MOONSHOT_80K_CANDIDATE_REGISTRY_CSV = REFERENCE_CONTROL_CE_MOONSHOT_80K_OUTPUT_ROOT / "summaries" / "autonomous_candidate_registry.csv"
REFERENCE_CONTROL_CE_MOONSHOT_80K_MULTIHORIZON_SCORE_CSV = REFERENCE_CONTROL_CE_MOONSHOT_80K_OUTPUT_ROOT / "summaries" / "autonomous_multihorizon_score.csv"
REFERENCE_CONTROL_CE_MOONSHOT_80K_BEST_RUN_REPORT_CSV = REFERENCE_CONTROL_CE_MOONSHOT_80K_OUTPUT_ROOT / "reports" / "autonomous_best_run_report.csv"
REFERENCE_CONTROL_CE_MOONSHOT_80K_GUARDED_OUTPUT_ROOT = BASE_OUTPUT_ROOT / CONTROL_CE_MOONSHOT_80K_GUARDED_RESEARCH_BRANCH
REFERENCE_CONTROL_CE_MOONSHOT_80K_GUARDED_CANDIDATE_REGISTRY_CSV = REFERENCE_CONTROL_CE_MOONSHOT_80K_GUARDED_OUTPUT_ROOT / "summaries" / "autonomous_candidate_registry.csv"
REFERENCE_CONTROL_CE_MOONSHOT_80K_GUARDED_MULTIHORIZON_SCORE_CSV = REFERENCE_CONTROL_CE_MOONSHOT_80K_GUARDED_OUTPUT_ROOT / "summaries" / "autonomous_multihorizon_score.csv"
REFERENCE_CONTROL_CE_MOONSHOT_80K_GUARDED_BEST_RUN_REPORT_CSV = REFERENCE_CONTROL_CE_MOONSHOT_80K_GUARDED_OUTPUT_ROOT / "reports" / "autonomous_best_run_report.csv"


def is_control_like_branch(research_branch: str | None) -> bool:
    return (research_branch or DEFAULT_RESEARCH_BRANCH) in {
        CONTROL_AWARE_RESEARCH_BRANCH,
        CONTROL_CE_RESEARCH_BRANCH,
        CONTROL_CE_HUMP_RESEARCH_BRANCH,
        CONTROL_CE_SWEETSPOT_RESEARCH_BRANCH,
        CONTROL_CE_MOONSHOT_80K_RESEARCH_BRANCH,
        CONTROL_CE_MOONSHOT_55K_RESEARCH_BRANCH,
        CONTROL_CE_MOONSHOT_80K_GUARDED_RESEARCH_BRANCH,
        CONTROL_CE_GRAND_TIMING_55K_RESEARCH_BRANCH,
        CONTROL_CE_GRAND_SOLAR_55K_RESEARCH_BRANCH,
        CONTROL_CE_GRAND_ROBUST_80K_RESEARCH_BRANCH,
    }


def configure_output_paths(output_branch: str | None = None) -> None:
    global OUTPUT_ROOT
    global DIRS
    global HISTORY_INDEX_CSV
    global COMBINED_HISTORY_SNAPSHOT_CSV
    global HISTORY_HYPOTHESIS_CSV
    global HISTORY_PARAM_SPACE_CSV
    global HISTORY_DEDUP_CSV
    global HISTORY_SUMMARY_MD
    global LEARNED_CONCLUSIONS_JSON
    global LEARNED_CONCLUSIONS_MD
    global LOOP_STATE_JSON
    global RUN_QUEUE_JSON
    global CURRENT_BEST_JSON
    global EXPERIMENT_REGISTRY_CSV
    global AUTONOMOUS_MASTER_SUMMARY_CSV
    global AUTONOMOUS_CANDIDATE_REGISTRY_CSV
    global AUTONOMOUS_MULTIHORIZON_SCORE_CSV
    global AUTONOMOUS_WEIGHTED_SCORE_CSV
    global AUTONOMOUS_PARETO_CSV
    global PROPOSED_VS_HISTORY_CSV
    global REJECTED_DUPLICATES_CSV
    global AUTONOMOUS_BEST_RUN_REPORT_CSV
    global AUTONOMOUS_CYCLE_SUMMARY_CSV
    global AUTONOMOUS_HYPOTHESIS_LOG_CSV
    global ATTAINABILITY_REPORT_CSV
    global ATTAINABILITY_REPORT_MD
    global DATA_SANITY_REPORT_MD
    global AUTONOMOUS_PROGRESS_LOG
    global RUNNER_MANIFEST_JSON
    global PLOTS_ROOT
    global PLOT_MANIFEST_CSV
    global BEST_PLOT_STATE_JSON

    if output_branch and slugify(output_branch) not in {"", DEFAULT_RESEARCH_BRANCH}:
        OUTPUT_ROOT = BASE_OUTPUT_ROOT / slugify(output_branch)
    else:
        OUTPUT_ROOT = BASE_OUTPUT_ROOT

    DIRS = {
        "history": OUTPUT_ROOT / "history",
        "state": OUTPUT_ROOT / "state",
        "configs": OUTPUT_ROOT / "configs",
        "runs": OUTPUT_ROOT / "runs",
        "summaries": OUTPUT_ROOT / "summaries",
        "reports": OUTPUT_ROOT / "reports",
        "logs": OUTPUT_ROOT / "logs",
        "artifacts": OUTPUT_ROOT / "artifacts",
    }

    HISTORY_INDEX_CSV = DIRS["history"] / "history_index.csv"
    COMBINED_HISTORY_SNAPSHOT_CSV = DIRS["history"] / "combined_history_snapshot.csv"
    HISTORY_HYPOTHESIS_CSV = DIRS["history"] / "history_hypothesis_registry.csv"
    HISTORY_PARAM_SPACE_CSV = DIRS["history"] / "history_parameter_space_registry.csv"
    HISTORY_DEDUP_CSV = DIRS["history"] / "history_dedup_registry.csv"
    HISTORY_SUMMARY_MD = DIRS["history"] / "history_summary.md"
    LEARNED_CONCLUSIONS_JSON = DIRS["history"] / "learned_conclusions.json"
    LEARNED_CONCLUSIONS_MD = DIRS["history"] / "learned_conclusions.md"

    LOOP_STATE_JSON = DIRS["state"] / "loop_state.json"
    RUN_QUEUE_JSON = DIRS["state"] / "run_queue.json"
    CURRENT_BEST_JSON = DIRS["state"] / "current_best.json"
    EXPERIMENT_REGISTRY_CSV = DIRS["state"] / "experiment_registry.csv"

    AUTONOMOUS_MASTER_SUMMARY_CSV = DIRS["summaries"] / "autonomous_master_summary.csv"
    AUTONOMOUS_CANDIDATE_REGISTRY_CSV = DIRS["summaries"] / "autonomous_candidate_registry.csv"
    AUTONOMOUS_MULTIHORIZON_SCORE_CSV = DIRS["summaries"] / "autonomous_multihorizon_score.csv"
    AUTONOMOUS_WEIGHTED_SCORE_CSV = AUTONOMOUS_MULTIHORIZON_SCORE_CSV
    AUTONOMOUS_PARETO_CSV = DIRS["summaries"] / "autonomous_pareto_candidates.csv"
    PROPOSED_VS_HISTORY_CSV = DIRS["summaries"] / "proposed_vs_history_similarity.csv"
    REJECTED_DUPLICATES_CSV = DIRS["summaries"] / "rejected_duplicate_configs.csv"

    AUTONOMOUS_BEST_RUN_REPORT_CSV = DIRS["reports"] / "autonomous_best_run_report.csv"
    AUTONOMOUS_CYCLE_SUMMARY_CSV = DIRS["reports"] / "autonomous_cycle_summary.csv"
    AUTONOMOUS_HYPOTHESIS_LOG_CSV = DIRS["reports"] / "autonomous_hypothesis_log.csv"
    ATTAINABILITY_REPORT_CSV = DIRS["reports"] / "attainability_report.csv"
    ATTAINABILITY_REPORT_MD = DIRS["reports"] / "attainability_report.md"
    DATA_SANITY_REPORT_MD = DIRS["reports"] / "data_sanity_check.md"

    AUTONOMOUS_PROGRESS_LOG = DIRS["logs"] / "autonomous_progress.log"
    RUNNER_MANIFEST_JSON = DIRS["artifacts"] / "notebook_runner_manifest.json"
    PLOTS_ROOT = DIRS["reports"] / "plots"
    PLOT_MANIFEST_CSV = DIRS["reports"] / "plot_manifest.csv"
    BEST_PLOT_STATE_JSON = DIRS["state"] / "best_plot_state.json"
    os.environ["MPLCONFIGDIR"] = str(OUTPUT_ROOT / "artifacts" / "mplconfig")


configure_output_paths()


def ensure_output_dirs() -> None:
    SCRIPT_ROOT.mkdir(parents=True, exist_ok=True)
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    for path in DIRS.values():
        path.mkdir(parents=True, exist_ok=True)


def setup_logging() -> logging.Logger:
    logger = logging.getLogger("auto_research_loop")
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
    logger.addHandler(handler)
    logger.propagate = False
    return logger


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def safe_float(value: Any, default: float = np.nan) -> float:
    try:
        if value is None:
            return default
        out = float(value)
        if np.isfinite(out):
            return out
        return default
    except Exception:
        return default


def slugify(text: Any) -> str:
    text = str(text).strip().lower()
    out = []
    for ch in text:
        if ch.isalnum() or ch in {"_", "-"}:
            out.append(ch)
        elif ch in {" ", "/", "."}:
            out.append("_")
    result = "".join(out)
    while "__" in result:
        result = result.replace("__", "_")
    return result.strip("_") or "unnamed"


def json_dumps(value: Any) -> str:
    def _default(obj: Any):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            val = float(obj)
            return None if not np.isfinite(val) else val
        if isinstance(obj, (np.bool_,)):
            return bool(obj)
        if isinstance(obj, Path):
            return str(obj)
        raise TypeError(f"Object of type {obj.__class__.__name__} is not JSON serializable")

    return json.dumps(value, sort_keys=True, ensure_ascii=True, default=_default)


def load_module_from_path(path: Path, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def export_control_schedule_fields(control_cfg: dict[str, Any] | None) -> dict[str, Any]:
    cfg = control_cfg or {}
    out: dict[str, Any] = {}
    for out_key, cfg_key in CONTROL_SCHEDULE_EXPORT_FIELDS.items():
        default = "" if cfg_key in CONTROL_EXPORT_STRING_FIELDS else np.nan
        value = cfg.get(cfg_key, default)
        if isinstance(value, (bool, np.bool_)):
            out[out_key] = bool(value)
        elif cfg_key in CONTROL_EXPORT_STRING_FIELDS:
            out[out_key] = str(value) if value not in {None, ""} else ""
        else:
            out[out_key] = safe_float(value, np.nan)
    return out


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n")


def read_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return deepcopy(default)
    try:
        return json.loads(path.read_text())
    except Exception:
        return deepcopy(default)


def write_df(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def read_csv_safe(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path, low_memory=False)
    except Exception:
        return pd.DataFrame()


def format_table_for_markdown(df: pd.DataFrame) -> str:
    if len(df) == 0:
        return "No rows."
    return "```\n" + df.to_string(index=False) + "\n```"


def dedupe_strings(values: Iterable[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for value in values:
        if value in seen or value is None or value == "":
            continue
        seen.add(value)
        out.append(value)
    return out


def listify_maybe(value: Any) -> list[str]:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    if isinstance(value, list):
        return [str(v) for v in value if str(v)]
    text = str(value).strip()
    if not text:
        return []
    if text.startswith("[") and text.endswith("]"):
        try:
            raw = json.loads(text)
            if isinstance(raw, list):
                return [str(v) for v in raw if str(v)]
        except Exception:
            pass
    parts = [p.strip() for p in re.split(r"[|,;]", text) if p.strip()]
    return dedupe_strings(parts)


def jaccard_similarity(a: Iterable[str], b: Iterable[str]) -> float:
    sa = set(a)
    sb = set(b)
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def overlap_ratio(interval_a: tuple[float, float], interval_b: tuple[float, float]) -> float:
    alo, ahi = interval_a
    blo, bhi = interval_b
    if not all(np.isfinite([alo, ahi, blo, bhi])):
        return 0.0
    lo = max(min(alo, ahi), min(blo, bhi))
    hi = min(max(alo, ahi), max(blo, bhi))
    union_lo = min(min(alo, ahi), min(blo, bhi))
    union_hi = max(max(alo, ahi), max(blo, bhi))
    denom = max(1e-12, union_hi - union_lo)
    return max(0.0, hi - lo) / denom


def shift_array(arr: np.ndarray, steps: int) -> np.ndarray:
    out = np.asarray(arr, dtype=float).copy()
    if steps == 0 or out.size == 0:
        return out
    if steps > 0:
        out[steps:] = out[:-steps]
        out[:steps] = out[steps]
    else:
        steps_abs = abs(steps)
        out[:-steps_abs] = out[steps_abs:]
        out[-steps_abs:] = out[-steps_abs - 1]
    return out


def first_order_lag(arr: np.ndarray, tau_hours: float, dt_seconds: float) -> np.ndarray:
    x = np.asarray(arr, dtype=float)
    if x.size == 0 or (not np.isfinite(tau_hours)) or tau_hours <= 0.0:
        return x.copy()
    out = np.empty_like(x)
    out[0] = x[0]
    alpha = min(1.0, (dt_seconds / 3600.0) / tau_hours)
    for i in range(1, len(x)):
        out[i] = out[i - 1] + alpha * (x[i] - out[i - 1])
    return out


def parse_jsonish_dict(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return deepcopy(value)
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return {}
    text = str(value).strip()
    if not text:
        return {}
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass
    return {}


def infer_experiment_family(path: Path) -> str:
    name = path.name
    for token in [
        "post_grand_moonshot_confirmation",
        "grand_moonshot",
        "moonshot_aggressive",
        "amp_focus",
        "moonshot",
    ]:
        if token in name or token in str(path.parent):
            return token
    if path.suffix == ".ipynb":
        return slugify(path.stem)
    return slugify(path.parent.name or path.stem)


def infer_source_type(path: Path) -> str:
    name = path.name.lower()
    if name.endswith("_master_summary.csv"):
        return "master_summary"
    if "_results__" in name and name.endswith("_stage1.csv"):
        return "results_stage1"
    if "_results__" in name and name.endswith(".csv"):
        return "results_final"
    if "ranking" in name and name.endswith(".csv"):
        return "ranking"
    if "best_run_report" in name and name.endswith(".csv"):
        return "best_run_report"
    if "stage_progression" in name and name.endswith(".csv"):
        return "stage_progression_summary"
    if "experiment_matrix" in name and name.endswith(".csv"):
        return "experiment_matrix"
    if path.suffix == ".ipynb":
        return "notebook"
    if path.suffix == ".py":
        return "script"
    if path.suffix == ".html":
        return "html"
    if path.suffix in {".json"}:
        return "json"
    if path.suffix in {".yaml", ".yml"}:
        return "yaml"
    if path.suffix == ".csv":
        return "csv"
    return "other"


def infer_tags_from_text(text: str) -> list[str]:
    low = text.lower()
    tags: list[str] = []
    mapping = {
        "a_5state": ["a_5state"],
        "b_6state": ["b_6state"],
        "c_6state_lag": ["c_6state_lag"],
        "f_solar_air": ["solar_split"],
        "f_qint_air": ["qint_split"],
        "q_bg_air": ["q_bg_air"],
        "sensor_lag": ["sensor_lag"],
        "solar_input_shift": ["solar_shift"],
        "hvac_lag": ["hvac_lag"],
        "gamma_oa": ["oa_scaling"],
        "gamma_infil": ["infiltration_scaling"],
        "nonlinear_solar_mode": ["nonlinear_solar"],
        "solar_knee_w": ["nonlinear_solar"],
        "tau_solar_h": ["solar_lag"],
    }
    for needle, mapped in mapping.items():
        if needle in low:
            tags.extend(mapped)
    if "locked" in low and "oa" in low:
        tags.append("oa_locked")
    if "unlock" in low and "oa" in low:
        tags.append("oa_unlocked")
    if "ablate" in low:
        tags.append("ablation")
    if "confirm" in low:
        tags.append("confirmation")
    if "zoom" in low:
        tags.append("local_zoom")
    if "rescue" in low:
        tags.append("rescue")
    if "nonlinear" in low:
        tags.append("nonlinear")
    if "split" in low:
        tags.append("split")
    if "benchmark" in low or "control" in low:
        tags.append("control")
    return dedupe_strings(tags)


def is_final_row(df: pd.DataFrame) -> pd.Series:
    if len(df) == 0:
        return pd.Series(dtype=bool, index=df.index)
    if "is_final_run" in df.columns:
        mask = df["is_final_run"].astype(str).str.lower().isin({"true", "1"})
        if mask.any():
            return mask
    if "row_type" in df.columns:
        mask = df["row_type"].astype(str).str.lower().eq("final")
        if mask.any():
            return mask
    return pd.Series(True, index=df.index)


class CombinedHistoryLoader:
    def __init__(self, logger: logging.Logger):
        self.logger = logger

    def load(self) -> dict[str, pd.DataFrame]:
        frames = {
            "combined_history": read_csv_safe(PRIMARY_COMBINED_HISTORY_CSV),
            "source_registry": read_csv_safe(PRIMARY_COMBINED_SOURCE_REGISTRY_CSV),
            "dedup_registry": read_csv_safe(PRIMARY_COMBINED_DEDUP_CSV),
            "top_candidates": read_csv_safe(PRIMARY_COMBINED_TOP_CANDIDATES_CSV),
        }
        history_df = frames["combined_history"].copy()
        if len(history_df):
            history_df["source_priority"] = "combined_multihorizon_primary"
            history_df["combined_history_available"] = True
            if "combined_row_index" not in history_df.columns:
                history_df.insert(0, "combined_row_index", np.arange(len(history_df), dtype=int))
            dedup_df = frames["dedup_registry"]
            if len(dedup_df) and "combined_row_index" in dedup_df.columns:
                dedup_cols = [
                    c
                    for c in [
                        "combined_row_index",
                        "exact_dedup_signature",
                        "exact_dedup_group_size",
                        "canonical_combined_row_index",
                        "is_exact_duplicate",
                    ]
                    if c in dedup_df.columns
                ]
                history_df = history_df.merge(dedup_df[dedup_cols], on="combined_row_index", how="left")
            write_df(COMBINED_HISTORY_SNAPSHOT_CSV, history_df)
        else:
            write_df(COMBINED_HISTORY_SNAPSHOT_CSV, history_df)
            self.logger.warning("Primary combined history is missing or empty at %s", PRIMARY_COMBINED_HISTORY_CSV)

        self._log_sanity(frames)
        frames["combined_history"] = history_df
        return frames

    def _log_sanity(self, frames: dict[str, pd.DataFrame]) -> None:
        history_df = frames["combined_history"]
        if len(history_df) == 0:
            return
        final_mask = is_final_row(history_df)
        success_mask = history_df.get("multihorizon_eval_status", pd.Series(index=history_df.index, dtype=object)).astype(str).eq("success")
        models = dedupe_strings(history_df.get("model", pd.Series(dtype=object)).dropna().astype(str).tolist())
        param_cols = sorted([c for c in history_df.columns if c.startswith("p_")])
        availability = {}
        for days in MULTIHORIZON_WINDOW_DAYS:
            col = f"rmse_test_{days}d"
            if col in history_df.columns:
                availability[col] = int(pd.to_numeric(history_df[col], errors="coerce").notna().sum())
        availability["rmse_full_replay"] = int(pd.to_numeric(history_df.get("rmse_full_replay", np.nan), errors="coerce").notna().sum())
        dedup_df = frames["dedup_registry"]
        duplicate_groups = 0
        if len(dedup_df) and "exact_dedup_group_size" in dedup_df.columns:
            duplicate_groups = int((pd.to_numeric(dedup_df["exact_dedup_group_size"], errors="coerce") > 1).sum())
        self.logger.info(
            "Combined history loaded: rows=%d final_rows=%d success_rows=%d models=%s",
            len(history_df),
            int(final_mask.sum()),
            int((final_mask & success_mask).sum()),
            models,
        )
        self.logger.info(
            "Combined history sanity: metric_coverage=%s param_cols=%d duplicate_groups=%d",
            availability,
            len(param_cols),
            duplicate_groups,
        )


class ObjectiveDesigner:
    def __init__(self, logger: logging.Logger | None = None):
        self.logger = logger

    def score_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        if len(out) == 0:
            out["multihorizon_score"] = pd.Series(dtype=float)
            out["control_branch_score"] = pd.Series(dtype=float)
            out["selection_score"] = pd.Series(dtype=float)
            out["score_view"] = pd.Series(dtype=object)
            out["multihorizon_score_version"] = pd.Series(dtype=object)
            out["domination_count"] = pd.Series(dtype=float)
            out["is_pareto"] = pd.Series(dtype=bool)
            out["is_near_pareto"] = pd.Series(dtype=bool)
            return out

        numeric_needed = [
            "rmse_test",
            "rmse_train",
            "rmse_full_replay",
            "annual_late_year_rmse",
            "annual_late_year_bias",
            "annual_late_year_warm_bias",
            "late_year_te_minus_ta_mean",
            "late_year_te_persistence_lag1",
            "cm_to_ce_ratio",
            "ce_to_cm_ratio",
            "env_tau_effective_days",
            "env_tau_cap_excess_days",
            "tm_shift_shortfall",
            "rmse_test_14d",
            "rmse_test_30d",
            "rmse_test_90d",
            "rmse_test_365d",
            "daily_amp_ratio_mean_test",
            "daily_amp_ratio_mean_test_30d",
            "daily_amp_ratio_mean_test_90d",
            "daily_amp_ratio_mean_test_365d",
            "daily_amp_ratio_mean_full_replay",
            "abs_corr_qsolar",
            "abs_corr_qsolar_test_90d",
            "abs_corr_qsolar_test_365d",
            "abs_corr_qsolar_full_replay",
            "max_30d_rmse_test_rolling",
            "p95_30d_rmse_test_rolling",
            "max_30d_amp_ratio_rolling",
            "p95_30d_amp_ratio_rolling",
            "tau_min_ratio",
            "residual_autocorr_lag1_full_replay",
            "bias_full_replay",
            "wall_flux_full_replay_rmse_mean",
            "offset_reliance_abs",
            "control_energy_share_abs_full_replay",
            "ua_env_abs_err",
            "ua_shared_abs_err",
        ]
        for col in numeric_needed:
            if col not in out.columns:
                out[col] = np.nan
            out[col] = pd.to_numeric(out[col], errors="coerce")

        admissible_series = out["admissible"] if "admissible" in out.columns else pd.Series(False, index=out.index)
        out["admissible_bool"] = admissible_series.astype(str).str.lower().isin({"true", "1"})
        out["abs_amp_error"] = (pd.to_numeric(out.get("daily_amp_ratio_mean_test", np.nan), errors="coerce") - 1.0).abs()
        out["abs_amp_error_30d"] = (out["daily_amp_ratio_mean_test_30d"] - 1.0).abs()
        out["abs_amp_error_90d"] = (out["daily_amp_ratio_mean_test_90d"] - 1.0).abs()
        out["amp_ratio_365d_or_full"] = out["daily_amp_ratio_mean_test_365d"].where(
            np.isfinite(out["daily_amp_ratio_mean_test_365d"]),
            pd.to_numeric(out.get("daily_amp_ratio_mean_full_replay", np.nan), errors="coerce"),
        )
        out["abs_amp_error_365d_or_full"] = (out["amp_ratio_365d_or_full"] - 1.0).abs()
        out["rmse_long_proxy"] = out["rmse_test_365d"].where(np.isfinite(out["rmse_test_365d"]), out["rmse_full_replay"])
        out["abs_corr_qsolar_long_proxy"] = out["abs_corr_qsolar_test_365d"].where(
            np.isfinite(out["abs_corr_qsolar_test_365d"]),
            out["abs_corr_qsolar_full_replay"],
        )
        out["rolling_max_amp_error"] = (out["max_30d_amp_ratio_rolling"] - 1.0).abs()
        out["rolling_p95_amp_error"] = (out["p95_30d_amp_ratio_rolling"] - 1.0).abs()

        norm_sources = {
            "norm_rmse_test_14d": out["rmse_test_14d"],
            "norm_rmse_test_30d": out["rmse_test_30d"],
            "norm_rmse_test_90d": out["rmse_test_90d"],
            "norm_rmse_test_365d": out["rmse_test_365d"],
            "norm_rmse_full_replay": out["rmse_full_replay"],
            "norm_abs_amp_error_30d": out["abs_amp_error_30d"],
            "norm_abs_amp_error_90d": out["abs_amp_error_90d"],
            "norm_abs_amp_error_365d_or_full": out["abs_amp_error_365d_or_full"],
            "norm_abs_corr_qsolar_90d": out["abs_corr_qsolar_test_90d"],
            "norm_abs_corr_qsolar_long_proxy": out["abs_corr_qsolar_long_proxy"],
            "norm_max_30d_rmse_test_rolling": out["max_30d_rmse_test_rolling"],
            "norm_p95_30d_rmse_test_rolling": out["p95_30d_rmse_test_rolling"],
            "norm_rolling_max_amp_error": out["rolling_max_amp_error"],
            "norm_rolling_p95_amp_error": out["rolling_p95_amp_error"],
        }
        for norm_col, source in norm_sources.items():
            out[norm_col] = self._normalize_minimize(source)

        rolling_parts = [
            "norm_max_30d_rmse_test_rolling",
            "norm_p95_30d_rmse_test_rolling",
            "norm_rolling_max_amp_error",
            "norm_rolling_p95_amp_error",
        ]
        out["rolling_penalty"] = pd.concat([out[c] for c in rolling_parts], axis=1).mean(axis=1, skipna=True)
        out["constraint_penalty"] = 0.0
        out.loc[~out["admissible_bool"], "constraint_penalty"] = 1.0
        out.loc[out["tau_min_ratio"] < DEFAULT_TAU_THRESHOLD, "constraint_penalty"] = np.maximum(
            out.loc[out["tau_min_ratio"] < DEFAULT_TAU_THRESHOLD, "constraint_penalty"],
            0.6,
        )
        out["rolling_penalty"] = pd.concat(
            [out["rolling_penalty"], out["constraint_penalty"]],
            axis=1,
        ).mean(axis=1, skipna=True)

        out["multihorizon_score"] = out.apply(self._row_score, axis=1)
        out["control_branch_score"] = self._control_branch_score(out)
        has_control_branch = ("control_stage" in out.columns) and out["control_stage"].astype(str).str.len().gt(0).any()
        out["selection_score"] = out["control_branch_score"] if has_control_branch else out["multihorizon_score"]
        out["score_view"] = "control_branch" if has_control_branch else "multihorizon"
        out["multihorizon_score_version"] = MULTIHORIZON_SCORE_VERSION
        out["domination_count"] = self._pareto_domination_counts(out)
        out["is_pareto"] = out["domination_count"] == 0
        out["is_near_pareto"] = out["domination_count"] <= 2
        return out

    def default_objective_weights(self) -> dict[str, float]:
        return deepcopy(MULTIHORIZON_SCORE_WEIGHTS)

    def historical_score_columns(self) -> list[str]:
        return [
            "rmse_test_14d",
            "rmse_test_30d",
            "rmse_test_90d",
            "rmse_test_365d",
            "rmse_full_replay",
            "abs_amp_error_30d",
            "abs_amp_error_90d",
            "abs_amp_error_365d_or_full",
            "abs_corr_qsolar_test_90d",
            "abs_corr_qsolar_long_proxy",
            "rolling_penalty",
            "multihorizon_score",
        ]

    def _row_score(self, row: pd.Series) -> float:
        weights = deepcopy(MULTIHORIZON_SCORE_WEIGHTS)
        values = {
            "rmse_test_14d": row.get("norm_rmse_test_14d", np.nan),
            "rmse_test_30d": row.get("norm_rmse_test_30d", np.nan),
            "rmse_test_90d": row.get("norm_rmse_test_90d", np.nan),
            "rmse_test_365d": row.get("norm_rmse_test_365d", np.nan),
            "rmse_full_replay": row.get("norm_rmse_full_replay", np.nan),
            "abs_amp_error_30d": row.get("norm_abs_amp_error_30d", np.nan),
            "abs_amp_error_90d": row.get("norm_abs_amp_error_90d", np.nan),
            "abs_amp_error_365d_or_full": row.get("norm_abs_amp_error_365d_or_full", np.nan),
            "abs_corr_qsolar_90d": row.get("norm_abs_corr_qsolar_90d", np.nan),
            "abs_corr_qsolar_long_proxy": row.get("norm_abs_corr_qsolar_long_proxy", np.nan),
            "rolling_penalty": row.get("rolling_penalty", np.nan),
        }
        if not np.isfinite(row.get("rmse_test_365d", np.nan)):
            weights["rmse_full_replay"] += weights.pop("rmse_test_365d")
            values.pop("rmse_test_365d", None)
        if not np.isfinite(row.get("daily_amp_ratio_mean_test_365d", np.nan)):
            weights["abs_amp_error_365d_or_full"] += 0.0
        score = 0.0
        weight_sum = 0.0
        for key, weight in weights.items():
            value = safe_float(values.get(key, np.nan))
            if not np.isfinite(value):
                continue
            score += weight * value
            weight_sum += weight
        if weight_sum <= 0.0:
            return np.nan
        return float(score / weight_sum)

    def _normalize_minimize(self, series: pd.Series) -> pd.Series:
        s = pd.to_numeric(series, errors="coerce")
        finite = s[np.isfinite(s)]
        if len(finite) == 0:
            return pd.Series(np.nan, index=series.index)
        lo = float(finite.min())
        hi = float(finite.max())
        if abs(hi - lo) < 1e-12:
            return pd.Series(0.0, index=series.index)
        return (s - lo) / (hi - lo)

    def _pareto_domination_counts(self, df: pd.DataFrame) -> pd.Series:
        core = pd.DataFrame(
            {
                "local_rmse": pd.to_numeric(df.get("rmse_test_14d", np.nan), errors="coerce"),
                "medium_rmse": pd.to_numeric(df.get("rmse_test_90d", np.nan), errors="coerce"),
                "long_rmse": pd.to_numeric(df.get("rmse_long_proxy", np.nan), errors="coerce"),
                "amp_error": pd.to_numeric(df.get("abs_amp_error_365d_or_full", np.nan), errors="coerce"),
                "solar_corr": pd.to_numeric(df.get("abs_corr_qsolar_long_proxy", np.nan), errors="coerce"),
                "rolling": pd.to_numeric(df.get("rolling_penalty", np.nan), errors="coerce"),
            }
        ).to_numpy(dtype=float)
        admissible = df.get("admissible_bool", pd.Series(False, index=df.index)).to_numpy(dtype=bool)
        tau = pd.to_numeric(df.get("tau_min_ratio", np.nan), errors="coerce").to_numpy(dtype=float)
        counts = np.zeros(len(df), dtype=int)
        for i in range(len(df)):
            if (not admissible[i]) or (not np.isfinite(tau[i])) or tau[i] < DEFAULT_TAU_THRESHOLD or not np.all(np.isfinite(core[i])):
                counts[i] = len(df) - 1
                continue
            for j in range(len(df)):
                if i == j:
                    continue
                if (not admissible[j]) or (not np.isfinite(tau[j])) or tau[j] < DEFAULT_TAU_THRESHOLD or not np.all(np.isfinite(core[j])):
                    continue
                less_equal = np.all(core[j] <= core[i] + 1e-12)
                strictly_less = np.any(core[j] < core[i] - 1e-12)
                if less_equal and strictly_less:
                    counts[i] += 1
        return pd.Series(counts, index=df.index)

    def _control_branch_score(self, df: pd.DataFrame) -> pd.Series:
        if ("control_stage" not in df.columns) or (not df["control_stage"].astype(str).str.len().gt(0).any()):
            return pd.to_numeric(df.get("multihorizon_score", np.nan), errors="coerce")

        out = df.copy()
        out["norm_multihorizon_score"] = self._normalize_minimize(pd.to_numeric(out.get("multihorizon_score", np.nan), errors="coerce"))
        out["norm_resid_autocorr_full"] = self._normalize_minimize(pd.to_numeric(out.get("residual_autocorr_lag1_full_replay", np.nan), errors="coerce").abs())
        out["norm_abs_bias_full"] = self._normalize_minimize(pd.to_numeric(out.get("bias_full_replay", np.nan), errors="coerce").abs())
        out["norm_annual_late_year_rmse"] = self._normalize_minimize(pd.to_numeric(out.get("annual_late_year_rmse", np.nan), errors="coerce"))
        out["norm_annual_late_year_warm_bias"] = self._normalize_minimize(pd.to_numeric(out.get("annual_late_year_warm_bias", np.nan), errors="coerce"))
        out["norm_late_year_te_minus_ta"] = self._normalize_minimize(pd.to_numeric(out.get("late_year_te_minus_ta_mean", np.nan), errors="coerce"))
        out["norm_wall_flux_rmse_full"] = self._normalize_minimize(pd.to_numeric(out.get("wall_flux_full_replay_rmse_mean", np.nan), errors="coerce"))
        out["norm_offset_reliance"] = self._normalize_minimize(pd.to_numeric(out.get("offset_reliance_abs", np.nan), errors="coerce"))
        out["norm_control_energy_share"] = self._normalize_minimize(pd.to_numeric(out.get("control_energy_share_abs_full_replay", np.nan), errors="coerce"))
        out["norm_ua_env_abs_err"] = self._normalize_minimize(pd.to_numeric(out.get("ua_env_abs_err", np.nan), errors="coerce"))
        out["norm_ua_shared_abs_err"] = self._normalize_minimize(pd.to_numeric(out.get("ua_shared_abs_err", np.nan), errors="coerce"))
        out["norm_env_tau_cap_excess"] = self._normalize_minimize(pd.to_numeric(out.get("env_tau_cap_excess_days", np.nan), errors="coerce"))
        out["norm_tm_shift_shortfall"] = self._normalize_minimize(pd.to_numeric(out.get("tm_shift_shortfall", np.nan), errors="coerce"))
        out["norm_local_rmse"] = self._normalize_minimize(pd.to_numeric(out.get("rmse_test", np.nan), errors="coerce"))
        components = {
            "norm_multihorizon_score": 0.38,
            "norm_annual_late_year_rmse": 0.18,
            "norm_annual_late_year_warm_bias": 0.10,
            "norm_late_year_te_minus_ta": 0.06,
            "norm_resid_autocorr_full": 0.07,
            "norm_abs_bias_full": 0.04,
            "norm_wall_flux_rmse_full": 0.06,
            "norm_offset_reliance": 0.03,
            "norm_control_energy_share": 0.03,
            "norm_ua_env_abs_err": 0.01,
            "norm_ua_shared_abs_err": 0.01,
            "norm_env_tau_cap_excess": 0.02,
            "norm_tm_shift_shortfall": 0.02,
            "norm_local_rmse": 0.05,
        }
        scores: list[float] = []
        for _, row in out.iterrows():
            weighted_sum = 0.0
            weight_total = 0.0
            for col, weight in components.items():
                value = safe_float(row.get(col, np.nan), np.nan)
                if not np.isfinite(value):
                    continue
                weighted_sum += weight * value
                weight_total += weight
            scores.append(float(weighted_sum / weight_total) if weight_total > 0 else np.nan)
        return pd.Series(scores, index=df.index, dtype=float)


@dataclass
class ExperimentDefinition:
    cycle_index: int
    name: str
    model: str
    phase: str
    family: str
    purpose: str
    lane: str
    intent: str
    matrix_order: int
    bounds: dict[str, tuple[float, float]]
    n_starts: int
    enabled: bool = True
    n_starts_override: int | None = None
    maxiter_stage1: int = 140
    maxiter_stage2: int = 180
    use_solar_split: bool = False
    use_qint_split: bool = False
    use_q_bg_air: bool = False
    nonlinear_solar_mode: str = "none"
    fixed_params_by_model: dict[str, dict[str, float]] = field(default_factory=dict)
    fixed_params_global: dict[str, float] = field(default_factory=dict)
    warm_start_seed_params: dict[str, float] = field(default_factory=dict)
    hypothesis_tags: list[str] = field(default_factory=list)
    structure_flags: list[str] = field(default_factory=list)
    structure_id: str = ""
    tied_params: list[str] = field(default_factory=list)
    transformed_params: list[str] = field(default_factory=list)
    objective_weights: dict[str, float] = field(default_factory=dict)
    source_history_ids: list[str] = field(default_factory=list)
    explanation: str = ""
    source_config: str = ""
    source_start: int | None = None
    novelty_score: float = np.nan
    history_match_id: str = ""
    duplicate_rejection_reason: str = ""
    duplicate_of: str = ""
    seed_order: int | None = None
    q0_bounds: tuple[float, float] | None = None
    tau_solar_h_bounds: tuple[float, float] | None = None
    sensor_lag_steps: int | None = None
    solar_input_shift_steps: int | None = None
    qint_input_shift_steps: int | None = None
    hvac_lag_h: float | None = None
    research_branch: str = DEFAULT_RESEARCH_BRANCH
    control_cfg: dict[str, Any] = field(default_factory=dict)

    def free_params(self) -> list[str]:
        fixed = set(self.fixed_params_global.keys())
        fixed.update(self.fixed_params_by_model.get(self.model, {}).keys())
        return [k for k in self.bounds.keys() if k not in fixed]

    def fixed_params(self) -> list[str]:
        fixed = set(self.fixed_params_global.keys())
        fixed.update(self.fixed_params_by_model.get(self.model, {}).keys())
        return sorted(fixed)

    def signature_payload(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "free_params": sorted(self.free_params()),
            "fixed_params": self.fixed_params(),
            "bounds": {k: [float(v[0]), float(v[1])] for k, v in sorted(self.bounds.items())},
            "phase": self.phase,
            "family": self.family,
            "intent": self.intent,
            "use_solar_split": self.use_solar_split,
            "use_qint_split": self.use_qint_split,
            "use_q_bg_air": self.use_q_bg_air,
            "nonlinear_solar_mode": self.nonlinear_solar_mode,
            "structure_id": self.structure_id,
            "tied_params": sorted(self.tied_params),
            "transformed_params": sorted(self.transformed_params),
            "objective_weights": self.objective_weights,
            "sensor_lag_steps": self.sensor_lag_steps,
            "solar_input_shift_steps": self.solar_input_shift_steps,
            "qint_input_shift_steps": self.qint_input_shift_steps,
            "hvac_lag_h": self.hvac_lag_h,
            "research_branch": self.research_branch,
            "control_cfg": deepcopy(self.control_cfg),
            "maxiter_stage1": self.maxiter_stage1,
            "maxiter_stage2": self.maxiter_stage2,
            "n_starts": self.n_starts_override if self.n_starts_override is not None else self.n_starts,
        }

    def signature_id(self) -> str:
        payload = json_dumps(self.signature_payload()).encode("utf-8")
        return hashlib.sha1(payload).hexdigest()[:16]

    def to_config_row(self) -> dict[str, Any]:
        row = {
            "cycle_index": self.cycle_index,
            "matrix_order": self.matrix_order,
            "phase": self.phase,
            "lane": self.lane,
            "model": self.model,
            "enabled": self.enabled,
            "name": self.name,
            "family": self.family,
            "purpose": self.purpose,
            "intent": self.intent,
            "core_free_params": ", ".join(self.free_params()),
            "actual_free_params": ", ".join(self.free_params()),
            "fixed_params": ", ".join(self.fixed_params()),
            "n_starts": self.n_starts,
            "n_starts_override": self.n_starts_override,
            "maxiter_stage1": self.maxiter_stage1,
            "maxiter_stage2": self.maxiter_stage2,
            "source_config": self.source_config,
            "source_start_for_zoom": self.source_start,
            "use_solar_split": self.use_solar_split,
            "use_qint_split": self.use_qint_split,
            "use_q_bg_air": self.use_q_bg_air,
            "nonlinear_solar_mode": self.nonlinear_solar_mode,
            "bounds_summary": json_dumps({k: [float(v[0]), float(v[1])] for k, v in self.bounds.items()}),
            "hypothesis_tags": "|".join(self.hypothesis_tags),
            "structure_flags": "|".join(self.structure_flags),
            "structure_id": self.structure_id,
            "tied_params": "|".join(self.tied_params),
            "transformed_params": "|".join(self.transformed_params),
            "objective_weights": json_dumps(self.objective_weights),
            "source_history_ids": "|".join(self.source_history_ids),
            "explanation": self.explanation,
            "novelty_score": self.novelty_score,
            "history_match_id": self.history_match_id,
            "signature_id": self.signature_id(),
            "sensor_lag_steps": self.sensor_lag_steps,
            "solar_input_shift_steps": self.solar_input_shift_steps,
            "qint_input_shift_steps": self.qint_input_shift_steps,
            "hvac_lag_h": self.hvac_lag_h,
            "research_branch": self.research_branch,
            "control_stage": str(self.control_cfg.get("control_stage", "")),
            "control_variant": str(self.control_cfg.get("variant_name", "")),
            "control_use_embedded_pi": bool(self.control_cfg.get("use_embedded_pi", False)),
            "control_cfg": json_dumps(self.control_cfg),
        }
        row.update(export_control_schedule_fields(self.control_cfg))
        return row

    def to_runner_cfg(self) -> dict[str, Any]:
        cfg = {
            "name": self.name,
            "phase": self.phase,
            "lane": self.lane,
            "family": self.family,
            "purpose": self.purpose,
            "intent": self.intent,
            "matrix_order": self.matrix_order,
            "seed_order": self.seed_order if self.seed_order is not None else self.matrix_order,
            "model": self.model,
            "free_params": self.free_params(),
            "fixed_params": self.fixed_params(),
            "use_solar_split": self.use_solar_split,
            "use_qint_split": self.use_qint_split,
            "use_q_bg_air": self.use_q_bg_air,
            "nonlinear_solar_mode": self.nonlinear_solar_mode,
            "extra_bounds": deepcopy(self.bounds),
            "bounds_summary": deepcopy(self.bounds),
            "n_starts": self.n_starts,
            "n_starts_override": self.n_starts_override,
            "maxiter_stage1": self.maxiter_stage1,
            "maxiter_stage2": self.maxiter_stage2,
            "fixed_params_global": deepcopy(self.fixed_params_global),
            "fixed_params_by_model": deepcopy(self.fixed_params_by_model),
            "warm_start_seed_params": deepcopy(self.warm_start_seed_params),
            "source_config_for_zoom": self.source_config,
            "source_start_for_zoom": self.source_start,
            "auto_generated": True,
            "hypothesis_tags": deepcopy(self.hypothesis_tags),
            "structure_flags": deepcopy(self.structure_flags),
            "structure_id": self.structure_id,
            "tied_params": deepcopy(self.tied_params),
            "transformed_params": deepcopy(self.transformed_params),
            "objective_weights": deepcopy(self.objective_weights),
            "source_history_ids": deepcopy(self.source_history_ids),
            "explanation": self.explanation,
            "cycle_index": self.cycle_index,
            "novelty_score": self.novelty_score,
            "history_match_id": self.history_match_id,
            "signature_id": self.signature_id(),
            "sensor_lag_steps": self.sensor_lag_steps,
            "solar_input_shift_steps": self.solar_input_shift_steps,
            "qint_input_shift_steps": self.qint_input_shift_steps,
            "hvac_lag_h": self.hvac_lag_h,
            "research_branch": self.research_branch,
            "control_cfg": deepcopy(self.control_cfg),
        }
        if self.q0_bounds is not None:
            cfg["q0_bounds"] = tuple(self.q0_bounds)
        if self.tau_solar_h_bounds is not None:
            cfg["tau_solar_h_bounds"] = tuple(self.tau_solar_h_bounds)
        return cfg


class StateStore:
    def __init__(self, logger: logging.Logger):
        self.logger = logger

    def load_loop_state(self) -> dict[str, Any]:
        return read_json(
            LOOP_STATE_JSON,
            {
                "created_at": utc_now_iso(),
                "updated_at": utc_now_iso(),
                "current_cycle": 0,
                "status": "initialized",
                "target_met": False,
                "termination_reason": "",
            },
        )

    def save_loop_state(self, state: dict[str, Any]) -> None:
        state = deepcopy(state)
        state["updated_at"] = utc_now_iso()
        write_json(LOOP_STATE_JSON, state)

    def load_run_queue(self) -> list[dict[str, Any]]:
        return read_json(RUN_QUEUE_JSON, [])

    def save_run_queue(self, queue: list[dict[str, Any]]) -> None:
        write_json(RUN_QUEUE_JSON, queue)

    def save_current_best(self, row: dict[str, Any]) -> None:
        write_json(CURRENT_BEST_JSON, row)

    def append_experiment_registry(self, records: list[dict[str, Any]]) -> pd.DataFrame:
        existing = read_csv_safe(EXPERIMENT_REGISTRY_CSV)
        incoming = pd.DataFrame(records)
        df = pd.concat([existing, incoming], ignore_index=True) if len(existing) else incoming
        if len(df):
            subset = [c for c in ["cycle_index", "name", "model", "signature_id"] if c in df.columns]
            df = df.drop_duplicates(subset=subset, keep="last")
        write_df(EXPERIMENT_REGISTRY_CSV, df)
        return df


class HistoryIndexer:
    def __init__(self, logger: logging.Logger, combined_loader: CombinedHistoryLoader, objective_designer: ObjectiveDesigner):
        self.logger = logger
        self.combined_loader = combined_loader
        self.objective_designer = objective_designer
        self.matrix_lookup: dict[tuple[str, str, str], dict[str, Any]] = {}

    def build_or_load(self, rebuild: bool) -> dict[str, pd.DataFrame]:
        combined_frames = self.combined_loader.load()
        if (
            (not rebuild)
            and HISTORY_INDEX_CSV.exists()
            and HISTORY_PARAM_SPACE_CSV.exists()
            and HISTORY_HYPOTHESIS_CSV.exists()
            and HISTORY_DEDUP_CSV.exists()
        ):
            self.logger.info("Loading cached history index from %s", HISTORY_INDEX_CSV)
            payload = {
                "history_index": read_csv_safe(HISTORY_INDEX_CSV),
                "parameter_space": read_csv_safe(HISTORY_PARAM_SPACE_CSV),
                "hypothesis_registry": read_csv_safe(HISTORY_HYPOTHESIS_CSV),
                "dedup_registry": read_csv_safe(HISTORY_DEDUP_CSV),
            }
            payload.update(combined_frames)
            return payload

        file_records: list[dict[str, Any]] = []
        raw_config_records: list[dict[str, Any]] = []
        hypothesis_records: list[dict[str, Any]] = []

        all_paths: list[Path] = []
        for root in HISTORY_ROOTS:
            if not root.exists():
                continue
            for path in root.rglob("*"):
                if path.is_file():
                    low_path = str(path).lower()
                    if any(
                        token in low_path
                        for token in [
                            "/multi-horizon validation experiment/",
                            "/combined multi-horizon validation experiment/",
                        ]
                    ):
                        continue
                    if " copy" in path.name.lower() or "_multihorizon" in path.name.lower():
                        continue
                    source_type = infer_source_type(path)
                    if source_type in {
                        "master_summary",
                        "results_final",
                        "results_stage1",
                        "ranking",
                        "best_run_report",
                        "stage_progression_summary",
                        "experiment_matrix",
                        "notebook",
                        "script",
                        "html",
                        "json",
                        "yaml",
                    }:
                        all_paths.append(path)
        all_paths = sorted(set(all_paths))
        self.logger.info("Scanning %d historical sources", len(all_paths))

        for path in all_paths:
            source_type = infer_source_type(path)
            family = infer_experiment_family(path)
            rel_path = str(path.relative_to(ROOT))
            record = {
                "source_path": str(path),
                "relative_path": rel_path,
                "source_type": source_type,
                "experiment_family": family,
                "size_bytes": path.stat().st_size,
                "modified_at": datetime.fromtimestamp(path.stat().st_mtime).astimezone().isoformat(timespec="seconds"),
                "parsed_rows": np.nan,
                "parsed_final_rows": np.nan,
                "best_rmse_test": np.nan,
                "best_abs_corr_qsolar": np.nan,
                "best_day_amp_ratio": np.nan,
                "model_mentions": "",
                "config_mentions": "",
                "hypothesis_tags": "",
            }

            if source_type == "experiment_matrix":
                df = read_csv_safe(path)
                record["parsed_rows"] = len(df)
                tags = infer_tags_from_text(df.to_string(max_rows=min(50, len(df))) if len(df) else path.name)
                record["hypothesis_tags"] = "|".join(tags)
                file_records.append(record)
                self._register_matrix(df, family, path)
                continue

            if source_type in {"master_summary", "results_final", "results_stage1"}:
                df = read_csv_safe(path)
                record["parsed_rows"] = len(df)
                final_rows = self._final_rows(df)
                record["parsed_final_rows"] = len(final_rows)
                if len(final_rows):
                    if "rmse_test" in final_rows.columns:
                        record["best_rmse_test"] = safe_float(final_rows["rmse_test"].min())
                    if "abs_corr_qsolar" in final_rows.columns:
                        record["best_abs_corr_qsolar"] = safe_float(final_rows["abs_corr_qsolar"].min())
                    if "daily_amp_ratio_mean_test" in final_rows.columns:
                        amp_err = (pd.to_numeric(final_rows["daily_amp_ratio_mean_test"], errors="coerce") - 1.0).abs()
                        record["best_day_amp_ratio"] = safe_float(amp_err.min())
                tags = infer_tags_from_text(df.head(50).to_string() if len(df) else path.name)
                models = []
                configs = []
                if "model" in df.columns:
                    models = dedupe_strings(df["model"].dropna().astype(str).tolist())
                if "config_name" in df.columns:
                    configs = dedupe_strings(df["config_name"].dropna().astype(str).tolist())
                record["model_mentions"] = "|".join(models)
                record["config_mentions"] = "|".join(configs)
                record["hypothesis_tags"] = "|".join(dedupe_strings(tags))
                file_records.append(record)
                raw_config_records.extend(self._extract_config_records(df, family, path))
                continue

            if source_type in {"ranking", "best_run_report", "stage_progression_summary", "csv"}:
                df = read_csv_safe(path)
                record["parsed_rows"] = len(df)
                tags = infer_tags_from_text(df.head(20).to_string() if len(df) else path.name)
                record["hypothesis_tags"] = "|".join(tags)
                file_records.append(record)
                continue

            if source_type in {"notebook", "script", "html", "json", "yaml"}:
                text = self._read_limited_text(path)
                tags = infer_tags_from_text(text or path.name)
                models = [m for m in ["A_5state", "B_6state", "C_6state_lag"] if m in (text or "")]
                record["model_mentions"] = "|".join(models)
                record["hypothesis_tags"] = "|".join(tags)
                file_records.append(record)
                hypothesis_records.extend(self._extract_hypothesis_records_from_text(path, family, text))
                continue

            file_records.append(record)

        file_df = pd.DataFrame(file_records).sort_values(["experiment_family", "source_type", "relative_path"]).reset_index(drop=True)
        raw_config_df = pd.DataFrame(raw_config_records)
        if len(raw_config_df):
            raw_config_df = self._deduplicate_config_records(raw_config_df)
        config_df = self._build_primary_parameter_space(combined_frames["combined_history"], raw_config_df)
        if len(config_df):
            config_df = self._deduplicate_config_records(config_df)
            hypothesis_df = self._build_hypothesis_registry(config_df, hypothesis_records)
            dedup_df = self._build_history_dedup_registry(config_df, combined_frames["dedup_registry"])
        else:
            hypothesis_df = pd.DataFrame(hypothesis_records)
            dedup_df = combined_frames["dedup_registry"].copy()

        write_df(HISTORY_INDEX_CSV, file_df)
        write_df(HISTORY_PARAM_SPACE_CSV, config_df)
        write_df(HISTORY_HYPOTHESIS_CSV, hypothesis_df)
        write_df(HISTORY_DEDUP_CSV, dedup_df)
        self._write_history_summary(file_df, config_df, hypothesis_df)
        payload = {
            "history_index": file_df,
            "parameter_space": config_df,
            "hypothesis_registry": hypothesis_df,
            "dedup_registry": dedup_df,
        }
        payload.update(combined_frames)
        return payload

    def _read_limited_text(self, path: Path) -> str:
        try:
            if path.suffix == ".ipynb":
                raw = path.read_text()
                if len(raw) > MAX_NOTEBOOK_TEXT_CHARS:
                    raw = raw[:MAX_NOTEBOOK_TEXT_CHARS]
                return raw
            raw = path.read_text(errors="ignore")
            if len(raw) > MAX_SCRIPT_TEXT_CHARS:
                raw = raw[:MAX_SCRIPT_TEXT_CHARS]
            return raw
        except Exception:
            return ""

    def _final_rows(self, df: pd.DataFrame) -> pd.DataFrame:
        if len(df) == 0:
            return df
        if "is_final_run" in df.columns:
            mask = df["is_final_run"].astype(str).str.lower().isin({"true", "1"})
            out = df[mask].copy()
            if len(out):
                return out
        if "row_type" in df.columns:
            out = df[df["row_type"].astype(str).str.lower() == "final"].copy()
            if len(out):
                return out
        return df.copy()

    def _register_matrix(self, df: pd.DataFrame, family: str, path: Path) -> None:
        if len(df) == 0:
            return
        for _, row in df.iterrows():
            config_name = str(row.get("name", row.get("config_name", ""))).strip()
            if not config_name:
                continue
            model = str(row.get("model", "")).strip() or "any"
            key = (family, config_name, model)
            self.matrix_lookup[key] = row.to_dict()
            if model != "any":
                self.matrix_lookup[(family, config_name, "any")] = row.to_dict()

    def _extract_config_records(self, df: pd.DataFrame, family: str, path: Path) -> list[dict[str, Any]]:
        final_rows = self._final_rows(df)
        records: list[dict[str, Any]] = []
        if len(final_rows) == 0:
            return records
        group_cols = [c for c in ["config_name", "model", "phase", "lane"] if c in final_rows.columns]
        if "config_name" not in group_cols or "model" not in group_cols:
            return records
        for group_values, grp in final_rows.groupby(["config_name", "model"], dropna=False):
            config_name, model = group_values
            grp = grp.copy()
            sort_cols = [c for c in ["rmse_test", "abs_corr_qsolar", "daily_amp_ratio_mean_test"] if c in grp.columns]
            if sort_cols:
                grp = grp.sort_values(sort_cols, na_position="last")
            best = grp.iloc[0]
            matrix_row = (
                self.matrix_lookup.get((family, str(config_name), str(model)))
                or self.matrix_lookup.get((family, str(config_name), "any"))
                or {}
            )
            bounds_summary = parse_jsonish_dict(matrix_row.get("bounds_summary", {}))
            free_params = listify_maybe(matrix_row.get("actual_free_params", matrix_row.get("core_free_params", "")))
            fixed_params = listify_maybe(matrix_row.get("fixed_params", ""))
            if not free_params:
                free_params = [
                    c[2:]
                    for c in grp.columns
                    if c.startswith("p_") and grp[c].notna().any()
                ]
            hypothesis_tags = dedupe_strings(
                listify_maybe(matrix_row.get("hypothesis_tags", ""))
                + infer_tags_from_text(f"{config_name} {matrix_row.get('purpose', '')} {path.name}")
            )
            signature_payload = {
                "model": str(model),
                "free_params": sorted(free_params),
                "fixed_params": sorted(fixed_params),
                "bounds_summary": bounds_summary,
                "phase": best.get("phase", ""),
                "lane": best.get("lane", ""),
                "run_mode": best.get("run_mode", ""),
                "window_mode": best.get("window_mode", ""),
                "n_starts": safe_float(best.get("n_starts_used", matrix_row.get("n_starts", np.nan))),
                "solar_split_enabled": bool(best.get("solar_split_enabled", False)),
                "qint_split_enabled": bool(best.get("qint_split_enabled", False)),
                "nonlinear_solar_mode": best.get("nonlinear_solar_mode", matrix_row.get("nonlinear_solar_mode", "none")),
            }
            signature_id = hashlib.sha1(json_dumps(signature_payload).encode("utf-8")).hexdigest()[:16]
            record = {
                "history_record_id": f"{family}:{slugify(config_name)}:{slugify(model)}:{signature_id}",
                "signature_id": signature_id,
                "source_path": str(path),
                "source_type": infer_source_type(path),
                "experiment_family": family,
                "phase": best.get("phase", ""),
                "lane": best.get("lane", ""),
                "model_name": str(model),
                "config_name": str(config_name),
                "purpose": matrix_row.get("purpose", best.get("config_description", "")),
                "free_params": "|".join(sorted(free_params)),
                "fixed_params": "|".join(sorted(fixed_params)),
                "bounds_signature": json_dumps(bounds_summary),
                "bounds_summary": json_dumps(bounds_summary),
                "n_starts": safe_float(best.get("n_starts_used", matrix_row.get("n_starts", np.nan))),
                "stage_settings": json_dumps(
                    {
                        "run_mode": best.get("run_mode", ""),
                        "window_mode": best.get("window_mode", ""),
                        "n_days": best.get("n_days", np.nan),
                        "train_frac": best.get("train_frac", np.nan),
                    }
                ),
                "best_rmse_test": safe_float(best.get("rmse_test")),
                "best_rmse_train": safe_float(best.get("rmse_train")),
                "best_abs_corr_qsolar": safe_float(best.get("abs_corr_qsolar")),
                "best_day_amp_ratio_error": safe_float(abs(safe_float(best.get("daily_amp_ratio_mean_test")) - 1.0)),
                "best_day_amp_ratio": safe_float(best.get("daily_amp_ratio_mean_test")),
                "best_osc_test_ms2_norm": safe_float(best.get("osc_test_ms2_norm")),
                "best_tau_min_ratio": safe_float(best.get("tau_min_ratio")),
                "admissible": bool(best.get("admissible", False)),
                "solar_split_enabled": bool(best.get("solar_split_enabled", False)),
                "qint_split_enabled": bool(best.get("qint_split_enabled", False)),
                "nonlinear_solar_mode": best.get("nonlinear_solar_mode", "none"),
                "oa_unlocked": bool(("gamma_oa" in free_params) or ("gamma_infil" in free_params)),
                "oa_locked": not (("gamma_oa" in free_params) or ("gamma_infil" in free_params)),
                "hypothesis_tags": "|".join(hypothesis_tags),
                "dead_or_alive": "unknown",
                "p_q0": safe_float(best.get("p_q0", best.get("q0_fit", np.nan))),
                "p_q_bg_air": safe_float(best.get("p_q_bg_air", best.get("q_bg_air_fit", np.nan))),
                "p_Ci": safe_float(best.get("p_Ci", np.nan)),
                "p_Cm": safe_float(best.get("p_Cm", np.nan)),
                "p_Rmi": safe_float(best.get("p_Rmi", np.nan)),
                "p_Rsm": safe_float(best.get("p_Rsm", np.nan)),
                "p_tau_solar_h": safe_float(best.get("p_tau_solar_h", np.nan)),
                "p_f_solar_air": safe_float(best.get("p_f_solar_air", np.nan)),
                "p_f_qint_air": safe_float(best.get("p_f_qint_air", np.nan)),
                "bounds_hit_flags": self._infer_bounds_hit_flags(best, bounds_summary),
            }
            records.append(record)
        return records

    def _build_primary_parameter_space(self, combined_df: pd.DataFrame, raw_config_df: pd.DataFrame) -> pd.DataFrame:
        records: list[dict[str, Any]] = []
        represented_sources = set()
        if len(combined_df):
            represented_sources = set(combined_df.get("history_source_master_csv", pd.Series(dtype=object)).dropna().astype(str).tolist())
            final_mask = is_final_row(combined_df)
            success_mask = combined_df.get("multihorizon_eval_status", pd.Series(index=combined_df.index, dtype=object)).astype(str).eq("success")
            canonical_mask = ~combined_df.get("is_exact_duplicate", pd.Series(False, index=combined_df.index)).astype(str).str.lower().isin({"true", "1"})
            primary_rows = combined_df[final_mask & success_mask & canonical_mask].copy()
            if len(primary_rows):
                primary_rows = self.objective_designer.score_frame(primary_rows)
            for _, row in primary_rows.iterrows():
                family = str(row.get("history_source_family", infer_experiment_family(Path(str(row.get("history_source_master_csv", "")))))).strip() or "unknown"
                config_name = str(row.get("config_name", "")).strip()
                model = str(row.get("model", "")).strip()
                matrix_row = (
                    self.matrix_lookup.get((family, config_name, model))
                    or self.matrix_lookup.get((family, config_name, "any"))
                    or {}
                )
                bounds_summary = parse_jsonish_dict(matrix_row.get("bounds_summary", {}))
                free_params = listify_maybe(matrix_row.get("actual_free_params", matrix_row.get("core_free_params", "")))
                if not free_params:
                    free_params = self._infer_free_params_from_row(row)
                fixed_params = listify_maybe(matrix_row.get("fixed_params", ""))
                hypothesis_tags = dedupe_strings(
                    listify_maybe(matrix_row.get("hypothesis_tags", ""))
                    + infer_tags_from_text(
                        " ".join(
                            [
                                config_name,
                                str(row.get("config_description", "")),
                                str(row.get("lane", "")),
                                str(row.get("phase", "")),
                                model,
                                family,
                            ]
                        )
                    )
                )
                if bool(row.get("solar_split_enabled", False)):
                    hypothesis_tags.append("solar_split")
                if bool(row.get("qint_split_enabled", False)):
                    hypothesis_tags.append("qint_split")
                if pd.notna(row.get("p_q_bg_air", np.nan)):
                    hypothesis_tags.append("q_bg_air")
                if str(row.get("nonlinear_solar_mode", "none")).strip().lower() not in {"", "none", "nan"}:
                    hypothesis_tags.append("nonlinear_solar")
                if not ({"gamma_oa", "gamma_infil"} & set(free_params)):
                    hypothesis_tags.append("oa_locked")
                else:
                    hypothesis_tags.append("oa_unlocked")
                objective_weights = self.objective_designer.default_objective_weights()
                signature_payload = {
                    "model": model,
                    "free_params": sorted(free_params),
                    "fixed_params": sorted(fixed_params),
                    "bounds_summary": bounds_summary,
                    "structure_flags": sorted(dedupe_strings(hypothesis_tags)),
                    "objective_weights": objective_weights,
                    "phase": row.get("phase", ""),
                    "lane": row.get("lane", ""),
                }
                signature_id = hashlib.sha1(json_dumps(signature_payload).encode("utf-8")).hexdigest()[:16]
                record = {
                    "history_record_id": f"combined:{int(row.get('combined_row_index', -1))}:{signature_id}",
                    "signature_id": signature_id,
                    "source_path": str(row.get("history_source_master_csv", "")),
                    "source_type": "combined_multihorizon_final",
                    "experiment_family": family,
                    "phase": row.get("phase", ""),
                    "lane": row.get("lane", ""),
                    "model_name": model,
                    "config_name": config_name,
                    "purpose": matrix_row.get("purpose", row.get("config_description", "")),
                    "free_params": "|".join(sorted(free_params)),
                    "fixed_params": "|".join(sorted(fixed_params)),
                    "bounds_signature": json_dumps(bounds_summary),
                    "bounds_summary": json_dumps(bounds_summary),
                    "n_starts": safe_float(row.get("n_starts_used", matrix_row.get("n_starts", np.nan))),
                    "stage_settings": json_dumps(
                        {
                            "run_mode": row.get("run_mode", ""),
                            "window_mode": row.get("window_mode", ""),
                            "n_days": row.get("n_days", np.nan),
                            "train_frac": row.get("train_frac", np.nan),
                        }
                    ),
                    "best_rmse_test": safe_float(row.get("rmse_test")),
                    "best_rmse_train": safe_float(row.get("rmse_train")),
                    "best_abs_corr_qsolar": safe_float(row.get("abs_corr_qsolar")),
                    "best_day_amp_ratio_error": safe_float(abs(safe_float(row.get("daily_amp_ratio_mean_test")) - 1.0)),
                    "best_day_amp_ratio": safe_float(row.get("daily_amp_ratio_mean_test")),
                    "best_osc_test_ms2_norm": safe_float(row.get("osc_test_ms2_norm")),
                    "best_tau_min_ratio": safe_float(row.get("tau_min_ratio")),
                    "admissible": bool(row.get("admissible", False)),
                    "solar_split_enabled": bool(row.get("solar_split_enabled", False)),
                    "qint_split_enabled": bool(row.get("qint_split_enabled", False)),
                    "nonlinear_solar_mode": row.get("nonlinear_solar_mode", "none"),
                    "oa_unlocked": bool(("gamma_oa" in free_params) or ("gamma_infil" in free_params)),
                    "oa_locked": not (("gamma_oa" in free_params) or ("gamma_infil" in free_params)),
                    "hypothesis_tags": "|".join(dedupe_strings(hypothesis_tags)),
                    "dead_or_alive": "unknown",
                    "source_priority": "combined_multihorizon_primary",
                    "combined_row_index": int(row.get("combined_row_index", -1)),
                    "history_source_row_index": safe_float(row.get("history_source_row_index", np.nan)),
                    "exact_dedup_group_size": safe_float(row.get("exact_dedup_group_size", np.nan)),
                    "canonical_combined_row_index": safe_float(row.get("canonical_combined_row_index", np.nan)),
                    "multihorizon_score": safe_float(row.get("multihorizon_score", np.nan)),
                    "rmse_test_14d": safe_float(row.get("rmse_test_14d", np.nan)),
                    "rmse_test_30d": safe_float(row.get("rmse_test_30d", np.nan)),
                    "rmse_test_90d": safe_float(row.get("rmse_test_90d", np.nan)),
                    "rmse_test_365d": safe_float(row.get("rmse_test_365d", np.nan)),
                    "rmse_full_replay": safe_float(row.get("rmse_full_replay", np.nan)),
                    "daily_amp_ratio_mean_test_30d": safe_float(row.get("daily_amp_ratio_mean_test_30d", np.nan)),
                    "daily_amp_ratio_mean_test_90d": safe_float(row.get("daily_amp_ratio_mean_test_90d", np.nan)),
                    "daily_amp_ratio_mean_test_365d": safe_float(row.get("daily_amp_ratio_mean_test_365d", np.nan)),
                    "daily_amp_ratio_mean_full_replay": safe_float(row.get("daily_amp_ratio_mean_full_replay", np.nan)),
                    "abs_corr_qsolar_test_90d": safe_float(row.get("abs_corr_qsolar_test_90d", np.nan)),
                    "abs_corr_qsolar_full_replay": safe_float(row.get("abs_corr_qsolar_full_replay", np.nan)),
                    "abs_corr_qsolar_long_proxy": safe_float(row.get("abs_corr_qsolar_long_proxy", np.nan)),
                    "max_30d_rmse_test_rolling": safe_float(row.get("max_30d_rmse_test_rolling", np.nan)),
                    "p95_30d_rmse_test_rolling": safe_float(row.get("p95_30d_rmse_test_rolling", np.nan)),
                    "max_30d_amp_ratio_rolling": safe_float(row.get("max_30d_amp_ratio_rolling", np.nan)),
                    "p95_30d_amp_ratio_rolling": safe_float(row.get("p95_30d_amp_ratio_rolling", np.nan)),
                    "rolling_penalty": safe_float(row.get("rolling_penalty", np.nan)),
                    "local_to_global_rmse_gap": safe_float(row.get("rmse_full_replay", np.nan) - row.get("rmse_test_30d", np.nan)),
                    "objective_weights": json_dumps(objective_weights),
                    "structure_flags": "|".join(dedupe_strings(hypothesis_tags)),
                    "bounds_hit_flags": self._infer_bounds_hit_flags(row, bounds_summary),
                }
                for col in [c for c in row.index if str(c).startswith("p_")]:
                    record[col] = safe_float(row.get(col, np.nan))
                records.append(record)

        if len(raw_config_df):
            raw_fallback = raw_config_df.copy()
            if represented_sources:
                raw_fallback = raw_fallback[~raw_fallback["source_path"].astype(str).isin(represented_sources)].copy()
            if len(raw_fallback):
                raw_fallback["source_priority"] = "raw_fallback"
                if "multihorizon_score" not in raw_fallback.columns:
                    raw_fallback["multihorizon_score"] = np.nan
                if "objective_weights" not in raw_fallback.columns:
                    raw_fallback["objective_weights"] = json_dumps(self.objective_designer.default_objective_weights())
                if "structure_flags" not in raw_fallback.columns:
                    raw_fallback["structure_flags"] = raw_fallback.get("hypothesis_tags", "")
                records.extend(raw_fallback.to_dict("records"))
        return pd.DataFrame(records)

    def _infer_free_params_from_row(self, row: pd.Series) -> list[str]:
        candidate_params = [c[2:] for c in row.index if str(c).startswith("p_") and pd.notna(row[c])]
        free_params: list[str] = []
        for key in candidate_params:
            if key in {"Cs", "Rsi"} and str(row.get("model", "")).strip() in {"B_6state", "C_6state_lag"}:
                continue
            if key in {"f_solar_air"} and not bool(row.get("solar_split_enabled", False)):
                continue
            if key in {"f_qint_air"} and not bool(row.get("qint_split_enabled", False)):
                continue
            if key in {"solar_knee_w", "solar_high_gain"} and str(row.get("nonlinear_solar_mode", "none")).strip().lower() in {"", "none", "nan"}:
                continue
            if key == "q_bg_air" and pd.isna(row.get("p_q_bg_air", np.nan)):
                continue
            free_params.append(key)
        return sorted(dedupe_strings(free_params))

    def _infer_bounds_hit_flags(self, row: pd.Series, bounds_summary: dict[str, Any]) -> str:
        hits = []
        for key, bounds in bounds_summary.items():
            if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
                continue
            value = safe_float(row.get(f"p_{key}", np.nan))
            lo = safe_float(bounds[0])
            hi = safe_float(bounds[1])
            if not np.isfinite(value) or not np.isfinite(lo) or not np.isfinite(hi):
                continue
            span = max(1e-12, hi - lo)
            if abs(value - lo) <= 0.05 * span:
                hits.append(f"{key}:low")
            if abs(value - hi) <= 0.05 * span:
                hits.append(f"{key}:high")
        return "|".join(hits)

    def _extract_hypothesis_records_from_text(self, path: Path, family: str, text: str) -> list[dict[str, Any]]:
        tags = infer_tags_from_text(text)
        records = []
        for tag in tags:
            records.append(
                {
                    "source_path": str(path),
                    "experiment_family": family,
                    "hypothesis_tag": tag,
                    "evidence_type": infer_source_type(path),
                    "evidence_text": path.name,
                }
            )
        return records

    def _deduplicate_config_records(self, df: pd.DataFrame) -> pd.DataFrame:
        if len(df) == 0:
            return df
        df = df.copy()
        df = df.sort_values(["best_rmse_test", "best_abs_corr_qsolar"], na_position="last")
        df = df.drop_duplicates(subset=["history_record_id"], keep="first")
        return df.reset_index(drop=True)

    def _build_history_dedup_registry(self, df: pd.DataFrame, exact_dedup_df: pd.DataFrame | None = None) -> pd.DataFrame:
        if len(df) == 0:
            return exact_dedup_df.copy() if exact_dedup_df is not None else pd.DataFrame()
        rows = []
        records = df.to_dict("records")
        for i, rec in enumerate(records):
            dup_matches = []
            for j, other in enumerate(records):
                if i == j:
                    continue
                similarity = DeduplicationEngine.static_similarity_from_history_records(rec, other)
                if similarity >= DUPLICATE_SIMILARITY_THRESHOLD:
                    dup_matches.append((other["history_record_id"], similarity))
            dup_matches.sort(key=lambda x: x[1], reverse=True)
            rows.append(
                {
                    "history_record_id": rec["history_record_id"],
                    "signature_id": rec["signature_id"],
                    "duplicate_count": len(dup_matches),
                    "likely_duplicate_of": dup_matches[0][0] if dup_matches else "",
                    "best_similarity": dup_matches[0][1] if dup_matches else 0.0,
                    "exact_dedup_group_size": safe_float(rec.get("exact_dedup_group_size", np.nan)),
                    "canonical_combined_row_index": safe_float(rec.get("canonical_combined_row_index", np.nan)),
                }
            )
        dedup_df = pd.DataFrame(rows).sort_values(["duplicate_count", "best_similarity"], ascending=[False, False]).reset_index(drop=True)
        if exact_dedup_df is not None and len(exact_dedup_df):
            exact_cols = [
                c
                for c in [
                    "combined_row_index",
                    "exact_dedup_signature",
                    "exact_dedup_group_size",
                    "canonical_combined_row_index",
                    "is_exact_duplicate",
                ]
                if c in exact_dedup_df.columns
            ]
            if exact_cols and "combined_row_index" in dedup_df.columns:
                dedup_df = dedup_df.merge(exact_dedup_df[exact_cols], on="combined_row_index", how="left")
        return dedup_df

    def _build_hypothesis_registry(self, config_df: pd.DataFrame, text_records: list[dict[str, Any]]) -> pd.DataFrame:
        rows = []
        all_tags = set()
        for tags in config_df.get("hypothesis_tags", pd.Series(dtype=str)).fillna("").astype(str):
            all_tags.update(listify_maybe(tags))
        for rec in text_records:
            all_tags.add(rec["hypothesis_tag"])

        for tag in sorted(t for t in all_tags if t):
            pattern = rf"(?:^|\|){re.escape(tag)}(?:\||$)"
            matched = config_df[config_df["hypothesis_tags"].fillna("").astype(str).str.contains(pattern, regex=True)]
            rows.append(
                {
                    "hypothesis_tag": tag,
                    "n_config_records": len(matched),
                    "best_rmse_test": safe_float(matched["best_rmse_test"].min()) if len(matched) else np.nan,
                    "median_rmse_test": safe_float(matched["best_rmse_test"].median()) if len(matched) else np.nan,
                    "best_abs_corr_qsolar": safe_float(matched["best_abs_corr_qsolar"].min()) if len(matched) else np.nan,
                    "best_day_amp_ratio_error": safe_float(matched["best_day_amp_ratio_error"].min()) if len(matched) else np.nan,
                    "admissible_fraction": safe_float(pd.to_numeric(matched["admissible"], errors="coerce").mean()) if len(matched) else np.nan,
                    "oa_locked_fraction": safe_float(pd.to_numeric(matched["oa_locked"], errors="coerce").mean()) if len(matched) else np.nan,
                    "alive_status": "unknown",
                    "evidence_sources": "|".join(dedupe_strings(matched["source_path"].astype(str).tolist()[:6])),
                }
            )
        return pd.DataFrame(rows).sort_values(["best_rmse_test", "hypothesis_tag"], na_position="last").reset_index(drop=True)

    def _write_history_summary(self, file_df: pd.DataFrame, config_df: pd.DataFrame, hypothesis_df: pd.DataFrame) -> None:
        family_counts = file_df["experiment_family"].value_counts().to_dict() if len(file_df) else {}
        model_counts = config_df["model_name"].value_counts().to_dict() if len(config_df) else {}
        best_rows = config_df.sort_values(["best_rmse_test", "best_abs_corr_qsolar"], na_position="last").head(12)
        combined_df = read_csv_safe(COMBINED_HISTORY_SNAPSHOT_CSV)
        combined_lines: list[str] = []
        if len(combined_df):
            final_mask = is_final_row(combined_df)
            success_mask = combined_df.get("multihorizon_eval_status", pd.Series(index=combined_df.index, dtype=object)).astype(str).eq("success")
            coverage = {}
            for days in MULTIHORIZON_WINDOW_DAYS:
                col = f"rmse_test_{days}d"
                if col in combined_df.columns:
                    coverage[col] = int(pd.to_numeric(combined_df[col], errors="coerce").notna().sum())
            coverage["rmse_full_replay"] = int(pd.to_numeric(combined_df.get("rmse_full_replay", np.nan), errors="coerce").notna().sum())
            combined_lines.extend(
                [
                    "## Combined Multihorizon Canonical Memory",
                    "",
                    f"- Primary combined rows: {len(combined_df)}",
                    f"- Primary combined final rows: {int(final_mask.sum())}",
                    f"- Primary combined successful replay rows: {int((final_mask & success_mask).sum())}",
                    f"- Primary combined source families: {json_dumps(combined_df.get('history_source_family', pd.Series(dtype=object)).value_counts().to_dict())}",
                    f"- Primary metric coverage: {json_dumps(coverage)}",
                    "",
                ]
            )
        lines = [
            "# History Summary",
            "",
            f"- Generated at: {utc_now_iso()}",
            f"- Historical files indexed: {len(file_df)}",
            f"- Historical config/model records: {len(config_df)}",
            f"- Experiment families seen: {json_dumps(family_counts)}",
            f"- Model counts: {json_dumps(model_counts)}",
            "",
        ] + combined_lines + [
            "## Best Historical Configs",
            "",
        ]
        if len(best_rows):
            cols = ["experiment_family", "config_name", "model_name", "best_rmse_test", "best_abs_corr_qsolar", "best_day_amp_ratio_error", "admissible"]
            lines.append(format_table_for_markdown(best_rows[cols]))
        else:
            lines.append("No historical config rows parsed.")
        lines.append("")
        lines.append("## Hypothesis Tags")
        lines.append("")
        if len(hypothesis_df):
            cols = ["hypothesis_tag", "n_config_records", "best_rmse_test", "best_abs_corr_qsolar"]
            lines.append(format_table_for_markdown(hypothesis_df.head(20)[cols]))
        else:
            lines.append("No hypothesis tags parsed.")
        HISTORY_SUMMARY_MD.write_text("\n".join(lines) + "\n")


class HistoryInterpreter:
    def __init__(self, logger: logging.Logger, objective_designer: ObjectiveDesigner):
        self.logger = logger
        self.objective_designer = objective_designer

    def interpret(self, history_frames: dict[str, pd.DataFrame], autonomous_candidates: pd.DataFrame | None = None) -> dict[str, Any]:
        config_df = history_frames["parameter_space"].copy()
        hypothesis_df = history_frames["hypothesis_registry"].copy()
        if autonomous_candidates is not None and len(autonomous_candidates):
            auto = autonomous_candidates.copy()
            if "model_name" not in auto.columns:
                auto["model_name"] = auto.get("model", "")
            if "experiment_family" not in auto.columns:
                auto["experiment_family"] = auto.get("family", auto.get("model", ""))
            config_df = pd.concat([config_df, auto], ignore_index=True, sort=False)

        if len(config_df) == 0:
            payload = {
                "generated_at": utc_now_iso(),
                "alive_families": [],
                "dead_families": [],
                "likely_bottlenecks": [],
                "confirmed_findings": [],
                "falsified_or_weak_findings": [],
                "best_overall": {},
            }
            write_json(LEARNED_CONCLUSIONS_JSON, payload)
            LEARNED_CONCLUSIONS_MD.write_text("# Learned Conclusions\n\nNo historical config records were available.\n")
            return payload

        scored = self.objective_designer.score_frame(config_df.copy())
        if "multihorizon_score" not in scored.columns:
            scored["multihorizon_score"] = np.nan
        if "rmse_long_proxy" not in scored.columns:
            scored["rmse_long_proxy"] = pd.to_numeric(scored.get("rmse_full_replay", np.nan), errors="coerce")
        if "abs_corr_qsolar_long_proxy" not in scored.columns:
            scored["abs_corr_qsolar_long_proxy"] = pd.to_numeric(scored.get("best_abs_corr_qsolar", np.nan), errors="coerce")
        if "best_day_amp_ratio_error" not in scored.columns:
            scored["best_day_amp_ratio_error"] = pd.to_numeric(scored.get("abs_amp_error", np.nan), errors="coerce")
        best = scored.sort_values(
            ["multihorizon_score", "rmse_long_proxy", "best_rmse_test", "best_abs_corr_qsolar"],
            na_position="last",
        ).iloc[0].to_dict()
        best_rmse = safe_float(best.get("best_rmse_test"))
        best_multihorizon = safe_float(best.get("multihorizon_score"))
        best_long = safe_float(best.get("rmse_long_proxy"))

        model_best = (
            scored.groupby("model_name", as_index=False)["multihorizon_score"]
            .min()
            .sort_values("multihorizon_score", na_position="last")
        )
        alive_families = []
        dead_families = []
        for _, row in model_best.iterrows():
            model = row["model_name"]
            score = safe_float(row["multihorizon_score"])
            if not np.isfinite(score):
                continue
            if score <= best_multihorizon + 0.10:
                alive_families.append(model)
            else:
                dead_families.append(model)

        findings: list[str] = []
        weak_findings: list[str] = []

        def best_score_for(mask: pd.Series) -> float:
            subset = scored[mask]
            return safe_float(subset["multihorizon_score"].min()) if len(subset) else np.nan

        c_split_mask = (scored["model_name"] == "C_6state_lag") & scored["solar_split_enabled"] & scored["qint_split_enabled"]
        c_split_best = best_score_for(c_split_mask)
        b_best = best_score_for(scored["model_name"] == "B_6state")
        a_best = best_score_for(scored["model_name"] == "A_5state")
        nonlinear_best = best_score_for(scored["nonlinear_solar_mode"].fillna("none") == "knee")
        oa_locked_best = best_score_for(scored["oa_locked"] == True)
        oa_unlocked_best = best_score_for(scored["oa_unlocked"] == True)
        slow_tau_best = best_score_for(scored["hypothesis_tags"].fillna("").str.contains("slow_tau"))
        qbg_best = best_score_for(scored["hypothesis_tags"].fillna("").str.contains("q_bg_air"))
        local_only_mask = (
            pd.to_numeric(scored.get("best_rmse_test", np.nan), errors="coerce") <= 0.60
        ) & (
            pd.to_numeric(scored.get("rmse_long_proxy", np.nan), errors="coerce")
            >= pd.to_numeric(scored.get("best_rmse_test", np.nan), errors="coerce") + 0.50
        )

        if np.isfinite(a_best) and np.isfinite(best_multihorizon) and a_best > best_multihorizon + 0.12:
            dead_families.append("A_5state")
            findings.append("A_5state is effectively ruled out as a lead family relative to the current best directions.")
        if np.isfinite(c_split_best) and np.isfinite(b_best) and c_split_best <= b_best + 0.05:
            findings.append("C_6state_lag with explicit solar and internal gain partitioning remains the strongest multi-horizon physics-direction family.")
        if np.isfinite(oa_locked_best) and np.isfinite(oa_unlocked_best):
            if oa_locked_best <= oa_unlocked_best - 0.02:
                findings.append("OA/infiltration unlocked configurations continue to underperform the locked variants on multi-horizon generalization, suggesting compensation freedom can hide structural misspecification.")
            else:
                weak_findings.append("OA lock vs unlock is not decisively separated by the current historical evidence alone.")
        if np.isfinite(nonlinear_best) and np.isfinite(best_multihorizon) and nonlinear_best > best_multihorizon + 0.03:
            weak_findings.append("Nonlinear solar mapping has been explored historically but has not been the main multi-horizon breakthrough so far.")
        if np.isfinite(slow_tau_best) and np.isfinite(best_multihorizon) and slow_tau_best > best_multihorizon + 0.03:
            weak_findings.append("Slower solar lag alone did not resolve the error floor once generalization is considered.")
        if int(local_only_mask.sum()) > 0:
            findings.append("Some low-RMSE local winners collapse under long-horizon replay, so the loop should not optimize only for the original test window.")
        best_q0 = safe_float(best.get("p_q0"))
        if np.isfinite(best_q0) and best_q0 > 0.8 * 60.0:
            findings.append("High fitted q0 in leading solutions suggests a remaining missing quasi-constant background load or bias term.")
        elif np.isfinite(best_q0) and best_q0 > 20.0:
            findings.append("q0 still leans positive in strong candidates, so missing background/internal bias remains plausible.")
        top_c = scored[c_split_mask].sort_values("multihorizon_score").head(10)
        if len(top_c):
            high_storage = {
                "median_p_Ci": safe_float(top_c["p_Ci"].median()),
                "median_p_Cm": safe_float(top_c["p_Cm"].median()),
                "median_p_Rmi": safe_float(top_c["p_Rmi"].median()),
                "median_p_Rsm": safe_float(top_c["p_Rsm"].median()),
                "median_p_tau_solar_h": safe_float(top_c["p_tau_solar_h"].median()),
                "median_p_f_solar_air": safe_float(top_c["p_f_solar_air"].median()),
                "median_p_f_qint_air": safe_float(top_c["p_f_qint_air"].median()),
            }
            if np.isfinite(high_storage["median_p_Ci"]) and high_storage["median_p_Ci"] >= 8e5:
                findings.append("Historically strong C_6state_lag split-gain candidates cluster in a high-storage corner with elevated Ci and Cm.")
            if np.isfinite(high_storage["median_p_Rmi"]) and high_storage["median_p_Rmi"] <= 0.30:
                findings.append("Leading split-gain C solutions prefer relatively low Rmi/Rsm once gains are routed explicitly.")
            if np.isfinite(high_storage["median_p_tau_solar_h"]) and high_storage["median_p_tau_solar_h"] <= 4.0:
                findings.append("The leading C split-gain solutions favor low-to-moderate tau_solar_h rather than extremely slow solar delivery.")
        likely_bottlenecks = []
        if not np.isfinite(qbg_best) or (np.isfinite(best_multihorizon) and qbg_best > best_multihorizon + 0.03):
            likely_bottlenecks.append("missing_constant_background_gain")
        if int(local_only_mask.sum()) > 0:
            likely_bottlenecks.extend(["missing_structure_for_long_horizon_generalization", "measurement_or_input_alignment"])
        likely_bottlenecks.extend([
            "sensor_or_measurement_lag",
            "input_timing_misalignment",
            "hvac_control_lag_or_hysteresis",
            "remaining_gain_routing_misspecification",
            "practical_error_floor_with_current_signals",
        ])

        alive_families = dedupe_strings(alive_families)
        dead_families = [x for x in dedupe_strings(dead_families) if x not in alive_families]
        payload = {
            "generated_at": utc_now_iso(),
            "best_overall": best,
            "best_multihorizon_score": best_multihorizon,
            "best_long_horizon_rmse": best_long,
            "alive_families": alive_families,
            "dead_families": dead_families,
            "likely_bottlenecks": likely_bottlenecks,
            "confirmed_findings": findings,
            "falsified_or_weak_findings": weak_findings,
            "historical_hypothesis_table_rows": int(len(hypothesis_df)),
        }
        write_json(LEARNED_CONCLUSIONS_JSON, payload)

        md = ["# Learned Conclusions", ""]
        md.append(f"- Generated at: {payload['generated_at']}")
        md.append(f"- Best historical RMSE test: {best_rmse:.4f}" if np.isfinite(best_rmse) else "- Best historical RMSE test: n/a")
        md.append(f"- Best historical multihorizon score: {best_multihorizon:.4f}" if np.isfinite(best_multihorizon) else "- Best historical multihorizon score: n/a")
        md.append(f"- Best historical long/full replay RMSE proxy: {best_long:.4f}" if np.isfinite(best_long) else "- Best historical long/full replay RMSE proxy: n/a")
        md.append(f"- Alive families: {', '.join(alive_families) if alive_families else 'none'}")
        md.append(f"- Dead families: {', '.join(dead_families) if dead_families else 'none'}")
        md.append("")
        md.append("## Confirmed Findings")
        md.append("")
        if findings:
            md.extend([f"- {line}" for line in findings])
        else:
            md.append("- No strong conclusions were inferred from parsed historical results alone.")
        md.append("")
        md.append("## Weak Or Falsified Directions")
        md.append("")
        if weak_findings:
            md.extend([f"- {line}" for line in weak_findings])
        else:
            md.append("- No weak directions were isolated.")
        md.append("")
        md.append("## Likely Remaining Bottlenecks")
        md.append("")
        md.extend([f"- {tag}" for tag in likely_bottlenecks])
        LEARNED_CONCLUSIONS_MD.write_text("\n".join(md) + "\n")
        return payload


class DeduplicationEngine:
    def __init__(self, history_config_df: pd.DataFrame, logger: logging.Logger):
        self.logger = logger
        self.history_config_df = history_config_df.copy() if len(history_config_df) else pd.DataFrame()
        self.current_config_registry = read_csv_safe(EXPERIMENT_REGISTRY_CSV)

    @staticmethod
    def static_similarity_from_history_records(a: dict[str, Any], b: dict[str, Any]) -> float:
        model_sim = 1.0 if str(a.get("model_name")) == str(b.get("model_name")) else 0.0
        free_sim = jaccard_similarity(listify_maybe(a.get("free_params")), listify_maybe(b.get("free_params")))
        fixed_sim = jaccard_similarity(listify_maybe(a.get("fixed_params")), listify_maybe(b.get("fixed_params")))
        bounds_a = parse_jsonish_dict(a.get("bounds_summary"))
        bounds_b = parse_jsonish_dict(b.get("bounds_summary"))
        bound_keys = sorted(set(bounds_a.keys()) & set(bounds_b.keys()))
        if bound_keys:
            bound_sim = float(np.mean([overlap_ratio(tuple(bounds_a[k]), tuple(bounds_b[k])) for k in bound_keys]))
        else:
            bound_sim = 0.30
        structure_a = listify_maybe(a.get("hypothesis_tags")) + listify_maybe(a.get("structure_flags"))
        structure_b = listify_maybe(b.get("hypothesis_tags")) + listify_maybe(b.get("structure_flags"))
        structure_sim = jaccard_similarity(structure_a, structure_b)
        stage_a = parse_jsonish_dict(a.get("stage_settings"))
        stage_b = parse_jsonish_dict(b.get("stage_settings"))
        stage_sim = 1.0 if stage_a == stage_b and stage_a else 0.5
        tied_sim = jaccard_similarity(listify_maybe(a.get("tied_params")), listify_maybe(b.get("tied_params")))
        transformed_sim = jaccard_similarity(listify_maybe(a.get("transformed_params")), listify_maybe(b.get("transformed_params")))
        objective_sim = 1.0 if parse_jsonish_dict(a.get("objective_weights")) == parse_jsonish_dict(b.get("objective_weights")) else 0.5
        return (
            0.25 * model_sim
            + 0.15 * free_sim
            + 0.10 * fixed_sim
            + 0.15 * bound_sim
            + 0.15 * structure_sim
            + 0.05 * tied_sim
            + 0.05 * transformed_sim
            + 0.05 * objective_sim
            + 0.05 * stage_sim
        )

    def compare(self, exp: ExperimentDefinition) -> dict[str, Any]:
        proposed = exp.to_config_row()
        rows = []
        best_match_id = ""
        best_similarity = 0.0
        best_reason = ""

        for _, hist in self.history_config_df.iterrows():
            hist_rec = hist.to_dict()
            similarity = self._similarity_experiment_to_history(exp, hist_rec)
            if similarity > best_similarity:
                best_similarity = similarity
                best_match_id = str(hist_rec.get("history_record_id", ""))
                best_reason = str(hist_rec.get("config_name", ""))
            rows.append(
                {
                    "cycle_index": exp.cycle_index,
                    "proposed_name": exp.name,
                    "proposed_model": exp.model,
                    "proposed_intent": exp.intent,
                    "history_record_id": hist_rec.get("history_record_id", ""),
                    "history_experiment_family": hist_rec.get("experiment_family", ""),
                    "history_config_name": hist_rec.get("config_name", ""),
                    "history_model_name": hist_rec.get("model_name", ""),
                    "similarity": similarity,
                    "novelty_score": 1.0 - similarity,
                }
            )

        for _, current in self.current_config_registry.iterrows():
            if str(current.get("status", "")) in {"rejected_duplicate"}:
                continue
            similarity = self._similarity_experiment_to_registry_row(exp, current.to_dict())
            if similarity > best_similarity:
                best_similarity = similarity
                best_match_id = str(current.get("signature_id", ""))
                best_reason = str(current.get("name", ""))
            rows.append(
                {
                    "cycle_index": exp.cycle_index,
                    "proposed_name": exp.name,
                    "proposed_model": exp.model,
                    "proposed_intent": exp.intent,
                    "history_record_id": current.get("signature_id", ""),
                    "history_experiment_family": "autonomous_current",
                    "history_config_name": current.get("name", ""),
                    "history_model_name": current.get("model", ""),
                    "similarity": similarity,
                    "novelty_score": 1.0 - similarity,
                }
            )

        novelty = 1.0 - best_similarity
        intentional = exp.intent in {"confirmation", "ablation", "local_zoom", "rescue", "control", "structural_mutation"}
        reject = (novelty < DUPLICATE_NOVELTY_THRESHOLD) and (not intentional)
        rejection_reason = ""
        if reject:
            rejection_reason = f"Low novelty ({novelty:.3f}) against {best_reason or best_match_id}"

        return {
            "novelty_score": novelty,
            "best_similarity": best_similarity,
            "history_match_id": best_match_id,
            "reject": reject,
            "rejection_reason": rejection_reason,
            "rows": rows,
        }

    def _similarity_experiment_to_history(self, exp: ExperimentDefinition, hist: dict[str, Any]) -> float:
        model_sim = 1.0 if exp.model == str(hist.get("model_name", "")) else 0.0
        free_sim = jaccard_similarity(exp.free_params(), listify_maybe(hist.get("free_params", "")))
        fixed_sim = jaccard_similarity(exp.fixed_params(), listify_maybe(hist.get("fixed_params", "")))
        bounds_hist = parse_jsonish_dict(hist.get("bounds_summary"))
        bound_keys = sorted(set(exp.bounds.keys()) & set(bounds_hist.keys()))
        if bound_keys:
            bound_sim = float(np.mean([overlap_ratio(exp.bounds[k], tuple(bounds_hist[k])) for k in bound_keys]))
        else:
            bound_sim = 0.25
        structure_hist = listify_maybe(hist.get("hypothesis_tags", "")) + listify_maybe(hist.get("structure_flags", ""))
        structure_sim = jaccard_similarity(exp.hypothesis_tags + exp.structure_flags, structure_hist)
        tied_sim = jaccard_similarity(exp.tied_params, listify_maybe(hist.get("tied_params", "")))
        transformed_sim = jaccard_similarity(exp.transformed_params, listify_maybe(hist.get("transformed_params", "")))
        objective_sim = 1.0 if exp.objective_weights == parse_jsonish_dict(hist.get("objective_weights", {})) else 0.5
        oa_hist = 1.0 if bool(hist.get("oa_locked", False)) == ("oa_locked" in exp.structure_flags) else 0.5
        return (
            0.25 * model_sim
            + 0.15 * free_sim
            + 0.10 * fixed_sim
            + 0.15 * bound_sim
            + 0.15 * structure_sim
            + 0.05 * tied_sim
            + 0.05 * transformed_sim
            + 0.05 * objective_sim
            + 0.05 * oa_hist
        )

    def _similarity_experiment_to_registry_row(self, exp: ExperimentDefinition, row: dict[str, Any]) -> float:
        model_sim = 1.0 if exp.model == str(row.get("model", "")) else 0.0
        free_sim = jaccard_similarity(exp.free_params(), listify_maybe(row.get("actual_free_params", row.get("core_free_params", ""))))
        fixed_sim = jaccard_similarity(exp.fixed_params(), listify_maybe(row.get("fixed_params", "")))
        bounds_hist = parse_jsonish_dict(row.get("bounds_summary", {}))
        bound_keys = sorted(set(exp.bounds.keys()) & set(bounds_hist.keys()))
        if bound_keys:
            bound_sim = float(np.mean([overlap_ratio(exp.bounds[k], tuple(bounds_hist[k])) for k in bound_keys]))
        else:
            bound_sim = 0.25
        structure_sim = jaccard_similarity(exp.hypothesis_tags + exp.structure_flags, listify_maybe(row.get("hypothesis_tags", "")) + listify_maybe(row.get("structure_flags", "")))
        tied_sim = jaccard_similarity(exp.tied_params, listify_maybe(row.get("tied_params", "")))
        transformed_sim = jaccard_similarity(exp.transformed_params, listify_maybe(row.get("transformed_params", "")))
        objective_sim = 1.0 if exp.objective_weights == parse_jsonish_dict(row.get("objective_weights", {})) else 0.5
        return (
            0.25 * model_sim
            + 0.15 * free_sim
            + 0.10 * fixed_sim
            + 0.15 * bound_sim
            + 0.15 * structure_sim
            + 0.05 * tied_sim
            + 0.05 * transformed_sim
            + 0.10 * objective_sim
        )


class NotebookRunnerAdapter:
    def __init__(
        self,
        logger: logging.Logger,
        maxiter_stage1: int,
        maxiter_stage2: int,
        n_starts: int,
        research_branch: str = DEFAULT_RESEARCH_BRANCH,
    ):
        self.logger = logger
        self.maxiter_stage1 = int(maxiter_stage1)
        self.maxiter_stage2 = int(maxiter_stage2)
        self.n_starts = int(n_starts)
        self.research_branch = research_branch or DEFAULT_RESEARCH_BRANCH
        self.ns: dict[str, Any] = {}
        self.active_config: dict[str, Any] = {}
        self._load_namespace()
        self._configure_namespace()
        self._install_control_extensions()
        self._install_row_augmenters()
        self._capture_base_state()
        self._write_manifest()

    def _load_namespace(self) -> None:
        payload = json.loads(REFERENCE_NOTEBOOK.read_text())
        ns: dict[str, Any] = {"__name__": "__autonomous_runner__"}

        cells_to_exec_whole = [2, 3, 4, 5, 6, 8, 9, 10]
        with contextlib.redirect_stdout(io.StringIO()):
            for idx in cells_to_exec_whole:
                code = "".join(payload["cells"][idx]["source"])
                exec(compile(code, f"{REFERENCE_NOTEBOOK}#cell{idx}", "exec"), ns)

            cell11_code = "".join(payload["cells"][11]["source"])
            tree = ast.parse(cell11_code, filename=f"{REFERENCE_NOTEBOOK}#cell11")
            filtered = []
            for node in tree.body:
                if isinstance(node, ast.FunctionDef):
                    filtered.append(node)
                    continue
                if isinstance(node, ast.Assign):
                    target_names = [t.id for t in node.targets if isinstance(t, ast.Name)]
                    if target_names == ["MODEL_ORDER"]:
                        filtered.append(node)
            mod = ast.Module(body=filtered, type_ignores=[])
            exec(compile(mod, f"{REFERENCE_NOTEBOOK}#cell11_defs", "exec"), ns)
        self.ns = ns

    def _configure_namespace(self) -> None:
        active_name = "autonomous_research_loop" if self.research_branch == DEFAULT_RESEARCH_BRANCH else f"autonomous_research_loop__{slugify(self.research_branch)}"
        self.ns["PRESET"] = active_name
        self.ns["ACTIVE_EXPERIMENT"] = active_name
        self.ns["USE_EXPERIMENT_PRESET"] = True
        self.ns["RUN_MODE"] = "model_list_study"
        self.ns["CONFIG_RUN_MODE"] = "focused_multi_config"
        self.ns["MODEL_LIST"] = ["B_6state", "C_6state_lag"]
        self.ns["ALL_MODELS"] = ["A_5state", "B_6state", "C_6state_lag"]
        self.ns["N_STARTS"] = self.n_starts
        self.ns["MAXITER_STAGE1"] = self.maxiter_stage1
        self.ns["MAXITER_STAGE2"] = self.maxiter_stage2
        self.ns["MAX_TOTAL_WALLCLOCK_HOURS"] = None
        self.ns["EARLY_STOP_IF_TARGET_RMSE_REACHED"] = False
        self.ns["TARGET_TEST_RMSE"] = DEFAULT_TARGET_RMSE
        self.ns["STUDY_MAX_RUNS"] = None
        self.ns["OUTPUT_ROOT"] = OUTPUT_ROOT
        self.ns["OUTDIR"] = DIRS["runs"]
        self.ns["MASTER_SUMMARY_CSV"] = AUTONOMOUS_MASTER_SUMMARY_CSV
        self.ns["EXPERIMENT_MATRIX_CSV"] = DIRS["configs"] / "autonomous_experiment_matrix_cycle_0.csv"
        self.ns["RESULT_FILE_PREFIX"] = RESULT_FILE_PREFIX
        self.ns["PHASE1_EXPERIMENT_MATRIX"] = []
        self.ns["PHASE1_ACTIVE_CONFIGS"] = []
        self.ns["CONFIG_LIST"] = []
        self.ns["EXPERIMENT_CONFIG_MAP"] = {}
        self.ns["SLUG_TO_CONFIG_NAME"] = {}
        self.ns["study_start_time"] = time.time()
        self.ns["run_log"] = []

    def _install_control_extensions(self) -> None:
        ns = self.ns
        original_simulate_6state = ns["simulate_6state"]
        original_canonical_param_keys = ns["canonical_param_keys"]
        original_select_bounds = ns["select_bounds"]
        original_collect_run_diagnostics = ns["collect_run_diagnostics"]
        original_objective_model = ns["objective_model"]

        self._original_simulate_6state = original_simulate_6state
        self._original_collect_run_diagnostics = original_collect_run_diagnostics

        ns["PARAM_EXPORT_KEYS"] = list(dict.fromkeys(list(ns.get("PARAM_EXPORT_KEYS", [])) + CONTROL_PARAM_KEYS))
        ns["CONTROL_PARAM_KEYS"] = CONTROL_PARAM_KEYS[:]

        def canonical_param_keys_wrapper(model_name: str, use_solar_lag: bool = False, cfg=None):
            keys = list(original_canonical_param_keys(model_name, use_solar_lag=use_solar_lag, cfg=cfg))
            control_cfg = self._control_cfg_for(cfg)
            if model_name != "A_5state" and control_cfg:
                if bool(control_cfg.get("use_embedded_pi", False)):
                    keys.extend(["Kp_ctrl", "Ki_ctrl"])
                else:
                    if bool(control_cfg.get("use_error_term", False)):
                        keys.append("k_ctrl_err")
                    if bool(control_cfg.get("use_integral_term", False)):
                        keys.append("k_ctrl_int")
                    if bool(control_cfg.get("use_lagged_error", False)):
                        keys.append("k_ctrl_err_lag")
            return list(dict.fromkeys(keys))

        def select_bounds_wrapper(model_name: str, use_solar_lag: bool = False, cfg=None):
            bounds = dict(original_select_bounds(model_name, use_solar_lag=use_solar_lag, cfg=cfg))
            for key in CONTROL_PARAM_KEYS:
                bounds.pop(key, None)
            control_cfg = self._control_cfg_for(cfg)
            if model_name == "A_5state" or not control_cfg:
                return bounds
            requested_bounds = parse_jsonish_dict(control_cfg.get("param_bounds", {}))
            if bool(control_cfg.get("use_embedded_pi", False)):
                for key, default in CONTROL_PI_PARAM_BOUNDS.items():
                    bounds[key] = tuple(requested_bounds.get(key, default))
            else:
                if bool(control_cfg.get("use_error_term", False)):
                    bounds["k_ctrl_err"] = tuple(requested_bounds.get("k_ctrl_err", CONTROL_PROXY_PARAM_BOUNDS["k_ctrl_err"]))
                if bool(control_cfg.get("use_integral_term", False)):
                    bounds["k_ctrl_int"] = tuple(requested_bounds.get("k_ctrl_int", CONTROL_PROXY_PARAM_BOUNDS["k_ctrl_int"]))
                if bool(control_cfg.get("use_lagged_error", False)):
                    bounds["k_ctrl_err_lag"] = tuple(requested_bounds.get("k_ctrl_err_lag", CONTROL_PROXY_PARAM_BOUNDS["k_ctrl_err_lag"]))
            max_ce_override = safe_float(control_cfg.get("max_Ce_override", np.nan), np.nan)
            if np.isfinite(max_ce_override) and "Ce" in bounds:
                lo, hi = bounds["Ce"]
                bounds["Ce"] = (float(lo), float(max(lo, min(hi, max_ce_override))))
            return bounds

        def simulate_6state_wrapper(params, X, dt=None, use_solar_lag=False, cfg=None):
            control_cfg = self._control_cfg_for(cfg)
            if not control_cfg:
                sim = original_simulate_6state(params, X, dt=dt if dt is not None else self.dt_seconds, use_solar_lag=use_solar_lag, cfg=cfg)
                return self._augment_simulation_outputs(params, X, sim)
            return self._simulate_6state_control(params, X, dt=dt, use_solar_lag=use_solar_lag, cfg=cfg)

        def objective_model_wrapper(model_name: str, p: dict, stage_mask, use_solar_lag: bool = False, cfg=None):
            obj, sim, comp = original_objective_model(model_name, p, stage_mask, use_solar_lag=use_solar_lag, cfg=cfg)
            control_cfg = self._control_cfg_for(cfg)
            if model_name == "A_5state" or not control_cfg:
                return obj, sim, comp

            penalty = 0.0
            reg_weight = safe_float(control_cfg.get("regularization_weight", 0.0), 0.0)
            if reg_weight > 0.0:
                scales = {
                    "k_ctrl_err": 80.0,
                    "k_ctrl_int": 8.0,
                    "k_ctrl_err_lag": 60.0,
                    "Kp_ctrl": 120.0,
                    "Ki_ctrl": 8.0,
                }
                terms = []
                for key, scale in scales.items():
                    value = safe_float(p.get(key, np.nan), np.nan)
                    if np.isfinite(value):
                        terms.append((value / scale) ** 2)
                if terms:
                    penalty += reg_weight * float(np.mean(terms))

            qhc_effective = np.asarray(sim.get("Qhc_effective", np.full(len(self.ns["Ti"]), np.nan)), dtype=float)
            qhc_measured = np.asarray(self.ns["X"]["Qhc"], dtype=float)
            mask = np.asarray(stage_mask, dtype=bool) & np.isfinite(qhc_effective) & np.isfinite(qhc_measured)
            if mask.any():
                control_share = float(np.mean(np.abs(qhc_effective[mask] - qhc_measured[mask])) / (np.mean(np.abs(qhc_measured[mask])) + 1e-6))
                dominance_weight = safe_float(control_cfg.get("dominance_penalty_weight", 0.0), 0.0)
                if dominance_weight > 0.0 and np.isfinite(control_share) and control_share > 0.75:
                    penalty += dominance_weight * (control_share - 0.75) ** 2
                comp = dict(comp)
                comp["control_energy_share_abs_stage"] = control_share

            ce_diag = self._ce_constraint_diagnostics(p, control_cfg)
            env_tau_weight = safe_float(control_cfg.get("env_tau_penalty_weight", 0.0), 0.0)
            if env_tau_weight > 0.0 and np.isfinite(ce_diag["env_tau_cap_excess_days"]) and ce_diag["env_tau_cap_excess_days"] > 0.0:
                penalty += env_tau_weight * (ce_diag["env_tau_cap_excess_days"] / 7.0) ** 2
            tm_shift_weight = safe_float(control_cfg.get("tm_shift_penalty_weight", 0.0), 0.0)
            if tm_shift_weight > 0.0 and np.isfinite(ce_diag["tm_shift_shortfall"]) and ce_diag["tm_shift_shortfall"] > 0.0:
                penalty += tm_shift_weight * ce_diag["tm_shift_shortfall"] ** 2
            tau_floor_weight = safe_float(control_cfg.get("tau_solar_floor_penalty_weight", 0.0), 0.0)
            if tau_floor_weight > 0.0 and np.isfinite(ce_diag["tau_solar_floor_shortfall"]) and ce_diag["tau_solar_floor_shortfall"] > 0.0:
                penalty += tau_floor_weight * (ce_diag["tau_solar_floor_shortfall"] / max(0.05, safe_float(control_cfg.get("tau_solar_floor_target", 0.08), 0.08))) ** 2
            f_qint_ceiling_weight = safe_float(control_cfg.get("f_qint_air_ceiling_penalty_weight", 0.0), 0.0)
            if f_qint_ceiling_weight > 0.0 and np.isfinite(ce_diag["f_qint_air_ceiling_excess"]) and ce_diag["f_qint_air_ceiling_excess"] > 0.0:
                penalty += f_qint_ceiling_weight * (ce_diag["f_qint_air_ceiling_excess"] / 0.05) ** 2
            q0_floor_weight = safe_float(control_cfg.get("q0_floor_penalty_weight", 0.0), 0.0)
            if q0_floor_weight > 0.0 and np.isfinite(ce_diag["q0_floor_shortfall"]) and ce_diag["q0_floor_shortfall"] > 0.0:
                penalty += q0_floor_weight * (ce_diag["q0_floor_shortfall"] / 2.0) ** 2
            late_bias_weight = safe_float(control_cfg.get("late_year_bias_penalty_weight", 0.0), 0.0)
            if late_bias_weight > 0.0 and np.isfinite(ce_diag["te_minus_ta_proxy"]) and ce_diag["te_minus_ta_proxy"] > 10.0:
                penalty += late_bias_weight * ((ce_diag["te_minus_ta_proxy"] - 10.0) / 5.0) ** 2

            if penalty > 0.0 and np.isfinite(obj):
                obj = float(obj + penalty)
                comp = dict(comp)
                comp["pen_control_regularization"] = float(penalty)
                comp["objective_total"] = float(obj)
            return obj, sim, comp

        def collect_run_diagnostics_wrapper(model_name: str, p: dict, sim: dict, cfg=None):
            out = dict(original_collect_run_diagnostics(model_name, p, sim, cfg=cfg))
            ti = np.asarray(self.ns["Ti"], dtype=float)
            resid = np.asarray(sim.get("Ti", np.full(len(ti), np.nan)), dtype=float) - ti
            out["residual_autocorr_lag1_train"] = self._lag1_autocorr(resid, self.ns["train_idx"])
            out["residual_autocorr_lag1_test"] = self._lag1_autocorr(resid, self.ns["test_idx"])
            out["residual_bias_train"] = self._masked_mean(resid, self.ns["train_idx"])
            out["residual_bias_test"] = self._masked_mean(resid, self.ns["test_idx"])
            out["offset_reliance_abs"] = abs(safe_float(out.get("q0_fit", np.nan), 0.0)) + 0.5 * abs(safe_float(out.get("q_bg_air_fit", np.nan), 0.0))
            out.update(self._wall_flux_metrics(model_name, p, sim, self.ns["df"], mask=self.ns["test_idx"], prefix="wall_flux_test"))
            out.update(self._wall_flux_metrics(model_name, p, sim, self.ns["df"], mask=self.ns["train_idx"], prefix="wall_flux_train"))

            qhc_effective = np.asarray(sim.get("Qhc_effective", np.full(len(ti), np.nan)), dtype=float)
            qhc_measured = np.asarray(self.ns["X"]["Qhc"], dtype=float)
            delta = qhc_effective - qhc_measured
            out["control_term_abs_mean_test"] = self._masked_mean(np.abs(delta), self.ns["test_idx"])
            out["control_term_abs_mean_train"] = self._masked_mean(np.abs(delta), self.ns["train_idx"])
            out["control_energy_share_abs_test"] = self._masked_share(np.abs(delta), np.abs(qhc_measured), self.ns["test_idx"])
            out["control_energy_share_abs_train"] = self._masked_share(np.abs(delta), np.abs(qhc_measured), self.ns["train_idx"])
            out["qhc_effective_abs_mean_test"] = self._masked_mean(np.abs(qhc_effective), self.ns["test_idx"])
            out["qhc_measured_abs_mean_test"] = self._masked_mean(np.abs(qhc_measured), self.ns["test_idx"])

            control_cfg = self._control_cfg_for(cfg)
            out["control_enabled"] = bool(control_cfg)
            out["control_stage"] = str(control_cfg.get("control_stage", "")) if control_cfg else ""
            out["control_variant"] = str(control_cfg.get("variant_name", "")) if control_cfg else ""
            out["control_use_embedded_pi"] = bool(control_cfg.get("use_embedded_pi", False)) if control_cfg else False
            out.update(export_control_schedule_fields(control_cfg))
            out.update(self._ce_constraint_diagnostics(p, control_cfg))
            return out

        ns["canonical_param_keys"] = canonical_param_keys_wrapper
        ns["select_bounds"] = select_bounds_wrapper
        ns["simulate_6state"] = simulate_6state_wrapper
        ns["objective_model"] = objective_model_wrapper
        ns["collect_run_diagnostics"] = collect_run_diagnostics_wrapper

    def _control_cfg_for(self, cfg: Any) -> dict[str, Any]:
        if cfg is None:
            return {}
        raw = {}
        if isinstance(cfg, dict):
            if isinstance(cfg.get("control_cfg"), dict):
                raw = deepcopy(cfg.get("control_cfg", {}))
            else:
                raw = parse_jsonish_dict(cfg.get("control_cfg", {}))
        if not raw:
            return {}
        merged = deepcopy(CONTROL_PROXY_DEFAULTS)
        merged.update(raw)
        merged["enabled"] = bool(merged.get("enabled", False))
        merged["control_stage"] = str(merged.get("control_stage", "proxy") or "proxy")
        merged["variant_name"] = str(merged.get("variant_name", merged["control_stage"]) or merged["control_stage"])
        return merged if merged["enabled"] else {}

    def _effective_env_tau_seconds(self, params: dict[str, Any]) -> float:
        Ce = safe_float(params.get("Ce", np.nan), np.nan)
        Rea = safe_float(params.get("Rea", np.nan), np.nan)
        Res = safe_float(params.get("Res", np.nan), np.nan)
        if not (np.isfinite(Ce) and np.isfinite(Rea) and np.isfinite(Res) and Ce > 0.0 and Rea > 0.0 and Res > 0.0):
            return np.nan
        g_total = (1.0 / Rea) + (1.0 / Res)
        if g_total <= 0.0:
            return np.nan
        return float(Ce / g_total)

    def _ce_constraint_diagnostics(self, params: dict[str, Any], control_cfg: dict[str, Any]) -> dict[str, Any]:
        Ce = safe_float(params.get("Ce", np.nan), np.nan)
        Cm = safe_float(params.get("Cm", np.nan), np.nan)
        Rmi = safe_float(params.get("Rmi", np.nan), np.nan)
        Rsm = safe_float(params.get("Rsm", np.nan), np.nan)
        tau_solar_h = safe_float(params.get("tau_solar_h", np.nan), np.nan)
        f_qint_air = safe_float(params.get("f_qint_air", np.nan), np.nan)
        q0 = safe_float(params.get("q0", np.nan), np.nan)
        env_tau_s = self._effective_env_tau_seconds(params)
        env_tau_cap_s = safe_float(control_cfg.get("max_tau_env_override", np.nan), np.nan)
        cm_to_ce = (Cm / Ce) if np.isfinite(Cm) and np.isfinite(Ce) and Ce > 0.0 else np.nan
        ce_to_cm = (Ce / Cm) if np.isfinite(Cm) and np.isfinite(Ce) and Cm > 0.0 else np.nan
        tm_shift_target = safe_float(control_cfg.get("tm_shift_ratio_min", np.nan), np.nan)
        rmi_floor_target = safe_float(control_cfg.get("tm_distinct_rmi_floor", np.nan), np.nan)
        rsm_floor_target = safe_float(control_cfg.get("tm_distinct_rsm_floor", np.nan), np.nan)
        tau_solar_floor_target = safe_float(control_cfg.get("tau_solar_floor_target", np.nan), np.nan)
        f_qint_air_ceiling_target = safe_float(control_cfg.get("f_qint_air_ceiling_target", np.nan), np.nan)
        q0_floor_target = safe_float(control_cfg.get("q0_floor_target", np.nan), np.nan)
        reference_ce = safe_float(control_cfg.get("reference_p_Ce", np.nan), np.nan)
        reference_cm = safe_float(control_cfg.get("reference_p_Cm", np.nan), np.nan)
        te_minus_ta_proxy = env_tau_s / 86400.0 if np.isfinite(env_tau_s) else np.nan
        return {
            "ce_cap_mode": str(control_cfg.get("ce_cap_mode", "") or ""),
            "ce_cap_value": safe_float(control_cfg.get("max_Ce_override", np.nan), np.nan),
            "env_tau_cap_mode": str(control_cfg.get("env_tau_cap_mode", "") or ""),
            "env_tau_cap_value": env_tau_cap_s,
            "tm_shift_mode": str(control_cfg.get("tm_shift_mode", "") or ""),
            "tm_distinct_mode": str(control_cfg.get("tm_distinct_mode", "") or ""),
            "tm_distinct_rmi_floor": rmi_floor_target,
            "tm_distinct_rsm_floor": rsm_floor_target,
            "anti_comp_mode": str(control_cfg.get("anti_comp_mode", "") or ""),
            "tau_solar_floor_target": tau_solar_floor_target,
            "f_qint_air_ceiling_target": f_qint_air_ceiling_target,
            "q0_floor_target": q0_floor_target,
            "env_tau_effective_s": env_tau_s,
            "env_tau_effective_days": env_tau_s / 86400.0 if np.isfinite(env_tau_s) else np.nan,
            "env_tau_cap_excess_days": max(0.0, (env_tau_s - env_tau_cap_s) / 86400.0) if np.isfinite(env_tau_s) and np.isfinite(env_tau_cap_s) else 0.0,
            "cm_to_ce_ratio": cm_to_ce,
            "ce_to_cm_ratio": ce_to_cm,
            "tm_shift_shortfall": max(0.0, tm_shift_target - cm_to_ce) if np.isfinite(tm_shift_target) and np.isfinite(cm_to_ce) else 0.0,
            "rmi_floor_shortfall": max(0.0, rmi_floor_target - Rmi) if np.isfinite(rmi_floor_target) and np.isfinite(Rmi) else 0.0,
            "rsm_floor_shortfall": max(0.0, rsm_floor_target - Rsm) if np.isfinite(rsm_floor_target) and np.isfinite(Rsm) else 0.0,
            "tau_solar_floor_shortfall": max(0.0, tau_solar_floor_target - tau_solar_h) if np.isfinite(tau_solar_floor_target) and np.isfinite(tau_solar_h) else 0.0,
            "f_qint_air_ceiling_excess": max(0.0, f_qint_air - f_qint_air_ceiling_target) if np.isfinite(f_qint_air_ceiling_target) and np.isfinite(f_qint_air) else 0.0,
            "q0_floor_shortfall": max(0.0, q0_floor_target - q0) if np.isfinite(q0_floor_target) and np.isfinite(q0) else 0.0,
            "te_storage_share": (Ce / (Ce + Cm)) if np.isfinite(Ce) and np.isfinite(Cm) and (Ce + Cm) > 0.0 else np.nan,
            "tm_storage_share": (Cm / (Ce + Cm)) if np.isfinite(Ce) and np.isfinite(Cm) and (Ce + Cm) > 0.0 else np.nan,
            "Ce_rel_to_reference": (Ce / reference_ce) if np.isfinite(Ce) and np.isfinite(reference_ce) and reference_ce > 0.0 else np.nan,
            "Cm_rel_to_reference": (Cm / reference_cm) if np.isfinite(Cm) and np.isfinite(reference_cm) and reference_cm > 0.0 else np.nan,
            "te_minus_ta_proxy": te_minus_ta_proxy,
        }

    def _build_control_features(self, df: pd.DataFrame, X: dict[str, np.ndarray], cfg: dict[str, Any]) -> dict[str, np.ndarray]:
        control_cfg = self._control_cfg_for(cfg)
        if not control_cfg:
            return {}

        index = pd.DatetimeIndex(df.index)
        dt_hours = self.dt_seconds / 3600.0
        Ta = pd.Series(np.asarray(X["Ta"], dtype=float), index=index).ffill().bfill()
        qint = pd.Series(np.asarray(X["Qint"], dtype=float), index=index).fillna(0.0)
        qhc = pd.Series(np.asarray(X["Qhc"], dtype=float), index=index).fillna(0.0)

        hours = index.hour + index.minute / 60.0
        schedule_gate = (hours >= safe_float(control_cfg.get("occ_start_hour", 7.0), 7.0)) & (hours < safe_float(control_cfg.get("occ_end_hour", 18.0), 18.0))
        if bool(control_cfg.get("weekday_only", True)):
            schedule_gate = schedule_gate & (index.dayofweek < 5)

        left_heat = np.full(len(df), safe_float(control_cfg.get("left_heat_setpoint_c", 22.0), 22.0), dtype=float)
        left_cool = np.full(len(df), safe_float(control_cfg.get("left_cool_setpoint_c", 28.0), 28.0), dtype=float)
        central_heat = np.full(len(df), safe_float(control_cfg.get("central_heat_setpoint_c", 19.0), 19.0), dtype=float)
        central_cool = np.full(len(df), safe_float(control_cfg.get("central_cool_setpoint_c", 26.0), 26.0), dtype=float)

        right_schedule_gate = (hours >= safe_float(control_cfg.get("right_schedule_start_hour", 6.0), 6.0)) & (
            hours < safe_float(control_cfg.get("right_schedule_end_hour", 23.0), 23.0)
        )
        if bool(control_cfg.get("right_schedule_weekday_only", False)):
            right_schedule_gate = right_schedule_gate & (index.dayofweek < 5)
        right_heat = np.where(
            right_schedule_gate,
            safe_float(control_cfg.get("right_heat_day_setpoint_c", 18.0), 18.0),
            safe_float(control_cfg.get("right_heat_night_setpoint_c", 16.0), 16.0),
        ).astype(float)
        right_cool = np.where(
            right_schedule_gate,
            safe_float(control_cfg.get("right_cool_day_setpoint_c", 25.0), 25.0),
            safe_float(control_cfg.get("right_cool_night_setpoint_c", 23.0), 23.0),
        ).astype(float)

        occ_threshold = safe_float(control_cfg.get("occ_qint_threshold_w", 120.0), 120.0)
        if str(control_cfg.get("setpoint_mode", "seasonal_schedule")) == "explicit_zone_schedule":
            occ_proxy = right_schedule_gate | (qint.to_numpy(dtype=float) >= occ_threshold)
            schedule_gate = right_schedule_gate
        else:
            occ_proxy = schedule_gate | (qint.to_numpy(dtype=float) >= occ_threshold)
        if not bool(control_cfg.get("use_occupancy_gate", True)):
            occ_proxy = np.ones(len(df), dtype=bool)
        qhc_activity_gate = np.abs(qhc.to_numpy(dtype=float)) >= safe_float(control_cfg.get("qhc_activity_threshold_w", 60.0), 60.0)
        if not bool(control_cfg.get("use_qhc_activity_gate", True)):
            qhc_activity_gate = np.ones(len(df), dtype=bool)

        season_balance = safe_float(control_cfg.get("season_balance_temp_c", 18.0), 18.0)
        trailing_window = max(1, int(round(24.0 / max(dt_hours, 1e-9))))
        ta_trailing = Ta.rolling(trailing_window, min_periods=1).mean().to_numpy(dtype=float)
        heating_season = ta_trailing <= season_balance

        occ_heat = safe_float(control_cfg.get("occ_setpoint_heat_c", 21.0), 21.0)
        unocc_heat = safe_float(control_cfg.get("unocc_setpoint_heat_c", 19.5), 19.5)
        occ_cool = safe_float(control_cfg.get("occ_setpoint_cool_c", 24.0), 24.0)
        unocc_cool = safe_float(control_cfg.get("unocc_setpoint_cool_c", 26.0), 26.0)
        setpoint_mode = str(control_cfg.get("setpoint_mode", "seasonal_schedule"))
        if setpoint_mode == "single_schedule":
            occ_cool = occ_heat
            unocc_cool = unocc_heat

        if setpoint_mode == "explicit_zone_schedule":
            heat_schedule = central_heat
            cool_schedule = central_cool
        else:
            heat_schedule = np.where(occ_proxy, occ_heat, unocc_heat).astype(float)
            cool_schedule = np.where(occ_proxy, occ_cool, unocc_cool).astype(float)

        tset = 0.5 * (heat_schedule + cool_schedule)

        gate = occ_proxy.astype(float) * qhc_activity_gate.astype(float)
        sign_gate = np.sign(qhc.to_numpy(dtype=float))
        if not bool(control_cfg.get("use_qhc_sign_gate", False)):
            sign_gate = np.ones(len(df), dtype=float)
        return {
            "Tset_proxy": tset,
            "Tset_heat_proxy": heat_schedule,
            "Tset_cool_proxy": cool_schedule,
            "Tset_heat_left_proxy": left_heat,
            "Tset_cool_left_proxy": left_cool,
            "Tset_heat_central_proxy": central_heat,
            "Tset_cool_central_proxy": central_cool,
            "Tset_heat_right_proxy": right_heat,
            "Tset_cool_right_proxy": right_cool,
            "control_gate": gate,
            "control_schedule_gate": schedule_gate.astype(float),
            "control_occ_proxy_gate": occ_proxy.astype(float),
            "control_qhc_activity_gate": qhc_activity_gate.astype(float),
            "control_qhc_sign_gate": sign_gate.astype(float),
        }

    def _simulate_6state_control(self, params: dict[str, Any], X: dict[str, np.ndarray], dt=None, use_solar_lag: bool = False, cfg=None) -> dict[str, Any]:
        control_cfg = self._control_cfg_for(cfg)
        if not control_cfg:
            sim = self._original_simulate_6state(params, X, dt=dt if dt is not None else self.dt_seconds, use_solar_lag=use_solar_lag, cfg=cfg)
            return self._augment_simulation_outputs(params, X, sim)

        dt_seconds = safe_float(dt, self.dt_seconds)
        dt_hours = dt_seconds / 3600.0
        Ci, Cs, Cm, Ce, Cw = params["Ci"], params["Cs"], params["Cm"], params["Ce"], params["Cw"]
        Rea, Res, Rsi, Rsm, Rmi = params["Rea"], params["Res"], params["Rsi"], params["Rsm"], params["Rmi"]
        Riw, Rwo = params["Riw"], params["Rwo"]
        gamma_oa, gamma_infil = params["gamma_oa"], params["gamma_infil"]
        q0 = params["q0"]
        q_bg_air = float(params.get("q_bg_air", 0.0))

        use_solar_split = bool(cfg.get("use_solar_split", False)) if cfg is not None else False
        use_qint_split = bool(cfg.get("use_qint_split", False)) if cfg is not None else False

        Ta = np.asarray(X["Ta"], dtype=float)
        TiL = np.asarray(X["TiL"], dtype=float)
        TiR = np.asarray(X["TiR"], dtype=float)
        Qhc_measured = np.asarray(X["Qhc"], dtype=float)
        Qint = np.asarray(X["Qint"], dtype=float)
        Qsol = np.asarray(X["Qsolar"], dtype=float)
        Tset_proxy = np.asarray(X.get("Tset_proxy", np.full(len(Ta), np.nan)), dtype=float)
        Tset_heat_proxy = np.asarray(X.get("Tset_heat_proxy", Tset_proxy), dtype=float)
        Tset_cool_proxy = np.asarray(X.get("Tset_cool_proxy", Tset_proxy), dtype=float)
        control_gate = np.asarray(X.get("control_gate", np.ones(len(Ta))), dtype=float)
        control_sign_gate = np.asarray(X.get("control_qhc_sign_gate", np.ones(len(Ta))), dtype=float)
        Vdot = gamma_oa * np.asarray(X["Voa_m3s"], dtype=float) + gamma_infil * np.asarray(X["Vinfil_m3s"], dtype=float)
        n = len(Ta)

        Ti = np.empty(n)
        Ts = np.empty(n)
        Tm = np.empty(n)
        Te = np.empty(n)
        TwL = np.empty(n)
        TwR = np.empty(n)
        Ti[0] = X["Ti_meas"][0]
        Ts[0] = X["Ti_meas"][0]
        Tm[0] = X["Ti_meas"][0]
        Te[0] = Ta[0]
        TwL[0] = X["Ti_meas"][0]
        TwR[0] = X["Ti_meas"][0]

        Qvent = np.empty(n)
        Qvent[0] = 0.0
        Qsol_drive = np.zeros(n, float)
        Qsol_eff = np.zeros(n, float)
        Qsol_air = np.zeros(n, float)
        Qsol_mass = np.zeros(n, float)
        Qint_air = np.zeros(n, float)
        Qint_mass = np.zeros(n, float)
        Qbg_air = np.full(n, q_bg_air, float)
        Qhc_effective = np.full(n, np.nan, float)
        Qctrl_proxy = np.zeros(n, float)
        Qctrl_pi = np.zeros(n, float)
        Qwall_L_model = np.zeros(n, float)
        Qwall_R_model = np.zeros(n, float)
        ctrl_error_raw = np.zeros(n, float)
        ctrl_error_db = np.zeros(n, float)
        ctrl_integral = np.zeros(n, float)
        ctrl_error_lag = np.zeros(n, float)
        tau_s = max(1.0, float(params.get("tau_solar_h", 2.0)) * 3600.0)
        bailout_q_w = 1e6

        deadband_c = max(0.0, safe_float(control_cfg.get("deadband_c", 0.25), 0.25))
        leak_per_h = max(0.0, safe_float(control_cfg.get("integral_leak_per_h", 0.06), 0.06))
        integral_clip = max(1.0, safe_float(control_cfg.get("integral_clip_kh", 8.0), 8.0))
        lag_tau_h = max(1e-6, safe_float(control_cfg.get("error_lag_h", 0.5), 0.5))
        lag_alpha = min(1.0, dt_hours / lag_tau_h) if bool(control_cfg.get("use_lagged_error", False)) else 0.0
        leak_factor = math.exp(-leak_per_h * dt_hours)
        mix_qhc = float(np.clip(safe_float(control_cfg.get("pi_measured_qhc_mix", 0.50), 0.50), 0.0, 1.0))
        heat_limit = max(0.0, safe_float(control_cfg.get("pi_heat_limit_w", 3500.0), 3500.0))
        cool_limit = max(0.0, safe_float(control_cfg.get("pi_cool_limit_w", 3500.0), 3500.0))

        for k in range(1, n):
            if (not np.isfinite(Ti[k - 1])) or (not np.isfinite(TwL[k - 1])) or (not np.isfinite(TwR[k - 1])) or (not np.isfinite(Ts[k - 1])):
                Ti[k:] = np.nan
                Ts[k:] = np.nan
                Tm[k:] = np.nan
                Te[k:] = np.nan
                TwL[k:] = np.nan
                TwR[k:] = np.nan
                Qhc_effective[k:] = np.nan
                break

            Qvent[k - 1] = self.ns["RHO_AIR"] * self.ns["CP_AIR"] * Vdot[k - 1] * (Ta[k - 1] - Ti[k - 1])
            if (not np.isfinite(Qvent[k - 1])) or abs(Qvent[k - 1]) > bailout_q_w:
                Ti[k:] = np.nan
                Ts[k:] = np.nan
                Tm[k:] = np.nan
                Te[k:] = np.nan
                TwL[k:] = np.nan
                TwR[k:] = np.nan
                Qhc_effective[k:] = np.nan
                break

            QwL = (TwL[k - 1] - Ti[k - 1]) / Riw
            QwR = (TwR[k - 1] - Ti[k - 1]) / Riw
            Qwall_L_model[k - 1] = QwL
            Qwall_R_model[k - 1] = QwR
            if (not np.isfinite(QwL)) or (not np.isfinite(QwR)) or abs(QwL) > bailout_q_w or abs(QwR) > bailout_q_w:
                Ti[k:] = np.nan
                Ts[k:] = np.nan
                Tm[k:] = np.nan
                Te[k:] = np.nan
                TwL[k:] = np.nan
                TwR[k:] = np.nan
                Qhc_effective[k:] = np.nan
                break

            qsol_drive = self.ns["nonlinear_solar_effect"](Qsol[k - 1], params, cfg=cfg)
            Qsol_drive[k - 1] = qsol_drive
            if use_solar_lag:
                Qsol_eff[k] = Qsol_eff[k - 1] + (dt_seconds / tau_s) * (qsol_drive - Qsol_eff[k - 1])
                qsol_use = Qsol_eff[k - 1]
            else:
                qsol_use = qsol_drive
                Qsol_eff[k - 1] = qsol_use

            if use_solar_split:
                f_solar_air = float(np.clip(params.get("f_solar_air", 0.0), 0.0, 1.0))
                qsol_air = f_solar_air * qsol_use
                qsol_mass = (1.0 - f_solar_air) * qsol_use
                qsol_surface = 0.0
            else:
                qsol_air = 0.0
                qsol_mass = qsol_use
                qsol_surface = qsol_use

            if use_qint_split:
                f_qint_air = float(np.clip(params.get("f_qint_air", 0.5), 0.0, 1.0))
                qint_air = f_qint_air * Qint[k - 1]
                qint_mass = (1.0 - f_qint_air) * Qint[k - 1]
            else:
                qint_air = Qint[k - 1]
                qint_mass = 0.0

            Qsol_air[k - 1] = qsol_air
            Qsol_mass[k - 1] = qsol_mass
            Qint_air[k - 1] = qint_air
            Qint_mass[k - 1] = qint_mass

            heat_sp = safe_float(Tset_heat_proxy[k - 1], np.nan)
            cool_sp = safe_float(Tset_cool_proxy[k - 1], np.nan)
            if np.isfinite(heat_sp) and np.isfinite(cool_sp):
                if cool_sp < heat_sp:
                    cool_sp = heat_sp
                if Ti[k - 1] < heat_sp:
                    err_raw = heat_sp - Ti[k - 1]
                elif Ti[k - 1] > cool_sp:
                    err_raw = cool_sp - Ti[k - 1]
                else:
                    err_raw = 0.0
            else:
                err_raw = safe_float(Tset_proxy[k - 1] - Ti[k - 1], 0.0)
            err_eff = 0.0 if abs(err_raw) <= deadband_c and bool(control_cfg.get("use_deadband", False)) else err_raw
            gate = safe_float(control_gate[k - 1], 1.0)
            sign_gate = safe_float(control_sign_gate[k - 1], 1.0)
            if bool(control_cfg.get("use_qhc_sign_gate", False)) and np.isfinite(sign_gate):
                if sign_gate == 0.0 or err_eff * sign_gate < 0.0:
                    err_eff = 0.0
            err_eff *= gate
            ctrl_error_raw[k - 1] = err_raw
            ctrl_error_db[k - 1] = err_eff

            proposed_integral = np.clip(leak_factor * ctrl_integral[k - 1] + err_eff * dt_hours, -integral_clip, integral_clip)
            if bool(control_cfg.get("use_lagged_error", False)):
                ctrl_error_lag[k] = ctrl_error_lag[k - 1] + lag_alpha * (err_eff - ctrl_error_lag[k - 1])
                lag_source = ctrl_error_lag[k - 1]
            else:
                ctrl_error_lag[k] = ctrl_error_lag[k - 1]
                lag_source = 0.0

            qhc_eff = Qhc_measured[k - 1]
            q_ctrl_proxy = 0.0
            q_ctrl_pi = 0.0
            if bool(control_cfg.get("use_embedded_pi", False)):
                kp = max(0.0, safe_float(params.get("Kp_ctrl", 0.0), 0.0))
                ki = max(0.0, safe_float(params.get("Ki_ctrl", 0.0), 0.0))
                raw_pi = kp * err_eff + ki * ctrl_integral[k - 1]
                q_ctrl_pi = float(np.clip(raw_pi, -cool_limit, heat_limit))
                if bool(control_cfg.get("pi_antiwindup", True)) and raw_pi != q_ctrl_pi:
                    proposed_integral = ctrl_integral[k - 1]
                qhc_eff = mix_qhc * Qhc_measured[k - 1] + (1.0 - mix_qhc) * q_ctrl_pi
            else:
                if bool(control_cfg.get("use_error_term", False)):
                    q_ctrl_proxy += max(0.0, safe_float(params.get("k_ctrl_err", 0.0), 0.0)) * err_eff
                if bool(control_cfg.get("use_integral_term", False)):
                    q_ctrl_proxy += max(0.0, safe_float(params.get("k_ctrl_int", 0.0), 0.0)) * ctrl_integral[k - 1]
                if bool(control_cfg.get("use_lagged_error", False)):
                    q_ctrl_proxy += max(0.0, safe_float(params.get("k_ctrl_err_lag", 0.0), 0.0)) * lag_source
                qhc_eff = Qhc_measured[k - 1] + q_ctrl_proxy

            ctrl_integral[k] = proposed_integral
            Qhc_effective[k - 1] = qhc_eff
            Qctrl_proxy[k - 1] = q_ctrl_proxy
            Qctrl_pi[k - 1] = q_ctrl_pi
            if (not np.isfinite(qhc_eff)) or abs(qhc_eff) > 5e6:
                Ti[k:] = np.nan
                Ts[k:] = np.nan
                Tm[k:] = np.nan
                Te[k:] = np.nan
                TwL[k:] = np.nan
                TwR[k:] = np.nan
                Qhc_effective[k:] = np.nan
                break

            dTi = (
                (Ts[k - 1] - Ti[k - 1]) / (Rsi * Ci)
                + (Tm[k - 1] - Ti[k - 1]) / (Rmi * Ci)
                + Qvent[k - 1] / Ci
                + (qint_air + qhc_eff + q0 + q_bg_air + qsol_air) / Ci
                + QwL / Ci + QwR / Ci
            ) * dt_seconds
            dTs = (
                (Te[k - 1] - Ts[k - 1]) / (Res * Cs)
                + (Ti[k - 1] - Ts[k - 1]) / (Rsi * Cs)
                + (Tm[k - 1] - Ts[k - 1]) / (Rsm * Cs)
                + qsol_surface / Cs
            ) * dt_seconds
            dTm = (
                (Ts[k - 1] - Tm[k - 1]) / (Rsm * Cm)
                + (Ti[k - 1] - Tm[k - 1]) / (Rmi * Cm)
                + (qsol_mass + qint_mass) / Cm
            ) * dt_seconds
            dTe = (
                (Ta[k - 1] - Te[k - 1]) / (Rea * Ce)
                + (Ts[k - 1] - Te[k - 1]) / (Res * Ce)
            ) * dt_seconds
            dTwL = (
                (TiL[k - 1] - TwL[k - 1]) / (Rwo * Cw)
                + (Ti[k - 1] - TwL[k - 1]) / (Riw * Cw)
            ) * dt_seconds
            dTwR = (
                (TiR[k - 1] - TwR[k - 1]) / (Rwo * Cw)
                + (Ti[k - 1] - TwR[k - 1]) / (Riw * Cw)
            ) * dt_seconds

            Ti[k] = Ti[k - 1] + dTi
            Ts[k] = Ts[k - 1] + dTs
            Tm[k] = Tm[k - 1] + dTm
            Te[k] = Te[k - 1] + dTe
            TwL[k] = TwL[k - 1] + dTwL
            TwR[k] = TwR[k - 1] + dTwR

            if (not np.isfinite(Ti[k])) or abs(Ti[k]) > 1e3:
                Ti[k:] = np.nan
                Ts[k:] = np.nan
                Tm[k:] = np.nan
                Te[k:] = np.nan
                TwL[k:] = np.nan
                TwR[k:] = np.nan
                Qhc_effective[k:] = np.nan
                break

        sim = {
            "Ti": Ti,
            "Ts": Ts,
            "Tm": Tm,
            "Te": Te,
            "TwL": TwL,
            "TwR": TwR,
            "Qvent": Qvent,
            "Qsol_drive": Qsol_drive,
            "Qsol_eff": Qsol_eff,
            "Qsol_air": Qsol_air,
            "Qsol_mass": Qsol_mass,
            "Qint_air": Qint_air,
            "Qint_mass": Qint_mass,
            "Qbg_air": Qbg_air,
            "Qhc_effective": Qhc_effective,
            "Qctrl_proxy": Qctrl_proxy,
            "Qctrl_pi": Qctrl_pi,
            "control_error_raw": ctrl_error_raw,
            "control_error_db": ctrl_error_db,
            "control_integral": ctrl_integral,
            "control_error_lag": ctrl_error_lag,
            "Tset_proxy": Tset_proxy,
            "Tset_heat_proxy": Tset_heat_proxy,
            "Tset_cool_proxy": Tset_cool_proxy,
            "control_gate": control_gate,
            "Qwall_L_model": Qwall_L_model,
            "Qwall_R_model": Qwall_R_model,
        }
        return self._augment_simulation_outputs(params, X, sim)

    def _augment_simulation_outputs(self, params: dict[str, Any], X: dict[str, np.ndarray], sim: dict[str, Any]) -> dict[str, Any]:
        out = dict(sim)
        n = len(np.asarray(X["Qhc"], dtype=float))
        out.setdefault("Qhc_effective", np.asarray(X["Qhc"], dtype=float).copy())
        out.setdefault("Qctrl_proxy", np.zeros(n, dtype=float))
        out.setdefault("Qctrl_pi", np.zeros(n, dtype=float))
        out.setdefault("control_error_raw", np.zeros(n, dtype=float))
        out.setdefault("control_error_db", np.zeros(n, dtype=float))
        out.setdefault("control_integral", np.zeros(n, dtype=float))
        out.setdefault("control_error_lag", np.zeros(n, dtype=float))
        if "Tset_proxy" in X:
            out.setdefault("Tset_proxy", np.asarray(X["Tset_proxy"], dtype=float).copy())
        if "Tset_heat_proxy" in X:
            out.setdefault("Tset_heat_proxy", np.asarray(X["Tset_heat_proxy"], dtype=float).copy())
        if "Tset_cool_proxy" in X:
            out.setdefault("Tset_cool_proxy", np.asarray(X["Tset_cool_proxy"], dtype=float).copy())
        if "control_gate" in X:
            out.setdefault("control_gate", np.asarray(X["control_gate"], dtype=float).copy())
        riw = safe_float(params.get("Riw", np.nan), np.nan)
        if "Qwall_L_model" not in out and np.isfinite(riw) and riw > 0.0 and "TwL" in out and "Ti" in out:
            out["Qwall_L_model"] = (np.asarray(out["TwL"], dtype=float) - np.asarray(out["Ti"], dtype=float)) / riw
        if "Qwall_R_model" not in out and np.isfinite(riw) and riw > 0.0 and "TwR" in out and "Ti" in out:
            out["Qwall_R_model"] = (np.asarray(out["TwR"], dtype=float) - np.asarray(out["Ti"], dtype=float)) / riw
        return out

    def _lag1_autocorr(self, values: np.ndarray, mask: np.ndarray) -> float:
        arr = np.asarray(values, dtype=float)
        mm = np.asarray(mask, dtype=bool) & np.isfinite(arr)
        arr = arr[mm]
        if arr.size < 3:
            return np.nan
        x0 = arr[:-1]
        x1 = arr[1:]
        if np.std(x0) < 1e-12 or np.std(x1) < 1e-12:
            return np.nan
        return float(np.corrcoef(x0, x1)[0, 1])

    def _masked_mean(self, values: np.ndarray, mask: np.ndarray) -> float:
        arr = np.asarray(values, dtype=float)
        mm = np.asarray(mask, dtype=bool) & np.isfinite(arr)
        if mm.sum() == 0:
            return np.nan
        return float(np.mean(arr[mm]))

    def _masked_share(self, numerator: np.ndarray, denominator: np.ndarray, mask: np.ndarray) -> float:
        num = np.asarray(numerator, dtype=float)
        den = np.asarray(denominator, dtype=float)
        mm = np.asarray(mask, dtype=bool) & np.isfinite(num) & np.isfinite(den)
        if mm.sum() == 0:
            return np.nan
        return float(np.mean(num[mm]) / (np.mean(den[mm]) + 1e-6))

    def _wall_flux_metrics(self, model_name: str, p: dict[str, Any], sim: dict[str, Any], df: pd.DataFrame, mask: np.ndarray, prefix: str) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if model_name not in {"B_6state", "C_6state_lag"}:
            return out
        left_obs_col = "Qwall_L_IDA"
        right_obs_col = "Qwall_R_IDA"
        if left_obs_col not in df.columns or right_obs_col not in df.columns:
            return out
        qwl = np.asarray(sim.get("Qwall_L_model", np.full(len(df), np.nan)), dtype=float)
        qwr = np.asarray(sim.get("Qwall_R_model", np.full(len(df), np.nan)), dtype=float)
        obs_l = pd.to_numeric(df[left_obs_col], errors="coerce").to_numpy(dtype=float)
        obs_r = pd.to_numeric(df[right_obs_col], errors="coerce").to_numpy(dtype=float)
        mm_l = np.asarray(mask, dtype=bool) & np.isfinite(qwl) & np.isfinite(obs_l)
        mm_r = np.asarray(mask, dtype=bool) & np.isfinite(qwr) & np.isfinite(obs_r)
        out[f"{prefix}_rmse_left"] = float(np.sqrt(np.mean((qwl[mm_l] - obs_l[mm_l]) ** 2))) if mm_l.any() else np.nan
        out[f"{prefix}_rmse_right"] = float(np.sqrt(np.mean((qwr[mm_r] - obs_r[mm_r]) ** 2))) if mm_r.any() else np.nan
        rmse_parts = [out[f"{prefix}_rmse_left"], out[f"{prefix}_rmse_right"]]
        out[f"{prefix}_rmse_mean"] = float(np.nanmean(rmse_parts)) if np.isfinite(np.nanmean(rmse_parts)) else np.nan
        if mm_l.sum() > 3 and np.std(qwl[mm_l]) > 1e-12 and np.std(obs_l[mm_l]) > 1e-12:
            out[f"{prefix}_corr_left"] = float(np.corrcoef(qwl[mm_l], obs_l[mm_l])[0, 1])
        else:
            out[f"{prefix}_corr_left"] = np.nan
        if mm_r.sum() > 3 and np.std(qwr[mm_r]) > 1e-12 and np.std(obs_r[mm_r]) > 1e-12:
            out[f"{prefix}_corr_right"] = float(np.corrcoef(qwr[mm_r], obs_r[mm_r])[0, 1])
        else:
            out[f"{prefix}_corr_right"] = np.nan
        out[f"{prefix}_corr_mean"] = float(np.nanmean([out[f"{prefix}_corr_left"], out[f"{prefix}_corr_right"]])) if np.isfinite(np.nanmean([out[f"{prefix}_corr_left"], out[f"{prefix}_corr_right"]])) else np.nan
        return out

    def _install_row_augmenters(self) -> None:
        original_append_result = self.ns["append_result"]
        original_append_master_row = self.ns["append_master_row"]

        def augment_row(row: dict[str, Any]) -> dict[str, Any]:
            cfg = self.active_config or {}
            row = dict(row)
            control_cfg = self._control_cfg_for(cfg)
            row["cycle_index"] = cfg.get("cycle_index", np.nan)
            row["family"] = cfg.get("family", "")
            row["intent"] = cfg.get("intent", "")
            row["novelty_score"] = safe_float(cfg.get("novelty_score", np.nan))
            row["history_match_id"] = cfg.get("history_match_id", "")
            row["source_config"] = cfg.get("source_config_for_zoom", cfg.get("source_config", ""))
            row["signature_id"] = cfg.get("signature_id", "")
            row["structure_flags"] = "|".join(listify_maybe(cfg.get("structure_flags", [])))
            row["hypothesis_tags"] = "|".join(listify_maybe(cfg.get("hypothesis_tags", [])))
            row["p_sensor_lag_steps"] = cfg.get("sensor_lag_steps", np.nan)
            row["p_solar_input_shift_steps"] = cfg.get("solar_input_shift_steps", np.nan)
            row["p_qint_input_shift_steps"] = cfg.get("qint_input_shift_steps", np.nan)
            row["p_hvac_lag_h"] = cfg.get("hvac_lag_h", np.nan)
            row["oa_locked"] = "oa_locked" in listify_maybe(cfg.get("structure_flags", []))
            row["research_branch"] = cfg.get("research_branch", self.research_branch)
            row["control_enabled"] = bool(control_cfg)
            row["control_stage"] = str(control_cfg.get("control_stage", "")) if control_cfg else ""
            row["control_variant"] = str(control_cfg.get("variant_name", "")) if control_cfg else ""
            row["control_use_embedded_pi"] = bool(control_cfg.get("use_embedded_pi", False)) if control_cfg else False
            row["control_cfg"] = json_dumps(control_cfg) if control_cfg else "{}"
            row.update(export_control_schedule_fields(control_cfg))
            return row

        def append_result_wrapper(model_name: str, row: dict[str, Any], stage1: bool = False, config_name: str | None = None):
            return original_append_result(model_name, augment_row(row), stage1=stage1, config_name=config_name)

        def append_master_wrapper(row: dict[str, Any]):
            augmented = augment_row(row)
            try:
                return original_append_master_row(augmented)
            except pd.errors.EmptyDataError:
                master_path = Path(self.ns["MASTER_SUMMARY_CSV"])
                if master_path.exists() and master_path.stat().st_size <= 1:
                    master_path.unlink()
                return original_append_master_row(augmented)

        self.ns["append_result"] = append_result_wrapper
        self.ns["append_master_row"] = append_master_wrapper

    def _capture_base_state(self) -> None:
        self.base_df = self.ns["df"].copy(deep=True)
        self.base_X = {k: np.asarray(v).copy() for k, v in self.ns["X"].items()}
        self.base_Ti = np.asarray(self.ns["Ti"]).copy()
        self.base_train_idx = np.asarray(self.ns["train_idx"]).copy()
        self.base_test_idx = np.asarray(self.ns["test_idx"]).copy()
        self.base_night_mask = np.asarray(self.ns["night_mask"]).copy()
        self.base_day_mask = np.asarray(self.ns["day_mask"]).copy()
        self.base_night_train = np.asarray(self.ns["night_train"]).copy()
        self.base_day_train = np.asarray(self.ns["day_train"]).copy()
        self.base_qsol = np.asarray(self.base_X["Qsolar"]).copy()
        self.dt_seconds = safe_float(self.ns.get("DT_SECONDS", 300.0), 300.0)

    def _write_manifest(self) -> None:
        write_json(
            RUNNER_MANIFEST_JSON,
            {
                "generated_at": utc_now_iso(),
                "reference_notebook": str(REFERENCE_NOTEBOOK),
                "loaded_cells": [2, 3, 4, 5, 6, 8, 9, 10, "11_defs_only"],
                "result_file_prefix": RESULT_FILE_PREFIX,
                "master_summary_csv": str(AUTONOMOUS_MASTER_SUMMARY_CSV),
                "runs_dir": str(DIRS["runs"]),
                "research_branch": self.research_branch,
            },
        )

    def prepare_runtime_for_config(self, cfg: dict[str, Any]) -> None:
        self.active_config = deepcopy(cfg)
        df = self.base_df.copy(deep=True)
        X = {k: np.asarray(v).copy() for k, v in self.base_X.items()}
        Ti = np.asarray(self.base_Ti).copy()

        def clean_int(value: Any) -> int:
            vv = safe_float(value, 0.0)
            return int(vv) if np.isfinite(vv) else 0

        solar_shift = clean_int(cfg.get("solar_input_shift_steps", 0))
        qint_shift = clean_int(cfg.get("qint_input_shift_steps", 0))
        sensor_lag_steps = clean_int(cfg.get("sensor_lag_steps", 0))
        hvac_lag_h = safe_float(cfg.get("hvac_lag_h", np.nan))

        if solar_shift != 0:
            X["Qsolar"] = shift_array(X["Qsolar"], solar_shift)
            df["Qsolar_in"] = X["Qsolar"]
        if qint_shift != 0:
            X["Qint"] = shift_array(X["Qint"], qint_shift)
        if sensor_lag_steps != 0:
            Ti = shift_array(Ti, -sensor_lag_steps)
            X["Ti_meas"] = Ti.copy()
        if np.isfinite(hvac_lag_h) and hvac_lag_h > 0.0:
            X["Qhc"] = first_order_lag(X["Qhc"], hvac_lag_h, self.dt_seconds)

        control_features = self._build_control_features(df, X, cfg)
        for key, value in control_features.items():
            X[key] = np.asarray(value, dtype=float)
            df[key] = np.asarray(value, dtype=float)

        qsol = np.asarray(X["Qsolar"], dtype=float)
        solar_night_thresh = safe_float(self.ns.get("SOLAR_NIGHT_THRESH_W", 25.0), 25.0)
        solar_day_thresh = safe_float(self.ns.get("SOLAR_DAY_THRESH_W", 50.0), 50.0)
        night_mask = qsol <= solar_night_thresh
        day_mask = qsol >= solar_day_thresh
        train_idx = self.base_train_idx.copy()
        test_idx = self.base_test_idx.copy()

        self.ns["df"] = df
        self.ns["X"] = X
        self.ns["Ti"] = Ti
        self.ns["train_idx"] = train_idx
        self.ns["test_idx"] = test_idx
        self.ns["night_mask"] = night_mask
        self.ns["day_mask"] = day_mask
        self.ns["night_train"] = night_mask & train_idx
        self.ns["day_train"] = day_mask & train_idx
        self.ns["study_start_time"] = time.time()
        self.ns["active_control_cfg"] = deepcopy(self._control_cfg_for(cfg))

    def register_configs(self, configs: list[dict[str, Any]]) -> None:
        self.ns["register_configs"](configs)

    def set_experiment_matrix_csv(self, path: Path) -> None:
        self.ns["EXPERIMENT_MATRIX_CSV"] = path

    def save_experiment_matrix(self, configs: list[dict[str, Any]], note: str = "") -> pd.DataFrame:
        return self.ns["save_experiment_matrix"](configs, note=note)

    def result_path(self, model_name: str, config_name: str | None = None, stage1: bool = False) -> Path:
        if stage1:
            return self.ns["stage1_path"](model_name, config_name=config_name)
        return self.ns["result_path"](model_name, config_name=config_name)

    def run_single_config(self, config: dict[str, Any], config_idx: int) -> list[dict[str, Any]]:
        self.prepare_runtime_for_config(config)
        self.register_configs([config])
        summaries = []
        models = [config["model"]]
        for model_name in models:
            self.logger.info(
                "Running config=%s model=%s cycle=%s intent=%s novelty=%.3f",
                config.get("name"),
                model_name,
                config.get("cycle_index"),
                config.get("intent"),
                safe_float(config.get("novelty_score", np.nan)),
            )
            summary = self.ns["run_model_for_config"](model_name, config, config_idx)
            summaries.append(summary)
        return summaries

    def rebuild_master_summary(self) -> pd.DataFrame:
        return self.ns["rebuild_master_summary_from_results"](save=True)

    def get_base_data(self) -> dict[str, Any]:
        return {
            "df": self.base_df.copy(deep=True),
            "X": {k: np.asarray(v).copy() for k, v in self.base_X.items()},
            "Ti": self.base_Ti.copy(),
            "train_idx": self.base_train_idx.copy(),
            "test_idx": self.base_test_idx.copy(),
            "dt_seconds": self.dt_seconds,
        }

    def row_to_runtime_cfg(self, row: pd.Series | dict[str, Any]) -> dict[str, Any]:
        getter = row.get if isinstance(row, dict) else row.get
        control_cfg = parse_jsonish_dict(getter("control_cfg", getter("control_cfg_json", "{}")))
        return {
            "sensor_lag_steps": getter("p_sensor_lag_steps", np.nan),
            "solar_input_shift_steps": getter("p_solar_input_shift_steps", np.nan),
            "qint_input_shift_steps": getter("p_qint_input_shift_steps", np.nan),
            "hvac_lag_h": getter("p_hvac_lag_h", np.nan),
            "use_solar_split": bool(getter("solar_split_enabled", False)),
            "use_qint_split": bool(getter("qint_split_enabled", False)),
            "use_q_bg_air": np.isfinite(safe_float(getter("p_q_bg_air", getter("q_bg_air_fit", np.nan)))),
            "nonlinear_solar_mode": getter("nonlinear_solar_mode", "none") or "none",
            "control_cfg": control_cfg,
        }

    def simulate_row(self, row: pd.Series | dict[str, Any]) -> dict[str, Any]:
        if isinstance(row, dict):
            row_series = pd.Series(row)
        else:
            row_series = row.copy()
        cfg = self.row_to_runtime_cfg(row_series)
        self.prepare_runtime_for_config(cfg)
        params = {}
        for key, value in row_series.items():
            if str(key).startswith("p_") and pd.notna(value):
                params[str(key)[2:]] = float(value)
        model = str(row_series.get("model", ""))
        use_solar_lag = model == "C_6state_lag"
        sim = self.ns["run_simulation"](model, params, use_solar_lag=use_solar_lag, cfg=cfg)
        return {
            "cfg": cfg,
            "params": params,
            "model": model,
            "sim": sim,
            "df": self.ns["df"].copy(deep=True),
            "Ti": np.asarray(self.ns["Ti"], dtype=float).copy(),
            "X": {k: np.asarray(v).copy() for k, v in self.ns["X"].items()},
            "train_idx": np.asarray(self.ns["train_idx"], dtype=bool).copy(),
            "test_idx": np.asarray(self.ns["test_idx"], dtype=bool).copy(),
        }


class ExperimentRunner:
    def __init__(self, logger: logging.Logger, maxiter_stage1: int, maxiter_stage2: int, n_starts: int, research_branch: str = DEFAULT_RESEARCH_BRANCH):
        self.adapter = NotebookRunnerAdapter(
            logger=logger,
            maxiter_stage1=maxiter_stage1,
            maxiter_stage2=maxiter_stage2,
            n_starts=n_starts,
            research_branch=research_branch,
        )

    def __getattr__(self, name: str) -> Any:
        return getattr(self.adapter, name)


class DataSanityChecker:
    def __init__(self, adapter: NotebookRunnerAdapter, logger: logging.Logger):
        self.adapter = adapter
        self.logger = logger

    def run(self) -> dict[str, Any]:
        data = self.adapter.get_base_data()
        df = data["df"]
        X = data["X"]
        report: dict[str, Any] = {}

        report["rows"] = len(df)
        report["duplicate_index_rows"] = int(df.index.duplicated().sum())
        report["missing_numeric_total"] = int(df.select_dtypes(include=[np.number]).isna().sum().sum())
        dt_minutes = (
            pd.Series(df.index).diff().dropna().dt.total_seconds().div(60.0)
            if len(df) > 1
            else pd.Series(dtype=float)
        )
        report["dt_unique_minutes"] = sorted(dedupe_strings([f"{v:.6f}" for v in dt_minutes.unique().tolist()])) if len(dt_minutes) else []
        report["dt_consistent"] = bool(len(report["dt_unique_minutes"]) <= 1)
        report["train_rows"] = int(np.sum(data["train_idx"]))
        report["test_rows"] = int(np.sum(data["test_idx"]))
        train_days = report["train_rows"] * data["dt_seconds"] / 86400.0
        test_days = report["test_rows"] * data["dt_seconds"] / 86400.0
        report["train_days_available"] = train_days
        report["test_days_available"] = test_days
        report["window_availability"] = {
            f"{days}d": {
                "train": bool(train_days + 1e-9 >= days),
                "test": bool(test_days + 1e-9 >= days),
            }
            for days in MULTIHORIZON_WINDOW_DAYS
        }
        report["parameter_columns_available"] = sorted(
            [c for c in self.adapter.ns.get("PARAM_EXPORT_KEYS", [])]
        )
        report["model_family_reconstruction"] = {
            model: bool(
                callable(self.adapter.ns.get("canonical_param_keys"))
                and len(self.adapter.ns["canonical_param_keys"](model, use_solar_lag=(model == "C_6state_lag"), cfg={})) > 0
            )
            for model in ["A_5state", "B_6state", "C_6state_lag"]
        }

        qsol = np.asarray(X["Qsolar"], dtype=float)
        qint = np.asarray(X["Qint"], dtype=float)
        ti = np.asarray(X["Ti_meas"], dtype=float)
        dti = np.diff(ti, prepend=ti[0])

        report["solar_zero_fraction"] = float(np.mean(np.isclose(qsol, 0.0)))
        report["qint_zero_fraction"] = float(np.mean(np.isclose(qint, 0.0)))
        report["solar_lag_suggestion"] = self._best_cross_correlation_lag(qsol, dti, max_lag=12)
        report["qint_lag_suggestion"] = self._best_cross_correlation_lag(qint, dti, max_lag=12)
        report["sensor_lag_suggestion"] = self._best_cross_correlation_lag(ti[:-1], ti[1:] - ti[:-1], max_lag=6)
        report["dominant_alignment_bottleneck"] = bool(
            abs(report["solar_lag_suggestion"]["best_lag"]) >= 2
            or abs(report["qint_lag_suggestion"]["best_lag"]) >= 2
        )

        lines = [
            "# Data Sanity Check",
            "",
            f"- Generated at: {utc_now_iso()}",
            f"- Rows: {report['rows']}",
            f"- Duplicate index rows: {report['duplicate_index_rows']}",
            f"- Missing numeric cells: {report['missing_numeric_total']}",
            f"- dt consistent: {report['dt_consistent']}",
            f"- dt unique minutes: {report['dt_unique_minutes']}",
            f"- Train rows: {report['train_rows']}",
            f"- Test rows: {report['test_rows']}",
            f"- Train days available: {report['train_days_available']}",
            f"- Test days available: {report['test_days_available']}",
            f"- Window availability: {json_dumps(report['window_availability'])}",
            f"- Parameter columns available: {json_dumps(report['parameter_columns_available'])}",
            f"- Model family reconstruction: {json_dumps(report['model_family_reconstruction'])}",
            f"- Solar lag suggestion: {json_dumps(report['solar_lag_suggestion'])}",
            f"- Qint lag suggestion: {json_dumps(report['qint_lag_suggestion'])}",
            f"- Sensor lag suggestion: {json_dumps(report['sensor_lag_suggestion'])}",
            f"- Dominant alignment bottleneck suspected: {report['dominant_alignment_bottleneck']}",
        ]
        DATA_SANITY_REPORT_MD.write_text("\n".join(lines) + "\n")
        self.logger.info(
            "Data sanity: rows=%d train=%d test=%d dt_consistent=%s solar_lag=%s qint_lag=%s",
            report["rows"],
            report["train_rows"],
            report["test_rows"],
            report["dt_consistent"],
            report["solar_lag_suggestion"],
            report["qint_lag_suggestion"],
        )
        return report

    def _best_cross_correlation_lag(self, x: np.ndarray, y: np.ndarray, max_lag: int) -> dict[str, Any]:
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        best_lag = 0
        best_corr = np.nan
        for lag in range(-max_lag, max_lag + 1):
            xs = shift_array(x, lag)
            mask = np.isfinite(xs) & np.isfinite(y)
            if mask.sum() < 10:
                continue
            if np.std(xs[mask]) < 1e-12 or np.std(y[mask]) < 1e-12:
                continue
            corr = float(np.corrcoef(xs[mask], y[mask])[0, 1])
            if (not np.isfinite(best_corr)) or (abs(corr) > abs(best_corr)):
                best_corr = corr
                best_lag = lag
        return {"best_lag": int(best_lag), "corr": safe_float(best_corr)}


class MultiHorizonEvaluator:
    def __init__(
        self,
        adapter: NotebookRunnerAdapter,
        objective_designer: ObjectiveDesigner,
        logger: logging.Logger,
        research_branch: str = DEFAULT_RESEARCH_BRANCH,
    ):
        self.adapter = adapter
        self.objective_designer = objective_designer
        self.logger = logger
        self.research_branch = research_branch or DEFAULT_RESEARCH_BRANCH
        self._annual_helper = None

    def enrich_final_rows(self, master_df: pd.DataFrame) -> pd.DataFrame:
        if len(master_df) == 0:
            return pd.DataFrame()
        final_rows = master_df[is_final_row(master_df)].copy()
        if len(final_rows) == 0:
            return pd.DataFrame()
        final_rows["autonomous_eval_key"] = final_rows.apply(self._row_key, axis=1)
        evaluation_version = self._evaluation_version()
        existing = read_csv_safe(AUTONOMOUS_CANDIDATE_REGISTRY_CSV)
        existing_by_key: dict[str, dict[str, Any]] = {}
        if len(existing) and "autonomous_eval_key" in existing.columns:
            for _, row in existing.iterrows():
                key = str(row.get("autonomous_eval_key", "")).strip()
                if key:
                    existing_by_key[key] = row.to_dict()

        enriched_rows: list[dict[str, Any]] = []
        for _, row in final_rows.iterrows():
            key = str(row.get("autonomous_eval_key", "")).strip()
            cached = existing_by_key.get(key, {})
            if (
                str(cached.get("multihorizon_eval_status", "")).strip() == "success"
                and str(cached.get("multihorizon_eval_version", "")).strip() == evaluation_version
            ):
                merged = row.to_dict()
                for col, value in cached.items():
                    if col not in merged or pd.isna(merged.get(col)):
                        merged[col] = value
                enriched_rows.append(merged)
                continue
            merged = row.to_dict()
            if is_control_like_branch(self.research_branch):
                rmse_test = pd.to_numeric(pd.Series([row.get("rmse_test", np.nan)]), errors="coerce").iloc[0]
                if np.isfinite(rmse_test) and rmse_test >= 1e8:
                    merged.update(self._skip_control_row(row))
                else:
                    merged.update(self._evaluate_row_control_annual(row))
            else:
                merged.update(self._evaluate_row(row))
            enriched_rows.append(merged)
        enriched = pd.DataFrame(enriched_rows)
        enriched = self.objective_designer.score_frame(enriched)
        return enriched

    def _evaluation_version(self) -> str:
        if self.research_branch in {
            CONTROL_CE_RESEARCH_BRANCH,
            CONTROL_CE_HUMP_RESEARCH_BRANCH,
            CONTROL_CE_SWEETSPOT_RESEARCH_BRANCH,
            CONTROL_CE_MOONSHOT_80K_RESEARCH_BRANCH,
            CONTROL_CE_MOONSHOT_55K_RESEARCH_BRANCH,
            CONTROL_CE_MOONSHOT_80K_GUARDED_RESEARCH_BRANCH,
            CONTROL_CE_GRAND_TIMING_55K_RESEARCH_BRANCH,
            CONTROL_CE_GRAND_SOLAR_55K_RESEARCH_BRANCH,
            CONTROL_CE_GRAND_ROBUST_80K_RESEARCH_BRANCH,
        }:
            return CONTROL_CE_ANNUAL_REPLAY_VERSION
        if self.research_branch == CONTROL_AWARE_RESEARCH_BRANCH:
            return CONTROL_AWARE_ANNUAL_REPLAY_VERSION
        return MULTIHORIZON_SCORE_VERSION

    def _row_key(self, row: pd.Series) -> str:
        payload = {
            "cycle_index": row.get("cycle_index", np.nan),
            "config_name": row.get("config_name", ""),
            "model": row.get("model", ""),
            "start": row.get("start", np.nan),
            "timestamp": row.get("timestamp", ""),
            "signature_id": row.get("signature_id", ""),
        }
        return hashlib.sha1(json_dumps(payload).encode("utf-8")).hexdigest()[:16]

    def _evaluate_row(self, row: pd.Series) -> dict[str, Any]:
        out: dict[str, Any] = {
            "multihorizon_eval_status": "success",
            "multihorizon_eval_timestamp": utc_now_iso(),
            "multihorizon_eval_version": MULTIHORIZON_SCORE_VERSION,
            "source_master_csv": str(AUTONOMOUS_MASTER_SUMMARY_CSV),
            "multihorizon_missing_params": "",
            "multihorizon_error": "",
        }
        try:
            run = self.adapter.simulate_row(row)
            sim = run["sim"]
            df = run["df"]
            y_true = np.asarray(run["Ti"], dtype=float)
            y_pred = np.asarray(sim["Ti"], dtype=float)
            X = run["X"]
            train_idx = np.asarray(run["train_idx"], dtype=bool)
            test_idx = np.asarray(run["test_idx"], dtype=bool)
            ns = self.adapter.ns
            for days in MULTIHORIZON_WINDOW_DAYS:
                train_mask, train_days = self._mask_last_n_days(df.index, train_idx, days)
                test_mask, test_days = self._mask_first_n_days(df.index, test_idx, days)
                out[f"train_window_available_{days}d"] = self._window_available(train_idx, train_mask, days, train_days)
                out[f"test_window_available_{days}d"] = self._window_available(test_idx, test_mask, days, test_days)
                out[f"train_window_available_days_{days}d"] = min(float(days), train_days)
                out[f"test_window_available_days_{days}d"] = min(float(days), test_days)
                if out[f"train_window_available_{days}d"]:
                    train_metrics = self._window_metrics(ns, df.index, X, y_true, y_pred, train_mask)
                    out[f"rmse_train_{days}d"] = train_metrics["rmse"]
                    out[f"mae_train_{days}d"] = train_metrics["mae"]
                    out[f"bias_train_{days}d"] = train_metrics["bias"]
                else:
                    out[f"rmse_train_{days}d"] = np.nan
                    out[f"mae_train_{days}d"] = np.nan
                    out[f"bias_train_{days}d"] = np.nan
                if out[f"test_window_available_{days}d"]:
                    test_metrics = self._window_metrics(ns, df.index, X, y_true, y_pred, test_mask)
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
                    out[f"residual_autocorr_lag1_test_{days}d"] = test_metrics["residual_autocorr_lag1"]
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
                        f"residual_autocorr_lag1_test_{days}d",
                    ]:
                        out[metric_name] = np.nan

            full_mask = np.isfinite(y_true) & np.isfinite(y_pred)
            full_metrics = self._window_metrics(ns, df.index, X, y_true, y_pred, full_mask)
            out.update(
                {
                    "rmse_full_replay": full_metrics["rmse"],
                    "mae_full_replay": full_metrics["mae"],
                    "bias_full_replay": full_metrics["bias"],
                    "abs_corr_qsolar_full_replay": full_metrics["abs_corr_qsolar"],
                    "abs_corr_qint_full_replay": full_metrics["abs_corr_qint"],
                    "abs_corr_ta_full_replay": full_metrics["abs_corr_ta"],
                    "abs_corr_qhc_full_replay": full_metrics["abs_corr_qhc"],
                    "daily_amp_ratio_mean_full_replay": full_metrics["daily_amp_ratio_mean"],
                    "daily_amp_bias_mean_full_replay": full_metrics["daily_amp_bias_mean"],
                    "daytime_var_ratio_full_replay": full_metrics["daytime_var_ratio"],
                    "osc_full_replay_ms2_norm": full_metrics["osc_ms2_norm"],
                    "residual_autocorr_lag1_full_replay": full_metrics["residual_autocorr_lag1"],
                }
            )
            wall_metrics = self._full_replay_wall_flux_metrics(run["params"], sim, df)
            out.update(wall_metrics)
            out["offset_reliance_abs"] = abs(safe_float(row.get("p_q0", row.get("q0_fit", np.nan)), 0.0)) + 0.5 * abs(safe_float(row.get("p_q_bg_air", row.get("q_bg_air_fit", np.nan)), 0.0))
            qhc_effective = np.asarray(sim.get("Qhc_effective", np.full(len(y_true), np.nan)), dtype=float)
            qhc_reference = np.asarray(X["Qhc"], dtype=float)
            qhc_delta = qhc_effective - qhc_reference
            out["control_term_abs_mean_full_replay"] = self._mean_abs(qhc_delta, full_mask)
            out["control_energy_share_abs_full_replay"] = self._mean_abs(qhc_delta, full_mask) / (self._mean_abs(qhc_reference, full_mask) + 1e-6) if np.asarray(full_mask, dtype=bool).any() else np.nan
            out["qhc_effective_abs_mean_full_replay"] = self._mean_abs(qhc_effective, full_mask)
            out.update(self._rolling_metrics(ns, df.index, X, y_true, y_pred, test_idx))
        except Exception as exc:
            out["multihorizon_eval_status"] = "replay_failed"
            out["multihorizon_error"] = f"{type(exc).__name__}: {exc}"
            self.logger.exception("Multihorizon replay failed for config=%s model=%s", row.get("config_name", ""), row.get("model", ""))
        return out

    def _load_annual_helper(self):
        if self._annual_helper is not None:
            return self._annual_helper
        if not ANNUAL_VALIDATION_HELPER_PY.exists():
            raise FileNotFoundError(f"Annual validation helper not found: {ANNUAL_VALIDATION_HELPER_PY}")
        self._annual_helper = load_module_from_path(
            ANNUAL_VALIDATION_HELPER_PY,
            "control_aware_annual_validation_helper",
        )
        return self._annual_helper

    def _skip_control_row(self, row: pd.Series) -> dict[str, Any]:
        timestamp = utc_now_iso()
        version = self._evaluation_version()
        return {
            "multihorizon_eval_status": "skipped_invalid",
            "multihorizon_eval_timestamp": timestamp,
            "multihorizon_eval_version": version,
            "source_master_csv": str(AUTONOMOUS_MASTER_SUMMARY_CSV),
            "multihorizon_missing_params": "",
            "multihorizon_error": "",
            "validation_source_kind": "annual_csv",
            "validation_source_csv": str(ANNUAL_VALIDATION_CSV),
            "annual_eval_status": "skipped_invalid",
            "annual_eval_timestamp": timestamp,
            "annual_eval_version": version,
            "annual_source_csv": str(ANNUAL_VALIDATION_CSV),
            "annual_eval_error": "Skipped full-year replay because rmse_test indicates a penalized/invalid fit.",
            "full_year_ranking_active": True,
        }

    def _evaluate_row_control_annual(self, row: pd.Series) -> dict[str, Any]:
        timestamp = utc_now_iso()
        version = self._evaluation_version()
        out: dict[str, Any] = {
            "multihorizon_eval_status": "success",
            "multihorizon_eval_timestamp": timestamp,
            "multihorizon_eval_version": version,
            "source_master_csv": str(AUTONOMOUS_MASTER_SUMMARY_CSV),
            "multihorizon_missing_params": "",
            "multihorizon_error": "",
            "validation_source_kind": "annual_csv",
            "validation_source_csv": str(ANNUAL_VALIDATION_CSV),
            "annual_eval_status": "success",
            "annual_eval_timestamp": timestamp,
            "annual_eval_version": version,
            "annual_source_csv": str(ANNUAL_VALIDATION_CSV),
            "annual_eval_error": "",
            "full_year_ranking_active": True,
        }
        try:
            helper = self._load_annual_helper()
            replay = helper.replay_candidate(
                row=row,
                label="control_annual_eval",
                window_days_list=MULTIHORIZON_WINDOW_DAYS,
                window_mode="anchored_from_end",
                annual_data_csv=ANNUAL_VALIDATION_CSV,
            )
            full = replay.full_metrics
            out.update(
                {
                    "rmse_full_replay": full.get("rmse_full_replay", np.nan),
                    "mae_full_replay": full.get("mae_full_replay", np.nan),
                    "bias_full_replay": full.get("bias_full_replay", np.nan),
                    "abs_corr_qsolar_full_replay": full.get("abs_corr_qsolar_full_replay", np.nan),
                    "abs_corr_qint_full_replay": full.get("abs_corr_qint_full_replay", np.nan),
                    "abs_corr_ta_full_replay": full.get("abs_corr_ta_full_replay", np.nan),
                    "abs_corr_qhc_full_replay": full.get("abs_corr_qhc_full_replay", np.nan),
                    "daily_amp_ratio_mean_full_replay": full.get("daily_amp_ratio_mean_full_replay", np.nan),
                    "daily_amp_bias_mean_full_replay": full.get("daily_amp_bias_mean_full_replay", np.nan),
                    "daytime_var_ratio_full_replay": full.get("daytime_var_ratio_full_replay", np.nan),
                    "osc_full_replay_ms2_norm": full.get("osc_full_replay_ms2_norm", np.nan),
                    "full_rows_available": replay.full_rows_available,
                    "full_days_available": replay.full_days_available,
                    "true_365d_available": replay.dataset_info.get("true_365d_available", False),
                    "annual_window_mode": replay.window_mode,
                }
            )
            for _, wr in replay.window_metrics.iterrows():
                days = int(wr["window_days_requested"])
                out[f"rmse_window_{days}d"] = wr.get("rmse", np.nan)
                out[f"mae_window_{days}d"] = wr.get("mae", np.nan)
                out[f"bias_window_{days}d"] = wr.get("bias", np.nan)
                out[f"abs_corr_qsolar_window_{days}d"] = wr.get("abs_corr_qsolar", np.nan)
                out[f"abs_corr_qint_window_{days}d"] = wr.get("abs_corr_qint", np.nan)
                out[f"abs_corr_ta_window_{days}d"] = wr.get("abs_corr_ta", np.nan)
                out[f"abs_corr_qhc_window_{days}d"] = wr.get("abs_corr_qhc", np.nan)
                out[f"daily_amp_ratio_mean_window_{days}d"] = wr.get("daily_amp_ratio_mean", np.nan)
                out[f"daily_amp_bias_mean_window_{days}d"] = wr.get("daily_amp_bias_mean", np.nan)
                out[f"daytime_var_ratio_window_{days}d"] = wr.get("daytime_var_ratio", np.nan)
                out[f"true_{days}d_available"] = bool(wr.get("true_window_available", False))
                out[f"window_effective_days_{days}d"] = safe_float(wr.get("effective_days", np.nan))
                # Map annual-replay windows into the generic ranking columns used by the main scorer.
                out[f"rmse_test_{days}d"] = wr.get("rmse", np.nan)
                out[f"mae_test_{days}d"] = wr.get("mae", np.nan)
                out[f"bias_test_{days}d"] = wr.get("bias", np.nan)
                out[f"daily_amp_ratio_mean_test_{days}d"] = wr.get("daily_amp_ratio_mean", np.nan)
                out[f"daily_amp_bias_mean_test_{days}d"] = wr.get("daily_amp_bias_mean", np.nan)
                out[f"daytime_var_ratio_test_{days}d"] = wr.get("daytime_var_ratio", np.nan)
                out[f"abs_corr_qsolar_test_{days}d"] = wr.get("abs_corr_qsolar", np.nan)
                out[f"abs_corr_qint_test_{days}d"] = wr.get("abs_corr_qint", np.nan)
                out[f"abs_corr_ta_test_{days}d"] = wr.get("abs_corr_ta", np.nan)
                out[f"abs_corr_qhc_test_{days}d"] = wr.get("abs_corr_qhc", np.nan)
                out[f"osc_test_ms2_norm_{days}d"] = wr.get("osc_ms2_norm", np.nan)
                out[f"test_window_available_{days}d"] = bool(wr.get("true_window_available", False))
                out[f"test_window_available_days_{days}d"] = safe_float(wr.get("effective_days", np.nan))

            seasonal_df = replay.seasonal_metrics.copy()
            for _, sr in seasonal_df.iterrows():
                season = str(sr.get("season", ""))
                if not season:
                    continue
                out[f"{season}_rmse"] = sr.get("rmse", np.nan)
                out[f"{season}_mae"] = sr.get("mae", np.nan)
                out[f"{season}_bias"] = sr.get("bias", np.nan)
                out[f"{season}_abs_corr_qsolar"] = sr.get("abs_corr_qsolar", np.nan)
                out[f"{season}_daily_amp_ratio_mean"] = sr.get("daily_amp_ratio_mean", np.nan)
                out[f"{season}_daytime_var_ratio"] = sr.get("daytime_var_ratio", np.nan)

            frame = helper._series_frame(replay)
            late_year_mask = frame.index.month >= 9
            if np.asarray(late_year_mask, dtype=bool).any():
                late_true = frame.loc[late_year_mask, "Ti_measured"].to_numpy(dtype=float)
                late_pred = frame.loc[late_year_mask, "Ti_model"].to_numpy(dtype=float)
                late_mask = np.isfinite(late_true) & np.isfinite(late_pred)
                late_resid = late_pred - late_true
                out["annual_late_year_rmse"] = float(np.sqrt(np.mean(late_resid[late_mask] ** 2))) if late_mask.any() else np.nan
                out["annual_late_year_bias"] = float(np.mean(late_resid[late_mask])) if late_mask.any() else np.nan
                out["annual_late_year_warm_bias"] = max(0.0, safe_float(out["annual_late_year_bias"], np.nan)) if np.isfinite(safe_float(out["annual_late_year_bias"], np.nan)) else np.nan
                if "Te_model" in frame.columns and "Ta" in frame.columns:
                    te_minus_ta = frame.loc[late_year_mask, "Te_model"].to_numpy(dtype=float) - frame.loc[late_year_mask, "Ta"].to_numpy(dtype=float)
                    te_mask = np.isfinite(te_minus_ta)
                    out["late_year_te_minus_ta_mean"] = float(np.mean(te_minus_ta[te_mask])) if te_mask.any() else np.nan
                    out["late_year_te_persistence_lag1"] = self._lag1_autocorr(
                        frame.loc[late_year_mask, "Te_model"].to_numpy(dtype=float),
                        np.isfinite(frame.loc[late_year_mask, "Te_model"].to_numpy(dtype=float)),
                    )
                else:
                    out["late_year_te_minus_ta_mean"] = np.nan
                    out["late_year_te_persistence_lag1"] = np.nan
            else:
                out["annual_late_year_rmse"] = np.nan
                out["annual_late_year_bias"] = np.nan
                out["annual_late_year_warm_bias"] = np.nan
                out["late_year_te_minus_ta_mean"] = np.nan
                out["late_year_te_persistence_lag1"] = np.nan
            rolling_rmse = helper._rolling_rmse(
                frame.index,
                frame["Ti_measured"].to_numpy(),
                frame["Ti_model"].to_numpy(),
                window_days=30,
            )
            daily_amp_df = helper._daily_amp_dataframe(replay, frame, helper.get_adapter().ns)
            rolling_daily = helper._rolling_daily_metrics(daily_amp_df, window_days=30)
            residual = frame["Ti_model"].to_numpy(dtype=float) - frame["Ti_measured"].to_numpy(dtype=float)
            mask = np.isfinite(frame["Ti_model"].to_numpy(dtype=float)) & np.isfinite(frame["Ti_measured"].to_numpy(dtype=float))
            out["rolling_30d_window_count"] = int(len(rolling_rmse))
            out["rolling_30d_rmse_max"] = safe_float(rolling_rmse["rmse"].max() if len(rolling_rmse) else np.nan)
            out["rolling_30d_rmse_p95"] = safe_float(rolling_rmse["rmse"].quantile(0.95) if len(rolling_rmse) else np.nan)
            out["rolling_30d_amp_ratio_max"] = safe_float(rolling_daily["rolling_amp_ratio"].max() if len(rolling_daily) else np.nan)
            out["rolling_30d_amp_ratio_p95"] = safe_float(rolling_daily["rolling_amp_ratio"].quantile(0.95) if len(rolling_daily) else np.nan)
            out["max_30d_rmse_test_rolling"] = out["rolling_30d_rmse_max"]
            out["p95_30d_rmse_test_rolling"] = out["rolling_30d_rmse_p95"]
            out["max_30d_amp_ratio_rolling"] = out["rolling_30d_amp_ratio_max"]
            out["p95_30d_amp_ratio_rolling"] = out["rolling_30d_amp_ratio_p95"]
            out["residual_autocorr_lag1_full_replay"] = self._lag1_autocorr(residual, mask)

            replay_payload = replay.replay
            out.update(self._full_replay_wall_flux_metrics(replay_payload["params"], replay_payload["sim"], replay_payload["df"]))
            out["offset_reliance_abs"] = (
                abs(safe_float(row.get("p_q0", row.get("q0_fit", np.nan)), 0.0))
                + 0.5 * abs(safe_float(row.get("p_q_bg_air", row.get("q_bg_air_fit", np.nan)), 0.0))
            )
            qhc_effective = np.asarray(replay_payload["sim"].get("Qhc_effective", np.full(len(replay_payload["Ti"]), np.nan)), dtype=float)
            qhc_reference = np.asarray(replay_payload["X"]["Qhc"], dtype=float)
            full_mask = np.isfinite(np.asarray(replay_payload["Ti"], dtype=float)) & np.isfinite(np.asarray(replay_payload["sim"]["Ti"], dtype=float))
            qhc_delta = qhc_effective - qhc_reference
            out["control_term_abs_mean_full_replay"] = self._mean_abs(qhc_delta, full_mask)
            out["control_energy_share_abs_full_replay"] = (
                self._mean_abs(qhc_delta, full_mask) / (self._mean_abs(qhc_reference, full_mask) + 1e-6)
                if np.asarray(full_mask, dtype=bool).any()
                else np.nan
            )
            out["qhc_effective_abs_mean_full_replay"] = self._mean_abs(qhc_effective, full_mask)
            control_cfg = self.adapter._control_cfg_for({"control_cfg": row.get("control_cfg", {})})
            out.update(self.adapter._ce_constraint_diagnostics(replay_payload["params"], control_cfg))
        except Exception as exc:
            out["multihorizon_eval_status"] = "replay_failed"
            out["multihorizon_error"] = f"{type(exc).__name__}: {exc}"
            out["annual_eval_status"] = "replay_failed"
            out["annual_eval_error"] = f"{type(exc).__name__}: {exc}"
            self.logger.exception(
                "Full-year control replay failed for config=%s model=%s",
                row.get("config_name", ""),
                row.get("model", ""),
            )
        return out

    def _mask_last_n_days(self, index: pd.DatetimeIndex, base_mask: np.ndarray, n_days: int) -> tuple[np.ndarray, float]:
        m = np.asarray(base_mask, dtype=bool)
        if not m.any():
            return np.zeros(len(index), dtype=bool), 0.0
        idx = index[m]
        end = idx.max()
        start = end - pd.Timedelta(days=n_days)
        window_mask = m & (index > start) & (index <= end)
        coverage = (end - idx.min()).total_seconds() / 86400.0
        return window_mask, float(coverage)

    def _mask_first_n_days(self, index: pd.DatetimeIndex, base_mask: np.ndarray, n_days: int) -> tuple[np.ndarray, float]:
        m = np.asarray(base_mask, dtype=bool)
        if not m.any():
            return np.zeros(len(index), dtype=bool), 0.0
        idx = index[m]
        start = idx.min()
        end = start + pd.Timedelta(days=n_days)
        window_mask = m & (index >= start) & (index < end)
        coverage = (idx.max() - start).total_seconds() / 86400.0
        return window_mask, float(coverage)

    def _window_available(self, base_mask: np.ndarray, actual_mask: np.ndarray, n_days: int, available_days: float) -> bool:
        return bool(np.asarray(base_mask, dtype=bool).any() and np.asarray(actual_mask, dtype=bool).any() and (available_days + 1e-9 >= float(n_days)))

    def _window_metrics(
        self,
        ns: dict[str, Any],
        index: pd.DatetimeIndex,
        X: dict[str, np.ndarray],
        y_true: np.ndarray,
        y_pred: np.ndarray,
        mask: np.ndarray,
    ) -> dict[str, Any]:
        resid = y_pred - y_true
        metrics: dict[str, Any] = {}
        metrics["rmse"] = self._rmse(y_pred, y_true, mask)
        metrics["mae"] = self._mae(y_pred, y_true, mask)
        metrics["bias"] = self._bias(y_pred, y_true, mask)
        metrics["daytime_var_ratio"], _ = ns["daytime_variance_ratio"](y_pred, y_true, mask)
        daily_df = ns["daily_amplitude_dataframe"](index, y_true, y_pred, mask)
        amp_summary = ns["summarize_daily_amplitude"](daily_df)
        metrics["daily_amp_ratio_mean"] = amp_summary.get("daily_amp_ratio_mean", np.nan)
        metrics["daily_amp_bias_mean"] = amp_summary.get("daily_amp_bias_mean", np.nan)
        metrics["abs_corr_qsolar"] = self._abs_corr(ns, X["Qsolar"], resid, mask)
        metrics["abs_corr_qint"] = self._abs_corr(ns, X["Qint"], resid, mask)
        metrics["abs_corr_ta"] = self._abs_corr(ns, X["Ta"], resid, mask)
        metrics["abs_corr_qhc"] = self._abs_corr(ns, X["Qhc"], resid, mask)
        osc = ns["compute_oscillation_metrics"](y_pred, mask=mask)
        metrics["osc_ms2_norm"] = safe_float(osc.get("osc_ms2_norm", np.nan))
        metrics["residual_autocorr_lag1"] = self._lag1_autocorr(resid, mask)
        return metrics

    def _rolling_metrics(
        self,
        ns: dict[str, Any],
        index: pd.DatetimeIndex,
        X: dict[str, np.ndarray],
        y_true: np.ndarray,
        y_pred: np.ndarray,
        test_idx: np.ndarray,
    ) -> dict[str, Any]:
        if not np.asarray(test_idx, dtype=bool).any():
            return {
                "rolling_30d_window_count": 0,
                "max_30d_rmse_test_rolling": np.nan,
                "p95_30d_rmse_test_rolling": np.nan,
                "max_30d_amp_ratio_rolling": np.nan,
                "p95_30d_amp_ratio_rolling": np.nan,
            }
        test_index = index[np.asarray(test_idx, dtype=bool)]
        start = test_index.min()
        end = test_index.max()
        window_span = pd.Timedelta(days=30)
        step_span = pd.Timedelta(days=1)
        if end - start < window_span:
            return {
                "rolling_30d_window_count": 0,
                "max_30d_rmse_test_rolling": np.nan,
                "p95_30d_rmse_test_rolling": np.nan,
                "max_30d_amp_ratio_rolling": np.nan,
                "p95_30d_amp_ratio_rolling": np.nan,
            }
        rmse_vals: list[float] = []
        amp_vals: list[float] = []
        current = start
        while current + window_span <= end + pd.Timedelta(minutes=5):
            mask = np.asarray(test_idx, dtype=bool) & (index >= current) & (index < current + window_span)
            metrics = self._window_metrics(ns, index, X, y_true, y_pred, mask)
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

    def _rmse(self, pred: np.ndarray, obs: np.ndarray, mask: np.ndarray) -> float:
        m = np.asarray(mask, dtype=bool) & np.isfinite(pred) & np.isfinite(obs)
        if m.sum() == 0:
            return np.nan
        return float(np.sqrt(np.mean((pred[m] - obs[m]) ** 2)))

    def _mae(self, pred: np.ndarray, obs: np.ndarray, mask: np.ndarray) -> float:
        m = np.asarray(mask, dtype=bool) & np.isfinite(pred) & np.isfinite(obs)
        if m.sum() == 0:
            return np.nan
        return float(np.mean(np.abs(pred[m] - obs[m])))

    def _bias(self, pred: np.ndarray, obs: np.ndarray, mask: np.ndarray) -> float:
        m = np.asarray(mask, dtype=bool) & np.isfinite(pred) & np.isfinite(obs)
        if m.sum() == 0:
            return np.nan
        return float(np.mean(pred[m] - obs[m]))

    def _abs_corr(self, ns: dict[str, Any], x: np.ndarray, resid: np.ndarray, mask: np.ndarray) -> float:
        corr, _ = ns["safe_corr_with_flag"](x, resid, mask)
        return float(abs(corr)) if np.isfinite(corr) else np.nan

    def _lag1_autocorr(self, values: np.ndarray, mask: np.ndarray) -> float:
        arr = np.asarray(values, dtype=float)
        mm = np.asarray(mask, dtype=bool) & np.isfinite(arr)
        arr = arr[mm]
        if arr.size < 3:
            return np.nan
        if np.std(arr[:-1]) < 1e-12 or np.std(arr[1:]) < 1e-12:
            return np.nan
        return float(np.corrcoef(arr[:-1], arr[1:])[0, 1])

    def _mean_abs(self, values: np.ndarray, mask: np.ndarray) -> float:
        arr = np.asarray(values, dtype=float)
        mm = np.asarray(mask, dtype=bool) & np.isfinite(arr)
        if mm.sum() == 0:
            return np.nan
        return float(np.mean(np.abs(arr[mm])))

    def _full_replay_wall_flux_metrics(self, params: dict[str, Any], sim: dict[str, Any], df: pd.DataFrame) -> dict[str, Any]:
        out = {
            "wall_flux_full_replay_rmse_left": np.nan,
            "wall_flux_full_replay_rmse_right": np.nan,
            "wall_flux_full_replay_rmse_mean": np.nan,
            "wall_flux_full_replay_corr_left": np.nan,
            "wall_flux_full_replay_corr_right": np.nan,
            "wall_flux_full_replay_corr_mean": np.nan,
        }
        if ("Qwall_L_IDA" not in df.columns) or ("Qwall_R_IDA" not in df.columns):
            return out
        qwl = np.asarray(sim.get("Qwall_L_model", np.full(len(df), np.nan)), dtype=float)
        qwr = np.asarray(sim.get("Qwall_R_model", np.full(len(df), np.nan)), dtype=float)
        if (not np.isfinite(qwl).any()) or (not np.isfinite(qwr).any()):
            riw = safe_float(params.get("Riw", np.nan), np.nan)
            if np.isfinite(riw) and riw > 0.0 and "TwL" in sim and "TwR" in sim and "Ti" in sim:
                qwl = (np.asarray(sim["TwL"], dtype=float) - np.asarray(sim["Ti"], dtype=float)) / riw
                qwr = (np.asarray(sim["TwR"], dtype=float) - np.asarray(sim["Ti"], dtype=float)) / riw
        obs_l = pd.to_numeric(df["Qwall_L_IDA"], errors="coerce").to_numpy(dtype=float)
        obs_r = pd.to_numeric(df["Qwall_R_IDA"], errors="coerce").to_numpy(dtype=float)
        mask_l = np.isfinite(qwl) & np.isfinite(obs_l)
        mask_r = np.isfinite(qwr) & np.isfinite(obs_r)
        if mask_l.any():
            out["wall_flux_full_replay_rmse_left"] = float(np.sqrt(np.mean((qwl[mask_l] - obs_l[mask_l]) ** 2)))
            if mask_l.sum() > 3 and np.std(qwl[mask_l]) > 1e-12 and np.std(obs_l[mask_l]) > 1e-12:
                out["wall_flux_full_replay_corr_left"] = float(np.corrcoef(qwl[mask_l], obs_l[mask_l])[0, 1])
        if mask_r.any():
            out["wall_flux_full_replay_rmse_right"] = float(np.sqrt(np.mean((qwr[mask_r] - obs_r[mask_r]) ** 2)))
            if mask_r.sum() > 3 and np.std(qwr[mask_r]) > 1e-12 and np.std(obs_r[mask_r]) > 1e-12:
                out["wall_flux_full_replay_corr_right"] = float(np.corrcoef(qwr[mask_r], obs_r[mask_r])[0, 1])
        out["wall_flux_full_replay_rmse_mean"] = float(np.nanmean([out["wall_flux_full_replay_rmse_left"], out["wall_flux_full_replay_rmse_right"]])) if np.isfinite(np.nanmean([out["wall_flux_full_replay_rmse_left"], out["wall_flux_full_replay_rmse_right"]])) else np.nan
        out["wall_flux_full_replay_corr_mean"] = float(np.nanmean([out["wall_flux_full_replay_corr_left"], out["wall_flux_full_replay_corr_right"]])) if np.isfinite(np.nanmean([out["wall_flux_full_replay_corr_left"], out["wall_flux_full_replay_corr_right"]])) else np.nan
        return out


class CandidateRanker:
    def __init__(self, objective_designer: ObjectiveDesigner, logger: logging.Logger):
        self.objective_designer = objective_designer
        self.logger = logger

    def rank(self, final_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
        if len(final_df) == 0:
            empty = pd.DataFrame()
            return {
                "final_rows": empty,
                "weighted": empty,
                "pareto": empty,
                "by_rmse": empty,
                "by_corr": empty,
                "by_amp": empty,
            }
        final_rows = self.objective_designer.score_frame(final_df.copy())
        final_rows["family"] = final_rows.get("family", final_rows.get("model", ""))
        final_rows["phase"] = final_rows.get("phase", "")
        final_rows["cycle_index"] = pd.to_numeric(final_rows.get("cycle_index", np.nan), errors="coerce")
        final_rows["abs_day_amp_ratio_err"] = (pd.to_numeric(final_rows.get("daily_amp_ratio_mean_test", np.nan), errors="coerce") - 1.0).abs()
        final_rows["weighted_score"] = pd.to_numeric(final_rows.get("selection_score", final_rows.get("multihorizon_score", np.nan)), errors="coerce")

        weighted = final_rows.sort_values(
            ["weighted_score", "rmse_long_proxy", "rmse_test", "abs_corr_qsolar_long_proxy", "abs_day_amp_ratio_err"],
            na_position="last",
        ).reset_index(drop=True)
        pareto = weighted[weighted["is_near_pareto"]].copy().reset_index(drop=True)
        by_rmse = final_rows.sort_values(["rmse_test", "rmse_train"], na_position="last").reset_index(drop=True)
        by_corr = final_rows.sort_values(["abs_corr_qsolar_long_proxy", "rmse_long_proxy"], na_position="last").reset_index(drop=True)
        by_amp = final_rows.sort_values(["abs_amp_error_365d_or_full", "rmse_long_proxy"], na_position="last").reset_index(drop=True)
        return {
            "final_rows": final_rows.reset_index(drop=True),
            "weighted": weighted,
            "pareto": pareto,
            "by_rmse": by_rmse,
            "by_corr": by_corr,
            "by_amp": by_amp,
        }


class ResultCollector:
    def __init__(self, adapter: NotebookRunnerAdapter, multihorizon_evaluator: MultiHorizonEvaluator, ranker: CandidateRanker, logger: logging.Logger):
        self.adapter = adapter
        self.multihorizon_evaluator = multihorizon_evaluator
        self.ranker = ranker
        self.logger = logger

    def collect(self) -> dict[str, pd.DataFrame]:
        if AUTONOMOUS_MASTER_SUMMARY_CSV.exists() and AUTONOMOUS_MASTER_SUMMARY_CSV.stat().st_size <= 1:
            AUTONOMOUS_MASTER_SUMMARY_CSV.unlink()
        master = self.adapter.rebuild_master_summary()
        write_df(AUTONOMOUS_MASTER_SUMMARY_CSV, master)
        final_enriched = self.multihorizon_evaluator.enrich_final_rows(master)
        ranked = self.ranker.rank(final_enriched)
        write_df(AUTONOMOUS_CANDIDATE_REGISTRY_CSV, ranked["final_rows"])
        write_df(AUTONOMOUS_MULTIHORIZON_SCORE_CSV, ranked["weighted"])
        write_df(AUTONOMOUS_PARETO_CSV, ranked["pareto"])
        write_df(DIRS["summaries"] / "autonomous_ranking_lowest_rmse_test.csv", ranked["by_rmse"])
        write_df(DIRS["summaries"] / "autonomous_ranking_lowest_abs_corr_qsolar.csv", ranked["by_corr"])
        write_df(DIRS["summaries"] / "autonomous_ranking_best_day_amp_ratio.csv", ranked["by_amp"])
        self._write_best_report(ranked)
        return ranked

    def _write_best_report(self, ranked: dict[str, pd.DataFrame]) -> None:
        weighted = ranked["weighted"]
        if len(weighted) == 0:
            write_df(AUTONOMOUS_BEST_RUN_REPORT_CSV, pd.DataFrame())
            return
        best = weighted.iloc[0].copy()
        frame = pd.DataFrame([best.to_dict()])
        write_df(AUTONOMOUS_BEST_RUN_REPORT_CSV, frame)


class AttainabilityAnalyzer:
    def __init__(self, adapter: NotebookRunnerAdapter, history_df: pd.DataFrame, data_sanity: dict[str, Any], logger: logging.Logger):
        self.adapter = adapter
        self.history_df = history_df.copy() if len(history_df) else pd.DataFrame()
        self.data_sanity = data_sanity
        self.logger = logger

    def analyze(self, ranked: dict[str, pd.DataFrame], cycle_summary_df: pd.DataFrame) -> dict[str, Any]:
        weighted = ranked["weighted"]
        if len(weighted) == 0:
            payload = {
                "generated_at": utc_now_iso(),
                "classification": "clearly_improvable",
                "reason": "No autonomous runs completed yet.",
            }
            self._write(payload)
            return payload

        best = weighted.iloc[0].to_dict()
        final_rows = ranked["final_rows"]
        best_config = str(best.get("config_name", ""))
        same_config = final_rows[final_rows["config_name"] == best_config].copy()
        rmse_std = safe_float(pd.to_numeric(same_config["rmse_test"], errors="coerce").std())
        rmse_mean = safe_float(pd.to_numeric(same_config["rmse_test"], errors="coerce").mean())
        repeated_corner = bool(len(same_config) >= 3 and rmse_std <= 0.03)
        residual_lag1 = np.nan

        try:
            row = pd.Series(best)
            cfg = {
                "sensor_lag_steps": row.get("p_sensor_lag_steps", np.nan),
                "solar_input_shift_steps": row.get("p_solar_input_shift_steps", np.nan),
                "qint_input_shift_steps": row.get("p_qint_input_shift_steps", np.nan),
                "hvac_lag_h": row.get("p_hvac_lag_h", np.nan),
            }
            self.adapter.prepare_runtime_for_config(cfg)
            p = {}
            for col in final_rows.columns:
                if col.startswith("p_") and pd.notna(row.get(col)):
                    p[col[2:]] = float(row[col])
            model = row.get("model")
            use_lag = model == "C_6state_lag"
            sim = self.adapter.ns["run_simulation"](model, p, use_solar_lag=use_lag, cfg=cfg)
            ti = np.asarray(self.adapter.ns["Ti"], dtype=float)
            resid = np.asarray(sim["Ti"], dtype=float) - ti
            mask = np.asarray(self.adapter.ns["test_idx"], dtype=bool)
            rr = resid[mask]
            rr = rr[np.isfinite(rr)]
            if rr.size > 2 and np.std(rr[:-1]) > 1e-12 and np.std(rr[1:]) > 1e-12:
                residual_lag1 = float(np.corrcoef(rr[:-1], rr[1:])[0, 1])
        except Exception:
            residual_lag1 = np.nan

        naive_rmse = self._naive_persistence_rmse()
        best_rmse = safe_float(best.get("rmse_test"))
        best_cycle_improvement = np.nan
        if len(cycle_summary_df) >= 2:
            best_cycle_improvement = safe_float(cycle_summary_df["best_multihorizon_score"].iloc[-2] - cycle_summary_df["best_multihorizon_score"].iloc[-1])

        classification = "clearly_improvable"
        bottleneck = "parameter_space_not_exhausted"
        best_long = safe_float(best.get("rmse_long_proxy", best.get("rmse_full_replay", np.nan)))
        rolling_p95 = safe_float(best.get("p95_30d_rmse_test_rolling", np.nan))
        bound_hits = listify_maybe(best.get("bounds_hit_flags", ""))
        historical_best = safe_float(pd.to_numeric(self.history_df.get("multihorizon_score", np.nan), errors="coerce").min()) if len(self.history_df) else np.nan
        if np.isfinite(best_rmse) and best_rmse <= DEFAULT_TARGET_RMSE and np.isfinite(best_long) and best_long <= max(0.75, DEFAULT_TARGET_RMSE + 0.35):
            classification = "target_achieved"
            bottleneck = "target_met"
        elif repeated_corner and np.isfinite(best_cycle_improvement) and best_cycle_improvement < ATTAINABILITY_IMPROVEMENT_EPS:
            classification = "near_a_local_floor"
            bottleneck = "repeated_near_duplicate_convergence"
        if np.isfinite(best_long) and np.isfinite(best_rmse) and best_long >= best_rmse + 0.50 and classification != "target_achieved":
            classification = "bottlenecked_by_missing_structure"
            bottleneck = "local_winner_does_not_generalize"
        if np.isfinite(residual_lag1) and abs(residual_lag1) > 0.45 and classification != "target_achieved":
            classification = "bottlenecked_by_missing_signals_or_data_alignment"
            bottleneck = "residual_autocorrelation_remains_high"
        if self.data_sanity.get("dominant_alignment_bottleneck") and classification != "target_achieved":
            classification = "bottlenecked_by_missing_signals_or_data_alignment"
            bottleneck = "history_and_data_sanity_point_to_alignment_issues"

        payload = {
            "generated_at": utc_now_iso(),
            "classification": classification,
            "bottleneck": bottleneck,
            "best_rmse_test": best_rmse,
            "best_rmse_long_proxy": best_long,
            "best_weighted_score": safe_float(best.get("weighted_score")),
            "rmse_std_within_best_config": rmse_std,
            "rmse_mean_within_best_config": rmse_mean,
            "repeated_corner": repeated_corner,
            "residual_lag1_test": residual_lag1,
            "naive_persistence_rmse_test": naive_rmse,
            "recent_best_cycle_improvement": best_cycle_improvement,
            "historical_best_multihorizon_score": historical_best,
            "best_p95_30d_rmse_test_rolling": rolling_p95,
            "bound_hits": "|".join(bound_hits),
        }
        self._write(payload)
        return payload

    def _naive_persistence_rmse(self) -> float:
        data = self.adapter.get_base_data()
        ti = np.asarray(data["Ti"], dtype=float)
        test_idx = np.asarray(data["test_idx"], dtype=bool)
        pred = shift_array(ti, 1)
        mask = test_idx & np.isfinite(ti) & np.isfinite(pred)
        if mask.sum() == 0:
            return np.nan
        return float(np.sqrt(np.mean((pred[mask] - ti[mask]) ** 2)))

    def _write(self, payload: dict[str, Any]) -> None:
        write_df(ATTAINABILITY_REPORT_CSV, pd.DataFrame([payload]))
        lines = [
            "# Attainability Report",
            "",
            f"- Generated at: {payload.get('generated_at', utc_now_iso())}",
            f"- Classification: {payload.get('classification', '')}",
            f"- Bottleneck: {payload.get('bottleneck', '')}",
            f"- Best RMSE test: {payload.get('best_rmse_test', np.nan)}",
            f"- Best long/full replay RMSE proxy: {payload.get('best_rmse_long_proxy', np.nan)}",
            f"- Best weighted score: {payload.get('best_weighted_score', np.nan)}",
            f"- RMSE std within best config: {payload.get('rmse_std_within_best_config', np.nan)}",
            f"- Residual lag-1 on test: {payload.get('residual_lag1_test', np.nan)}",
            f"- Naive persistence RMSE test: {payload.get('naive_persistence_rmse_test', np.nan)}",
            f"- Recent best-cycle improvement: {payload.get('recent_best_cycle_improvement', np.nan)}",
            f"- Historical best multihorizon score: {payload.get('historical_best_multihorizon_score', np.nan)}",
            f"- P95 rolling 30d RMSE: {payload.get('best_p95_30d_rmse_test_rolling', np.nan)}",
            f"- Bound hits: {payload.get('bound_hits', '')}",
        ]
        ATTAINABILITY_REPORT_MD.write_text("\n".join(lines) + "\n")


class PlotManager:
    def __init__(self, adapter: NotebookRunnerAdapter, logger: logging.Logger):
        self.adapter = adapter
        self.logger = logger
        PLOTS_ROOT.mkdir(parents=True, exist_ok=True)
        import matplotlib

        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt

        self.plt = plt

    def update_best_plots(
        self,
        ranked: dict[str, pd.DataFrame],
        previous_best: dict[str, Any],
        cycle_index: int | None = None,
        force: bool = False,
    ) -> dict[str, Any]:
        weighted = ranked.get("weighted", pd.DataFrame())
        final_rows = ranked.get("final_rows", pd.DataFrame())
        if len(weighted) == 0:
            return {"generated": False, "new_best": False, "message": "No final rows available."}

        best_row = weighted.iloc[0].copy()
        latest_family_dir = PLOTS_ROOT / "latest_by_family"
        latest_family_dir.mkdir(parents=True, exist_ok=True)

        manifest_rows: list[dict[str, Any]] = []
        for family, grp in weighted.groupby("family"):
            row = grp.iloc[0].copy()
            family_slug = slugify(family)
            family_dir = latest_family_dir / family_slug
            generated = self._generate_plot_bundle(
                row=row,
                bundle_dir=family_dir,
                title_prefix=f"Best {family}",
                cycle_index=cycle_index,
                snapshot=False,
            )
            manifest_rows.extend(generated)

        is_new_best = force or self._is_new_best(best_row, previous_best)
        bundle_dir = None
        if is_new_best:
            timestamp_slug = datetime.now().strftime("%Y%m%d_%H%M%S")
            cfg_slug = slugify(best_row.get("config_name", "best"))
            bundle_dir = PLOTS_ROOT / "best_snapshots" / f"{timestamp_slug}__cycle{int(cycle_index) if cycle_index is not None and np.isfinite(cycle_index) else 'na'}__{cfg_slug}"
            generated = self._generate_plot_bundle(
                row=best_row,
                bundle_dir=bundle_dir,
                title_prefix="New Best Candidate",
                cycle_index=cycle_index,
                snapshot=True,
            )
            manifest_rows.extend(generated)
            latest_best_dir = PLOTS_ROOT / "latest_best"
            if latest_best_dir.exists():
                shutil.rmtree(latest_best_dir)
            shutil.copytree(bundle_dir, latest_best_dir)
            write_json(
                BEST_PLOT_STATE_JSON,
                {
                    "generated_at": utc_now_iso(),
                    "cycle_index": cycle_index,
                    "config_name": best_row.get("config_name", ""),
                    "model": best_row.get("model", ""),
                    "rmse_test": safe_float(best_row.get("rmse_test")),
                    "weighted_score": safe_float(best_row.get("weighted_score")),
                    "bundle_dir": str(bundle_dir),
                    "latest_best_dir": str(latest_best_dir),
                },
            )
            self.logger.info(
                "NEW BEST DETECTED: config=%s | model=%s | rmse_test=%.4f | weighted=%.4f | plots=%s",
                best_row.get("config_name", ""),
                best_row.get("model", ""),
                safe_float(best_row.get("rmse_test")),
                safe_float(best_row.get("weighted_score")),
                latest_best_dir,
            )

        if manifest_rows:
            existing = read_csv_safe(PLOT_MANIFEST_CSV)
            df = pd.concat([existing, pd.DataFrame(manifest_rows)], ignore_index=True) if len(existing) else pd.DataFrame(manifest_rows)
            write_df(PLOT_MANIFEST_CSV, df)

        return {
            "generated": True,
            "new_best": is_new_best,
            "bundle_dir": str(bundle_dir) if bundle_dir else "",
        }

    def _is_new_best(self, candidate: pd.Series, previous_best: dict[str, Any]) -> bool:
        if not previous_best:
            return True
        prev_weighted = safe_float(previous_best.get("weighted_score", np.nan))
        prev_rmse = safe_float(previous_best.get("rmse_test", np.nan))
        cand_weighted = safe_float(candidate.get("weighted_score", np.nan))
        cand_rmse = safe_float(candidate.get("rmse_test", np.nan))
        if (not np.isfinite(prev_weighted)) and np.isfinite(cand_weighted):
            return True
        if np.isfinite(cand_weighted) and np.isfinite(prev_weighted):
            if cand_weighted < prev_weighted - 1e-9:
                return True
            if abs(cand_weighted - prev_weighted) <= 1e-9 and np.isfinite(cand_rmse) and cand_rmse < prev_rmse - 1e-9:
                return True
        return False

    def _generate_plot_bundle(
        self,
        row: pd.Series,
        bundle_dir: Path,
        title_prefix: str,
        cycle_index: int | None,
        snapshot: bool,
    ) -> list[dict[str, Any]]:
        bundle_dir.mkdir(parents=True, exist_ok=True)
        run = self.adapter.simulate_row(row)
        sim = run["sim"]
        df = run["df"]
        Ti = run["Ti"]
        X = run["X"]
        train_idx = run["train_idx"]
        test_idx = run["test_idx"]
        t = df.index
        residual = np.asarray(sim["Ti"], dtype=float) - np.asarray(Ti, dtype=float)
        Qsol = np.asarray(X["Qsolar"], dtype=float)
        Qint = np.asarray(X["Qint"], dtype=float)
        Ta = np.asarray(X["Ta"], dtype=float)
        plt = self.plt
        manifest_rows: list[dict[str, Any]] = []

        def save_current(fig_name: str) -> None:
            path = bundle_dir / fig_name
            plt.tight_layout()
            plt.savefig(path, dpi=160, bbox_inches="tight")
            plt.close()
            manifest_rows.append(
                {
                    "timestamp": utc_now_iso(),
                    "cycle_index": cycle_index,
                    "config_name": row.get("config_name", ""),
                    "model": row.get("model", ""),
                    "family": row.get("family", ""),
                    "plot_name": fig_name,
                    "path": str(path),
                    "snapshot": snapshot,
                }
            )

        plt.figure(figsize=(16, 10))
        ax1 = plt.subplot(3, 1, 1)
        ax1.plot(t, Ta, label="Ta")
        ax1.plot(t, Ti, label="Ti_measured", linewidth=1.1)
        ax1.plot(t, sim["Ti"], label="Ti_model", linewidth=1.1)
        if "Te" in sim:
            ax1.plot(t, sim["Te"], label="Te_model", linewidth=1.0, alpha=0.9)
        ax1.set_title(f"{title_prefix}: full timeseries")
        ax1.grid(True)
        ax1.legend(loc="best")

        ax2 = plt.subplot(3, 1, 2, sharex=ax1)
        ax2.plot(t, Qsol, label="Qsolar_in", linewidth=0.9)
        ax2.plot(t, Qint, label="Qint", linewidth=0.9)
        ax2.plot(t, X["Qhc"], label="Qhc", linewidth=0.9)
        ax2.grid(True)
        ax2.legend(loc="best")
        ax2.set_ylabel("W")

        ax3 = plt.subplot(3, 1, 3, sharex=ax1)
        ax3.plot(t, residual, label="Residual", linewidth=0.9)
        ax3.fill_between(t, residual, where=test_idx, alpha=0.15, label="test", step="pre")
        ax3.grid(True)
        ax3.legend(loc="best")
        ax3.set_ylabel("Ti_model - Ti_measured")
        save_current("timeseries_full.png")

        roll = pd.Series(Qsol).rolling(int(round(86400 / self.adapter.dt_seconds)), min_periods=1).mean().to_numpy()
        peak_idx = int(np.nanargmax(roll))
        pts_per_day = int(round(86400 / self.adapter.dt_seconds))
        win = slice(max(0, peak_idx - 7 * pts_per_day), min(len(Qsol), peak_idx + 7 * pts_per_day))
        plt.figure(figsize=(16, 7))
        ax1 = plt.subplot(2, 1, 1)
        ax1.plot(t[win], Qsol[win], label="Qsolar_in", linewidth=1.0)
        ax1.grid(True)
        ax1.legend(loc="best")
        ax1.set_title(f"{title_prefix}: solar spikes vs temperature response")
        ax2 = plt.subplot(2, 1, 2, sharex=ax1)
        ax2.plot(t[win], Ti[win], label="Ti_measured", linewidth=1.0)
        ax2.plot(t[win], sim["Ti"][win], label="Ti_model", linewidth=1.0)
        if "Te" in sim:
            ax2.plot(t[win], sim["Te"][win], label="Te_model", linewidth=0.9, alpha=0.8)
        ax2.grid(True)
        ax2.legend(loc="best")
        save_current("solar_response_window.png")

        plt.figure(figsize=(7, 5))
        mask = test_idx & np.isfinite(Qsol) & np.isfinite(residual)
        plt.scatter(Qsol[mask], residual[mask], s=6, alpha=0.2)
        plt.axhline(0.0, linewidth=1)
        plt.grid(True)
        plt.xlabel("Qsolar_in [W]")
        plt.ylabel("Residual [degC]")
        plt.title(f"{title_prefix}: residual vs Qsolar")
        save_current("residual_vs_qsolar.png")

        plt.figure(figsize=(7, 5))
        mask = test_idx & np.isfinite(Qint) & np.isfinite(residual)
        plt.scatter(Qint[mask], residual[mask], s=6, alpha=0.2)
        plt.axhline(0.0, linewidth=1)
        plt.grid(True)
        plt.xlabel("Qint [W]")
        plt.ylabel("Residual [degC]")
        plt.title(f"{title_prefix}: residual vs Qint")
        save_current("residual_vs_qint.png")

        daily_df = self.adapter.ns["daily_amplitude_dataframe"](df.index, Ti, sim["Ti"], test_idx)
        if len(daily_df):
            plt.figure(figsize=(8, 5))
            plt.scatter(daily_df["amp_meas"], daily_df["amp_pred"], s=16, alpha=0.7)
            max_amp = np.nanmax(np.r_[daily_df["amp_meas"].to_numpy(dtype=float), daily_df["amp_pred"].to_numpy(dtype=float)])
            if np.isfinite(max_amp):
                plt.plot([0, max_amp], [0, max_amp], linewidth=1)
            plt.grid(True)
            plt.xlabel("Daily amplitude measured [degC]")
            plt.ylabel("Daily amplitude model [degC]")
            plt.title(f"{title_prefix}: daily amplitude measured vs model")
            save_current("daily_amplitude_scatter.png")

            plt.figure(figsize=(8, 5))
            if "amp_ratio" in daily_df.columns:
                ratio = pd.to_numeric(daily_df["amp_ratio"], errors="coerce").dropna()
            elif {"amp_meas", "amp_pred"}.issubset(daily_df.columns):
                ratio = (pd.to_numeric(daily_df["amp_pred"], errors="coerce") / (pd.to_numeric(daily_df["amp_meas"], errors="coerce") + 1e-12)).dropna()
            else:
                ratio = pd.Series(dtype=float)
            plt.hist(ratio, bins=min(40, max(8, len(ratio))))
            plt.grid(True)
            plt.xlabel("Daily amplitude ratio")
            plt.ylabel("Count")
            plt.title(f"{title_prefix}: histogram of daily amplitude ratio")
            save_current("daily_amplitude_ratio_hist.png")

        summary = {
            "generated_at": utc_now_iso(),
            "cycle_index": cycle_index,
            "config_name": row.get("config_name", ""),
            "model": row.get("model", ""),
            "family": row.get("family", ""),
            "rmse_test": safe_float(row.get("rmse_test")),
            "weighted_score": safe_float(row.get("weighted_score")),
            "abs_corr_qsolar": safe_float(row.get("abs_corr_qsolar")),
            "daily_amp_ratio_mean_test": safe_float(row.get("daily_amp_ratio_mean_test")),
            "bundle_dir": str(bundle_dir),
        }
        write_json(bundle_dir / "plot_bundle_summary.json", summary)
        return manifest_rows


class StructuralMutationEngine:
    def __init__(
        self,
        history_df: pd.DataFrame,
        learned_conclusions: dict[str, Any],
        data_sanity: dict[str, Any],
        logger: logging.Logger,
    ):
        self.history_df = history_df.copy() if len(history_df) else pd.DataFrame()
        self.learned_conclusions = learned_conclusions
        self.data_sanity = data_sanity
        self.logger = logger

    def recommend(self, current_ranked: dict[str, pd.DataFrame], cycle_index: int) -> list[dict[str, Any]]:
        weighted = current_ranked.get("weighted", pd.DataFrame())
        best = weighted.iloc[0].to_dict() if len(weighted) else {}
        recommendations: list[dict[str, Any]] = []
        q0 = safe_float(best.get("p_q0", best.get("q0_fit", np.nan)))
        abs_corr_long = safe_float(best.get("abs_corr_qsolar_long_proxy", best.get("abs_corr_qsolar", np.nan)))
        rolling_worst = safe_float(best.get("max_30d_rmse_test_rolling", np.nan))
        if (not np.isfinite(q0)) or q0 >= 0.9 * 60.0 or "missing_constant_background_gain" in self.learned_conclusions.get("likely_bottlenecks", []):
            recommendations.append({"tag": "q_bg_air", "reason": "q0 remains high or history still points to a missing background gain."})
        if self.data_sanity.get("dominant_alignment_bottleneck") or ("sensor_or_measurement_lag" in self.learned_conclusions.get("likely_bottlenecks", [])):
            recommendations.append({"tag": "sensor_lag", "reason": "data sanity and history both leave measurement lag plausible."})
        solar_lag_suggestion = abs(int(self.data_sanity.get("solar_lag_suggestion", {}).get("best_lag", 0) or 0))
        if solar_lag_suggestion >= 1 or ("input_timing_misalignment" in self.learned_conclusions.get("likely_bottlenecks", [])):
            recommendations.append({"tag": "solar_input_shift", "reason": "solar/input timing misalignment remains plausible."})
        qint_lag_suggestion = abs(int(self.data_sanity.get("qint_lag_suggestion", {}).get("best_lag", 0) or 0))
        if qint_lag_suggestion >= 1:
            recommendations.append({"tag": "qint_input_shift", "reason": "internal-gain timing mismatch still looks plausible from lag scans."})
        if cycle_index >= 2 and (np.isfinite(abs_corr_long) and abs_corr_long > 0.18 or np.isfinite(rolling_worst) and rolling_worst > 1.0):
            recommendations.append({"tag": "hvac_lag", "reason": "rolling worst-case behavior suggests unresolved fast dynamics."})
        nonlinear_hist = self.history_df[
            self.history_df.get("nonlinear_solar_mode", pd.Series(dtype=object)).astype(str).str.lower().eq("knee")
        ].copy()
        if cycle_index >= 3 and len(nonlinear_hist) and np.isfinite(abs_corr_long) and abs_corr_long > 0.22:
            recommendations.append({"tag": "nonlinear_solar", "reason": "nonlinear solar remains secondary, but residual solar spikes still justify a focused retest."})
        return recommendations


class StructuralHypothesisManager:
    def __init__(self, learned_conclusions: dict[str, Any], data_sanity: dict[str, Any]):
        self.learned_conclusions = learned_conclusions
        self.data_sanity = data_sanity

    def suggested_rescue_order(self) -> list[str]:
        order = ["q_bg_air", "sensor_lag", "solar_input_shift", "hvac_lag"]
        if self.data_sanity.get("dominant_alignment_bottleneck"):
            return ["sensor_lag", "solar_input_shift", "q_bg_air", "hvac_lag"]
        return order


class ConfigGenerator:
    def __init__(
        self,
        history_df: pd.DataFrame,
        learned_conclusions: dict[str, Any],
        data_sanity: dict[str, Any],
        objective_designer: ObjectiveDesigner,
        logger: logging.Logger,
        research_branch: str = DEFAULT_RESEARCH_BRANCH,
    ):
        self.history_df = history_df.copy() if len(history_df) else pd.DataFrame()
        self.learned_conclusions = learned_conclusions
        self.data_sanity = data_sanity
        self.objective_designer = objective_designer
        self.logger = logger
        self.research_branch = research_branch or DEFAULT_RESEARCH_BRANCH
        self.reference_autonomous_candidates = read_csv_safe(REFERENCE_AUTONOMOUS_CANDIDATE_REGISTRY_CSV)
        self.reference_autonomous_weighted = read_csv_safe(REFERENCE_AUTONOMOUS_MULTIHORIZON_SCORE_CSV)
        self.reference_autonomous_best = read_csv_safe(REFERENCE_AUTONOMOUS_BEST_RUN_REPORT_CSV)
        self.reference_control_aware_candidates = read_csv_safe(REFERENCE_CONTROL_AWARE_CANDIDATE_REGISTRY_CSV)
        self.reference_control_aware_weighted = read_csv_safe(REFERENCE_CONTROL_AWARE_MULTIHORIZON_SCORE_CSV)
        self.reference_control_aware_best = read_csv_safe(REFERENCE_CONTROL_AWARE_BEST_RUN_REPORT_CSV)
        self.reference_control_ce_candidates = read_csv_safe(REFERENCE_CONTROL_CE_CANDIDATE_REGISTRY_CSV)
        self.reference_control_ce_weighted = read_csv_safe(REFERENCE_CONTROL_CE_MULTIHORIZON_SCORE_CSV)
        self.reference_control_ce_best = read_csv_safe(REFERENCE_CONTROL_CE_BEST_RUN_REPORT_CSV)
        self.reference_control_ce_hump_candidates = read_csv_safe(REFERENCE_CONTROL_CE_HUMP_CANDIDATE_REGISTRY_CSV)
        self.reference_control_ce_hump_weighted = read_csv_safe(REFERENCE_CONTROL_CE_HUMP_MULTIHORIZON_SCORE_CSV)
        self.reference_control_ce_hump_best = read_csv_safe(REFERENCE_CONTROL_CE_HUMP_BEST_RUN_REPORT_CSV)
        self.reference_control_ce_sweetspot_candidates = read_csv_safe(REFERENCE_CONTROL_CE_SWEETSPOT_CANDIDATE_REGISTRY_CSV)
        self.reference_control_ce_sweetspot_weighted = read_csv_safe(REFERENCE_CONTROL_CE_SWEETSPOT_MULTIHORIZON_SCORE_CSV)
        self.reference_control_ce_sweetspot_best = read_csv_safe(REFERENCE_CONTROL_CE_SWEETSPOT_BEST_RUN_REPORT_CSV)
        self.reference_control_ce_moonshot_55k_candidates = read_csv_safe(REFERENCE_CONTROL_CE_MOONSHOT_55K_CANDIDATE_REGISTRY_CSV)
        self.reference_control_ce_moonshot_55k_weighted = read_csv_safe(REFERENCE_CONTROL_CE_MOONSHOT_55K_MULTIHORIZON_SCORE_CSV)
        self.reference_control_ce_moonshot_55k_best = read_csv_safe(REFERENCE_CONTROL_CE_MOONSHOT_55K_BEST_RUN_REPORT_CSV)
        self.reference_control_ce_moonshot_80k_candidates = read_csv_safe(REFERENCE_CONTROL_CE_MOONSHOT_80K_CANDIDATE_REGISTRY_CSV)
        self.reference_control_ce_moonshot_80k_weighted = read_csv_safe(REFERENCE_CONTROL_CE_MOONSHOT_80K_MULTIHORIZON_SCORE_CSV)
        self.reference_control_ce_moonshot_80k_best = read_csv_safe(REFERENCE_CONTROL_CE_MOONSHOT_80K_BEST_RUN_REPORT_CSV)
        self.reference_control_ce_moonshot_80k_guarded_candidates = read_csv_safe(REFERENCE_CONTROL_CE_MOONSHOT_80K_GUARDED_CANDIDATE_REGISTRY_CSV)
        self.reference_control_ce_moonshot_80k_guarded_weighted = read_csv_safe(REFERENCE_CONTROL_CE_MOONSHOT_80K_GUARDED_MULTIHORIZON_SCORE_CSV)
        self.reference_control_ce_moonshot_80k_guarded_best = read_csv_safe(REFERENCE_CONTROL_CE_MOONSHOT_80K_GUARDED_BEST_RUN_REPORT_CSV)
        self.mutation_engine = StructuralMutationEngine(
            history_df=self.history_df,
            learned_conclusions=self.learned_conclusions,
            data_sanity=self.data_sanity,
            logger=self.logger,
        )

    def generate(
        self,
        cycle_index: int,
        current_ranked: dict[str, pd.DataFrame],
        mode: str,
    ) -> list[ExperimentDefinition]:
        if self.research_branch == CONTROL_AWARE_RESEARCH_BRANCH:
            return self._generate_control_branch(cycle_index, current_ranked, mode)
        if self.research_branch == CONTROL_CE_RESEARCH_BRANCH:
            return self._generate_control_ce_branch(cycle_index, current_ranked, mode)
        if self.research_branch == CONTROL_CE_HUMP_RESEARCH_BRANCH:
            return self._generate_control_ce_hump_branch(cycle_index, current_ranked, mode)
        if self.research_branch == CONTROL_CE_SWEETSPOT_RESEARCH_BRANCH:
            return self._generate_control_ce_sweetspot_branch(cycle_index, current_ranked, mode)
        if self.research_branch in {
            CONTROL_CE_MOONSHOT_80K_RESEARCH_BRANCH,
            CONTROL_CE_MOONSHOT_55K_RESEARCH_BRANCH,
            CONTROL_CE_MOONSHOT_80K_GUARDED_RESEARCH_BRANCH,
        }:
            return self._generate_control_ce_moonshot_branch(cycle_index, current_ranked, mode)
        if self.research_branch in {
            CONTROL_CE_GRAND_TIMING_55K_RESEARCH_BRANCH,
            CONTROL_CE_GRAND_SOLAR_55K_RESEARCH_BRANCH,
            CONTROL_CE_GRAND_ROBUST_80K_RESEARCH_BRANCH,
        }:
            return self._generate_control_ce_grand_branch(cycle_index, current_ranked, mode)
        if cycle_index == 0:
            configs = self._initial_cycle(cycle_index, mode)
        else:
            configs = self._followup_cycle(cycle_index, current_ranked, mode)
        return configs

    def _initial_cycle(self, cycle_index: int, mode: str) -> list[ExperimentDefinition]:
        best_c = self._best_seed_row(model="C_6state_lag")
        best_b = self._best_seed_row(model="B_6state")
        configs: list[ExperimentDefinition] = []
        order = 0

        if mode in {"exploit", "full"}:
            order += 1
            configs.append(self._make_c_locked_local(cycle_index, order, best_c, variant="local"))
            order += 1
            configs.append(self._make_c_locked_local(cycle_index, order, best_c, variant="bias_tight"))
            order += 1
            configs.append(self._make_c_locked_local(cycle_index, order, best_c, variant="high_airfrac"))
            order += 1
            configs.append(self._make_b_control(cycle_index, order, best_b))

        if mode in {"full"}:
            order += 1
            configs.append(self._make_c_ablation_unlock_oa(cycle_index, order, best_c))
            order += 1
            configs.append(self._make_c_ablation_no_qint(cycle_index, order, best_c))

        if mode == "structural":
            configs.extend(self._make_structural_rescues(cycle_index, order, best_c, force=True))

        return configs

    def _followup_cycle(self, cycle_index: int, current_ranked: dict[str, pd.DataFrame], mode: str) -> list[ExperimentDefinition]:
        configs: list[ExperimentDefinition] = []
        order = 0
        weighted = current_ranked.get("weighted", pd.DataFrame())
        if len(weighted):
            c_candidates = weighted[(weighted["model"] == "C_6state_lag") & (weighted["admissible_bool"] == True)].copy()
        else:
            c_candidates = pd.DataFrame()
        if len(c_candidates) == 0:
            c_candidates = self._history_candidates("C_6state_lag")

        top_seeds = c_candidates.head(3).to_dict("records") if len(c_candidates) else []
        for idx, seed in enumerate(top_seeds, start=1):
            order += 1
            configs.append(self._make_zoom_config(cycle_index, order, seed, idx))

        if mode in {"exploit", "full"} and len(c_candidates):
            order += 1
            configs.append(self._make_bias_refinement(cycle_index, order, top_seeds[0]))

        if mode == "full" and len(c_candidates):
            order += 1
            configs.append(self._make_c_ablation_unlock_oa(cycle_index, order, top_seeds[0]))

        if mode in {"structural", "full"} and self._should_trigger_rescue(cycle_index, current_ranked):
            configs.extend(self._make_structural_rescues(cycle_index, order, top_seeds[0] if top_seeds else self._best_seed_row("C_6state_lag"), force=False))

        if mode in {"exploit", "full"} and cycle_index % 2 == 1:
            order += 1
            configs.append(self._make_b_control(cycle_index, order, self._best_seed_row("B_6state")))

        return configs

    def _generate_control_branch(self, cycle_index: int, current_ranked: dict[str, pd.DataFrame], mode: str) -> list[ExperimentDefinition]:
        seed = self._reference_current_best_c(current_ranked)
        configs: list[ExperimentDefinition] = []
        order = 0
        if cycle_index == 0:
            order += 1
            configs.append(self._make_control_reference(cycle_index, order, seed))
            order += 1
            configs.append(self._make_control_proxy_variant(cycle_index, order, seed, variant="p_err"))
            order += 1
            configs.append(self._make_control_proxy_variant(cycle_index, order, seed, variant="p_err_ie"))
            order += 1
            configs.append(self._make_control_proxy_variant(cycle_index, order, seed, variant="deadband_ie"))
            order += 1
            configs.append(self._make_control_proxy_variant(cycle_index, order, seed, variant="bounded_gated"))
            return configs

        gate = self._control_proxy_stage_gate(current_ranked)
        self.logger.info("Control proxy gate at cycle %d: passed=%s details=%s", cycle_index, gate["passed"], gate)
        best_proxy_seed = self._best_control_variant_seed(current_ranked, "p_err") or gate.get("best_proxy_seed", {}) or seed
        best_deadband_seed = self._best_control_variant_seed(current_ranked, "deadband_ie") or best_proxy_seed
        order += 1
        configs.append(self._make_control_proxy_refinement(cycle_index, order, best_proxy_seed))
        order += 1
        configs.append(self._make_control_proxy_variant(cycle_index, order, best_proxy_seed, variant="p_err_tight_reg"))
        order += 1
        configs.append(self._make_control_proxy_variant(cycle_index, order, best_proxy_seed, variant="p_err_schedule_gate_on"))
        order += 1
        configs.append(self._make_control_proxy_variant(cycle_index, order, best_proxy_seed, variant="p_err_schedule_gate_off"))
        order += 1
        configs.append(self._make_control_proxy_variant(cycle_index, order, best_deadband_seed, variant="deadband_zoom"))
        if gate["passed"] and not gate["embedded_pi_already_run"]:
            self.logger.info(
                "Control proxy gate passed at cycle %d, but embedded PI remains deferred until a later stronger batch.",
                cycle_index,
            )
        return configs

    def _reference_current_best_c(self, current_ranked: dict[str, pd.DataFrame]) -> dict[str, Any]:
        weighted = current_ranked.get("weighted", pd.DataFrame())
        if len(weighted):
            subset = weighted[weighted.get("model", "").astype(str) == "C_6state_lag"]
            if len(subset):
                return subset.iloc[0].to_dict()
        for frame in [self.reference_autonomous_weighted, self.reference_autonomous_best, self.reference_autonomous_candidates]:
            if len(frame) == 0:
                continue
            model_col = "model" if "model" in frame.columns else "model_name"
            subset = frame[frame[model_col].astype(str) == "C_6state_lag"].copy()
            if len(subset):
                sort_cols = [c for c in ["weighted_score", "multihorizon_score", "rmse_full_replay", "rmse_test"] if c in subset.columns]
                if sort_cols:
                    subset = subset.sort_values(sort_cols, na_position="last")
                return subset.iloc[0].to_dict()
        return self._best_seed_row("C_6state_lag")

    def _best_control_variant_seed(self, current_ranked: dict[str, pd.DataFrame], variant: str) -> dict[str, Any]:
        final_rows = current_ranked.get("final_rows", pd.DataFrame())
        if len(final_rows) == 0 or "control_variant" not in final_rows.columns:
            return {}
        subset = final_rows[final_rows["control_variant"].astype(str) == variant].copy()
        if len(subset) == 0:
            return {}
        sort_cols = [c for c in ["selection_score", "weighted_score", "rmse_full_replay", "rmse_test"] if c in subset.columns]
        if not sort_cols:
            sort_cols = [c for c in ["rmse_full_replay", "rmse_test"] if c in subset.columns]
        if sort_cols:
            subset = subset.sort_values(sort_cols, na_position="last")
        return subset.iloc[0].to_dict()

    def _best_ce_variant_seed(
        self,
        current_ranked: dict[str, pd.DataFrame],
        variant: str | list[str],
        *,
        stage: str | None = None,
    ) -> dict[str, Any]:
        final_rows = current_ranked.get("final_rows", pd.DataFrame())
        if len(final_rows) == 0 or "control_variant" not in final_rows.columns:
            return {}
        variants = set(dedupe_strings(listify_maybe(variant)))
        subset = final_rows[final_rows["control_variant"].astype(str).isin(variants)].copy()
        if stage is not None and "control_stage" in subset.columns:
            subset = subset[subset["control_stage"].astype(str) == stage].copy()
        if len(subset) == 0:
            return {}
        sort_cols = [c for c in ["selection_score", "weighted_score", "rmse_full_replay", "annual_late_year_rmse", "rmse_test"] if c in subset.columns]
        if not sort_cols:
            sort_cols = [c for c in ["rmse_full_replay", "rmse_test"] if c in subset.columns]
        if sort_cols:
            subset = subset.sort_values(sort_cols, na_position="last")
        return subset.iloc[0].to_dict()

    def _control_proxy_stage_gate(self, current_ranked: dict[str, pd.DataFrame]) -> dict[str, Any]:
        final_rows = current_ranked.get("final_rows", pd.DataFrame())
        if len(final_rows) == 0:
            return {"passed": False, "reason": "no_control_rows_yet", "embedded_pi_already_run": False, "best_proxy_seed": {}}

        stage_col = final_rows.get("control_stage", pd.Series("", index=final_rows.index)).astype(str)
        proxy_rows = final_rows[stage_col.eq("proxy")].copy()
        baseline_rows = final_rows[stage_col.eq("baseline_reference")].copy()
        embedded_pi_rows = final_rows[stage_col.eq("embedded_pi")].copy()
        if len(proxy_rows) == 0 or len(baseline_rows) == 0:
            return {
                "passed": False,
                "reason": "insufficient_proxy_or_baseline_rows",
                "embedded_pi_already_run": len(embedded_pi_rows) > 0,
                "best_proxy_seed": proxy_rows.sort_values(["weighted_score", "rmse_test"], na_position="last").iloc[0].to_dict() if len(proxy_rows) else {},
            }

        best_proxy = proxy_rows.sort_values(["weighted_score", "rmse_full_replay", "rmse_test"], na_position="last").iloc[0]
        best_baseline = baseline_rows.sort_values(["weighted_score", "rmse_full_replay", "rmse_test"], na_position="last").iloc[0]
        proxy_score = safe_float(best_proxy.get("weighted_score", np.nan))
        baseline_score = safe_float(best_baseline.get("weighted_score", np.nan))
        proxy_amp = safe_float(best_proxy.get("abs_amp_error_365d_or_full", np.nan))
        baseline_amp = safe_float(best_baseline.get("abs_amp_error_365d_or_full", np.nan))
        proxy_auto = abs(safe_float(best_proxy.get("residual_autocorr_lag1_full_replay", np.nan)))
        baseline_auto = abs(safe_float(best_baseline.get("residual_autocorr_lag1_full_replay", np.nan)))
        proxy_offset = safe_float(best_proxy.get("offset_reliance_abs", np.nan))
        baseline_offset = safe_float(best_baseline.get("offset_reliance_abs", np.nan))
        proxy_wall = safe_float(best_proxy.get("wall_flux_full_replay_rmse_mean", np.nan))
        baseline_wall = safe_float(best_baseline.get("wall_flux_full_replay_rmse_mean", np.nan))

        wins = 0
        if np.isfinite(proxy_score) and np.isfinite(baseline_score) and proxy_score < baseline_score - 0.03:
            wins += 1
        if np.isfinite(safe_float(best_proxy.get("rmse_test", np.nan))) and np.isfinite(safe_float(best_baseline.get("rmse_test", np.nan))) and safe_float(best_proxy.get("rmse_test", np.nan)) < safe_float(best_baseline.get("rmse_test", np.nan)) - 0.02:
            wins += 1
        if np.isfinite(proxy_amp) and np.isfinite(baseline_amp) and proxy_amp < baseline_amp - 0.05:
            wins += 1
        if np.isfinite(proxy_auto) and np.isfinite(baseline_auto) and proxy_auto < baseline_auto - 0.05:
            wins += 1
        if np.isfinite(proxy_offset) and np.isfinite(baseline_offset) and proxy_offset < baseline_offset - 1.0:
            wins += 1
        wall_not_worse = (not np.isfinite(proxy_wall)) or (not np.isfinite(baseline_wall)) or proxy_wall <= baseline_wall + 0.20
        passed = wins >= 3 and wall_not_worse and safe_float(best_proxy.get("control_energy_share_abs_full_replay", np.nan), 0.0) <= 0.90
        return {
            "passed": passed,
            "wins": wins,
            "wall_not_worse": wall_not_worse,
            "embedded_pi_already_run": len(embedded_pi_rows) > 0,
            "best_proxy_seed": best_proxy.to_dict(),
            "best_baseline_seed": best_baseline.to_dict(),
            "score_delta": baseline_score - proxy_score if np.isfinite(proxy_score) and np.isfinite(baseline_score) else np.nan,
            "amp_delta": baseline_amp - proxy_amp if np.isfinite(proxy_amp) and np.isfinite(baseline_amp) else np.nan,
            "autocorr_delta": baseline_auto - proxy_auto if np.isfinite(proxy_auto) and np.isfinite(baseline_auto) else np.nan,
            "offset_delta": baseline_offset - proxy_offset if np.isfinite(proxy_offset) and np.isfinite(baseline_offset) else np.nan,
        }

    def _reference_control_aware_variant_seed(self, variant: str) -> dict[str, Any]:
        for frame in [self.reference_control_aware_weighted, self.reference_control_aware_best, self.reference_control_aware_candidates]:
            if len(frame) == 0 or "control_variant" not in frame.columns:
                continue
            subset = frame[frame["control_variant"].astype(str) == variant].copy()
            if len(subset) == 0:
                continue
            sort_cols = [c for c in ["selection_score", "weighted_score", "rmse_full_replay", "annual_late_year_rmse", "rmse_test"] if c in subset.columns]
            if sort_cols:
                subset = subset.sort_values(sort_cols, na_position="last")
            return subset.iloc[0].to_dict()
        return {}

    def _reference_control_ce_variant_seed(
        self,
        variant: str | None = None,
        *,
        stage: str | None = None,
    ) -> dict[str, Any]:
        for frame in [self.reference_control_ce_weighted, self.reference_control_ce_best, self.reference_control_ce_candidates]:
            if len(frame) == 0:
                continue
            subset = frame.copy()
            model_col = "model" if "model" in subset.columns else "model_name" if "model_name" in subset.columns else None
            if model_col is not None:
                subset = subset[subset[model_col].astype(str) == "C_6state_lag"].copy()
            if variant is not None:
                if "control_variant" not in subset.columns:
                    continue
                subset = subset[subset["control_variant"].astype(str) == variant].copy()
            if stage is not None:
                if "control_stage" not in subset.columns:
                    continue
                subset = subset[subset["control_stage"].astype(str) == stage].copy()
            if len(subset) == 0:
                continue
            sort_cols = [c for c in ["selection_score", "weighted_score", "rmse_full_replay", "annual_late_year_rmse", "rmse_test"] if c in subset.columns]
            if not sort_cols:
                sort_cols = [c for c in ["rmse_full_replay", "rmse_test"] if c in subset.columns]
            if sort_cols:
                subset = subset.sort_values(sort_cols, na_position="last")
            return subset.iloc[0].to_dict()
        return {}

    def _reference_control_ce_quick_anchor(self) -> dict[str, Any]:
        return (
            self._reference_control_ce_variant_seed("final_ce_lower", stage="ce_cap_final")
            or self._reference_control_ce_variant_seed("final_ref_confirm", stage="ce_cap_final")
            or self._reference_control_ce_variant_seed("ce_cap_p_err", stage="ce_cap_stage2")
            or self._reference_control_ce_variant_seed(stage="ce_cap_final")
            or self._reference_control_ce_variant_seed()
            or self._reference_control_aware_variant_seed("p_err")
            or self._reference_current_best_c({})
        )

    def _reference_control_ce_hump_seed(
        self,
        config_name: str | None = None,
        *,
        start: int | None = None,
    ) -> dict[str, Any]:
        for frame in [
            self.reference_control_ce_hump_candidates,
            self.reference_control_ce_hump_weighted,
            self.reference_control_ce_hump_best,
        ]:
            if len(frame) == 0:
                continue
            subset = frame.copy()
            model_col = "model" if "model" in subset.columns else "model_name" if "model_name" in subset.columns else None
            if model_col is not None:
                subset = subset[subset[model_col].astype(str) == "C_6state_lag"].copy()
            if config_name is not None:
                if "config_name" not in subset.columns:
                    continue
                subset = subset[subset["config_name"].astype(str) == config_name].copy()
            if start is not None:
                if "start" not in subset.columns:
                    continue
                subset = subset[pd.to_numeric(subset["start"], errors="coerce") == float(start)].copy()
            if len(subset) == 0:
                continue
            sort_cols = [
                c
                for c in [
                    "annual_late_year_rmse",
                    "rmse_window_90d",
                    "rmse_window_30d",
                    "rmse_test",
                    "selection_score",
                ]
                if c in subset.columns
            ]
            if sort_cols:
                subset = subset.sort_values(sort_cols, na_position="last")
            return subset.iloc[0].to_dict()
        return {}

    def _reference_control_ce_sweetspot_anchor(self) -> dict[str, Any]:
        return (
            self._reference_control_ce_hump_seed("cycle01_ce_hump_x0p50", start=0)
            or self._reference_control_ce_hump_seed("cycle01_ce_hump_x0p25", start=0)
            or self._reference_control_ce_hump_seed("cycle00_ce_hump_x0p01", start=0)
            or self._reference_control_ce_hump_seed()
            or self._reference_control_ce_quick_anchor()
        )

    def _reference_control_ce_sweetspot_seed(
        self,
        config_name: str | None = None,
        *,
        start: int | None = None,
    ) -> dict[str, Any]:
        for frame in [
            self.reference_control_ce_sweetspot_candidates,
            self.reference_control_ce_sweetspot_weighted,
            self.reference_control_ce_sweetspot_best,
        ]:
            if len(frame) == 0:
                continue
            subset = frame.copy()
            model_col = "model" if "model" in subset.columns else "model_name" if "model_name" in subset.columns else None
            if model_col is not None:
                subset = subset[subset[model_col].astype(str) == "C_6state_lag"].copy()
            if config_name is not None:
                if "config_name" not in subset.columns:
                    continue
                subset = subset[subset["config_name"].astype(str) == config_name].copy()
            if start is not None:
                if "start" not in subset.columns:
                    continue
                subset = subset[pd.to_numeric(subset["start"], errors="coerce") == float(start)].copy()
            if len(subset) == 0:
                continue
            sort_cols = [
                c
                for c in [
                    "selection_score",
                    "annual_late_year_rmse",
                    "rmse_window_90d",
                    "rmse_window_30d",
                    "rmse_test",
                ]
                if c in subset.columns
            ]
            if sort_cols:
                subset = subset.sort_values(sort_cols, na_position="last")
            return subset.iloc[0].to_dict()
        return {}

    def _reference_control_ce_moonshot_anchor(self, profile: str) -> dict[str, Any]:
        if profile == "55k":
            return (
                self._reference_control_ce_sweetspot_seed("cycle00_ce_sweetspot_ce55k_ref", start=0)
                or self._reference_control_ce_sweetspot_seed("cycle00_ce_sweetspot_ce55k_ref")
                or self._reference_control_ce_sweetspot_seed("cycle00_ce_sweetspot_ce80k_ref", start=0)
                or self._reference_control_ce_sweetspot_anchor()
            )
        return (
            self._reference_control_ce_sweetspot_seed("cycle00_ce_sweetspot_ce80k_ref", start=0)
            or self._reference_control_ce_sweetspot_seed("cycle00_ce_sweetspot_ce80k_ref")
            or self._reference_control_ce_sweetspot_seed("cycle00_ce_sweetspot_ce55k_ref", start=0)
            or self._reference_control_ce_sweetspot_anchor()
        )

    def _reference_control_ce_existing_moonshot_seed(
        self,
        profile: str,
        config_name: str | None = None,
        *,
        start: int | None = None,
    ) -> dict[str, Any]:
        if profile == "55k":
            frames = [
                self.reference_control_ce_moonshot_55k_candidates,
                self.reference_control_ce_moonshot_55k_weighted,
                self.reference_control_ce_moonshot_55k_best,
            ]
        elif profile == "80k_guarded":
            frames = [
                self.reference_control_ce_moonshot_80k_guarded_candidates,
                self.reference_control_ce_moonshot_80k_guarded_weighted,
                self.reference_control_ce_moonshot_80k_guarded_best,
            ]
        else:
            frames = [
                self.reference_control_ce_moonshot_80k_candidates,
                self.reference_control_ce_moonshot_80k_weighted,
                self.reference_control_ce_moonshot_80k_best,
            ]
        for frame in frames:
            if len(frame) == 0:
                continue
            subset = frame.copy()
            model_col = "model" if "model" in subset.columns else "model_name" if "model_name" in subset.columns else None
            if model_col is not None:
                subset = subset[subset[model_col].astype(str) == "C_6state_lag"].copy()
            if config_name is not None:
                if "config_name" not in subset.columns:
                    continue
                subset = subset[subset["config_name"].astype(str) == config_name].copy()
            if start is not None:
                if "start" not in subset.columns:
                    continue
                subset = subset[pd.to_numeric(subset["start"], errors="coerce") == float(start)].copy()
            if len(subset) == 0:
                continue
            sort_cols = [
                c
                for c in [
                    "selection_score",
                    "rmse_full_replay",
                    "annual_late_year_rmse",
                    "rmse_test_30d",
                    "rmse_test_90d",
                    "rmse_test",
                ]
                if c in subset.columns
            ]
            if sort_cols:
                subset = subset.sort_values(sort_cols, na_position="last")
            return subset.iloc[0].to_dict()
        return {}

    def _reference_control_ce_grand_anchor(self, profile: str) -> dict[str, Any]:
        if profile == "timing_55k":
            return (
                self._reference_control_ce_existing_moonshot_seed("55k", "cycle00_moonshot_55k_hvac", start=0)
                or self._reference_control_ce_existing_moonshot_seed("55k", "cycle00_moonshot_55k_sensor", start=0)
                or self._reference_control_ce_existing_moonshot_seed("55k")
            )
        if profile == "solar_55k":
            return (
                self._reference_control_ce_existing_moonshot_seed("55k", "cycle00_moonshot_55k_solar", start=0)
                or self._reference_control_ce_existing_moonshot_seed("55k", "cycle00_moonshot_55k_solar", start=4)
                or self._reference_control_ce_existing_moonshot_seed("55k")
            )
        return (
            self._reference_control_ce_existing_moonshot_seed("80k", "cycle00_moonshot_80k_hvac", start=0)
            or self._reference_control_ce_existing_moonshot_seed("80k", "cycle00_moonshot_80k_sensor", start=0)
            or self._reference_control_ce_existing_moonshot_seed("80k")
        )

    def _moonshot_alignment_settings(self) -> dict[str, Any]:
        solar = int(self.data_sanity.get("solar_lag_suggestion", {}).get("best_lag", -12) or -12)
        qint = int(self.data_sanity.get("qint_lag_suggestion", {}).get("best_lag", -12) or -12)
        sensor = int(self.data_sanity.get("sensor_lag_suggestion", {}).get("best_lag", 1) or 1)
        if solar == 0:
            solar = -12
        if qint == 0:
            qint = -12
        if sensor == 0:
            sensor = 1
        return {
            "sensor_lag_steps": int(max(-6, min(6, sensor))),
            "solar_input_shift_steps": int(max(-12, min(12, solar))),
            "qint_input_shift_steps": int(max(-12, min(12, qint))),
            "hvac_lag_h": 0.25,
        }

    def _generate_control_ce_branch(self, cycle_index: int, current_ranked: dict[str, pd.DataFrame], mode: str) -> list[ExperimentDefinition]:
        baseline_seed = self._reference_control_aware_variant_seed("baseline_reference") or self._reference_current_best_c(current_ranked)
        p_err_seed = self._reference_control_aware_variant_seed("p_err") or baseline_seed
        deadband_seed = self._reference_control_aware_variant_seed("deadband_ie") or p_err_seed
        configs: list[ExperimentDefinition] = []
        order = 0
        if cycle_index == 0:
            order += 1
            configs.append(self._make_ce_cap_variant(cycle_index, order, baseline_seed, variant="ce_cap_baseline"))
            order += 1
            configs.append(self._make_ce_cap_variant(cycle_index, order, baseline_seed, variant="ce_cap_tau_cap"))
            order += 1
            configs.append(self._make_ce_cap_variant(cycle_index, order, baseline_seed, variant="ce_cap_tm_shift"))
            return configs

        if cycle_index == 1:
            gate = self._control_ce_stage_gate(current_ranked)
            self.logger.info("Control-Ce stage gate at cycle %d: passed=%s details=%s", cycle_index, gate["passed"], gate)
            if not gate["passed"]:
                self.logger.info("Bounded-Ce stage 1 did not show strong enough annual evidence; bounded-Ce + control combinations remain deferred.")
                return configs
            order += 1
            configs.append(self._make_ce_cap_variant(cycle_index, order, p_err_seed, variant="ce_cap_p_err"))
            order += 1
            configs.append(self._make_ce_cap_variant(cycle_index, order, p_err_seed, variant="ce_cap_p_err_tight_reg"))
            order += 1
            configs.append(self._make_ce_cap_variant(cycle_index, order, deadband_seed, variant="ce_cap_deadband_zoom"))
            return configs

        if cycle_index == 2:
            final_seed = (
                self._best_ce_variant_seed(current_ranked, "ce_cap_p_err", stage="ce_cap_stage2")
                or self._best_ce_variant_seed(current_ranked, ["ce_cap_p_err_tight_reg", "ce_cap_deadband_zoom"], stage="ce_cap_stage2")
                or self._best_ce_variant_seed(current_ranked, ["ce_cap_p_err", "ce_cap_p_err_tight_reg", "ce_cap_deadband_zoom"])
            )
            if not final_seed:
                self.logger.info("Control-Ce final stage at cycle %d has no stage-2 seed yet; final local zoom remains deferred.", cycle_index)
                return configs
            self.logger.info(
                "Control-Ce final zoom anchor at cycle %d: config=%s start=%s rmse_full=%.4f late_year=%.4f",
                cycle_index,
                final_seed.get("config_name", ""),
                final_seed.get("start", np.nan),
                safe_float(final_seed.get("rmse_full_replay", np.nan), np.nan),
                safe_float(final_seed.get("annual_late_year_rmse", np.nan), np.nan),
            )
            for variant in [
                "final_ref_confirm",
                "final_ce_lower",
                "final_ce_lower_tm_distinct",
                "final_ce_lower_tm_distinct_anticomp",
                "final_tm_distinct_only",
            ]:
                order += 1
                configs.append(self._make_ce_cap_final_variant(cycle_index, order, final_seed, variant=variant))
            return configs

        self.logger.info("Control-Ce final stage already generated by cycle %d; no further automatic configs queued.", cycle_index)
        return configs

    def _generate_control_ce_hump_branch(self, cycle_index: int, current_ranked: dict[str, pd.DataFrame], mode: str) -> list[ExperimentDefinition]:
        configs: list[ExperimentDefinition] = []
        if mode not in {"exploit", "full"}:
            return configs

        order = 0
        if cycle_index == 0:
            seed = self._reference_control_ce_quick_anchor()
            if not seed:
                self.logger.info("Control-Ce hump quick branch has no reference seed yet; no configs queued.")
                return configs
            targets = self._ce_hump_targets(seed, cycle_index=cycle_index)
            self.logger.info(
                "Control-Ce hump quick anchor: config=%s start=%s Ce=%.4g targets=%s",
                seed.get("config_name", ""),
                seed.get("start", np.nan),
                safe_float(seed.get("p_Ce", seed.get("Ce", np.nan)), np.nan),
                [row["target_ce"] for row in targets],
            )
            for row in targets:
                order += 1
                configs.append(self._make_ce_hump_quick_variant(cycle_index, order, seed, row["factor"], row["target_ce"], row["factor_label"]))
            return configs

        decision = self._control_ce_hump_continue_decision(current_ranked, cycle_index)
        self.logger.info("Control-Ce hump decision at cycle %d: continue=%s details=%s", cycle_index, decision["continue"], decision)
        if not decision["continue"]:
            return configs

        seed = decision.get("best_seed", {})
        targets = self._ce_hump_targets(seed, cycle_index=cycle_index)
        for row in targets:
            order += 1
            configs.append(self._make_ce_hump_quick_variant(cycle_index, order, seed, row["factor"], row["target_ce"], row["factor_label"]))
        return configs

    def _generate_control_ce_sweetspot_branch(self, cycle_index: int, current_ranked: dict[str, pd.DataFrame], mode: str) -> list[ExperimentDefinition]:
        configs: list[ExperimentDefinition] = []
        if mode not in {"exploit", "full"}:
            return configs
        if cycle_index > 0:
            self.logger.info("Control-Ce sweetspot overnight branch only queues cycle 0; no further automatic configs for cycle %d.", cycle_index)
            return configs

        seed = self._reference_control_ce_sweetspot_anchor()
        if not seed:
            self.logger.info("Control-Ce sweetspot branch has no hump anchor yet; no configs queued.")
            return configs

        self.logger.info(
            "Control-Ce sweetspot anchor: config=%s start=%s Ce=%.4g full=%.4f late=%.4f",
            seed.get("config_name", ""),
            seed.get("start", np.nan),
            safe_float(seed.get("p_Ce", seed.get("Ce", np.nan)), np.nan),
            safe_float(seed.get("rmse_full_replay", np.nan), np.nan),
            safe_float(seed.get("annual_late_year_rmse", np.nan), np.nan),
        )

        variant_rows = [
            ("ce55k_ref", 5.5e4, False),
            ("ce80k_ref", 8.0e4, False),
            ("ce110k_ref", 1.1e5, False),
            ("ce55k_anticomp", 5.5e4, True),
            ("ce80k_anticomp", 8.0e4, True),
        ]
        order = 0
        for label, target_ce, anti_comp in variant_rows:
            order += 1
            configs.append(self._make_ce_sweetspot_variant(cycle_index, order, seed, target_ce=target_ce, label=label, anti_comp=anti_comp))
        return configs

    def _generate_control_ce_moonshot_branch(self, cycle_index: int, current_ranked: dict[str, pd.DataFrame], mode: str) -> list[ExperimentDefinition]:
        configs: list[ExperimentDefinition] = []
        if mode not in {"exploit", "full"}:
            return configs
        if cycle_index > 0:
            self.logger.info("Control-Ce moonshot branches only queue cycle 0; no further automatic configs for cycle %d.", cycle_index)
            return configs

        if self.research_branch == CONTROL_CE_MOONSHOT_55K_RESEARCH_BRANCH:
            profile = "55k"
            target_ce = 5.5e4
            guarded = False
        elif self.research_branch == CONTROL_CE_MOONSHOT_80K_GUARDED_RESEARCH_BRANCH:
            profile = "80k_guarded"
            target_ce = 8.0e4
            guarded = True
        else:
            profile = "80k"
            target_ce = 8.0e4
            guarded = False

        seed = self._reference_control_ce_moonshot_anchor("55k" if profile == "55k" else "80k")
        if not seed:
            self.logger.info("Control-Ce moonshot branch %s has no sweetspot anchor yet; no configs queued.", self.research_branch)
            return configs

        align = self._moonshot_alignment_settings()
        self.logger.info(
            "Control-Ce moonshot anchor for %s: config=%s start=%s Ce=%.4g align=%s",
            self.research_branch,
            seed.get("config_name", ""),
            seed.get("start", np.nan),
            target_ce,
            align,
        )

        variants = [
            ("sensor", {"sensor_lag_steps": align["sensor_lag_steps"]}),
            ("solar", {"solar_input_shift_steps": align["solar_input_shift_steps"]}),
            ("qint", {"qint_input_shift_steps": align["qint_input_shift_steps"]}),
            ("hvac", {"hvac_lag_h": align["hvac_lag_h"]}),
            (
                "solar_qint",
                {
                    "solar_input_shift_steps": align["solar_input_shift_steps"],
                    "qint_input_shift_steps": align["qint_input_shift_steps"],
                },
            ),
            (
                "full_combo",
                {
                    "sensor_lag_steps": align["sensor_lag_steps"],
                    "solar_input_shift_steps": align["solar_input_shift_steps"],
                    "qint_input_shift_steps": align["qint_input_shift_steps"],
                    "hvac_lag_h": align["hvac_lag_h"],
                },
            ),
        ]
        order = 0
        for label, timing_cfg in variants:
            order += 1
            configs.append(
                self._make_ce_moonshot_variant(
                    cycle_index,
                    order,
                    seed,
                    target_ce=target_ce,
                    branch_label=profile,
                    variant_label=label,
                    guarded=guarded,
                    timing_cfg=timing_cfg,
                )
            )
        return configs

    def _best_ce_hump_seed(self, current_ranked: dict[str, pd.DataFrame], *, max_cycle_exclusive: int | None = None) -> dict[str, Any]:
        final_rows = current_ranked.get("final_rows", pd.DataFrame())
        if len(final_rows) == 0 or "control_stage" not in final_rows.columns:
            return {}
        subset = final_rows[final_rows["control_stage"].astype(str) == "ce_hump_quick"].copy()
        if max_cycle_exclusive is not None and "cycle_index" in subset.columns:
            subset = subset[pd.to_numeric(subset["cycle_index"], errors="coerce") < max_cycle_exclusive].copy()
        if len(subset) == 0:
            return {}
        sort_cols = [c for c in ["selection_score", "weighted_score", "rmse_full_replay", "annual_late_year_rmse", "rmse_test"] if c in subset.columns]
        if not sort_cols:
            sort_cols = [c for c in ["rmse_full_replay", "rmse_test"] if c in subset.columns]
        if sort_cols:
            subset = subset.sort_values(sort_cols, na_position="last")
        return subset.iloc[0].to_dict()

    def _round_sig(self, value: float, digits: int = 2) -> float:
        if not np.isfinite(value) or value == 0.0:
            return float(value)
        return float(round(value, digits - int(np.floor(np.log10(abs(value)))) - 1))

    def _ce_hump_targets(self, seed: dict[str, Any], *, cycle_index: int) -> list[dict[str, Any]]:
        seed_ce = safe_float(seed.get("p_Ce", seed.get("Ce", np.nan)), np.nan)
        if not np.isfinite(seed_ce) or seed_ce <= 0.0:
            return []
        factors = [0.30, 0.10, 0.03, 0.01] if cycle_index == 0 else [0.50, 0.25, 0.10]
        seen: set[float] = set()
        targets: list[dict[str, Any]] = []
        for factor in factors:
            target_ce = self._round_sig(max(1.0e4, seed_ce * factor), digits=2)
            if target_ce >= seed_ce * 0.999:
                continue
            target_ce = float(target_ce)
            if target_ce in seen:
                continue
            seen.add(target_ce)
            factor_label = f"x{factor:.2f}".replace(".", "p")
            targets.append({"factor": factor, "target_ce": target_ce, "factor_label": factor_label})
        return targets

    def _metric_not_worse_than(self, candidate: dict[str, Any], reference: dict[str, Any], column: str, tolerance: float) -> bool:
        cand = safe_float(candidate.get(column, np.nan), np.nan)
        ref = safe_float(reference.get(column, np.nan), np.nan)
        if not np.isfinite(cand) or not np.isfinite(ref):
            return True
        return cand <= ref + tolerance

    def _control_ce_hump_continue_decision(self, current_ranked: dict[str, pd.DataFrame], cycle_index: int) -> dict[str, Any]:
        final_rows = current_ranked.get("final_rows", pd.DataFrame())
        if len(final_rows) == 0 or "control_stage" not in final_rows.columns:
            return {"continue": False, "reason": "no_quick_rows_yet", "best_seed": {}}
        subset = final_rows[final_rows["control_stage"].astype(str) == "ce_hump_quick"].copy()
        if len(subset) == 0 or "cycle_index" not in subset.columns:
            return {"continue": False, "reason": "no_quick_rows_yet", "best_seed": {}}
        latest_cycle = cycle_index - 1
        latest_rows = subset[pd.to_numeric(subset["cycle_index"], errors="coerce") == latest_cycle].copy()
        if len(latest_rows) == 0:
            return {"continue": False, "reason": "latest_cycle_missing", "best_seed": {}}

        sort_cols = [c for c in ["selection_score", "weighted_score", "rmse_full_replay", "annual_late_year_rmse", "rmse_test"] if c in latest_rows.columns]
        if not sort_cols:
            sort_cols = [c for c in ["rmse_full_replay", "rmse_test"] if c in latest_rows.columns]
        if sort_cols:
            latest_rows = latest_rows.sort_values(sort_cols, na_position="last")
        best_latest = latest_rows.iloc[0].to_dict()

        ce_series = pd.to_numeric(latest_rows.get("p_Ce", np.nan), errors="coerce")
        if ce_series.notna().sum() == 0:
            return {"continue": False, "reason": "missing_ce_metrics", "best_seed": best_latest}
        lowest_idx = ce_series.idxmin()
        lowest_row = latest_rows.loc[lowest_idx].to_dict()
        best_ce = safe_float(best_latest.get("p_Ce", np.nan), np.nan)
        lowest_ce = safe_float(lowest_row.get("p_Ce", np.nan), np.nan)
        if not np.isfinite(best_ce) or not np.isfinite(lowest_ce):
            return {"continue": False, "reason": "missing_ce_metrics", "best_seed": best_latest}

        previous_best = self._best_ce_hump_seed(current_ranked, max_cycle_exclusive=latest_cycle) or self._reference_control_ce_quick_anchor()
        score_improved = (
            np.isfinite(safe_float(best_latest.get("selection_score", np.nan), np.nan))
            and np.isfinite(safe_float(previous_best.get("selection_score", np.nan), np.nan))
            and safe_float(best_latest.get("selection_score", np.nan), np.nan)
            <= safe_float(previous_best.get("selection_score", np.nan), np.nan) - 0.005
        )
        full_improved = (
            np.isfinite(safe_float(best_latest.get("rmse_full_replay", np.nan), np.nan))
            and np.isfinite(safe_float(previous_best.get("rmse_full_replay", np.nan), np.nan))
            and safe_float(best_latest.get("rmse_full_replay", np.nan), np.nan)
            <= safe_float(previous_best.get("rmse_full_replay", np.nan), np.nan) - 0.010
        )
        late_improved = (
            np.isfinite(safe_float(best_latest.get("annual_late_year_rmse", np.nan), np.nan))
            and np.isfinite(safe_float(previous_best.get("annual_late_year_rmse", np.nan), np.nan))
            and safe_float(best_latest.get("annual_late_year_rmse", np.nan), np.nan)
            <= safe_float(previous_best.get("annual_late_year_rmse", np.nan), np.nan) - 0.020
        )
        amp_ok = self._metric_not_worse_than(best_latest, previous_best, "abs_amp_error_365d_or_full", 0.10)
        windows_ok = all(
            self._metric_not_worse_than(best_latest, previous_best, column, tolerance)
            for column, tolerance in {
                "rmse_test_14d": 0.20,
                "rmse_test_30d": 0.20,
                "rmse_test_90d": 0.20,
                "rmse_test_365d": 0.10,
            }.items()
        )
        best_is_lowest = best_ce <= lowest_ce * 1.02
        min_target_reached = best_ce <= 1.0e4 * 1.02
        should_continue = best_is_lowest and (score_improved or full_improved or late_improved) and amp_ok and windows_ok and not min_target_reached
        reason = "continue_lowering" if should_continue else "hump_or_guard_hit"
        if min_target_reached:
            reason = "minimum_ce_target_reached"
        return {
            "continue": should_continue,
            "reason": reason,
            "best_seed": best_latest,
            "best_config": best_latest.get("config_name", ""),
            "best_start": best_latest.get("start", np.nan),
            "best_ce": best_ce,
            "lowest_ce": lowest_ce,
            "best_is_lowest": best_is_lowest,
            "score_improved": score_improved,
            "full_improved": full_improved,
            "late_improved": late_improved,
            "amp_ok": amp_ok,
            "windows_ok": windows_ok,
            "reference_config": previous_best.get("config_name", ""),
            "reference_start": previous_best.get("start", np.nan),
        }

    def _make_ce_hump_quick_variant(
        self,
        cycle_index: int,
        order: int,
        seed: dict[str, Any],
        factor: float,
        target_ce: float,
        factor_label: str,
    ) -> ExperimentDefinition:
        control_cfg = self._control_cfg_from_seed(seed, variant_name=f"ce_hump_{factor_label}", stage="ce_hump_quick")
        control_cfg["reference_p_Ce"] = safe_float(seed.get("p_Ce", seed.get("Ce", np.nan)), np.nan)
        control_cfg["reference_p_Cm"] = safe_float(seed.get("p_Cm", seed.get("Cm", np.nan)), np.nan)
        control_cfg["ce_cap_mode"] = "hard_cap"
        control_cfg["max_Ce_override"] = target_ce
        control_cfg["env_tau_cap_mode"] = str(control_cfg.get("env_tau_cap_mode", "effective_tau_cap") or "effective_tau_cap")
        if not np.isfinite(safe_float(control_cfg.get("max_tau_env_override", np.nan), np.nan)):
            control_cfg["max_tau_env_override"] = 9.5e5
        if not control_cfg.get("param_bounds") and bool(control_cfg.get("use_error_term", False)):
            control_cfg["param_bounds"] = {"k_ctrl_err": (0.0, 150.0)}

        bounds = self._control_base_bounds(seed, tighter=True)
        bounds["Ce"] = (float(target_ce), float(target_ce))
        locked = self._default_locked_params()
        fixed = {**locked, "Ce": float(target_ce)}
        purpose = (
            f"Quick Ce hump search from the current control_ce_cap winner: fix Ce at {target_ce:.3g} "
            f"({factor:.2f}x of the seed) and re-optimize the remaining parameters."
        )
        return ExperimentDefinition(
            cycle_index=cycle_index,
            name=f"cycle{cycle_index:02d}_ce_hump_{factor_label}",
            model="C_6state_lag",
            phase="exploit",
            family="C_6state_lag_ce_hump_quick",
            purpose=purpose,
            lane="lane_control_ce_hump",
            intent="local_zoom",
            matrix_order=order,
            bounds=bounds,
            n_starts=4,
            maxiter_stage1=100,
            maxiter_stage2=140,
            use_solar_split=True,
            use_qint_split=True,
            fixed_params_by_model={"C_6state_lag": fixed},
            warm_start_seed_params=self._seed_param_map(seed),
            hypothesis_tags=["control_branch", "ce_cap", "ce_hump", "solar_split", "qint_split", "oa_locked", factor_label],
            structure_flags=["c6lag", "split_gain", "oa_locked", "ce_hump", factor_label],
            structure_id=f"c6lag_ce_hump_{factor_label}",
            objective_weights=self.objective_designer.default_objective_weights(),
            source_history_ids=[str(seed.get("history_record_id", seed.get("signature_id", "")))] if seed else [],
            explanation=purpose,
            source_config=str(seed.get("config_name", "")),
            source_start=int(seed.get("start")) if str(seed.get("start", "")).strip() not in {"", "nan"} else None,
            research_branch=self.research_branch,
            control_cfg=control_cfg,
        )

    def _make_ce_sweetspot_variant(
        self,
        cycle_index: int,
        order: int,
        seed: dict[str, Any],
        *,
        target_ce: float,
        label: str,
        anti_comp: bool,
    ) -> ExperimentDefinition:
        variant_name = f"ce_sweetspot_{label}"
        control_cfg = self._control_cfg_from_seed(seed, variant_name=variant_name, stage="ce_sweetspot")
        control_cfg["reference_p_Ce"] = safe_float(seed.get("p_Ce", seed.get("Ce", np.nan)), np.nan)
        control_cfg["reference_p_Cm"] = safe_float(seed.get("p_Cm", seed.get("Cm", np.nan)), np.nan)
        control_cfg["ce_cap_mode"] = "hard_cap"
        control_cfg["max_Ce_override"] = float(target_ce)
        control_cfg["env_tau_cap_mode"] = str(control_cfg.get("env_tau_cap_mode", "effective_tau_cap") or "effective_tau_cap")
        if not np.isfinite(safe_float(control_cfg.get("max_tau_env_override", np.nan), np.nan)):
            control_cfg["max_tau_env_override"] = 9.5e5
        if not control_cfg.get("param_bounds") and bool(control_cfg.get("use_error_term", False)):
            control_cfg["param_bounds"] = {"k_ctrl_err": (0.0, 150.0)}

        bounds = self._control_base_bounds(seed, tighter=True)
        bounds["Ce"] = (float(target_ce), float(target_ce))
        purpose = (
            f"Overnight sweet-spot confirmation around the Ce-hump anchor: fix Ce at {target_ce:.3g} and "
            "re-optimize the remaining parameters."
        )
        flags = ["c6lag", "split_gain", "oa_locked", "ce_sweetspot", label]
        tags = ["control_branch", "ce_cap", "ce_sweetspot", "solar_split", "qint_split", "oa_locked", label]

        if anti_comp:
            control_cfg.update(
                {
                    "anti_comp_mode": "mild_local_penalty",
                    "tau_solar_floor_target": 0.08,
                    "tau_solar_floor_penalty_weight": 0.05,
                    "f_qint_air_ceiling_target": 0.96,
                    "f_qint_air_ceiling_penalty_weight": 0.05,
                    "q0_floor_target": -10.0,
                    "q0_floor_penalty_weight": 0.04,
                    "regularization_weight": max(0.04, safe_float(control_cfg.get("regularization_weight", 0.03), 0.03)),
                    "dominance_penalty_weight": max(0.12, safe_float(control_cfg.get("dominance_penalty_weight", 0.10), 0.10)),
                }
            )
            bounds["tau_solar_h"] = (
                max(bounds["tau_solar_h"][0], 0.08),
                max(max(bounds["tau_solar_h"][0], 0.08) + 1e-9, min(bounds["tau_solar_h"][1], 0.60)),
            )
            bounds["f_qint_air"] = (
                bounds["f_qint_air"][0],
                max(bounds["f_qint_air"][0] + 1e-9, min(bounds["f_qint_air"][1], 0.96)),
            )
            bounds["q0"] = (
                max(bounds["q0"][0], -10.0),
                max(max(bounds["q0"][0], -10.0) + 1e-9, min(bounds["q0"][1], 8.0)),
            )
            purpose = (
                f"Overnight sweet-spot plus mild anti-compensation: fix Ce at {target_ce:.3g}, then keep tau_solar_h, "
                "f_qint_air, and q0 away from their easiest edge-compensation corners."
            )
            flags.append("anti_comp")
            tags.append("anti_comp")

        fixed = {**self._default_locked_params(), "Ce": float(target_ce)}
        return ExperimentDefinition(
            cycle_index=cycle_index,
            name=f"cycle{cycle_index:02d}_{variant_name}",
            model="C_6state_lag",
            phase="exploit",
            family="C_6state_lag_ce_sweetspot",
            purpose=purpose,
            lane="lane_control_ce_sweetspot",
            intent="local_zoom",
            matrix_order=order,
            bounds=bounds,
            n_starts=5,
            maxiter_stage1=110,
            maxiter_stage2=150,
            use_solar_split=True,
            use_qint_split=True,
            fixed_params_by_model={"C_6state_lag": fixed},
            warm_start_seed_params=self._seed_param_map(seed),
            hypothesis_tags=tags,
            structure_flags=flags,
            structure_id=f"c6lag_ce_sweetspot_{label}",
            objective_weights=self.objective_designer.default_objective_weights(),
            source_history_ids=[str(seed.get("history_record_id", seed.get("signature_id", "")))] if seed else [],
            explanation=purpose,
            source_config=str(seed.get("config_name", "")),
            source_start=int(seed.get("start")) if str(seed.get("start", "")).strip() not in {"", "nan"} else None,
            research_branch=self.research_branch,
            control_cfg=control_cfg,
        )

    def _make_ce_moonshot_variant(
        self,
        cycle_index: int,
        order: int,
        seed: dict[str, Any],
        *,
        target_ce: float,
        branch_label: str,
        variant_label: str,
        guarded: bool,
        timing_cfg: dict[str, Any],
    ) -> ExperimentDefinition:
        variant_name = f"moonshot_{branch_label}_{variant_label}"
        control_cfg = self._control_cfg_from_seed(seed, variant_name=variant_name, stage="ce_moonshot")
        control_cfg["reference_p_Ce"] = safe_float(seed.get("p_Ce", seed.get("Ce", np.nan)), np.nan)
        control_cfg["reference_p_Cm"] = safe_float(seed.get("p_Cm", seed.get("Cm", np.nan)), np.nan)
        control_cfg["ce_cap_mode"] = "hard_cap"
        control_cfg["max_Ce_override"] = float(target_ce)
        control_cfg["env_tau_cap_mode"] = str(control_cfg.get("env_tau_cap_mode", "effective_tau_cap") or "effective_tau_cap")
        if not np.isfinite(safe_float(control_cfg.get("max_tau_env_override", np.nan), np.nan)):
            control_cfg["max_tau_env_override"] = 9.5e5
        if not control_cfg.get("param_bounds") and bool(control_cfg.get("use_error_term", False)):
            control_cfg["param_bounds"] = {"k_ctrl_err": (0.0, 150.0)}

        bounds = self._control_base_bounds(seed, tighter=True)
        bounds["Ce"] = (float(target_ce), float(target_ce))
        purpose = (
            f"Final moonshot timing search at fixed Ce={target_ce:.3g}: test {variant_label.replace('_', '+')} as a "
            "timing/alignment rescue while re-optimizing the remaining thermal parameters."
        )
        flags = ["c6lag", "split_gain", "oa_locked", "ce_moonshot", branch_label, variant_label]
        tags = ["control_branch", "ce_cap", "ce_moonshot", "solar_split", "qint_split", "oa_locked", branch_label, variant_label]

        if guarded:
            control_cfg.update(
                {
                    "anti_comp_mode": "mild_local_penalty",
                    "tau_solar_floor_target": 0.08,
                    "tau_solar_floor_penalty_weight": 0.05,
                    "f_qint_air_ceiling_target": 0.95,
                    "f_qint_air_ceiling_penalty_weight": 0.05,
                    "q0_floor_target": -10.0,
                    "q0_floor_penalty_weight": 0.04,
                    "regularization_weight": max(0.04, safe_float(control_cfg.get("regularization_weight", 0.03), 0.03)),
                    "dominance_penalty_weight": max(0.12, safe_float(control_cfg.get("dominance_penalty_weight", 0.10), 0.10)),
                }
            )
            bounds["tau_solar_h"] = (
                max(bounds["tau_solar_h"][0], 0.08),
                max(max(bounds["tau_solar_h"][0], 0.08) + 1e-9, min(bounds["tau_solar_h"][1], 0.80)),
            )
            bounds["f_qint_air"] = (
                bounds["f_qint_air"][0],
                max(bounds["f_qint_air"][0] + 1e-9, min(bounds["f_qint_air"][1], 0.95)),
            )
            bounds["q0"] = (
                max(bounds["q0"][0], -10.0),
                max(max(bounds["q0"][0], -10.0) + 1e-9, min(bounds["q0"][1], 8.0)),
            )
            purpose = (
                f"Final moonshot timing search at fixed Ce={target_ce:.3g} with mild anti-compensation guards: "
                f"test {variant_label.replace('_', '+')} while keeping tau_solar_h, f_qint_air, and q0 away from easy edges."
            )
            flags.append("guarded")
            tags.append("guarded")

        fixed = {**self._default_locked_params(), "Ce": float(target_ce)}
        return ExperimentDefinition(
            cycle_index=cycle_index,
            name=f"cycle{cycle_index:02d}_{variant_name}",
            model="C_6state_lag",
            phase="exploit",
            family="C_6state_lag_ce_moonshot",
            purpose=purpose,
            lane="lane_control_ce_moonshot",
            intent="moonshot",
            matrix_order=order,
            bounds=bounds,
            n_starts=5,
            maxiter_stage1=110,
            maxiter_stage2=150,
            use_solar_split=True,
            use_qint_split=True,
            fixed_params_by_model={"C_6state_lag": fixed},
            warm_start_seed_params=self._seed_param_map(seed),
            hypothesis_tags=tags,
            structure_flags=flags,
            structure_id=f"c6lag_ce_moonshot_{branch_label}_{variant_label}",
            objective_weights=self.objective_designer.default_objective_weights(),
            source_history_ids=[str(seed.get("history_record_id", seed.get("signature_id", "")))] if seed else [],
            explanation=purpose,
            source_config=str(seed.get("config_name", "")),
            source_start=int(seed.get("start")) if str(seed.get("start", "")).strip() not in {"", "nan"} else None,
            research_branch=self.research_branch,
            control_cfg=control_cfg,
            sensor_lag_steps=timing_cfg.get("sensor_lag_steps"),
            solar_input_shift_steps=timing_cfg.get("solar_input_shift_steps"),
            qint_input_shift_steps=timing_cfg.get("qint_input_shift_steps"),
            hvac_lag_h=timing_cfg.get("hvac_lag_h"),
        )

    def _grand_moonshot_specs(self) -> tuple[str, float, list[dict[str, Any]]]:
        align = self._moonshot_alignment_settings()
        sensor = align["sensor_lag_steps"]
        solar = align["solar_input_shift_steps"]
        qint = align["qint_input_shift_steps"]
        hvac = align["hvac_lag_h"]
        if self.research_branch == CONTROL_CE_GRAND_TIMING_55K_RESEARCH_BRANCH:
            return (
                "timing_55k",
                5.5e4,
                [
                    {
                        "label": "hvac_sensor",
                        "seed_profile": "55k",
                        "seed_config": "cycle00_moonshot_55k_hvac",
                        "seed_start": 0,
                        "timing_cfg": {"sensor_lag_steps": sensor, "hvac_lag_h": hvac},
                        "purpose": "Combine the best balanced 55k HVAC-lag row with sensor alignment to test whether the remaining shoulder-season drift is partly measurement timing.",
                    },
                    {
                        "label": "hvac_solar",
                        "seed_profile": "55k",
                        "seed_config": "cycle00_moonshot_55k_hvac",
                        "seed_start": 0,
                        "timing_cfg": {"solar_input_shift_steps": solar, "hvac_lag_h": hvac},
                        "purpose": "Combine the best balanced 55k HVAC-lag row with solar timing to reduce overly warm and persistent solar-response windows.",
                    },
                    {
                        "label": "hvac_solar_sensor",
                        "seed_profile": "55k",
                        "seed_config": "cycle00_moonshot_55k_hvac",
                        "seed_start": 0,
                        "timing_cfg": {"sensor_lag_steps": sensor, "solar_input_shift_steps": solar, "hvac_lag_h": hvac},
                        "purpose": "Test whether balanced 55k performance improves when HVAC lag, solar timing, and measurement alignment act together rather than separately.",
                    },
                    {
                        "label": "hvac_qint",
                        "seed_profile": "55k",
                        "seed_config": "cycle00_moonshot_55k_hvac",
                        "seed_start": 0,
                        "timing_cfg": {"qint_input_shift_steps": qint, "hvac_lag_h": hvac},
                        "purpose": "Check whether shoulder-season warmth is partly internal-gain timing rather than solar timing by pairing qint shift with the balanced HVAC-lag anchor.",
                    },
                    {
                        "label": "hvac_solar_moderate",
                        "seed_profile": "55k",
                        "seed_config": "cycle00_moonshot_55k_hvac",
                        "seed_start": 0,
                        "timing_cfg": {"solar_input_shift_steps": solar, "hvac_lag_h": hvac},
                        "bounds_patch": {
                            "tau_solar_h": (0.10, 0.90),
                            "f_solar_air": (0.22, 0.50),
                            "f_qint_air": (0.70, 0.95),
                            "q0": (-10.5, 20.0),
                        },
                        "control_cfg_patch": {
                            "anti_comp_mode": "mild_local_penalty",
                            "tau_solar_floor_target": 0.10,
                            "tau_solar_floor_penalty_weight": 0.035,
                            "f_qint_air_ceiling_target": 0.95,
                            "f_qint_air_ceiling_penalty_weight": 0.035,
                            "q0_floor_target": -10.5,
                            "q0_floor_penalty_weight": 0.03,
                            "late_year_bias_penalty_weight": 0.08,
                        },
                        "purpose": "Keep the strong 55k HVAC+solar timing idea but force a more moderate solar-response shape so improvements do not come only from the fastest air-side compensation corners.",
                    },
                    {
                        "label": "hvac_solar_mass_buffer",
                        "seed_profile": "55k",
                        "seed_config": "cycle00_moonshot_55k_solar",
                        "seed_start": 3,
                        "timing_cfg": {"solar_input_shift_steps": solar, "hvac_lag_h": hvac},
                        "bounds_patch": {
                            "Cm": (2.8e7, 6.0e7),
                            "tau_solar_h": (0.50, 4.50),
                            "f_solar_air": (0.40, 0.65),
                            "f_qint_air": (0.60, 0.90),
                            "q0": (-12.0, 10.0),
                        },
                        "control_cfg_patch": {
                            "late_year_bias_penalty_weight": 0.06,
                        },
                        "purpose": "Revisit the better full-year solar solution under the balanced HVAC lag anchor and ask whether a larger interior mass buffer can absorb solar heat without the worst amplitude blow-up.",
                    },
                ],
            )
        if self.research_branch == CONTROL_CE_GRAND_SOLAR_55K_RESEARCH_BRANCH:
            return (
                "solar_55k",
                5.5e4,
                [
                    {
                        "label": "solar_hvac",
                        "seed_profile": "55k",
                        "seed_config": "cycle00_moonshot_55k_solar",
                        "seed_start": 0,
                        "timing_cfg": {"solar_input_shift_steps": solar, "hvac_lag_h": hvac},
                        "purpose": "Start from the strongest solar-timing row and add HVAC lag so local and late-year gains do not come at the cost of annual drift.",
                    },
                    {
                        "label": "solar_sensor",
                        "seed_profile": "55k",
                        "seed_config": "cycle00_moonshot_55k_solar",
                        "seed_start": 0,
                        "timing_cfg": {"sensor_lag_steps": sensor, "solar_input_shift_steps": solar},
                        "purpose": "Pair the strongest solar-timing row with sensor alignment to distinguish true solar-response mismatch from apparent delay caused by measurement timing.",
                    },
                    {
                        "label": "solar_hvac_sensor",
                        "seed_profile": "55k",
                        "seed_config": "cycle00_moonshot_55k_solar",
                        "seed_start": 0,
                        "timing_cfg": {"sensor_lag_steps": sensor, "solar_input_shift_steps": solar, "hvac_lag_h": hvac},
                        "purpose": "Test whether the best solar-timing signal needs both HVAC lag and sensor alignment to convert its short-window gains into a balanced annual winner.",
                    },
                    {
                        "label": "solar_moderate_tau",
                        "seed_profile": "55k",
                        "seed_config": "cycle00_moonshot_55k_solar",
                        "seed_start": 0,
                        "timing_cfg": {"solar_input_shift_steps": solar},
                        "bounds_patch": {
                            "tau_solar_h": (0.10, 1.20),
                            "f_solar_air": (0.22, 0.50),
                            "f_qint_air": (0.70, 0.95),
                            "q0": (-10.5, 20.0),
                        },
                        "control_cfg_patch": {
                            "anti_comp_mode": "mild_local_penalty",
                            "tau_solar_floor_target": 0.10,
                            "tau_solar_floor_penalty_weight": 0.035,
                            "f_qint_air_ceiling_target": 0.95,
                            "f_qint_air_ceiling_penalty_weight": 0.035,
                            "q0_floor_target": -10.5,
                            "q0_floor_penalty_weight": 0.03,
                            "late_year_bias_penalty_weight": 0.08,
                        },
                        "purpose": "Keep the strong solar advance but tame obviously too-fast or too-air-dominant solar response so the model can keep the timing benefit without exaggerated amplitude.",
                    },
                    {
                        "label": "solar_mass_buffer",
                        "seed_profile": "55k",
                        "seed_config": "cycle00_moonshot_55k_solar",
                        "seed_start": 0,
                        "timing_cfg": {"solar_input_shift_steps": solar},
                        "bounds_patch": {
                            "Cm": (2.5e7, 5.5e7),
                            "tau_solar_h": (0.25, 4.50),
                            "f_solar_air": (0.20, 0.48),
                            "f_qint_air": (0.60, 0.90),
                            "q0": (-12.0, 12.0),
                        },
                        "control_cfg_patch": {
                            "late_year_bias_penalty_weight": 0.08,
                        },
                        "purpose": "Test whether the solar-shift branch needs more interior storage and a less air-dominant solar partition rather than more timing changes.",
                    },
                    {
                        "label": "solar_fullreplay_blend",
                        "seed_profile": "55k",
                        "seed_config": "cycle00_moonshot_55k_solar",
                        "seed_start": 3,
                        "timing_cfg": {"solar_input_shift_steps": solar, "hvac_lag_h": hvac},
                        "bounds_patch": {
                            "Cm": (3.0e7, 6.0e7),
                            "tau_solar_h": (0.80, 4.80),
                            "f_solar_air": (0.45, 0.65),
                            "f_qint_air": (0.60, 0.85),
                            "q0": (-12.0, 8.0),
                        },
                        "control_cfg_patch": {
                            "late_year_bias_penalty_weight": 0.06,
                        },
                        "purpose": "Blend the best full-year solar row with HVAC lag to see whether the slow-solar/high-Cm regime can recover local fit without losing its annual replay advantage.",
                    },
                ],
            )
        return (
            "robust_80k",
            8.0e4,
            [
                {
                    "label": "hvac_sensor",
                    "seed_profile": "80k",
                    "seed_config": "cycle00_moonshot_80k_hvac",
                    "seed_start": 0,
                    "timing_cfg": {"sensor_lag_steps": sensor, "hvac_lag_h": hvac},
                    "purpose": "Use the more conservative 80k regime to test whether HVAC lag plus sensor alignment is a more robust explanation than the sharper 55k solutions.",
                },
                {
                    "label": "hvac_solar",
                    "seed_profile": "80k",
                    "seed_config": "cycle00_moonshot_80k_hvac",
                    "seed_start": 0,
                    "timing_cfg": {"solar_input_shift_steps": solar, "hvac_lag_h": hvac},
                    "purpose": "Check whether the 80k regime can combine HVAC lag and solar timing without the amplitude blow-up seen in the sharper 55k solar rows.",
                },
                {
                    "label": "sensor_solar",
                    "seed_profile": "80k",
                    "seed_config": "cycle00_moonshot_80k_sensor",
                    "seed_start": 0,
                    "timing_cfg": {"sensor_lag_steps": sensor, "solar_input_shift_steps": solar},
                    "purpose": "Probe whether 80k performance is more sensitive to measurement alignment plus solar timing than to HVAC lag.",
                },
                {
                    "label": "hvac_solar_sensor",
                    "seed_profile": "80k",
                    "seed_config": "cycle00_moonshot_80k_hvac",
                    "seed_start": 0,
                    "timing_cfg": {"sensor_lag_steps": sensor, "solar_input_shift_steps": solar, "hvac_lag_h": hvac},
                    "purpose": "Run the full 80k timing blend as a robustness check against the sharper 55k regime.",
                },
                {
                    "label": "hvac_sensor_lightguard",
                    "seed_profile": "80k",
                    "seed_config": "cycle00_moonshot_80k_hvac",
                    "seed_start": 0,
                    "timing_cfg": {"sensor_lag_steps": sensor, "hvac_lag_h": hvac},
                    "bounds_patch": {
                        "tau_solar_h": (0.08, 1.20),
                        "f_qint_air": (0.70, 0.96),
                        "q0": (-10.5, 20.0),
                    },
                    "control_cfg_patch": {
                        "anti_comp_mode": "mild_local_penalty",
                        "tau_solar_floor_target": 0.08,
                        "tau_solar_floor_penalty_weight": 0.03,
                        "f_qint_air_ceiling_target": 0.96,
                        "f_qint_air_ceiling_penalty_weight": 0.03,
                        "q0_floor_target": -10.5,
                        "q0_floor_penalty_weight": 0.025,
                        "late_year_bias_penalty_weight": 0.08,
                    },
                    "purpose": "Keep the 80k HVAC+sensor timing idea but lightly guard against the same compensation edges that kept appearing in the earlier winners.",
                },
                {
                    "label": "solar_shape_lightguard",
                    "seed_profile": "80k",
                    "seed_config": "cycle00_moonshot_80k_solar",
                    "seed_start": 0,
                    "timing_cfg": {"solar_input_shift_steps": solar, "hvac_lag_h": hvac},
                    "bounds_patch": {
                        "tau_solar_h": (0.12, 1.80),
                        "f_solar_air": (0.22, 0.52),
                        "f_qint_air": (0.70, 0.95),
                        "q0": (-10.5, 20.0),
                    },
                    "control_cfg_patch": {
                        "anti_comp_mode": "mild_local_penalty",
                        "tau_solar_floor_target": 0.12,
                        "tau_solar_floor_penalty_weight": 0.03,
                        "f_qint_air_ceiling_target": 0.95,
                        "f_qint_air_ceiling_penalty_weight": 0.03,
                        "q0_floor_target": -10.5,
                        "q0_floor_penalty_weight": 0.025,
                        "late_year_bias_penalty_weight": 0.08,
                    },
                    "purpose": "Revisit the 80k solar-timing signal with light shape discipline so solar improvements do not come only from stronger air-side compensation.",
                },
            ],
        )

    def _generate_control_ce_grand_branch(self, cycle_index: int, current_ranked: dict[str, pd.DataFrame], mode: str) -> list[ExperimentDefinition]:
        configs: list[ExperimentDefinition] = []
        if mode not in {"exploit", "full"}:
            return configs
        if cycle_index > 0:
            self.logger.info("Final grand moonshot branches only queue cycle 0; no further automatic configs for cycle %d.", cycle_index)
            return configs

        profile, target_ce, variant_specs = self._grand_moonshot_specs()
        anchor = self._reference_control_ce_grand_anchor(profile)
        if not anchor:
            self.logger.info("Final grand moonshot branch %s has no completed moonshot anchor yet; no configs queued.", self.research_branch)
            return configs
        self.logger.info(
            "Final grand moonshot anchor for %s: config=%s start=%s target_Ce=%.4g",
            self.research_branch,
            anchor.get("config_name", ""),
            anchor.get("start", np.nan),
            target_ce,
        )

        order = 0
        for spec in variant_specs:
            seed = self._reference_control_ce_existing_moonshot_seed(
                str(spec.get("seed_profile", "55k")),
                str(spec.get("seed_config", "")) or None,
                start=int(spec["seed_start"]) if spec.get("seed_start") is not None else None,
            )
            if not seed:
                self.logger.info(
                    "Skipping grand moonshot variant=%s for branch=%s because the requested seed %s/%s start=%s was not found.",
                    spec.get("label", ""),
                    self.research_branch,
                    spec.get("seed_profile", ""),
                    spec.get("seed_config", ""),
                    spec.get("seed_start", np.nan),
                )
                continue
            order += 1
            configs.append(
                self._make_ce_grand_variant(
                    cycle_index,
                    order,
                    seed,
                    target_ce=target_ce,
                    branch_family=profile,
                    variant_label=str(spec.get("label", "")),
                    timing_cfg=deepcopy(spec.get("timing_cfg", {})),
                    purpose=str(spec.get("purpose", "")),
                    bounds_patch=deepcopy(spec.get("bounds_patch", {})),
                    control_cfg_patch=deepcopy(spec.get("control_cfg_patch", {})),
                )
            )
        return configs

    def _make_ce_grand_variant(
        self,
        cycle_index: int,
        order: int,
        seed: dict[str, Any],
        *,
        target_ce: float,
        branch_family: str,
        variant_label: str,
        timing_cfg: dict[str, Any],
        purpose: str,
        bounds_patch: dict[str, tuple[float, float]] | None = None,
        control_cfg_patch: dict[str, Any] | None = None,
    ) -> ExperimentDefinition:
        variant_name = f"grand_{branch_family}_{variant_label}"
        control_cfg = self._control_cfg_from_seed(seed, variant_name=variant_name, stage="ce_grand_final")
        control_cfg["reference_p_Ce"] = safe_float(seed.get("p_Ce", seed.get("Ce", np.nan)), np.nan)
        control_cfg["reference_p_Cm"] = safe_float(seed.get("p_Cm", seed.get("Cm", np.nan)), np.nan)
        control_cfg["ce_cap_mode"] = "hard_cap"
        control_cfg["max_Ce_override"] = float(target_ce)
        control_cfg["env_tau_cap_mode"] = str(control_cfg.get("env_tau_cap_mode", "effective_tau_cap") or "effective_tau_cap")
        if not np.isfinite(safe_float(control_cfg.get("max_tau_env_override", np.nan), np.nan)):
            control_cfg["max_tau_env_override"] = 9.5e5
        if not control_cfg.get("param_bounds") and bool(control_cfg.get("use_error_term", False)):
            control_cfg["param_bounds"] = {"k_ctrl_err": (0.0, 150.0)}
        control_cfg["late_year_bias_penalty_weight"] = max(
            0.06,
            safe_float(control_cfg.get("late_year_bias_penalty_weight", 0.0), 0.0),
        )
        if control_cfg_patch:
            control_cfg.update(control_cfg_patch)

        bounds = self._control_base_bounds(seed, tighter=True)
        bounds["Ce"] = (float(target_ce), float(target_ce))
        for key, value in (bounds_patch or {}).items():
            lo, hi = float(value[0]), float(value[1])
            bounds[key] = (lo, max(lo + 1e-9, hi))

        fixed = {**self._default_locked_params(), "Ce": float(target_ce)}
        flags = ["c6lag", "split_gain", "oa_locked", "ce_grand_final", branch_family, variant_label]
        tags = ["control_branch", "ce_cap", "ce_grand_final", "solar_split", "qint_split", "oa_locked", branch_family, variant_label]
        if str(control_cfg.get("anti_comp_mode", "none")) != "none":
            flags.append("anti_comp")
            tags.append("anti_comp")
        if timing_cfg.get("sensor_lag_steps") is not None:
            flags.append("sensor_timing")
        if timing_cfg.get("solar_input_shift_steps") is not None:
            flags.append("solar_timing")
        if timing_cfg.get("qint_input_shift_steps") is not None:
            flags.append("qint_timing")
        if timing_cfg.get("hvac_lag_h") is not None:
            flags.append("hvac_timing")

        return ExperimentDefinition(
            cycle_index=cycle_index,
            name=f"cycle{cycle_index:02d}_{variant_name}",
            model="C_6state_lag",
            phase="exploit",
            family=f"C_6state_lag_{branch_family}",
            purpose=purpose,
            lane="lane_control_ce_grand_final",
            intent="moonshot",
            matrix_order=order,
            bounds=bounds,
            n_starts=4,
            maxiter_stage1=105,
            maxiter_stage2=145,
            use_solar_split=True,
            use_qint_split=True,
            fixed_params_by_model={"C_6state_lag": fixed},
            warm_start_seed_params=self._seed_param_map(seed),
            hypothesis_tags=tags,
            structure_flags=flags,
            structure_id=f"c6lag_ce_grand_final_{branch_family}_{variant_label}",
            objective_weights=self.objective_designer.default_objective_weights(),
            source_history_ids=[str(seed.get("history_record_id", seed.get("signature_id", "")))] if seed else [],
            explanation=purpose,
            source_config=str(seed.get("config_name", "")),
            source_start=int(seed.get("start")) if str(seed.get("start", "")).strip() not in {"", "nan"} else None,
            research_branch=self.research_branch,
            control_cfg=control_cfg,
            sensor_lag_steps=timing_cfg.get("sensor_lag_steps"),
            solar_input_shift_steps=timing_cfg.get("solar_input_shift_steps"),
            qint_input_shift_steps=timing_cfg.get("qint_input_shift_steps"),
            hvac_lag_h=timing_cfg.get("hvac_lag_h"),
        )

    def _control_ce_stage_gate(self, current_ranked: dict[str, pd.DataFrame]) -> dict[str, Any]:
        final_rows = current_ranked.get("final_rows", pd.DataFrame())
        if len(final_rows) == 0:
            return {"passed": False, "reason": "no_ce_rows_yet", "best_stage1_seed": {}}
        stage1_rows = final_rows[final_rows.get("control_stage", pd.Series("", index=final_rows.index)).astype(str) == "ce_cap_stage1"].copy()
        if len(stage1_rows) == 0:
            return {"passed": False, "reason": "no_ce_stage1_rows", "best_stage1_seed": {}}
        sort_cols = [c for c in ["selection_score", "weighted_score", "rmse_full_replay", "annual_late_year_rmse", "rmse_test"] if c in stage1_rows.columns]
        best_stage1 = stage1_rows.sort_values(sort_cols, na_position="last").iloc[0]
        ref_baseline = self._reference_control_aware_variant_seed("baseline_reference")
        ref_p_err = self._reference_control_aware_variant_seed("p_err")
        ref_full_candidates = [
            safe_float(ref_baseline.get("rmse_full_replay", np.nan), np.nan),
            safe_float(ref_p_err.get("rmse_full_replay", np.nan), np.nan),
        ]
        ref_late_candidates = [
            safe_float(ref_baseline.get("annual_late_year_rmse", np.nan), np.nan),
            safe_float(ref_p_err.get("annual_late_year_rmse", np.nan), np.nan),
        ]
        ref_wall_candidates = [
            safe_float(ref_baseline.get("wall_flux_full_replay_rmse_mean", np.nan), np.nan),
            safe_float(ref_p_err.get("wall_flux_full_replay_rmse_mean", np.nan), np.nan),
        ]
        ref_full_vals = [value for value in ref_full_candidates if np.isfinite(value)]
        ref_late_vals = [value for value in ref_late_candidates if np.isfinite(value)]
        ref_wall_vals = [value for value in ref_wall_candidates if np.isfinite(value)]
        ref_full = float(np.min(ref_full_vals)) if ref_full_vals else np.nan
        ref_late = float(np.min(ref_late_vals)) if ref_late_vals else np.nan
        ref_wall = float(np.min(ref_wall_vals)) if ref_wall_vals else np.nan
        if not np.isfinite(ref_late):
            ref_late_fallback_candidates = [
                safe_float(ref_baseline.get("annual_late_year_rmse", np.nan), np.nan),
                safe_float(ref_baseline.get("autumn_rmse", np.nan), np.nan),
                safe_float(ref_p_err.get("annual_late_year_rmse", np.nan), np.nan),
                safe_float(ref_p_err.get("autumn_rmse", np.nan), np.nan),
            ]
            ref_late_fallback_vals = [value for value in ref_late_fallback_candidates if np.isfinite(value)]
            ref_late = float(np.min(ref_late_fallback_vals)) if ref_late_fallback_vals else np.nan
        best_full = safe_float(best_stage1.get("rmse_full_replay", np.nan), np.nan)
        best_late = safe_float(best_stage1.get("annual_late_year_rmse", np.nan), np.nan)
        best_bias = safe_float(best_stage1.get("annual_late_year_warm_bias", np.nan), np.nan)
        best_local = safe_float(best_stage1.get("rmse_test", np.nan), np.nan)
        best_wall = safe_float(best_stage1.get("wall_flux_full_replay_rmse_mean", np.nan), np.nan)
        ref_bias_candidates = [
            safe_float(ref_baseline.get("annual_late_year_warm_bias", np.nan), np.nan),
            safe_float(ref_baseline.get("autumn_bias", np.nan), np.nan),
            safe_float(ref_p_err.get("annual_late_year_warm_bias", np.nan), np.nan),
            safe_float(ref_p_err.get("autumn_bias", np.nan), np.nan),
        ]
        ref_bias_vals = [value for value in ref_bias_candidates if np.isfinite(value)]
        ref_bias = float(np.min(ref_bias_vals)) if ref_bias_vals else np.nan
        ref_local = safe_float(ref_p_err.get("rmse_test", np.nan), np.nan)
        passes_full = np.isfinite(best_full) and np.isfinite(ref_full) and best_full <= ref_full - 0.08
        passes_late = np.isfinite(best_late) and np.isfinite(ref_late) and best_late <= ref_late - 0.10
        bias_ok = (not np.isfinite(best_bias)) or (
            best_bias <= 0.20
            or (np.isfinite(ref_bias) and best_bias <= ref_bias - 0.05)
            or (np.isfinite(ref_bias) and best_bias <= ref_bias + 0.10)
        )
        wall_ok = (not np.isfinite(best_wall)) or (not np.isfinite(ref_wall)) or best_wall <= ref_wall + 0.25
        local_ok = (not np.isfinite(best_local)) or best_local <= safe_float(ref_local, np.inf) + 0.18
        exploratory_local_ok = (not np.isfinite(best_local)) or best_local <= max(safe_float(ref_local, 0.0) + 0.35, 0.95)
        exploratory_pass = (passes_full or passes_late) and wall_ok and exploratory_local_ok
        passed = exploratory_pass
        return {
            "passed": passed,
            "reason": (
                "stage1_promising"
                if passed and bias_ok and local_ok
                else "stage1_exploratory_annual_gain"
                if passed
                else "stage1_not_strong_enough"
            ),
            "best_stage1_seed": best_stage1.to_dict(),
            "best_full_replay": best_full,
            "best_late_year_rmse": best_late,
            "reference_full_replay": ref_full,
            "reference_late_year_rmse": ref_late,
            "reference_late_year_bias": ref_bias,
            "reference_local_rmse": ref_local,
            "passes_full": passes_full,
            "passes_late": passes_late,
            "bias_ok": bias_ok,
            "wall_ok": wall_ok,
            "local_ok": local_ok,
            "exploratory_local_ok": exploratory_local_ok,
            "exploratory_pass": exploratory_pass,
        }

    def _control_base_bounds(self, seed: dict[str, Any], tighter: bool = False) -> dict[str, tuple[float, float]]:
        bounds = self._zoom_bounds_from_seed(seed)
        bounds["q0"] = (-12.0, 35.0) if tighter else (-15.0, 45.0)
        bounds["tau_solar_h"] = (0.05, 5.0)
        bounds["f_solar_air"] = (0.20, 0.65)
        bounds["f_qint_air"] = (0.65, 1.00)
        return bounds

    def _control_cfg_template(self, seed: dict[str, Any], *, variant_name: str, stage: str = "proxy") -> dict[str, Any]:
        cfg = deepcopy(CONTROL_PROXY_DEFAULTS)
        cfg["enabled"] = True
        cfg["control_stage"] = stage
        cfg["variant_name"] = variant_name
        cfg["setpoint_mode"] = "explicit_zone_schedule"
        cfg["occ_start_hour"] = 6.0
        cfg["occ_end_hour"] = 23.0
        cfg["weekday_only"] = False
        cfg["param_bounds"] = {}
        return cfg

    def _control_cfg_from_seed(self, seed: dict[str, Any], *, variant_name: str, stage: str) -> dict[str, Any]:
        cfg = self._control_cfg_template(seed, variant_name=variant_name, stage=stage)
        raw = parse_jsonish_dict(seed.get("control_cfg", {})) if seed else {}
        if raw:
            cfg.update(raw)
        cfg["enabled"] = True
        cfg["control_stage"] = stage
        cfg["variant_name"] = variant_name
        cfg["param_bounds"] = parse_jsonish_dict(cfg.get("param_bounds", {}))
        return cfg

    def _make_control_reference(self, cycle_index: int, order: int, seed: dict[str, Any]) -> ExperimentDefinition:
        control_cfg = self._control_cfg_template(seed, variant_name="baseline_reference")
        control_cfg.update(
            {
                "use_error_term": False,
                "use_integral_term": False,
                "use_deadband": False,
                "use_lagged_error": False,
                "regularization_weight": 0.0,
                "dominance_penalty_weight": 0.0,
            }
        )
        return ExperimentDefinition(
            cycle_index=cycle_index,
            name=f"cycle{cycle_index:02d}_ctrl_baseline_reference",
            model="C_6state_lag",
            phase="exploit",
            family="C_6state_lag_control_baseline_reference",
            purpose="Reference run on the current strongest split-gain C structure, without any control-aware augmentation.",
            lane="lane_control_proxy",
            intent="confirmation",
            matrix_order=order,
            bounds=self._control_base_bounds(seed),
            n_starts=12,
            maxiter_stage1=140,
            maxiter_stage2=180,
            use_solar_split=True,
            use_qint_split=True,
            fixed_params_by_model={"C_6state_lag": self._default_locked_params()},
            warm_start_seed_params=self._seed_param_map(seed),
            hypothesis_tags=["control_branch", "baseline_reference", "solar_split", "qint_split", "oa_locked"],
            structure_flags=["c6lag", "split_gain", "oa_locked", "control_reference"],
            structure_id="c6lag_control_reference",
            objective_weights=self.objective_designer.default_objective_weights(),
            source_history_ids=[str(seed.get("history_record_id", seed.get("signature_id", "")))] if seed else [],
            explanation="Baseline reference for the control-aware branch so proxy terms can be judged against the current best non-control structure.",
            source_config=str(seed.get("config_name", "")),
            research_branch=self.research_branch,
            control_cfg=control_cfg,
        )

    def _make_control_proxy_variant(self, cycle_index: int, order: int, seed: dict[str, Any], variant: str) -> ExperimentDefinition:
        control_cfg = self._control_cfg_template(seed, variant_name=variant, stage="proxy")
        bounds = self._control_base_bounds(seed, tighter=(variant in {"bounded_gated", "deadband_ie"}))
        purpose = "Proxy-control variant."
        flags = ["c6lag", "split_gain", "oa_locked", "control_proxy"]
        hypothesis_tags = ["control_branch", "proxy", "solar_split", "qint_split", "oa_locked"]
        if variant == "p_err":
            control_cfg["use_error_term"] = True
            control_cfg["param_bounds"] = {"k_ctrl_err": CONTROL_PROXY_PARAM_BOUNDS["k_ctrl_err"]}
            purpose = "Stage-1 proxy: add only a setpoint-error term on top of the strongest split-gain C structure."
            flags.append("control_p_err")
        elif variant == "p_err_ie":
            control_cfg["use_error_term"] = True
            control_cfg["use_integral_term"] = True
            control_cfg["param_bounds"] = {
                "k_ctrl_err": CONTROL_PROXY_PARAM_BOUNDS["k_ctrl_err"],
                "k_ctrl_int": CONTROL_PROXY_PARAM_BOUNDS["k_ctrl_int"],
            }
            purpose = "Stage-1 proxy: add proportional and integrated setpoint-error terms while keeping measured Qhc as the main forcing."
            flags.append("control_p_err_ie")
        elif variant == "deadband_ie":
            control_cfg["use_error_term"] = True
            control_cfg["use_integral_term"] = True
            control_cfg["use_deadband"] = True
            control_cfg["deadband_c"] = 0.35
            control_cfg["param_bounds"] = {
                "k_ctrl_err": (0.0, 140.0),
                "k_ctrl_int": (0.0, 14.0),
            }
            control_cfg["regularization_weight"] = 0.05
            purpose = "Stage-1 proxy: use deadbanded error and integrated error to test whether thermostat pushback explains amplitude suppression."
            flags.append("control_deadband")
        elif variant == "bounded_gated":
            control_cfg["use_error_term"] = True
            control_cfg["use_integral_term"] = True
            control_cfg["use_deadband"] = True
            control_cfg["use_occupancy_gate"] = True
            control_cfg["use_qhc_activity_gate"] = True
            control_cfg["param_bounds"] = {
                "k_ctrl_err": (0.0, 110.0),
                "k_ctrl_int": (0.0, 10.0),
            }
            control_cfg["regularization_weight"] = 0.08
            control_cfg["dominance_penalty_weight"] = 0.16
            purpose = "Stage-1 proxy: bounded and gated error/integral terms to reduce the risk that control-aware terms absorb missing physics."
            flags.append("control_bounded")
        elif variant == "lagged_error":
            control_cfg["use_error_term"] = True
            control_cfg["use_integral_term"] = True
            control_cfg["use_lagged_error"] = True
            control_cfg["error_lag_h"] = 0.75
            control_cfg["param_bounds"] = {
                "k_ctrl_err": (0.0, 140.0),
                "k_ctrl_int": (0.0, 14.0),
                "k_ctrl_err_lag": (0.0, 90.0),
            }
            control_cfg["regularization_weight"] = 0.06
            purpose = "Stage-2 proxy refinement: add a lagged-error term to test whether delayed control response explains residual structure."
            flags.append("control_lagged_error")
        elif variant == "p_err_tight_reg":
            control_cfg["use_error_term"] = True
            control_cfg["param_bounds"] = {"k_ctrl_err": (0.0, 120.0)}
            control_cfg["regularization_weight"] = 0.06
            control_cfg["dominance_penalty_weight"] = 0.14
            purpose = "Stage-2 proxy refinement: keep only the proportional setpoint-error term but tighten regularization and dominance penalties."
            flags.extend(["control_p_err", "tight_reg"])
        elif variant == "p_err_schedule_gate_on":
            control_cfg["use_error_term"] = True
            control_cfg["param_bounds"] = {"k_ctrl_err": (0.0, 150.0)}
            control_cfg["use_occupancy_gate"] = True
            control_cfg["right_schedule_weekday_only"] = True
            control_cfg["regularization_weight"] = 0.04
            purpose = "Stage-2 proxy refinement: proportional setpoint-error term with stricter right-zone schedule gating."
            flags.extend(["control_p_err", "schedule_gate_on"])
        elif variant == "p_err_schedule_gate_off":
            control_cfg["use_error_term"] = True
            control_cfg["param_bounds"] = {"k_ctrl_err": (0.0, 150.0)}
            control_cfg["use_occupancy_gate"] = False
            control_cfg["use_qhc_activity_gate"] = False
            control_cfg["regularization_weight"] = 0.04
            purpose = "Stage-2 proxy ablation: proportional setpoint-error term without right-zone schedule or HVAC-activity gating."
            flags.extend(["control_p_err", "schedule_gate_off"])
        elif variant == "deadband_zoom":
            control_cfg["use_error_term"] = True
            control_cfg["use_integral_term"] = True
            control_cfg["use_deadband"] = True
            control_cfg["deadband_c"] = 0.30
            control_cfg["param_bounds"] = {
                "k_ctrl_err": (0.0, 115.0),
                "k_ctrl_int": (0.0, 10.0),
            }
            control_cfg["regularization_weight"] = 0.05
            control_cfg["dominance_penalty_weight"] = 0.12
            purpose = "Stage-2 confirmation/zoom: revisit deadbanded error plus integral action with tighter bounds around the best deadband seed."
            flags.extend(["control_deadband", "zoom"])
        elif variant == "ungated_ie":
            control_cfg["use_error_term"] = True
            control_cfg["use_integral_term"] = True
            control_cfg["use_occupancy_gate"] = False
            control_cfg["use_qhc_activity_gate"] = False
            control_cfg["param_bounds"] = {
                "k_ctrl_err": (0.0, 120.0),
                "k_ctrl_int": (0.0, 12.0),
            }
            control_cfg["regularization_weight"] = 0.05
            purpose = "Stage-2 proxy ablation: remove occupancy and HVAC-activity gates to check whether the apparent improvement depends on schedule gating."
            flags.append("control_ungated")
        else:
            raise ValueError(f"Unsupported control proxy variant={variant}")

        return ExperimentDefinition(
            cycle_index=cycle_index,
            name=f"cycle{cycle_index:02d}_ctrl_{variant}",
            model="C_6state_lag",
            phase="exploit" if variant in {"p_err", "p_err_ie", "deadband_ie", "bounded_gated", "p_err_tight_reg", "p_err_schedule_gate_on", "deadband_zoom"} else "ablation",
            family="C_6state_lag_control_proxy",
            purpose=purpose,
            lane="lane_control_proxy",
            intent="local_zoom" if variant in {"lagged_error", "p_err_tight_reg", "p_err_schedule_gate_on", "deadband_zoom"} else "ablation",
            matrix_order=order,
            bounds=bounds,
            n_starts=12,
            n_starts_override=16 if variant in {"lagged_error", "p_err_tight_reg", "p_err_schedule_gate_on", "deadband_zoom"} else None,
            maxiter_stage1=140,
            maxiter_stage2=180,
            use_solar_split=True,
            use_qint_split=True,
            fixed_params_by_model={"C_6state_lag": self._default_locked_params()},
            warm_start_seed_params=self._seed_param_map(seed),
            hypothesis_tags=hypothesis_tags + [variant],
            structure_flags=flags,
            structure_id=f"c6lag_control_proxy_{variant}",
            objective_weights=self.objective_designer.default_objective_weights(),
            source_history_ids=[str(seed.get("history_record_id", seed.get("signature_id", "")))] if seed else [],
            explanation=purpose,
            source_config=str(seed.get("config_name", "")),
            source_start=int(seed.get("start")) if str(seed.get("start", "")).strip() not in {"", "nan"} else None,
            research_branch=self.research_branch,
            control_cfg=control_cfg,
        )

    def _make_control_proxy_refinement(self, cycle_index: int, order: int, seed: dict[str, Any]) -> ExperimentDefinition:
        control_cfg = self._control_cfg_template(seed, variant_name="proxy_zoom", stage="proxy")
        control_cfg.update(
            {
                "use_error_term": True,
                "use_integral_term": True,
                "use_deadband": True,
                "deadband_c": 0.30,
                "param_bounds": {
                    "k_ctrl_err": (0.0, 110.0),
                    "k_ctrl_int": (0.0, 10.0),
                },
                "regularization_weight": 0.05,
                "dominance_penalty_weight": 0.12,
            }
        )
        return ExperimentDefinition(
            cycle_index=cycle_index,
            name=f"cycle{cycle_index:02d}_ctrl_proxy_zoom",
            model="C_6state_lag",
            phase="exploit",
            family="C_6state_lag_control_proxy_zoom",
            purpose="Stage-2 proxy refinement around the best proxy-control candidate found so far.",
            lane="lane_control_proxy",
            intent="local_zoom",
            matrix_order=order,
            bounds=self._control_base_bounds(seed, tighter=True),
            n_starts=12,
            n_starts_override=20,
            maxiter_stage1=140,
            maxiter_stage2=180,
            use_solar_split=True,
            use_qint_split=True,
            fixed_params_by_model={"C_6state_lag": self._default_locked_params()},
            warm_start_seed_params=self._seed_param_map(seed),
            hypothesis_tags=["control_branch", "proxy", "proxy_zoom", "solar_split", "qint_split", "oa_locked"],
            structure_flags=["c6lag", "split_gain", "oa_locked", "control_proxy", "proxy_zoom"],
            structure_id="c6lag_control_proxy_zoom",
            objective_weights=self.objective_designer.default_objective_weights(),
            source_history_ids=[str(seed.get("history_record_id", seed.get("signature_id", "")))] if seed else [],
            explanation="Local refinement around the best proxy-control result before deciding whether embedded PI is warranted.",
            source_config=str(seed.get("config_name", "")),
            source_start=int(seed.get("start")) if str(seed.get("start", "")).strip() not in {"", "nan"} else None,
            research_branch=self.research_branch,
            control_cfg=control_cfg,
        )

    def _make_ce_cap_variant(self, cycle_index: int, order: int, seed: dict[str, Any], variant: str) -> ExperimentDefinition:
        stage = "ce_cap_stage1" if variant in {"ce_cap_baseline", "ce_cap_tau_cap", "ce_cap_tm_shift"} else "ce_cap_stage2"
        control_cfg = self._control_cfg_template(seed, variant_name=variant, stage=stage)
        control_cfg["reference_p_Ce"] = safe_float(seed.get("p_Ce", seed.get("Ce", np.nan)), np.nan)
        control_cfg["reference_p_Cm"] = safe_float(seed.get("p_Cm", seed.get("Cm", np.nan)), np.nan)
        bounds = self._control_base_bounds(seed, tighter=True)
        purpose = "Bounded-Ce investigation variant."
        flags = ["c6lag", "split_gain", "oa_locked", "ce_cap"]
        tags = ["control_branch", "ce_cap", "solar_split", "qint_split", "oa_locked"]
        n_starts_override = None
        intent = "ablation"
        phase = "exploit"
        family = "C_6state_lag_ce_cap"

        if variant == "ce_cap_baseline":
            control_cfg.update(
                {
                    "use_error_term": False,
                    "use_integral_term": False,
                    "ce_cap_mode": "hard_cap",
                    "max_Ce_override": 2.0e7,
                    "late_year_bias_penalty_weight": 0.08,
                }
            )
            purpose = "Stage-1 bounded-Ce baseline: cap Ce so Te behaves more like exterior-envelope mass, without control-aware terms."
            flags.append("baseline")
        elif variant == "ce_cap_tau_cap":
            control_cfg.update(
                {
                    "use_error_term": False,
                    "use_integral_term": False,
                    "ce_cap_mode": "hard_cap",
                    "max_Ce_override": 2.2e7,
                    "env_tau_cap_mode": "effective_tau_cap",
                    "max_tau_env_override": 9.5e5,
                    "env_tau_penalty_weight": 0.20,
                    "late_year_bias_penalty_weight": 0.10,
                }
            )
            purpose = "Stage-1 bounded-Ce plus effective Te time-constant cap to reduce the slow late-year warm tail."
            flags.append("tau_cap")
        elif variant == "ce_cap_tm_shift":
            control_cfg.update(
                {
                    "use_error_term": False,
                    "use_integral_term": False,
                    "ce_cap_mode": "hard_cap",
                    "max_Ce_override": 2.2e7,
                    "tm_shift_mode": "cm_over_ce_min",
                    "tm_shift_ratio_min": 1.8,
                    "tm_shift_penalty_weight": 0.18,
                    "late_year_bias_penalty_weight": 0.08,
                }
            )
            purpose = "Stage-1 bounded-Ce plus a storage-shift encouragement so Tm, not Te, carries more of the slow seasonal burden."
            flags.append("tm_shift")
        elif variant == "ce_cap_p_err":
            control_cfg.update(
                {
                    "use_error_term": True,
                    "use_integral_term": False,
                    "ce_cap_mode": "hard_cap",
                    "max_Ce_override": 2.0e7,
                    "env_tau_cap_mode": "effective_tau_cap",
                    "max_tau_env_override": 9.5e5,
                    "env_tau_penalty_weight": 0.18,
                    "late_year_bias_penalty_weight": 0.10,
                    "param_bounds": {"k_ctrl_err": (0.0, 150.0)},
                }
            )
            purpose = "Stage-2 bounded-Ce plus proportional setpoint-error proxy to test whether Te discipline and thermostat pushback help together."
            flags.extend(["p_err", "tau_cap"])
            tags.append("p_err")
            n_starts_override = 16
            intent = "local_zoom"
        elif variant == "ce_cap_p_err_tight_reg":
            control_cfg.update(
                {
                    "use_error_term": True,
                    "use_integral_term": False,
                    "ce_cap_mode": "hard_cap",
                    "max_Ce_override": 2.0e7,
                    "env_tau_cap_mode": "effective_tau_cap",
                    "max_tau_env_override": 9.0e5,
                    "env_tau_penalty_weight": 0.22,
                    "tm_shift_mode": "cm_over_ce_min",
                    "tm_shift_ratio_min": 1.8,
                    "tm_shift_penalty_weight": 0.16,
                    "regularization_weight": 0.06,
                    "dominance_penalty_weight": 0.14,
                    "late_year_bias_penalty_weight": 0.12,
                    "param_bounds": {"k_ctrl_err": (0.0, 120.0)},
                }
            )
            purpose = "Stage-2 bounded-Ce plus tightly regularized p_err to check whether the combined annual benefit is robust and not just absorbed by controller-like gains."
            flags.extend(["p_err", "tight_reg", "tau_cap"])
            tags.extend(["p_err", "tight_reg"])
            n_starts_override = 16
            intent = "local_zoom"
        elif variant == "ce_cap_deadband_zoom":
            control_cfg.update(
                {
                    "use_error_term": True,
                    "use_integral_term": True,
                    "use_deadband": True,
                    "deadband_c": 0.30,
                    "ce_cap_mode": "hard_cap",
                    "max_Ce_override": 2.0e7,
                    "env_tau_cap_mode": "effective_tau_cap",
                    "max_tau_env_override": 9.0e5,
                    "env_tau_penalty_weight": 0.20,
                    "tm_shift_mode": "cm_over_ce_min",
                    "tm_shift_ratio_min": 1.8,
                    "tm_shift_penalty_weight": 0.16,
                    "regularization_weight": 0.05,
                    "dominance_penalty_weight": 0.12,
                    "late_year_bias_penalty_weight": 0.10,
                    "param_bounds": {
                        "k_ctrl_err": (0.0, 115.0),
                        "k_ctrl_int": (0.0, 10.0),
                    },
                }
            )
            purpose = "Stage-2 bounded-Ce follow-up with deadbanded proxy control to test whether the combination improves annual replay without overusing control-like compensation."
            flags.extend(["deadband", "tau_cap"])
            tags.extend(["deadband_ie", "zoom"])
            n_starts_override = 16
            intent = "local_zoom"
        else:
            raise ValueError(f"Unsupported bounded-Ce variant={variant}")

        return ExperimentDefinition(
            cycle_index=cycle_index,
            name=f"cycle{cycle_index:02d}_{variant}",
            model="C_6state_lag",
            phase=phase,
            family=family,
            purpose=purpose,
            lane="lane_control_ce_cap",
            intent=intent,
            matrix_order=order,
            bounds=bounds,
            n_starts=12,
            n_starts_override=n_starts_override,
            maxiter_stage1=140,
            maxiter_stage2=180,
            use_solar_split=True,
            use_qint_split=True,
            fixed_params_by_model={"C_6state_lag": self._default_locked_params()},
            warm_start_seed_params=self._seed_param_map(seed),
            hypothesis_tags=tags + [variant],
            structure_flags=flags,
            structure_id=f"c6lag_ce_cap_{variant}",
            objective_weights=self.objective_designer.default_objective_weights(),
            source_history_ids=[str(seed.get("history_record_id", seed.get("signature_id", "")))] if seed else [],
            explanation=purpose,
            source_config=str(seed.get("config_name", "")),
            source_start=int(seed.get("start")) if str(seed.get("start", "")).strip() not in {"", "nan"} else None,
            research_branch=self.research_branch,
            control_cfg=control_cfg,
        )

    def _final_ce_cap_value(self, seed: dict[str, Any]) -> float:
        seed_cap = safe_float(seed.get("ce_cap_value", seed.get("max_Ce_override", np.nan)), np.nan)
        seed_ce = safe_float(seed.get("p_Ce", seed.get("Ce", np.nan)), np.nan)
        if not np.isfinite(seed_cap):
            seed_cap = max(1.8e7, seed_ce * 1.10) if np.isfinite(seed_ce) else 1.8e7
        targets = [seed_cap * 0.925]
        if np.isfinite(seed_ce):
            targets.append(seed_ce * 1.04)
        target = max(v for v in targets if np.isfinite(v))
        target = min(target, seed_cap - 2.0e5)
        return float(max(1.2e7, target))

    def _final_tm_distinct_floors(self, seed: dict[str, Any]) -> tuple[float, float]:
        seed_rmi = safe_float(seed.get("p_Rmi", np.nan), np.nan)
        seed_rsm = safe_float(seed.get("p_Rsm", np.nan), np.nan)
        rmi_floor = max(0.03, min(0.08, (seed_rmi if np.isfinite(seed_rmi) else 0.01) * 3.0))
        rsm_floor = max(0.025, min(0.08, (seed_rsm if np.isfinite(seed_rsm) else 0.01) * 2.5))
        return float(rmi_floor), float(rsm_floor)

    def _make_ce_cap_final_variant(self, cycle_index: int, order: int, seed: dict[str, Any], variant: str) -> ExperimentDefinition:
        control_cfg = self._control_cfg_template(seed, variant_name=variant, stage="ce_cap_final")
        control_cfg["reference_p_Ce"] = safe_float(seed.get("p_Ce", seed.get("Ce", np.nan)), np.nan)
        control_cfg["reference_p_Cm"] = safe_float(seed.get("p_Cm", seed.get("Cm", np.nan)), np.nan)
        seed_ce_cap = safe_float(seed.get("ce_cap_value", seed.get("max_Ce_override", np.nan)), np.nan)
        seed_env_tau_cap = safe_float(seed.get("env_tau_cap_value", seed.get("max_tau_env_override", np.nan)), np.nan)
        if not np.isfinite(seed_ce_cap):
            seed_ce_cap = max(2.0e7, safe_float(seed.get("p_Ce", np.nan), 1.8e7) * 1.10)
        if not np.isfinite(seed_env_tau_cap):
            seed_env_tau_cap = 9.5e5
        lowered_ce_cap = self._final_ce_cap_value(seed)
        rmi_floor, rsm_floor = self._final_tm_distinct_floors(seed)
        bounds = self._control_base_bounds(seed, tighter=True)
        purpose = "Final bounded-Ce local zoom variant."
        intent = "local_zoom"
        flags = ["c6lag", "split_gain", "oa_locked", "ce_cap", "final_zoom", "p_err"]
        tags = ["control_branch", "ce_cap", "ce_cap_final", "solar_split", "qint_split", "oa_locked", "p_err", variant]

        control_cfg.update(
            {
                "use_error_term": True,
                "use_integral_term": False,
                "ce_cap_mode": "hard_cap",
                "max_Ce_override": seed_ce_cap,
                "env_tau_cap_mode": "effective_tau_cap",
                "max_tau_env_override": seed_env_tau_cap,
                "env_tau_penalty_weight": 0.18,
                "late_year_bias_penalty_weight": 0.10,
                "regularization_weight": 0.03,
                "dominance_penalty_weight": 0.10,
                "param_bounds": {"k_ctrl_err": (0.0, 150.0)},
            }
        )

        if variant == "final_ref_confirm":
            intent = "confirmation"
            purpose = "Final reference confirmation around the current ce_cap_p_err winner before applying any further Ce/Tm discipline."
            flags.append("ref_confirm")
        elif variant == "final_ce_lower":
            control_cfg["max_Ce_override"] = lowered_ce_cap
            purpose = "Lower Ce by one modest notch relative to the current ce_cap_p_err winner, while keeping the rest of the branch as close as possible to the current best setup."
            flags.extend(["ce_lower", "tau_cap"])
            tags.append("ce_lower")
        elif variant == "final_ce_lower_tm_distinct":
            control_cfg.update(
                {
                    "max_Ce_override": lowered_ce_cap,
                    "tm_distinct_mode": "r_path_floor",
                    "tm_distinct_rmi_floor": rmi_floor,
                    "tm_distinct_rsm_floor": rsm_floor,
                }
            )
            bounds["Rmi"] = (max(bounds["Rmi"][0], rmi_floor), max(max(bounds["Rmi"][0], rmi_floor) + 1e-9, min(bounds["Rmi"][1], max(rmi_floor + 0.06, 0.12))))
            bounds["Rsm"] = (max(bounds["Rsm"][0], rsm_floor), max(max(bounds["Rsm"][0], rsm_floor) + 1e-9, min(bounds["Rsm"][1], max(rsm_floor + 0.06, 0.12))))
            purpose = "Lower Ce by one notch and keep Tm more distinct from Ti by lifting the local Rmi/Rsm floors away from their collapse point."
            flags.extend(["ce_lower", "tm_distinct"])
            tags.extend(["ce_lower", "tm_distinct"])
        elif variant == "final_ce_lower_tm_distinct_anticomp":
            control_cfg.update(
                {
                    "max_Ce_override": lowered_ce_cap,
                    "tm_distinct_mode": "r_path_floor",
                    "tm_distinct_rmi_floor": rmi_floor,
                    "tm_distinct_rsm_floor": rsm_floor,
                    "anti_comp_mode": "mild_local_penalty",
                    "tau_solar_floor_target": 0.08,
                    "tau_solar_floor_penalty_weight": 0.06,
                    "f_qint_air_ceiling_target": 0.98,
                    "f_qint_air_ceiling_penalty_weight": 0.05,
                    "q0_floor_target": -10.0,
                    "q0_floor_penalty_weight": 0.05,
                    "regularization_weight": 0.04,
                    "dominance_penalty_weight": 0.12,
                }
            )
            bounds["Rmi"] = (max(bounds["Rmi"][0], rmi_floor), max(max(bounds["Rmi"][0], rmi_floor) + 1e-9, min(bounds["Rmi"][1], max(rmi_floor + 0.06, 0.12))))
            bounds["Rsm"] = (max(bounds["Rsm"][0], rsm_floor), max(max(bounds["Rsm"][0], rsm_floor) + 1e-9, min(bounds["Rsm"][1], max(rsm_floor + 0.06, 0.12))))
            bounds["tau_solar_h"] = (max(bounds["tau_solar_h"][0], 0.08), max(max(bounds["tau_solar_h"][0], 0.08) + 1e-9, min(bounds["tau_solar_h"][1], 0.40)))
            bounds["f_qint_air"] = (max(bounds["f_qint_air"][0], 0.82), max(max(bounds["f_qint_air"][0], 0.82) + 1e-9, min(bounds["f_qint_air"][1], 0.98)))
            bounds["q0"] = (max(bounds["q0"][0], -10.0), max(max(bounds["q0"][0], -10.0) + 1e-9, min(bounds["q0"][1], 8.0)))
            purpose = "Lower Ce, keep Tm distinct, and add mild anti-compensation pressure so improvement is less likely to come only from edge-pinned tau_solar_h, f_qint_air, or q0."
            flags.extend(["ce_lower", "tm_distinct", "anti_comp"])
            tags.extend(["ce_lower", "tm_distinct", "anti_comp"])
        elif variant == "final_tm_distinct_only":
            control_cfg.update(
                {
                    "tm_distinct_mode": "r_path_floor",
                    "tm_distinct_rmi_floor": rmi_floor,
                    "tm_distinct_rsm_floor": rsm_floor,
                }
            )
            bounds["Rmi"] = (max(bounds["Rmi"][0], rmi_floor), max(max(bounds["Rmi"][0], rmi_floor) + 1e-9, min(bounds["Rmi"][1], max(rmi_floor + 0.06, 0.12))))
            bounds["Rsm"] = (max(bounds["Rsm"][0], rsm_floor), max(max(bounds["Rsm"][0], rsm_floor) + 1e-9, min(bounds["Rsm"][1], max(rsm_floor + 0.06, 0.12))))
            purpose = "Keep the current Ce-cap but make Tm more distinct from Ti to separate the Tm-path effect from the extra Ce reduction."
            flags.append("tm_distinct")
            tags.append("tm_distinct")
        else:
            raise ValueError(f"Unsupported final bounded-Ce variant={variant}")

        return ExperimentDefinition(
            cycle_index=cycle_index,
            name=f"cycle{cycle_index:02d}_{variant}",
            model="C_6state_lag",
            phase="exploit",
            family="C_6state_lag_ce_cap_final",
            purpose=purpose,
            lane="lane_control_ce_cap_final",
            intent=intent,
            matrix_order=order,
            bounds=bounds,
            n_starts=12,
            maxiter_stage1=140,
            maxiter_stage2=180,
            use_solar_split=True,
            use_qint_split=True,
            fixed_params_by_model={"C_6state_lag": self._default_locked_params()},
            warm_start_seed_params=self._seed_param_map(seed),
            hypothesis_tags=tags,
            structure_flags=flags,
            structure_id=f"c6lag_ce_cap_final_{variant}",
            objective_weights=self.objective_designer.default_objective_weights(),
            source_history_ids=[str(seed.get("history_record_id", seed.get("signature_id", "")))] if seed else [],
            explanation=purpose,
            source_config=str(seed.get("config_name", "")),
            source_start=int(seed.get("start")) if str(seed.get("start", "")).strip() not in {"", "nan"} else None,
            research_branch=self.research_branch,
            control_cfg=control_cfg,
        )

    def _make_control_pi_variant(self, cycle_index: int, order: int, seed: dict[str, Any], variant: str) -> ExperimentDefinition:
        control_cfg = self._control_cfg_template(seed, variant_name=variant, stage="embedded_pi")
        control_cfg["use_embedded_pi"] = True
        control_cfg["use_error_term"] = False
        control_cfg["use_integral_term"] = False
        control_cfg["param_bounds"] = dict(CONTROL_PI_PARAM_BOUNDS)
        control_cfg["regularization_weight"] = 0.10
        control_cfg["dominance_penalty_weight"] = 0.20
        flags = ["c6lag", "split_gain", "oa_locked", "embedded_pi"]
        if variant == "pi_blend":
            control_cfg["pi_measured_qhc_mix"] = 0.60
            purpose = "Stage-3 embedded controller: blend measured Qhc with a tightly bounded PI control law."
        elif variant == "pi_deadband":
            control_cfg["pi_measured_qhc_mix"] = 0.50
            control_cfg["use_deadband"] = True
            control_cfg["deadband_c"] = 0.30
            purpose = "Stage-3 embedded controller: PI branch with deadband and anti-windup, only after proxy evidence is strong."
            flags.append("deadband")
        else:
            raise ValueError(f"Unsupported embedded PI variant={variant}")
        return ExperimentDefinition(
            cycle_index=cycle_index,
            name=f"cycle{cycle_index:02d}_ctrl_{variant}",
            model="C_6state_lag",
            phase="structural",
            family="C_6state_lag_control_embedded_pi",
            purpose=purpose,
            lane="lane_control_pi",
            intent="structural_mutation",
            matrix_order=order,
            bounds=self._control_base_bounds(seed, tighter=True),
            n_starts=12,
            n_starts_override=16,
            maxiter_stage1=140,
            maxiter_stage2=180,
            use_solar_split=True,
            use_qint_split=True,
            fixed_params_by_model={"C_6state_lag": self._default_locked_params()},
            warm_start_seed_params=self._seed_param_map(seed),
            hypothesis_tags=["control_branch", "embedded_pi", "solar_split", "qint_split", "oa_locked"],
            structure_flags=flags,
            structure_id=f"c6lag_control_embedded_pi_{variant}",
            objective_weights=self.objective_designer.default_objective_weights(),
            source_history_ids=[str(seed.get("history_record_id", seed.get("signature_id", "")))] if seed else [],
            explanation=purpose,
            source_config=str(seed.get("config_name", "")),
            source_start=int(seed.get("start")) if str(seed.get("start", "")).strip() not in {"", "nan"} else None,
            research_branch=self.research_branch,
            control_cfg=control_cfg,
        )

    def _best_seed_row(self, model: str) -> dict[str, Any]:
        if len(self.history_df) == 0:
            return {}
        subset = self.history_df[self.history_df["model_name"] == model].copy()
        if len(subset) == 0:
            return {}
        sort_cols = [c for c in ["multihorizon_score", "rmse_full_replay", "best_rmse_test", "best_abs_corr_qsolar"] if c in subset.columns]
        if not sort_cols:
            sort_cols = ["best_rmse_test"]
        return subset.sort_values(sort_cols, na_position="last").iloc[0].to_dict()

    def _history_candidates(self, model: str) -> pd.DataFrame:
        subset = self.history_df[self.history_df["model_name"] == model].copy()
        if len(subset):
            subset["model"] = subset["model_name"]
            subset["config_name"] = subset["config_name"]
            subset["rmse_test"] = pd.to_numeric(subset["best_rmse_test"], errors="coerce")
            subset["abs_corr_qsolar"] = pd.to_numeric(subset["best_abs_corr_qsolar"], errors="coerce")
            subset["daily_amp_ratio_mean_test"] = pd.to_numeric(subset["best_day_amp_ratio"], errors="coerce")
            subset["osc_test_ms2_norm"] = pd.to_numeric(subset["best_osc_test_ms2_norm"], errors="coerce")
            subset["tau_min_ratio"] = pd.to_numeric(subset["best_tau_min_ratio"], errors="coerce")
            subset["admissible_bool"] = subset["admissible"].astype(str).str.lower().isin({"true", "1"})
            subset["weighted_score"] = pd.to_numeric(subset.get("multihorizon_score", np.nan), errors="coerce")
            subset["family"] = subset.get("experiment_family", subset["model_name"])
            return subset.sort_values(["weighted_score", "rmse_full_replay", "rmse_test"], na_position="last")
        return subset

    def _default_locked_params(self) -> dict[str, float]:
        best = self._best_seed_row("C_6state_lag")
        gamma_oa = safe_float(best.get("p_gamma_oa"), 2.0)
        gamma_infil = safe_float(best.get("p_gamma_infil"), 2.0)
        return {"gamma_oa": gamma_oa if np.isfinite(gamma_oa) else 2.0, "gamma_infil": gamma_infil if np.isfinite(gamma_infil) else 2.0}

    def _make_c_locked_local(self, cycle_index: int, order: int, seed: dict[str, Any], variant: str) -> ExperimentDefinition:
        base_bounds = {
            "Ci": (6.0e5, 3.2e6),
            "Cm": (2.0e7, 2.2e8),
            "Rmi": (0.02, 0.45),
            "Rsm": (0.02, 0.45),
            "tau_solar_h": (0.10, 6.0),
            "f_solar_air": (0.18, 0.55),
            "f_qint_air": (0.60, 1.00),
            "q0": (-10.0, 60.0),
        }
        intent = "confirmation"
        name_suffix = variant
        purpose = "Confirm and locally exploit the current OA-locked split-gain C_6state_lag corner."
        flags = ["c6lag", "split_gain", "oa_locked"]
        if variant == "bias_tight":
            base_bounds["q0"] = (-5.0, 35.0)
            purpose = "Test whether the winning OA-locked split-gain family survives with tighter q0 freedom."
            flags.append("bias_tight")
        elif variant == "high_airfrac":
            base_bounds["f_solar_air"] = (0.30, 0.72)
            base_bounds["f_qint_air"] = (0.75, 1.00)
            base_bounds["tau_solar_h"] = (0.10, 4.0)
            base_bounds["Rmi"] = (0.02, 0.40)
            base_bounds["Rsm"] = (0.02, 0.40)
            purpose = "Test whether the best C solutions want even stronger direct-to-air routing once OA is locked."
            flags.append("high_airfrac")
        bounds = self._center_bounds_from_seed(base_bounds, seed, allow_expand=True)
        warm = self._seed_param_map(seed)
        return ExperimentDefinition(
            cycle_index=cycle_index,
            name=f"cycle{cycle_index:02d}_c_locked_{name_suffix}",
            model="C_6state_lag",
            phase="exploit",
            family="C_6state_lag_split_locked",
            purpose=purpose,
            lane="lane_exploit_c",
            intent=intent,
            matrix_order=order,
            bounds=bounds,
            n_starts=12,
            maxiter_stage1=140,
            maxiter_stage2=180,
            use_solar_split=True,
            use_qint_split=True,
            fixed_params_by_model={"C_6state_lag": self._default_locked_params()},
            warm_start_seed_params=warm,
            hypothesis_tags=["solar_split", "qint_split", "oa_locked", "high_storage", "low_rmi_rsm"],
            structure_flags=flags,
            structure_id=f"c6lag_split_locked_{variant}",
            objective_weights=self.objective_designer.default_objective_weights(),
            source_history_ids=[str(seed.get("history_record_id", ""))] if seed else [],
            explanation="History-driven confirmation around the best combined multi-horizon C_6state_lag split-gain region.",
            source_config=str(seed.get("config_name", "")),
        )

    def _make_b_control(self, cycle_index: int, order: int, seed: dict[str, Any]) -> ExperimentDefinition:
        base_bounds = {
            "Ci": (2.0e5, 1.6e6),
            "Cm": (1.0e7, 1.2e8),
            "Rmi": (0.05, 1.00),
            "Rsm": (0.05, 1.00),
            "q0": (-60.0, 40.0),
        }
        bounds = self._center_bounds_from_seed(base_bounds, seed, allow_expand=True)
        return ExperimentDefinition(
            cycle_index=cycle_index,
            name=f"cycle{cycle_index:02d}_b_control_local",
            model="B_6state",
            phase="control",
            family="B_6state_control",
            purpose="Maintain a local B_6state control benchmark to test whether C still wins honestly.",
            lane="lane_control_b",
            intent="control",
            matrix_order=order,
            bounds=bounds,
            n_starts=12,
            maxiter_stage1=140,
            maxiter_stage2=180,
            use_solar_split=False,
            use_qint_split=False,
            warm_start_seed_params=self._seed_param_map(seed),
            hypothesis_tags=["control", "benchmark_b"],
            structure_flags=["b_control"],
            structure_id="b6_control_local",
            objective_weights=self.objective_designer.default_objective_weights(),
            source_history_ids=[str(seed.get("history_record_id", ""))] if seed else [],
            explanation="Control benchmark anchored to the best multi-horizon B_6state historical region.",
            source_config=str(seed.get("config_name", "")),
        )

    def _make_c_ablation_unlock_oa(self, cycle_index: int, order: int, seed: dict[str, Any]) -> ExperimentDefinition:
        base = self._make_c_locked_local(cycle_index, order, seed, variant="local")
        bounds = deepcopy(base.bounds)
        bounds["gamma_oa"] = (0.8, 2.0)
        bounds["gamma_infil"] = (0.8, 2.0)
        return ExperimentDefinition(
            cycle_index=cycle_index,
            name=f"cycle{cycle_index:02d}_c_ablate_unlock_oa",
            model="C_6state_lag",
            phase="ablation",
            family="C_6state_lag_split_oa_unlock_ablation",
            purpose="Controlled ablation: unlock OA and infiltration scaling to test whether compensation freedom still hurts realism.",
            lane="lane_ablate_c",
            intent="ablation",
            matrix_order=order,
            bounds=bounds,
            n_starts=12,
            maxiter_stage1=140,
            maxiter_stage2=180,
            use_solar_split=True,
            use_qint_split=True,
            warm_start_seed_params=base.warm_start_seed_params,
            hypothesis_tags=["solar_split", "qint_split", "oa_unlocked", "ablation"],
            structure_flags=["c6lag", "split_gain", "oa_unlocked"],
            structure_id="c6lag_unlock_oa_ablation",
            objective_weights=self.objective_designer.default_objective_weights(),
            source_history_ids=[str(seed.get("history_record_id", ""))] if seed else [],
            explanation="Ablation to verify whether OA freedom still degrades multi-horizon generalization.",
            source_config=str(seed.get("config_name", "")),
        )

    def _make_c_ablation_no_qint(self, cycle_index: int, order: int, seed: dict[str, Any]) -> ExperimentDefinition:
        base_bounds = {
            "Ci": (6.0e5, 3.2e6),
            "Cm": (2.0e7, 2.2e8),
            "Rmi": (0.02, 0.45),
            "Rsm": (0.02, 0.45),
            "tau_solar_h": (0.10, 6.0),
            "f_solar_air": (0.18, 0.55),
            "q0": (-10.0, 60.0),
        }
        bounds = self._center_bounds_from_seed(base_bounds, seed, allow_expand=True)
        locked = self._default_locked_params()
        return ExperimentDefinition(
            cycle_index=cycle_index,
            name=f"cycle{cycle_index:02d}_c_ablate_no_qint_split",
            model="C_6state_lag",
            phase="ablation",
            family="C_6state_lag_solar_split_only_ablation",
            purpose="Controlled ablation: disable internal-gain partitioning while keeping solar split and OA lock.",
            lane="lane_ablate_c",
            intent="ablation",
            matrix_order=order,
            bounds=bounds,
            n_starts=12,
            maxiter_stage1=140,
            maxiter_stage2=180,
            use_solar_split=True,
            use_qint_split=False,
            fixed_params_by_model={"C_6state_lag": {**locked, "f_qint_air": 1.0}},
            warm_start_seed_params=self._seed_param_map(seed),
            hypothesis_tags=["solar_split", "qint_split", "oa_locked", "ablation"],
            structure_flags=["c6lag", "solar_split_only", "oa_locked"],
            structure_id="c6lag_no_qint_split_ablation",
            objective_weights=self.objective_designer.default_objective_weights(),
            source_history_ids=[str(seed.get("history_record_id", ""))] if seed else [],
            explanation="Ablation to test whether the internal-gain split is essential for multi-horizon robustness.",
            source_config=str(seed.get("config_name", "")),
        )

    def _make_zoom_config(self, cycle_index: int, order: int, seed: dict[str, Any], rank_idx: int) -> ExperimentDefinition:
        source_config = str(seed.get("config_name", seed.get("source_config", "history_seed")))
        bounds = self._zoom_bounds_from_seed(seed)
        locked = self._default_locked_params()
        return ExperimentDefinition(
            cycle_index=cycle_index,
            name=f"cycle{cycle_index:02d}_zoom{rank_idx}_{slugify(source_config)}",
            model="C_6state_lag",
            phase="exploit",
            family="C_6state_lag_local_zoom",
            purpose="Programmatic local zoom around a top admissible split-gain C candidate.",
            lane="lane_zoom_c",
            intent="local_zoom",
            matrix_order=order,
            bounds=bounds,
            n_starts=12,
            n_starts_override=20,
            maxiter_stage1=140,
            maxiter_stage2=180,
            use_solar_split=True,
            use_qint_split=True,
            fixed_params_by_model={"C_6state_lag": locked},
            warm_start_seed_params=self._seed_param_map(seed),
            hypothesis_tags=["local_zoom", "solar_split", "qint_split", "oa_locked"],
            structure_flags=["c6lag", "split_gain", "oa_locked", "local_zoom"],
            structure_id="c6lag_local_zoom",
            objective_weights=self.objective_designer.default_objective_weights(),
            source_history_ids=[str(seed.get("history_record_id", ""))] if seed else [],
            explanation="Local zoom around a top admissible multi-horizon C_6state_lag seed.",
            source_config=source_config,
            source_start=int(seed.get("start")) if str(seed.get("start", "")).strip() not in {"", "nan"} else None,
        )

    def _make_bias_refinement(self, cycle_index: int, order: int, seed: dict[str, Any]) -> ExperimentDefinition:
        bounds = self._zoom_bounds_from_seed(seed)
        q0_value = safe_float(seed.get("p_q0", seed.get("q0_fit", 10.0)), 10.0)
        bounds["q0"] = (max(-10.0, q0_value - 10.0), min(35.0, q0_value + 10.0))
        locked = self._default_locked_params()
        return ExperimentDefinition(
            cycle_index=cycle_index,
            name=f"cycle{cycle_index:02d}_zoom_bias_tight",
            model="C_6state_lag",
            phase="exploit",
            family="C_6state_lag_local_zoom_bias_tight",
            purpose="Local zoom with tighter q0 to test whether the leading split-gain corner survives reduced bias freedom.",
            lane="lane_zoom_c",
            intent="local_zoom",
            matrix_order=order,
            bounds=bounds,
            n_starts=12,
            n_starts_override=20,
            maxiter_stage1=140,
            maxiter_stage2=180,
            use_solar_split=True,
            use_qint_split=True,
            fixed_params_by_model={"C_6state_lag": locked},
            warm_start_seed_params=self._seed_param_map(seed),
            hypothesis_tags=["local_zoom", "bias_tight", "solar_split", "qint_split", "oa_locked"],
            structure_flags=["c6lag", "split_gain", "oa_locked", "bias_tight"],
            structure_id="c6lag_local_zoom_bias_tight",
            objective_weights=self.objective_designer.default_objective_weights(),
            source_history_ids=[str(seed.get("history_record_id", ""))] if seed else [],
            explanation="Bias-tight local zoom to confirm the winner is not just exploiting q0 freedom.",
            source_config=str(seed.get("config_name", "")),
        )

    def _make_structural_rescues(self, cycle_index: int, order: int, seed: dict[str, Any], force: bool) -> list[ExperimentDefinition]:
        if not force and not seed:
            return []
        configs: list[ExperimentDefinition] = []
        rescue_order = [item["tag"] for item in self.mutation_engine.recommend({"weighted": pd.DataFrame([seed]) if seed else pd.DataFrame()}, cycle_index)]
        if not rescue_order:
            rescue_order = StructuralHypothesisManager(self.learned_conclusions, self.data_sanity).suggested_rescue_order()
        current_order = order
        zoom_bounds = self._zoom_bounds_from_seed(seed if seed else self._best_seed_row("C_6state_lag"))
        locked = self._default_locked_params()

        for tag in rescue_order:
            if tag == "q_bg_air":
                bounds = deepcopy(zoom_bounds)
                bounds["q_bg_air"] = (0.0, 150.0)
                configs.append(
                    ExperimentDefinition(
                        cycle_index=cycle_index,
                        name=f"cycle{cycle_index:02d}_rescue_qbg",
                        model="C_6state_lag",
                        phase="structural",
                        family="C_6state_lag_rescue_qbg",
                        purpose="Structural rescue: add a constant background gain term to test whether it reduces q0 compensation.",
                        lane="lane_rescue_c",
                        intent="rescue",
                        matrix_order=current_order + 1,
                        bounds=bounds,
                        n_starts=16,
                        maxiter_stage1=140,
                        maxiter_stage2=180,
                        use_solar_split=True,
                        use_qint_split=True,
                        use_q_bg_air=True,
                        fixed_params_by_model={"C_6state_lag": locked},
                        warm_start_seed_params=self._seed_param_map(seed),
                        hypothesis_tags=["rescue", "q_bg_air", "solar_split", "qint_split", "oa_locked"],
                        structure_flags=["c6lag", "split_gain", "oa_locked", "qbg"],
                        structure_id="c6lag_qbg_rescue",
                        objective_weights=self.objective_designer.default_objective_weights(),
                        source_history_ids=[str(seed.get("history_record_id", ""))] if seed else [],
                        explanation="Targeted rescue to see whether a constant background gain fixes q0-driven compensation.",
                        source_config=str(seed.get("config_name", "")),
                    )
                )
                current_order += 1
            elif tag == "sensor_lag":
                lag_suggestion = int(self.data_sanity.get("sensor_lag_suggestion", {}).get("best_lag", 1) or 1)
                lag_suggestion = int(max(-2, min(2, lag_suggestion if lag_suggestion != 0 else 1)))
                configs.append(
                    ExperimentDefinition(
                        cycle_index=cycle_index,
                        name=f"cycle{cycle_index:02d}_rescue_sensor_lag",
                        model="C_6state_lag",
                        phase="structural",
                        family="C_6state_lag_rescue_sensor_lag",
                        purpose="Structural rescue: test a fixed sensor-lag alignment proxy before further damping-only searches.",
                        lane="lane_rescue_c",
                        intent="rescue",
                        matrix_order=current_order + 1,
                        bounds=deepcopy(zoom_bounds),
                        n_starts=16,
                        maxiter_stage1=140,
                        maxiter_stage2=180,
                        use_solar_split=True,
                        use_qint_split=True,
                        fixed_params_by_model={"C_6state_lag": locked},
                        warm_start_seed_params=self._seed_param_map(seed),
                        hypothesis_tags=["rescue", "sensor_lag", "solar_split", "qint_split", "oa_locked"],
                        structure_flags=["c6lag", "split_gain", "oa_locked", "sensor_lag"],
                        structure_id="c6lag_sensor_lag_rescue",
                        objective_weights=self.objective_designer.default_objective_weights(),
                        source_history_ids=[str(seed.get("history_record_id", ""))] if seed else [],
                        explanation="Alignment rescue driven by history and lag diagnostics.",
                        source_config=str(seed.get("config_name", "")),
                        sensor_lag_steps=lag_suggestion,
                    )
                )
                current_order += 1
            elif tag == "solar_input_shift":
                lag_suggestion = int(self.data_sanity.get("solar_lag_suggestion", {}).get("best_lag", 1) or 1)
                lag_suggestion = int(max(-3, min(3, lag_suggestion if lag_suggestion != 0 else 1)))
                configs.append(
                    ExperimentDefinition(
                        cycle_index=cycle_index,
                        name=f"cycle{cycle_index:02d}_rescue_solar_shift",
                        model="C_6state_lag",
                        phase="structural",
                        family="C_6state_lag_rescue_solar_shift",
                        purpose="Structural rescue: shift solar input timing to test whether residual spikes are driven by alignment mismatch.",
                        lane="lane_rescue_c",
                        intent="rescue",
                        matrix_order=current_order + 1,
                        bounds=deepcopy(zoom_bounds),
                        n_starts=16,
                        maxiter_stage1=140,
                        maxiter_stage2=180,
                        use_solar_split=True,
                        use_qint_split=True,
                        fixed_params_by_model={"C_6state_lag": locked},
                        warm_start_seed_params=self._seed_param_map(seed),
                        hypothesis_tags=["rescue", "solar_shift", "solar_split", "qint_split", "oa_locked"],
                        structure_flags=["c6lag", "split_gain", "oa_locked", "solar_shift"],
                        structure_id="c6lag_solar_shift_rescue",
                        objective_weights=self.objective_designer.default_objective_weights(),
                        source_history_ids=[str(seed.get("history_record_id", ""))] if seed else [],
                        explanation="Timing rescue that shifts solar forcing instead of only changing thermal parameters.",
                        source_config=str(seed.get("config_name", "")),
                        solar_input_shift_steps=lag_suggestion,
                    )
                )
                current_order += 1
            elif tag == "qint_input_shift":
                lag_suggestion = int(self.data_sanity.get("qint_lag_suggestion", {}).get("best_lag", 1) or 1)
                lag_suggestion = int(max(-3, min(3, lag_suggestion if lag_suggestion != 0 else 1)))
                configs.append(
                    ExperimentDefinition(
                        cycle_index=cycle_index,
                        name=f"cycle{cycle_index:02d}_rescue_qint_shift",
                        model="C_6state_lag",
                        phase="structural",
                        family="C_6state_lag_rescue_qint_shift",
                        purpose="Structural rescue: shift internal-gain timing to test whether schedule mismatch is driving long-horizon degradation.",
                        lane="lane_rescue_c",
                        intent="rescue",
                        matrix_order=current_order + 1,
                        bounds=deepcopy(zoom_bounds),
                        n_starts=16,
                        maxiter_stage1=140,
                        maxiter_stage2=180,
                        use_solar_split=True,
                        use_qint_split=True,
                        fixed_params_by_model={"C_6state_lag": locked},
                        warm_start_seed_params=self._seed_param_map(seed),
                        hypothesis_tags=["rescue", "qint_shift", "solar_split", "qint_split", "oa_locked"],
                        structure_flags=["c6lag", "split_gain", "oa_locked", "qint_shift"],
                        structure_id="c6lag_qint_shift_rescue",
                        objective_weights=self.objective_designer.default_objective_weights(),
                        source_history_ids=[str(seed.get("history_record_id", ""))] if seed else [],
                        explanation="Schedule-alignment rescue targeting internal-gain timing mismatch.",
                        source_config=str(seed.get("config_name", "")),
                        qint_input_shift_steps=lag_suggestion,
                    )
                )
                current_order += 1
            elif tag == "hvac_lag":
                configs.append(
                    ExperimentDefinition(
                        cycle_index=cycle_index,
                        name=f"cycle{cycle_index:02d}_rescue_hvac_lag",
                        model="C_6state_lag",
                        phase="structural",
                        family="C_6state_lag_rescue_hvac_lag",
                        purpose="Structural rescue: add a simple HVAC lag proxy to test whether fast control dynamics are missing.",
                        lane="lane_rescue_c",
                        intent="rescue",
                        matrix_order=current_order + 1,
                        bounds=deepcopy(zoom_bounds),
                        n_starts=16,
                        maxiter_stage1=140,
                        maxiter_stage2=180,
                        use_solar_split=True,
                        use_qint_split=True,
                        fixed_params_by_model={"C_6state_lag": locked},
                        warm_start_seed_params=self._seed_param_map(seed),
                        hypothesis_tags=["rescue", "hvac_lag", "solar_split", "qint_split", "oa_locked"],
                        structure_flags=["c6lag", "split_gain", "oa_locked", "hvac_lag"],
                        structure_id="c6lag_hvac_lag_rescue",
                        objective_weights=self.objective_designer.default_objective_weights(),
                        source_history_ids=[str(seed.get("history_record_id", ""))] if seed else [],
                        explanation="Structural rescue that inserts a simple HVAC lag proxy into the replay path.",
                        source_config=str(seed.get("config_name", "")),
                        hvac_lag_h=0.25,
                    )
                )
                current_order += 1
            elif tag == "nonlinear_solar":
                bounds = deepcopy(zoom_bounds)
                bounds["solar_knee_w"] = (150.0, 700.0)
                bounds["solar_high_gain"] = (0.10, 0.80)
                configs.append(
                    ExperimentDefinition(
                        cycle_index=cycle_index,
                        name=f"cycle{cycle_index:02d}_structural_nonlinear_solar",
                        model="C_6state_lag",
                        phase="structural",
                        family="C_6state_lag_structural_nonlinear_solar",
                        purpose="Focused structural mutation: re-test nonlinear solar only because long-horizon solar spikes still persist.",
                        lane="lane_structural_c",
                        intent="structural_mutation",
                        matrix_order=current_order + 1,
                        bounds=bounds,
                        n_starts=16,
                        maxiter_stage1=140,
                        maxiter_stage2=180,
                        use_solar_split=True,
                        use_qint_split=True,
                        nonlinear_solar_mode="knee",
                        fixed_params_by_model={"C_6state_lag": locked},
                        warm_start_seed_params=self._seed_param_map(seed),
                        hypothesis_tags=["structural_mutation", "nonlinear_solar", "solar_split", "qint_split", "oa_locked"],
                        structure_flags=["c6lag", "split_gain", "oa_locked", "nonlinear_solar"],
                        structure_id="c6lag_nonlinear_solar_mutation",
                        objective_weights=self.objective_designer.default_objective_weights(),
                        source_history_ids=[str(seed.get("history_record_id", ""))] if seed else [],
                        explanation="Secondary structural mutation retained only for targeted retests of persistent solar-spike failures.",
                        source_config=str(seed.get("config_name", "")),
                    )
                )
                current_order += 1
            if len(configs) >= 4:
                break
        return configs

    def _should_trigger_rescue(self, cycle_index: int, current_ranked: dict[str, pd.DataFrame]) -> bool:
        if cycle_index < 2:
            return False
        weighted = current_ranked.get("weighted", pd.DataFrame())
        if len(weighted) == 0:
            return True
        best = weighted.iloc[0]
        rmse = safe_float(best.get("rmse_test"))
        q0 = safe_float(best.get("p_q0", best.get("q0_fit", np.nan)))
        abs_corr = safe_float(best.get("abs_corr_qsolar"))
        amp = safe_float(best.get("daily_amp_ratio_mean_test"))
        return (
            (np.isfinite(rmse) and rmse > 0.75)
            or (np.isfinite(q0) and q0 >= 0.9 * 60.0)
            or (np.isfinite(abs_corr) and abs_corr > 0.20)
            or (np.isfinite(amp) and amp > 2.5)
        )

    def _seed_param_map(self, seed: dict[str, Any]) -> dict[str, float]:
        out = {}
        if not seed:
            return out
        for key in [
            "Ci",
            "Cm",
            "Rmi",
            "Rsm",
            "tau_solar_h",
            "f_solar_air",
            "f_qint_air",
            "q0",
            "gamma_oa",
            "gamma_infil",
            "q_bg_air",
        ]:
            value = safe_float(seed.get(f"p_{key}", seed.get(key, np.nan)))
            if np.isfinite(value):
                out[key] = value
        return out

    def _center_bounds_from_seed(self, bounds: dict[str, tuple[float, float]], seed: dict[str, Any], allow_expand: bool) -> dict[str, tuple[float, float]]:
        out = deepcopy(bounds)
        if not seed:
            return out
        for key, (lo, hi) in bounds.items():
            value = safe_float(seed.get(f"p_{key}", seed.get(key, np.nan)))
            if not np.isfinite(value):
                continue
            base_span = max(1e-12, hi - lo)
            if key in {"f_solar_air", "f_qint_air"}:
                half = 0.08 if allow_expand else 0.06
                lo2 = max(lo, value - half)
                hi2 = min(hi, value + half)
                min_span = 0.12 if allow_expand else 0.08
                if (hi2 - lo2) < min_span:
                    center = min(max(value, lo), hi)
                    lo2 = max(lo, center - 0.5 * min_span)
                    hi2 = min(hi, center + 0.5 * min_span)
                out[key] = (lo2, max(lo2 + 1e-9, hi2))
            elif key == "q0":
                width = max(10.0, 0.35 * max(abs(value), 10.0))
                lo2 = max(lo, value - width)
                hi2 = min(hi, value + width)
                min_span = max(20.0, 0.25 * base_span)
                if (hi2 - lo2) < min_span:
                    center = min(max(value, lo), hi)
                    lo2 = max(lo, center - 0.5 * min_span)
                    hi2 = min(hi, center + 0.5 * min_span)
                out[key] = (lo2, max(lo2 + 1e-9, hi2))
            elif key.startswith("R"):
                local_lo = max(lo, value * 0.65)
                local_hi = min(hi, value * 1.45)
                if allow_expand and abs(value - lo) <= 0.05 * max(1e-12, hi - lo):
                    local_lo = lo
                if allow_expand and abs(value - hi) <= 0.05 * max(1e-12, hi - lo):
                    local_hi = hi
                lo2 = max(1e-6, local_lo)
                hi2 = max(lo2 + 1e-9, local_hi)
                min_span = max(0.08, 0.22 * base_span)
                if (hi2 - lo2) < min_span:
                    center = min(max(value, lo), hi)
                    lo2 = max(lo, center - 0.5 * min_span)
                    hi2 = min(hi, center + 0.5 * min_span)
                out[key] = (max(1e-6, lo2), max(max(1e-6, lo2) + 1e-9, hi2))
            else:
                local_lo = max(lo, value * 0.70)
                local_hi = min(hi, value * 1.30)
                if allow_expand and abs(value - lo) <= 0.05 * max(1e-12, hi - lo):
                    local_lo = lo
                if allow_expand and abs(value - hi) <= 0.05 * max(1e-12, hi - lo):
                    local_hi = hi
                lo2 = local_lo
                hi2 = max(local_lo + 1e-9, local_hi)
                min_span = 0.25 * base_span
                if (hi2 - lo2) < min_span:
                    center = min(max(value, lo), hi)
                    lo2 = max(lo, center - 0.5 * min_span)
                    hi2 = min(hi, center + 0.5 * min_span)
                out[key] = (lo2, max(lo2 + 1e-9, hi2))
        return out

    def _zoom_bounds_from_seed(self, seed: dict[str, Any]) -> dict[str, tuple[float, float]]:
        base = {
            "Ci": (4.0e5, 4.0e6),
            "Cm": (1.5e7, 3.0e8),
            "Rmi": (0.01, 0.80),
            "Rsm": (0.01, 0.80),
            "tau_solar_h": (0.05, 8.0),
            "f_solar_air": (0.00, 0.80),
            "f_qint_air": (0.20, 1.00),
            "q0": (-20.0, 60.0),
        }
        return self._center_bounds_from_seed(base, seed, allow_expand=True)


class ReportWriter:
    def __init__(self, logger: logging.Logger):
        self.logger = logger

    def write_cycle_summary(
        self,
        cycle_index: int,
        ranked: dict[str, pd.DataFrame],
        accepted: list[ExperimentDefinition],
        rejected_rows: list[dict[str, Any]],
        learned_conclusions: dict[str, Any],
        attainability: dict[str, Any],
    ) -> pd.DataFrame:
        weighted = ranked["weighted"]
        best = weighted.iloc[0].to_dict() if len(weighted) else {}
        best_b = weighted[weighted["model"] == "B_6state"].head(1)
        best_c = weighted[weighted["model"] == "C_6state_lag"].head(1)
        row = {
            "cycle_index": cycle_index,
            "timestamp": utc_now_iso(),
            "n_configs_run": len(accepted),
            "n_configs_rejected_as_duplicate": len(rejected_rows),
            "best_config_name": best.get("config_name", ""),
            "best_model": best.get("model", ""),
            "best_rmse_test": safe_float(best.get("rmse_test")),
            "best_rmse_test_90d": safe_float(best.get("rmse_test_90d", np.nan)),
            "best_rmse_long_proxy": safe_float(best.get("rmse_long_proxy", best.get("rmse_full_replay", np.nan))),
            "best_multihorizon_score": safe_float(best.get("weighted_score")),
            "best_abs_corr_qsolar": safe_float(best.get("abs_corr_qsolar")),
            "best_day_amp_ratio_mean_test": safe_float(best.get("daily_amp_ratio_mean_test")),
            "best_abs_corr_qsolar_long_proxy": safe_float(best.get("abs_corr_qsolar_long_proxy", np.nan)),
            "best_p95_30d_rmse_test_rolling": safe_float(best.get("p95_30d_rmse_test_rolling", np.nan)),
            "best_q0": safe_float(best.get("p_q0", best.get("q0_fit", np.nan))),
            "best_oa_locked": bool(best.get("oa_locked", False)),
            "best_control_stage": best.get("control_stage", ""),
            "best_control_variant": best.get("control_variant", ""),
            "best_residual_autocorr_full_replay": safe_float(best.get("residual_autocorr_lag1_full_replay", np.nan)),
            "best_wall_flux_rmse_full_replay": safe_float(best.get("wall_flux_full_replay_rmse_mean", np.nan)),
            "best_control_energy_share_full_replay": safe_float(best.get("control_energy_share_abs_full_replay", np.nan)),
            "best_family_b_rmse": safe_float(best_b["rmse_test"].iloc[0]) if len(best_b) else np.nan,
            "best_family_c_rmse": safe_float(best_c["rmse_test"].iloc[0]) if len(best_c) else np.nan,
            "attainability_classification": attainability.get("classification", ""),
            "alive_families": "|".join(learned_conclusions.get("alive_families", [])),
            "dead_families": "|".join(learned_conclusions.get("dead_families", [])),
        }
        existing = read_csv_safe(AUTONOMOUS_CYCLE_SUMMARY_CSV)
        df = pd.concat([existing, pd.DataFrame([row])], ignore_index=True) if len(existing) else pd.DataFrame([row])
        df = df.drop_duplicates(subset=["cycle_index"], keep="last").sort_values("cycle_index").reset_index(drop=True)
        write_df(AUTONOMOUS_CYCLE_SUMMARY_CSV, df)
        self._append_hypothesis_log(cycle_index, learned_conclusions, rejected_rows, accepted)
        self._print_cycle_console_summary(cycle_index, ranked, rejected_rows, learned_conclusions, attainability)
        return df

    def _append_hypothesis_log(
        self,
        cycle_index: int,
        learned_conclusions: dict[str, Any],
        rejected_rows: list[dict[str, Any]],
        accepted: list[ExperimentDefinition],
    ) -> None:
        records = []
        for finding in learned_conclusions.get("confirmed_findings", []):
            records.append(
                {
                    "timestamp": utc_now_iso(),
                    "cycle_index": cycle_index,
                    "status": "alive_or_confirmed",
                    "message": finding,
                }
            )
        for finding in learned_conclusions.get("falsified_or_weak_findings", []):
            records.append(
                {
                    "timestamp": utc_now_iso(),
                    "cycle_index": cycle_index,
                    "status": "weak_or_falsified",
                    "message": finding,
                }
            )
        for row in rejected_rows:
            records.append(
                {
                    "timestamp": utc_now_iso(),
                    "cycle_index": cycle_index,
                    "status": "duplicate_rejected",
                    "message": row.get("rejection_reason", ""),
                }
            )
        for exp in accepted:
            records.append(
                {
                    "timestamp": utc_now_iso(),
                    "cycle_index": cycle_index,
                    "status": "next_territory",
                    "message": f"{exp.name}: {exp.purpose}",
                }
            )
        existing = read_csv_safe(AUTONOMOUS_HYPOTHESIS_LOG_CSV)
        df = pd.concat([existing, pd.DataFrame(records)], ignore_index=True) if len(existing) else pd.DataFrame(records)
        write_df(AUTONOMOUS_HYPOTHESIS_LOG_CSV, df)

    def _print_cycle_console_summary(
        self,
        cycle_index: int,
        ranked: dict[str, pd.DataFrame],
        rejected_rows: list[dict[str, Any]],
        learned_conclusions: dict[str, Any],
        attainability: dict[str, Any],
    ) -> None:
        weighted = ranked["weighted"]
        if len(weighted) == 0:
            self.logger.info("Cycle %d summary: no final autonomous rows yet", cycle_index)
            return
        best_rmse = ranked["by_rmse"].iloc[0]
        best_weighted = weighted.iloc[0]
        best_pareto = ranked["pareto"].iloc[0] if len(ranked["pareto"]) else best_weighted
        self.logger.info(
            "Cycle %d best by RMSE: %s | %s | rmse_test=%.4f",
            cycle_index,
            best_rmse.get("config_name", ""),
            best_rmse.get("model", ""),
            safe_float(best_rmse.get("rmse_test")),
        )
        self.logger.info(
            "Cycle %d best by multihorizon score: %s | %s | score=%.4f",
            cycle_index,
            best_weighted.get("config_name", ""),
            best_weighted.get("model", ""),
            safe_float(best_weighted.get("weighted_score")),
        )
        if str(best_weighted.get("control_stage", "")):
            self.logger.info(
                "Cycle %d control branch winner: stage=%s | variant=%s | resid_autocorr_full=%.4f | wall_flux_rmse_full=%.4f | control_share=%.4f",
                cycle_index,
                best_weighted.get("control_stage", ""),
                best_weighted.get("control_variant", ""),
                safe_float(best_weighted.get("residual_autocorr_lag1_full_replay", np.nan)),
                safe_float(best_weighted.get("wall_flux_full_replay_rmse_mean", np.nan)),
                safe_float(best_weighted.get("control_energy_share_abs_full_replay", np.nan)),
            )
        self.logger.info(
            "Cycle %d top Pareto candidate: %s | %s | rmse=%.4f | abs_corr=%.4f",
            cycle_index,
            best_pareto.get("config_name", ""),
            best_pareto.get("model", ""),
            safe_float(best_pareto.get("rmse_test")),
            safe_float(best_pareto.get("abs_corr_qsolar")),
        )
        for family, grp in weighted.groupby("family"):
            best = grp.iloc[0]
            self.logger.info(
                "Cycle %d best family=%s | config=%s | rmse_test=%.4f",
                cycle_index,
                family,
                best.get("config_name", ""),
                safe_float(best.get("weighted_score")),
            )
        q0_best = safe_float(best_weighted.get("p_q0", best_weighted.get("q0_fit", np.nan)))
        self.logger.info("Cycle %d q0 pinned near upper bound: %s", cycle_index, bool(np.isfinite(q0_best) and q0_best >= 54.0))
        self.logger.info("Cycle %d OA locked winner: %s", cycle_index, bool(best_weighted.get("oa_locked", False)))
        self.logger.info("Cycle %d alive hypotheses: %s", cycle_index, learned_conclusions.get("confirmed_findings", []))
        self.logger.info("Cycle %d weak/falsified hypotheses: %s", cycle_index, learned_conclusions.get("falsified_or_weak_findings", []))
        if rejected_rows:
            self.logger.info(
                "Cycle %d rejected duplicates: %s",
                cycle_index,
                [f"{row.get('name')} ({row.get('rejection_reason')})" for row in rejected_rows[:8]],
            )
        self.logger.info(
            "Cycle %d attainability: %s | bottleneck=%s",
            cycle_index,
            attainability.get("classification", ""),
            attainability.get("bottleneck", ""),
        )


class AutonomousResearchLoop:
    def __init__(self, args: argparse.Namespace):
        ensure_output_dirs()
        self.logger = setup_logging()
        self.args = args
        self.state_store = StateStore(self.logger)
        self.objective_designer = ObjectiveDesigner(self.logger)
        self.combined_history_loader = CombinedHistoryLoader(self.logger)
        self.history_indexer = HistoryIndexer(self.logger, self.combined_history_loader, self.objective_designer)
        self.history_frames = self.history_indexer.build_or_load(
            rebuild=args.rebuild_history_index or (not HISTORY_INDEX_CSV.exists())
        )
        self.history_interpreter = HistoryInterpreter(self.logger, self.objective_designer)
        self.learned_conclusions = self.history_interpreter.interpret(self.history_frames)

        if args.history_only:
            self.logger.info("History-only mode completed. No experiments were launched.")
            return

        self.runner = ExperimentRunner(
            logger=self.logger,
            maxiter_stage1=140,
            maxiter_stage2=180,
            n_starts=12,
            research_branch=args.research_branch,
        )
        self.adapter = self.runner.adapter
        self.data_sanity = DataSanityChecker(self.adapter, self.logger).run()
        self.dedup_engine = DeduplicationEngine(self.history_frames["parameter_space"], self.logger)
        self.config_generator = ConfigGenerator(
            history_df=self.history_frames["parameter_space"],
            learned_conclusions=self.learned_conclusions,
            data_sanity=self.data_sanity,
            objective_designer=self.objective_designer,
            logger=self.logger,
            research_branch=args.research_branch,
        )
        self.multihorizon_evaluator = MultiHorizonEvaluator(
            self.adapter,
            self.objective_designer,
            self.logger,
            research_branch=args.research_branch,
        )
        self.ranker = CandidateRanker(self.objective_designer, self.logger)
        self.result_collector = ResultCollector(self.adapter, self.multihorizon_evaluator, self.ranker, self.logger)
        self.attainability = AttainabilityAnalyzer(self.adapter, self.history_frames["parameter_space"], self.data_sanity, self.logger)
        self.plot_manager = PlotManager(self.adapter, self.logger)
        self.report_writer = ReportWriter(self.logger)

        if args.max_parallel and int(args.max_parallel) > 1:
            self.logger.info("max_parallel=%s requested, but this runner currently executes safely in sequential mode.", args.max_parallel)

    def run(self) -> None:
        if self.args.history_only:
            return
        loop_state = self.state_store.load_loop_state()
        start_cycle = int(loop_state.get("current_cycle", 0)) if self.args.resume or LOOP_STATE_JSON.exists() else 0

        current_ranked = self.result_collector.collect()
        self.learned_conclusions = self.history_interpreter.interpret(self.history_frames, current_ranked.get("final_rows"))
        self.config_generator.learned_conclusions = self.learned_conclusions
        self.config_generator.mutation_engine = StructuralMutationEngine(
            history_df=self.history_frames["parameter_space"],
            learned_conclusions=self.learned_conclusions,
            data_sanity=self.data_sanity,
            logger=self.logger,
        )
        previous_best = read_json(CURRENT_BEST_JSON, {})
        self.plot_manager.update_best_plots(current_ranked, previous_best=previous_best, cycle_index=start_cycle if len(current_ranked.get("weighted", pd.DataFrame())) else None, force=(not BEST_PLOT_STATE_JSON.exists()))
        self.state_store.save_current_best(self._best_row_dict(current_ranked))
        if self._check_target_met(current_ranked):
            self._terminate(loop_state, "target_already_met", current_ranked, pd.DataFrame(), [])
            return

        for cycle_index in range(start_cycle, int(self.args.max_cycles)):
            loop_state["current_cycle"] = cycle_index
            loop_state["status"] = "planning"
            self.state_store.save_loop_state(loop_state)

            configs = self.config_generator.generate(cycle_index, current_ranked, self.args.phase)
            accepted, rejected, similarity_rows = self._deduplicate_configs(configs)
            self._write_dedup_outputs(similarity_rows, rejected)
            experiment_registry_rows = []
            for exp in configs:
                row = exp.to_config_row()
                row["status"] = "accepted" if exp in accepted else "rejected_duplicate"
                row["rejection_reason"] = exp.duplicate_rejection_reason
                experiment_registry_rows.append(row)
            self.state_store.append_experiment_registry(experiment_registry_rows)

            matrix_path = DIRS["configs"] / f"autonomous_experiment_matrix_cycle_{cycle_index:02d}.csv"
            matrix_df = pd.DataFrame(experiment_registry_rows)
            if len(matrix_df):
                sort_cols = [c for c in ["status", "matrix_order"] if c in matrix_df.columns]
                if sort_cols:
                    matrix_df = matrix_df.sort_values(sort_cols)
            if len(matrix_df):
                write_df(matrix_path, matrix_df)
            self.adapter.set_experiment_matrix_csv(matrix_path)
            self.state_store.save_run_queue([exp.to_config_row() for exp in accepted])

            if len(accepted) == 0:
                self.logger.info("Cycle %d has no accepted configs after deduplication. Stopping.", cycle_index)
                current_cycle_summary = read_csv_safe(AUTONOMOUS_CYCLE_SUMMARY_CSV)
                attainability = self.attainability.analyze(current_ranked, current_cycle_summary)
                self._terminate(loop_state, "no_novel_configs_remaining", current_ranked, current_cycle_summary, rejected, attainability=attainability)
                return

            self.logger.info("Cycle %d accepted configs: %s", cycle_index, [exp.name for exp in accepted])
            if self.args.dry_run:
                self.logger.info("Dry-run mode: planned configs written, but no experiments executed.")
                return

            loop_state["status"] = "running"
            self.state_store.save_loop_state(loop_state)
            self._run_cycle(cycle_index, accepted)

            current_ranked = self.result_collector.collect()
            self.learned_conclusions = self.history_interpreter.interpret(self.history_frames, current_ranked.get("final_rows"))
            self.config_generator.learned_conclusions = self.learned_conclusions
            self.config_generator.mutation_engine = StructuralMutationEngine(
                history_df=self.history_frames["parameter_space"],
                learned_conclusions=self.learned_conclusions,
                data_sanity=self.data_sanity,
                logger=self.logger,
            )
            previous_best = read_json(CURRENT_BEST_JSON, {})
            self.plot_manager.update_best_plots(current_ranked, previous_best=previous_best, cycle_index=cycle_index)
            self.state_store.save_current_best(self._best_row_dict(current_ranked))
            current_cycle_summary = read_csv_safe(AUTONOMOUS_CYCLE_SUMMARY_CSV)
            attainability = self.attainability.analyze(current_ranked, current_cycle_summary)
            cycle_summary_df = self.report_writer.write_cycle_summary(
                cycle_index=cycle_index,
                ranked=current_ranked,
                accepted=accepted,
                rejected_rows=rejected,
                learned_conclusions=self.learned_conclusions,
                attainability=attainability,
            )

            if self._check_target_met(current_ranked):
                self._terminate(loop_state, "target_met", current_ranked, cycle_summary_df, rejected, attainability=attainability)
                return
            if self._should_stop_for_diminishing_returns(cycle_summary_df):
                self._terminate(loop_state, "diminishing_returns", current_ranked, cycle_summary_df, rejected, attainability=attainability)
                return
            if self._should_stop_for_structural_saturation(cycle_summary_df, attainability):
                self._terminate(loop_state, "structural_saturation", current_ranked, cycle_summary_df, rejected, attainability=attainability)
                return

            loop_state["current_cycle"] = cycle_index + 1
            loop_state["status"] = "cycle_completed"
            self.state_store.save_loop_state(loop_state)

        cycle_summary_df = read_csv_safe(AUTONOMOUS_CYCLE_SUMMARY_CSV)
        attainability = self.attainability.analyze(current_ranked, cycle_summary_df)
        self._terminate(loop_state, "max_cycles_reached", current_ranked, cycle_summary_df, [], attainability=attainability)

    def _run_cycle(self, cycle_index: int, accepted: list[ExperimentDefinition]) -> None:
        for exp in accepted:
            cfg = exp.to_runner_cfg()
            self.adapter.run_single_config(cfg, config_idx=int(exp.matrix_order + 1000 * cycle_index))
            # Rebuild summaries after every completed config so resume/checkpoint state stays current.
            partial_ranked = self.result_collector.collect()
            self.state_store.save_current_best(self._best_row_dict(partial_ranked))

    def _deduplicate_configs(self, configs: list[ExperimentDefinition]) -> tuple[list[ExperimentDefinition], list[dict[str, Any]], list[dict[str, Any]]]:
        accepted: list[ExperimentDefinition] = []
        rejected_rows: list[dict[str, Any]] = []
        similarity_rows: list[dict[str, Any]] = []
        for exp in configs:
            verdict = self.dedup_engine.compare(exp)
            exp.novelty_score = verdict["novelty_score"]
            exp.history_match_id = verdict["history_match_id"]
            similarity_rows.extend(verdict["rows"])
            if verdict["reject"]:
                exp.duplicate_rejection_reason = verdict["rejection_reason"]
                exp.duplicate_of = verdict["history_match_id"]
                rejected_rows.append(
                    {
                        **exp.to_config_row(),
                        "status": "rejected_duplicate",
                        "rejection_reason": verdict["rejection_reason"],
                    }
                )
            else:
                accepted.append(exp)
        return accepted, rejected_rows, similarity_rows

    def _write_dedup_outputs(self, similarity_rows: list[dict[str, Any]], rejected_rows: list[dict[str, Any]]) -> None:
        existing_similarity = read_csv_safe(PROPOSED_VS_HISTORY_CSV)
        sim_df = pd.concat([existing_similarity, pd.DataFrame(similarity_rows)], ignore_index=True) if len(existing_similarity) else pd.DataFrame(similarity_rows)
        if len(sim_df):
            sim_df = sim_df.sort_values(["cycle_index", "proposed_name", "similarity"], ascending=[True, True, False])
        write_df(PROPOSED_VS_HISTORY_CSV, sim_df)

        existing_rejected = read_csv_safe(REJECTED_DUPLICATES_CSV)
        rej_df = pd.concat([existing_rejected, pd.DataFrame(rejected_rows)], ignore_index=True) if len(existing_rejected) else pd.DataFrame(rejected_rows)
        if len(rej_df):
            rej_df = rej_df.drop_duplicates(subset=["cycle_index", "name", "model", "signature_id"], keep="last")
        write_df(REJECTED_DUPLICATES_CSV, rej_df)

    def _best_row_dict(self, ranked: dict[str, pd.DataFrame]) -> dict[str, Any]:
        weighted = ranked.get("weighted", pd.DataFrame())
        if len(weighted) == 0:
            return {}
        row = weighted.iloc[0].to_dict()
        clean = {}
        for key, value in row.items():
            if isinstance(value, (np.floating, float)):
                clean[key] = None if not np.isfinite(value) else float(value)
            elif isinstance(value, (np.integer, int)):
                clean[key] = int(value)
            elif isinstance(value, (np.bool_, bool)):
                clean[key] = bool(value)
            else:
                clean[key] = value
        return clean

    def _check_target_met(self, ranked: dict[str, pd.DataFrame]) -> bool:
        weighted = ranked.get("weighted", pd.DataFrame())
        if len(weighted) == 0:
            return False
        best = weighted.iloc[0]
        rmse = safe_float(best.get("rmse_test"))
        rmse_90d = safe_float(best.get("rmse_test_90d", np.nan))
        rmse_long = safe_float(best.get("rmse_long_proxy", best.get("rmse_full_replay", np.nan)))
        rolling_p95 = safe_float(best.get("p95_30d_rmse_test_rolling", np.nan))
        admissible = bool(best.get("admissible_bool", False))
        return (
            np.isfinite(rmse)
            and admissible
            and (rmse < float(self.args.target_rmse))
            and (not np.isfinite(rmse_90d) or rmse_90d <= float(self.args.target_rmse) + 0.15)
            and (not np.isfinite(rmse_long) or rmse_long <= max(0.75, float(self.args.target_rmse) + 0.35))
            and (not np.isfinite(rolling_p95) or rolling_p95 <= max(0.75, float(self.args.target_rmse) + 0.35))
        )

    def _should_stop_for_diminishing_returns(self, cycle_summary_df: pd.DataFrame) -> bool:
        if len(cycle_summary_df) < ATTAINABILITY_STAGNATION_CYCLES:
            return False
        recent = cycle_summary_df.sort_values("cycle_index").tail(ATTAINABILITY_STAGNATION_CYCLES)
        bests = pd.to_numeric(recent["best_multihorizon_score"], errors="coerce").to_numpy(dtype=float)
        if not np.all(np.isfinite(bests)):
            return False
        improvement = bests[0] - bests[-1]
        return improvement < 0.01

    def _should_stop_for_structural_saturation(self, cycle_summary_df: pd.DataFrame, attainability: dict[str, Any]) -> bool:
        if len(cycle_summary_df) < 3:
            return False
        classification = attainability.get("classification", "")
        if classification in {"near_a_local_floor", "bottlenecked_by_missing_signals_or_data_alignment", "bottlenecked_by_missing_structure"}:
            recent = cycle_summary_df.sort_values("cycle_index").tail(3)
            if pd.to_numeric(recent["best_multihorizon_score"], errors="coerce").diff().abs().fillna(1.0).sum() < 0.03:
                return True
        return False

    def _terminate(
        self,
        loop_state: dict[str, Any],
        reason: str,
        ranked: dict[str, pd.DataFrame],
        cycle_summary_df: pd.DataFrame,
        rejected_rows: list[dict[str, Any]],
        attainability: dict[str, Any] | None = None,
    ) -> None:
        attainability = attainability or self.attainability.analyze(ranked, cycle_summary_df)
        loop_state["status"] = "terminated"
        loop_state["termination_reason"] = reason
        loop_state["target_met"] = self._check_target_met(ranked)
        self.state_store.save_loop_state(loop_state)
        best = self._best_row_dict(ranked)
        if best:
            self.state_store.save_current_best(best)
        self.logger.info("Termination reason: %s", reason)
        self._print_final_summary(ranked, attainability, rejected_rows)

    def _print_final_summary(
        self,
        ranked: dict[str, pd.DataFrame],
        attainability: dict[str, Any],
        rejected_rows: list[dict[str, Any]],
    ) -> None:
        weighted = ranked.get("weighted", pd.DataFrame())
        if len(weighted) == 0:
            self.logger.info("No autonomous experiment results were available at termination.")
            return
        best_rmse = ranked["by_rmse"].iloc[0]
        best_weighted = weighted.iloc[0]
        best_pareto = ranked["pareto"].iloc[0] if len(ranked["pareto"]) else best_weighted
        target_met = self._check_target_met(ranked)
        self.logger.info("Did RMSE_test < %.3f happen? %s", float(self.args.target_rmse), target_met)
        self.logger.info("Best achieved RMSE_test: %.4f", safe_float(best_rmse.get("rmse_test")))
        self.logger.info("Best achieved RMSE_test_90d: %.4f", safe_float(best_weighted.get("rmse_test_90d", np.nan)))
        self.logger.info("Best achieved long/full replay RMSE proxy: %.4f", safe_float(best_weighted.get("rmse_long_proxy", best_weighted.get("rmse_full_replay", np.nan))))
        self.logger.info("Best multihorizon candidate: %s | %s", best_weighted.get("config_name", ""), best_weighted.get("model", ""))
        self.logger.info("Best Pareto candidate: %s | %s", best_pareto.get("config_name", ""), best_pareto.get("model", ""))
        self.logger.info(
            "Winner robustness: local_only=%s | full_replay_rmse=%.4f | p95_30d_rmse=%.4f",
            bool(
                np.isfinite(safe_float(best_weighted.get("rmse_long_proxy", np.nan)))
                and np.isfinite(safe_float(best_weighted.get("rmse_test", np.nan)))
                and safe_float(best_weighted.get("rmse_long_proxy", np.nan)) >= safe_float(best_weighted.get("rmse_test", np.nan)) + 0.50
            ),
            safe_float(best_weighted.get("rmse_full_replay", np.nan)),
            safe_float(best_weighted.get("p95_30d_rmse_test_rolling", np.nan)),
        )
        self.logger.info("Essential structural features suggested by the winner: solar_split=%s qint_split=%s oa_locked=%s q_bg=%s",
                         bool(best_weighted.get("solar_split_enabled", False)),
                         bool(best_weighted.get("qint_split_enabled", False)),
                         bool(best_weighted.get("oa_locked", False)),
                         np.isfinite(safe_float(best_weighted.get("p_q_bg_air", np.nan))))
        self.logger.info("Features that did not help enough historically: %s", self.learned_conclusions.get("falsified_or_weak_findings", []))
        self.logger.info(
            "Physical interpretation of winner: f_solar_air=%.3f f_qint_air=%.3f tau_solar_h=%.3f Rmi=%.4f Rsm=%.4f q0=%.3f q_bg_air=%.3f",
            safe_float(best_weighted.get("p_f_solar_air")),
            safe_float(best_weighted.get("p_f_qint_air")),
            safe_float(best_weighted.get("p_tau_solar_h")),
            safe_float(best_weighted.get("p_Rmi")),
            safe_float(best_weighted.get("p_Rsm")),
            safe_float(best_weighted.get("p_q0", best_weighted.get("q0_fit", np.nan))),
            safe_float(best_weighted.get("p_q_bg_air", best_weighted.get("q_bg_air_fit", np.nan))),
        )
        self.logger.info("Historically dead ideas still confirmed dead: %s", self.learned_conclusions.get("dead_families", []))
        self.logger.info("Most plausible remaining unexplored bottlenecks: %s", self.learned_conclusions.get("likely_bottlenecks", []))
        if rejected_rows:
            self.logger.info("Rejected duplicate proposals: %s", [row.get("name") for row in rejected_rows[:12]])
        self.logger.info("Attainability classification: %s | bottleneck=%s", attainability.get("classification", ""), attainability.get("bottleneck", ""))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Production-style autonomous experiment orchestration for the DarkGreyBox thermal workflow.")
    parser.add_argument("--target-rmse", type=float, default=DEFAULT_TARGET_RMSE)
    parser.add_argument("--max-cycles", type=int, default=DEFAULT_MAX_CYCLES)
    parser.add_argument("--max-parallel", type=int, default=1)
    parser.add_argument("--resume", action="store_true", default=True)
    parser.add_argument("--dry-run", action="store_true", default=DEFAULT_DRY_RUN)
    parser.add_argument("--phase", choices=["exploit", "structural", "full"], default="full")
    parser.add_argument("--history-only", action="store_true")
    parser.add_argument("--rebuild-history-index", action="store_true")
    parser.add_argument(
        "--research-branch",
        choices=[
            DEFAULT_RESEARCH_BRANCH,
            CONTROL_AWARE_RESEARCH_BRANCH,
            CONTROL_CE_RESEARCH_BRANCH,
            CONTROL_CE_HUMP_RESEARCH_BRANCH,
            CONTROL_CE_SWEETSPOT_RESEARCH_BRANCH,
            CONTROL_CE_MOONSHOT_80K_RESEARCH_BRANCH,
            CONTROL_CE_MOONSHOT_55K_RESEARCH_BRANCH,
            CONTROL_CE_MOONSHOT_80K_GUARDED_RESEARCH_BRANCH,
            CONTROL_CE_GRAND_TIMING_55K_RESEARCH_BRANCH,
            CONTROL_CE_GRAND_SOLAR_55K_RESEARCH_BRANCH,
            CONTROL_CE_GRAND_ROBUST_80K_RESEARCH_BRANCH,
        ],
        default=DEFAULT_RESEARCH_BRANCH,
    )
    parser.add_argument("--output-branch", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    requested_output_branch = args.output_branch
    if not requested_output_branch and args.research_branch != DEFAULT_RESEARCH_BRANCH:
        requested_output_branch = args.research_branch
    configure_output_paths(requested_output_branch)
    loop = AutonomousResearchLoop(args)
    if not args.history_only:
        loop.run()


if __name__ == "__main__":
    main()
