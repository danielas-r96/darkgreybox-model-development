#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import sys
import time
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path("/Users/danielsalinas/Desktop/DTU/TimeSeries_SpecialCourse")
SCRIPT_ROOT = ROOT / "autonomous_research_loop"
OUTPUT_ROOT = ROOT / "annual_generalization_loop_output"
BASE_LOOP_PY = SCRIPT_ROOT / "auto_research_loop.py"
ANNUAL_HELPER_PY = ROOT / "autonomous_research_loop_output/diagnostics/autonomous_best_candidate_comparison_helper.py"

ANNUAL_DATA_CSV = ROOT / "data/csv files/3 zone - dynamic/three_zone_master_final.csv"
AUTONOMOUS_CANDIDATE_REGISTRY_CSV = ROOT / "autonomous_research_loop_output/summaries/autonomous_candidate_registry.csv"
AUTONOMOUS_MULTIHORIZON_SCORE_CSV = ROOT / "autonomous_research_loop_output/summaries/autonomous_multihorizon_score.csv"
AUTONOMOUS_BEST_RUN_REPORT_CSV = ROOT / "autonomous_research_loop_output/reports/autonomous_best_run_report.csv"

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

LOOP_STATE_JSON = DIRS["state"] / "loop_state.json"
RUN_QUEUE_JSON = DIRS["state"] / "run_queue.json"
CURRENT_BEST_JSON = DIRS["state"] / "current_best.json"
EXPERIMENT_REGISTRY_CSV = DIRS["state"] / "experiment_registry.csv"

ANNUAL_MASTER_SUMMARY_CSV = DIRS["summaries"] / "annual_master_summary.csv"
ANNUAL_CANDIDATE_REGISTRY_CSV = DIRS["summaries"] / "annual_candidate_registry.csv"
ANNUAL_SCORE_CSV = DIRS["summaries"] / "annual_score.csv"
ANNUAL_PARETO_CSV = DIRS["summaries"] / "annual_pareto_candidates.csv"
ANNUAL_SEASONAL_METRICS_CSV = DIRS["summaries"] / "seasonal_metrics.csv"

ANNUAL_BEST_RUN_REPORT_CSV = DIRS["reports"] / "annual_best_run_report.csv"
ANNUAL_CYCLE_SUMMARY_CSV = DIRS["reports"] / "annual_cycle_summary.csv"
ANNUAL_ATTAINABILITY_REPORT_CSV = DIRS["reports"] / "annual_attainability_report.csv"
ANNUAL_ATTAINABILITY_REPORT_MD = DIRS["reports"] / "annual_attainability_report.md"
ANNUAL_SEED_REGISTRY_CSV = DIRS["history"] / "annual_seed_registry.csv"
ANNUAL_PROGRESS_LOG = DIRS["logs"] / "annual_generalization.log"
RUNNER_MANIFEST_JSON = DIRS["artifacts"] / "notebook_runner_manifest.json"

RESULT_FILE_PREFIX = "annual_generalization_results"
EVAL_VERSION = "annual_generalization_v1"
WINDOW_DAYS = [14, 30, 90, 365]
SEASONS = ["winter", "spring", "summer", "autumn"]
DEFAULT_TARGET_RMSE = 0.50
DEFAULT_MAX_CYCLES = 8

ANNUAL_SCORE_WEIGHTS = {
    "rmse_window_14d": 0.05,
    "rmse_window_30d": 0.10,
    "rmse_window_90d": 0.15,
    "rmse_window_365d": 0.25,
    "rmse_full_replay": 0.15,
    "winter_rmse": 0.05,
    "spring_rmse": 0.05,
    "summer_rmse": 0.05,
    "autumn_rmse": 0.05,
    "amp_error_365d_or_full": 0.05,
    "solar_corr_365d_or_full": 0.03,
    "rolling_penalty": 0.07,
}


def _load_module(path: Path, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


base = _load_module(BASE_LOOP_PY, "annual_generalization_base")
helper = _load_module(ANNUAL_HELPER_PY, "annual_generalization_helper")


def ensure_output_dirs() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    for path in DIRS.values():
        path.mkdir(parents=True, exist_ok=True)


def patch_base_paths() -> None:
    base.OUTPUT_ROOT = OUTPUT_ROOT
    base.DIRS = DIRS
    base.LOOP_STATE_JSON = LOOP_STATE_JSON
    base.RUN_QUEUE_JSON = RUN_QUEUE_JSON
    base.CURRENT_BEST_JSON = CURRENT_BEST_JSON
    base.EXPERIMENT_REGISTRY_CSV = EXPERIMENT_REGISTRY_CSV
    base.AUTONOMOUS_MASTER_SUMMARY_CSV = ANNUAL_MASTER_SUMMARY_CSV
    base.AUTONOMOUS_CANDIDATE_REGISTRY_CSV = ANNUAL_CANDIDATE_REGISTRY_CSV
    base.AUTONOMOUS_MULTIHORIZON_SCORE_CSV = ANNUAL_SCORE_CSV
    base.AUTONOMOUS_PARETO_CSV = ANNUAL_PARETO_CSV
    base.AUTONOMOUS_BEST_RUN_REPORT_CSV = ANNUAL_BEST_RUN_REPORT_CSV
    base.AUTONOMOUS_CYCLE_SUMMARY_CSV = ANNUAL_CYCLE_SUMMARY_CSV
    base.ATTAINABILITY_REPORT_CSV = ANNUAL_ATTAINABILITY_REPORT_CSV
    base.ATTAINABILITY_REPORT_MD = ANNUAL_ATTAINABILITY_REPORT_MD
    base.RUNNER_MANIFEST_JSON = RUNNER_MANIFEST_JSON
    base.RESULT_FILE_PREFIX = RESULT_FILE_PREFIX
    base.AUTONOMOUS_PROGRESS_LOG = ANNUAL_PROGRESS_LOG
    base.DEFAULT_TARGET_RMSE = DEFAULT_TARGET_RMSE
    base.MULTIHORIZON_WINDOW_DAYS = WINDOW_DAYS
    base.ensure_output_dirs()


def setup_logging() -> logging.Logger:
    logger = logging.getLogger("annual_generalization_loop")
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
    logger.addHandler(handler)
    logger.propagate = False
    return logger


def safe_float(value: Any, default: float = np.nan) -> float:
    return base.safe_float(value, default)


def read_csv_safe(path: Path) -> pd.DataFrame:
    return base.read_csv_safe(path)


def write_df(path: Path, df: pd.DataFrame) -> None:
    base.write_df(path, df)


def write_json(path: Path, payload: Any) -> None:
    base.write_json(path, payload)


def read_json(path: Path, default: Any) -> Any:
    return base.read_json(path, default)


def utc_now_iso() -> str:
    return base.utc_now_iso()


def slugify(text: Any) -> str:
    return base.slugify(text)


def json_dumps(value: Any) -> str:
    return base.json_dumps(value)


def is_final_row(df: pd.DataFrame) -> pd.Series:
    return helper.is_final_row(df)


def annual_dataset_info() -> dict[str, Any]:
    info = helper.load_full_dataset_info(annual_data_csv=ANNUAL_DATA_CSV)
    return info


@dataclass
class AnnualSeed:
    config_name: str
    model: str
    source: str
    row: dict[str, Any]


class StateStore:
    def load_loop_state(self) -> dict[str, Any]:
        return read_json(
            LOOP_STATE_JSON,
            {
                "created_at": utc_now_iso(),
                "updated_at": utc_now_iso(),
                "current_cycle": 0,
                "status": "initialized",
                "termination_reason": "",
                "target_met": False,
            },
        )

    def save_loop_state(self, payload: dict[str, Any]) -> None:
        state = deepcopy(payload)
        state["updated_at"] = utc_now_iso()
        write_json(LOOP_STATE_JSON, state)

    def load_run_queue(self) -> list[dict[str, Any]]:
        return read_json(RUN_QUEUE_JSON, [])

    def save_run_queue(self, queue: list[dict[str, Any]]) -> None:
        write_json(RUN_QUEUE_JSON, queue)

    def save_current_best(self, row: dict[str, Any]) -> None:
        write_json(CURRENT_BEST_JSON, row)


class AnnualObjectiveDesigner:
    def score_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        if len(out) == 0:
            out["annual_score"] = pd.Series(dtype=float)
            out["domination_count"] = pd.Series(dtype=float)
            out["is_pareto"] = pd.Series(dtype=bool)
            out["is_near_pareto"] = pd.Series(dtype=bool)
            return out

        numeric_cols = [
            "rmse_test",
            "rmse_full_replay",
            "daily_amp_ratio_mean_full_replay",
            "abs_corr_qsolar_full_replay",
            "rolling_30d_rmse_p95",
            "rolling_30d_amp_ratio_p95",
        ]
        for days in WINDOW_DAYS:
            numeric_cols.extend(
                [
                    f"rmse_window_{days}d",
                    f"daily_amp_ratio_mean_window_{days}d",
                    f"abs_corr_qsolar_window_{days}d",
                ]
            )
        for season in SEASONS:
            numeric_cols.extend(
                [
                    f"{season}_rmse",
                    f"{season}_daily_amp_ratio_mean",
                    f"{season}_abs_corr_qsolar",
                ]
            )
        for col in numeric_cols:
            if col not in out.columns:
                out[col] = np.nan
            out[col] = pd.to_numeric(out[col], errors="coerce")

        out["admissible_bool"] = out.get("admissible", False).astype(str).str.lower().isin({"true", "1"})
        out["amp_error_365d_or_full"] = (
            pd.to_numeric(out.get("daily_amp_ratio_mean_window_365d", np.nan), errors="coerce")
            .where(lambda s: np.isfinite(s), pd.to_numeric(out.get("daily_amp_ratio_mean_full_replay", np.nan), errors="coerce"))
            - 1.0
        ).abs()
        out["solar_corr_365d_or_full"] = pd.to_numeric(out.get("abs_corr_qsolar_window_365d", np.nan), errors="coerce").where(
            lambda s: np.isfinite(s),
            pd.to_numeric(out.get("abs_corr_qsolar_full_replay", np.nan), errors="coerce"),
        )
        out["rolling_penalty"] = pd.concat(
            [
                self._normalize_minimize(pd.to_numeric(out.get("rolling_30d_rmse_p95", np.nan), errors="coerce")),
                self._normalize_minimize((pd.to_numeric(out.get("rolling_30d_amp_ratio_p95", np.nan), errors="coerce") - 1.0).abs()),
            ],
            axis=1,
        ).mean(axis=1, skipna=True)

        for key in list(ANNUAL_SCORE_WEIGHTS):
            if key.startswith("rmse_window_") or key.endswith("_rmse"):
                out[f"norm_{key}"] = self._normalize_minimize(pd.to_numeric(out.get(key, np.nan), errors="coerce"))
        out["norm_rmse_full_replay"] = self._normalize_minimize(out["rmse_full_replay"])
        out["norm_amp_error_365d_or_full"] = self._normalize_minimize(out["amp_error_365d_or_full"])
        out["norm_solar_corr_365d_or_full"] = self._normalize_minimize(out["solar_corr_365d_or_full"])

        scores = []
        for _, row in out.iterrows():
            score = self._row_score(row)
            if not bool(row.get("admissible_bool", False)):
                score = score + 0.25 if np.isfinite(score) else score
            scores.append(score)
        out["annual_score"] = scores
        out["weighted_score"] = out["annual_score"]
        out["domination_count"] = self._pareto_domination_counts(out)
        out["is_pareto"] = out["domination_count"] == 0
        out["is_near_pareto"] = out["domination_count"] <= 2
        return out

    def _row_score(self, row: pd.Series) -> float:
        weights = deepcopy(ANNUAL_SCORE_WEIGHTS)
        score = 0.0
        weight_sum = 0.0
        for metric, weight in weights.items():
            norm_col = {
                "rmse_full_replay": "norm_rmse_full_replay",
                "amp_error_365d_or_full": "norm_amp_error_365d_or_full",
                "solar_corr_365d_or_full": "norm_solar_corr_365d_or_full",
                "rolling_penalty": "rolling_penalty",
            }.get(metric, f"norm_{metric}")
            value = safe_float(row.get(norm_col, np.nan))
            if not np.isfinite(value):
                continue
            score += weight * value
            weight_sum += weight
        return np.nan if weight_sum <= 0 else float(score / weight_sum)

    def _normalize_minimize(self, series: pd.Series) -> pd.Series:
        s = pd.to_numeric(series, errors="coerce")
        finite = s[np.isfinite(s)]
        if len(finite) == 0:
            return pd.Series(np.nan, index=s.index)
        lo = float(finite.min())
        hi = float(finite.max())
        if abs(hi - lo) < 1e-12:
            return pd.Series(0.0, index=s.index)
        return (s - lo) / (hi - lo)

    def _pareto_domination_counts(self, df: pd.DataFrame) -> pd.Series:
        core = pd.DataFrame(
            {
                "rmse30": pd.to_numeric(df.get("rmse_window_30d", np.nan), errors="coerce"),
                "rmse90": pd.to_numeric(df.get("rmse_window_90d", np.nan), errors="coerce"),
                "rmse365": pd.to_numeric(df.get("rmse_window_365d", np.nan), errors="coerce").where(
                    lambda s: np.isfinite(s),
                    pd.to_numeric(df.get("rmse_full_replay", np.nan), errors="coerce"),
                ),
                "amp": pd.to_numeric(df.get("amp_error_365d_or_full", np.nan), errors="coerce"),
                "solar": pd.to_numeric(df.get("solar_corr_365d_or_full", np.nan), errors="coerce"),
                "rolling": pd.to_numeric(df.get("rolling_penalty", np.nan), errors="coerce"),
            }
        ).to_numpy(dtype=float)
        counts = np.zeros(len(df), dtype=int)
        admissible = df.get("admissible_bool", pd.Series(False, index=df.index)).to_numpy(dtype=bool)
        for i in range(len(df)):
            if (not admissible[i]) or not np.all(np.isfinite(core[i])):
                counts[i] = len(df) - 1
                continue
            for j in range(len(df)):
                if i == j or (not admissible[j]) or not np.all(np.isfinite(core[j])):
                    continue
                if np.all(core[j] <= core[i] + 1e-12) and np.any(core[j] < core[i] - 1e-12):
                    counts[i] += 1
        return pd.Series(counts, index=df.index)


class AnnualRanker:
    def __init__(self, objective: AnnualObjectiveDesigner):
        self.objective = objective

    def rank(self, df: pd.DataFrame) -> dict[str, pd.DataFrame]:
        scored = self.objective.score_frame(df)
        if len(scored) == 0:
            empty = pd.DataFrame()
            return {"final_rows": empty, "weighted": empty, "pareto": empty, "by_rmse": empty}
        weighted = scored.sort_values(
            ["annual_score", "rmse_window_365d", "rmse_full_replay", "rmse_test"],
            na_position="last",
        ).reset_index(drop=True)
        pareto = weighted[weighted["is_near_pareto"]].copy().reset_index(drop=True)
        by_rmse = scored.sort_values(["rmse_test", "rmse_full_replay"], na_position="last").reset_index(drop=True)
        return {"final_rows": scored.reset_index(drop=True), "weighted": weighted, "pareto": pareto, "by_rmse": by_rmse}


class AnnualSeedLoader:
    def load(self) -> pd.DataFrame:
        frames = []
        for path, source in [
            (AUTONOMOUS_CANDIDATE_REGISTRY_CSV, "autonomous_candidate_registry"),
            (AUTONOMOUS_MULTIHORIZON_SCORE_CSV, "autonomous_multihorizon_score"),
            (AUTONOMOUS_BEST_RUN_REPORT_CSV, "autonomous_best_run_report"),
            (ANNUAL_CANDIDATE_REGISTRY_CSV, "annual_candidate_registry"),
        ]:
            df = read_csv_safe(path)
            if len(df) == 0:
                continue
            df = df.copy()
            df["seed_source"] = source
            frames.append(df)
        if not frames:
            return pd.DataFrame()
        seeds = pd.concat(frames, ignore_index=True, sort=False)
        for col in ["annual_score", "multihorizon_score", "rmse_full_replay", "rmse_test"]:
            if col not in seeds.columns:
                seeds[col] = np.nan
        if "rmse_test" in seeds.columns:
            seeds = seeds[pd.to_numeric(seeds["rmse_test"], errors="coerce").notna()].copy()
        seeds["model"] = seeds.get("model", "")
        seeds = seeds[seeds["model"].isin(["C_6state_lag", "B_6state"])].copy()
        seeds = seeds.sort_values(
            ["annual_score", "multihorizon_score", "rmse_full_replay", "rmse_test"],
            na_position="last",
        ).drop_duplicates(subset=[c for c in ["config_name", "model", "start", "seed_source"] if c in seeds.columns], keep="first")
        write_df(ANNUAL_SEED_REGISTRY_CSV, seeds)
        return seeds.reset_index(drop=True)


class AnnualConfigGenerator:
    def __init__(self, seeds: pd.DataFrame, objective: AnnualObjectiveDesigner):
        self.seeds = seeds.copy()
        self.objective = objective

    def generate(self, cycle_index: int, phase: str, ranked: dict[str, pd.DataFrame]) -> list[base.ExperimentDefinition]:
        if cycle_index == 0:
            return self._initial_cycle(cycle_index, phase)
        return self._followup_cycle(cycle_index, phase, ranked)

    def _initial_cycle(self, cycle_index: int, phase: str) -> list[base.ExperimentDefinition]:
        seeds_c = self._top_seed_rows("C_6state_lag", 3)
        seeds_b = self._top_seed_rows("B_6state", 1)
        configs: list[base.ExperimentDefinition] = []
        order = 0
        for idx, seed in enumerate(seeds_c, start=1):
            order += 1
            configs.append(self._make_annual_zoom(cycle_index, order, seed, idx, variant="confirm"))
        if phase in {"full", "structural"} and seeds_c:
            order += 1
            configs.append(self._make_bias_tight(cycle_index, order, seeds_c[0]))
            order += 1
            configs.append(self._make_oa_ablation(cycle_index, order, seeds_c[0]))
        if phase in {"full", "structural"} and seeds_c:
            order += 1
            configs.append(self._make_rescue(cycle_index, order, seeds_c[0], rescue="solar_shift"))
            order += 1
            configs.append(self._make_rescue(cycle_index, order, seeds_c[0], rescue="sensor_lag"))
        if seeds_b:
            order += 1
            configs.append(self._make_b_control(cycle_index, order, seeds_b[0]))
        return configs

    def _followup_cycle(self, cycle_index: int, phase: str, ranked: dict[str, pd.DataFrame]) -> list[base.ExperimentDefinition]:
        weighted = ranked.get("weighted", pd.DataFrame())
        seeds_c = weighted[weighted.get("model", "").eq("C_6state_lag")].head(3).to_dict("records") if len(weighted) else self._top_seed_rows("C_6state_lag", 3)
        configs: list[base.ExperimentDefinition] = []
        order = 0
        for idx, seed in enumerate(seeds_c, start=1):
            order += 1
            configs.append(self._make_annual_zoom(cycle_index, order, seed, idx, variant="zoom"))
        if seeds_c:
            order += 1
            configs.append(self._make_bias_tight(cycle_index, order, seeds_c[0]))
        if phase in {"full", "structural"} and seeds_c:
            best = seeds_c[0]
            if safe_float(best.get("rmse_window_365d", best.get("rmse_full_replay", np.nan))) > 0.50:
                order += 1
                configs.append(self._make_rescue(cycle_index, order, best, rescue="hvac_lag"))
                order += 1
                configs.append(self._make_rescue(cycle_index, order, best, rescue="qint_shift"))
        return configs

    def _top_seed_rows(self, model: str, n: int) -> list[dict[str, Any]]:
        if len(self.seeds) == 0:
            return []
        sub = self.seeds[self.seeds["model"].eq(model)].copy()
        if len(sub) == 0:
            return []
        sub = sub.sort_values(["annual_score", "multihorizon_score", "rmse_full_replay", "rmse_test"], na_position="last")
        return sub.head(n).to_dict("records")

    def _default_locked_params(self, seed: dict[str, Any]) -> dict[str, float]:
        gamma_oa = safe_float(seed.get("p_gamma_oa", 2.0), 2.0)
        gamma_infil = safe_float(seed.get("p_gamma_infil", 2.0), 2.0)
        return {"gamma_oa": gamma_oa, "gamma_infil": gamma_infil}

    def _seed_params(self, seed: dict[str, Any]) -> dict[str, float]:
        out = {}
        for key in ["Ci", "Cm", "Rmi", "Rsm", "tau_solar_h", "f_solar_air", "f_qint_air", "q0", "q_bg_air", "gamma_oa", "gamma_infil"]:
            value = safe_float(seed.get(f"p_{key}", seed.get(key, np.nan)))
            if np.isfinite(value):
                out[key] = value
        return out

    def _bounds_from_seed(self, seed: dict[str, Any], variant: str) -> dict[str, tuple[float, float]]:
        bounds = {
            "Ci": (1.5e6, 8.0e6),
            "Cm": (2.0e7, 1.2e8),
            "Rmi": (0.005, 0.08),
            "Rsm": (0.005, 0.08),
            "tau_solar_h": (0.03, 0.50),
            "f_solar_air": (0.35, 0.70),
            "f_qint_air": (0.80, 1.00),
            "q0": (-15.0, 10.0),
        }
        if variant == "confirm":
            return self._center_bounds(bounds, seed, min_expand=0.15)
        if variant == "bias_tight":
            centered = self._center_bounds(bounds, seed, min_expand=0.12)
            q0 = safe_float(seed.get("p_q0", 0.0), 0.0)
            centered["q0"] = (max(-10.0, q0 - 6.0), min(6.0, q0 + 6.0))
            return centered
        return self._center_bounds(bounds, seed, min_expand=0.10)

    def _center_bounds(self, bounds: dict[str, tuple[float, float]], seed: dict[str, Any], min_expand: float) -> dict[str, tuple[float, float]]:
        out = deepcopy(bounds)
        for key, (lo, hi) in bounds.items():
            value = safe_float(seed.get(f"p_{key}", np.nan))
            if not np.isfinite(value):
                continue
            span = hi - lo
            if key in {"f_solar_air", "f_qint_air"}:
                half = max(0.05, min_expand)
                out[key] = (max(lo, value - half), min(hi, value + half))
            elif key == "q0":
                half = max(4.0, 0.20 * max(abs(value), 5.0))
                out[key] = (max(lo, value - half), min(hi, value + half))
            else:
                lower = max(lo, value * (1.0 - 0.30 - min_expand))
                upper = min(hi, value * (1.0 + 0.30 + min_expand))
                if upper - lower < 0.15 * span:
                    center = min(max(value, lo), hi)
                    lower = max(lo, center - 0.075 * span)
                    upper = min(hi, center + 0.075 * span)
                out[key] = (max(lo, lower), min(hi, upper))
        return out

    def _make_annual_zoom(self, cycle_index: int, order: int, seed: dict[str, Any], rank_idx: int, variant: str) -> base.ExperimentDefinition:
        source = str(seed.get("config_name", "seed"))
        bounds = self._bounds_from_seed(seed, "confirm" if variant == "confirm" else "zoom")
        return base.ExperimentDefinition(
            cycle_index=cycle_index,
            name=f"cycle{cycle_index:02d}_{variant}{rank_idx}_{slugify(source)}",
            model="C_6state_lag",
            phase="exploit",
            family="annual_c6_split_locked_zoom",
            purpose="Annual-generalization local zoom around a strong split-gain C candidate.",
            lane="annual_zoom_c",
            intent="local_zoom" if variant != "confirm" else "confirmation",
            matrix_order=order,
            bounds=bounds,
            n_starts=12 if variant == "confirm" else 16,
            n_starts_override=None if variant == "confirm" else 16,
            maxiter_stage1=140,
            maxiter_stage2=180,
            use_solar_split=True,
            use_qint_split=True,
            fixed_params_by_model={"C_6state_lag": self._default_locked_params(seed)},
            warm_start_seed_params=self._seed_params(seed),
            hypothesis_tags=["annual_generalization", "solar_split", "qint_split", "oa_locked"],
            structure_flags=["c6lag", "split_gain", "oa_locked", "annual_validation"],
            structure_id="annual_c6_split_locked",
            objective_weights=deepcopy(ANNUAL_SCORE_WEIGHTS),
            source_history_ids=[str(seed.get("config_name", ""))],
            explanation="Annual loop confirmation/zoom around the current best split-gain C structure.",
            source_config=source,
            source_start=int(seed.get("start")) if str(seed.get("start", "")).strip() not in {"", "nan"} else None,
        )

    def _make_bias_tight(self, cycle_index: int, order: int, seed: dict[str, Any]) -> base.ExperimentDefinition:
        cfg = self._make_annual_zoom(cycle_index, order, seed, 9, "zoom")
        cfg.name = f"cycle{cycle_index:02d}_annual_bias_tight"
        cfg.family = "annual_c6_bias_tight"
        cfg.purpose = "Annual bias-tight ablation around the leading C candidate."
        cfg.intent = "ablation"
        cfg.phase = "ablation"
        cfg.bounds = self._bounds_from_seed(seed, "bias_tight")
        cfg.hypothesis_tags = ["annual_generalization", "bias_tight", "solar_split", "qint_split", "oa_locked"]
        cfg.structure_flags = ["c6lag", "split_gain", "oa_locked", "bias_tight", "annual_validation"]
        return cfg

    def _make_oa_ablation(self, cycle_index: int, order: int, seed: dict[str, Any]) -> base.ExperimentDefinition:
        cfg = self._make_annual_zoom(cycle_index, order, seed, 8, "zoom")
        cfg.name = f"cycle{cycle_index:02d}_annual_unlock_oa"
        cfg.family = "annual_c6_unlock_oa"
        cfg.phase = "ablation"
        cfg.intent = "ablation"
        cfg.purpose = "Annual OA unlock ablation around the leading C candidate."
        cfg.bounds["gamma_oa"] = (0.8, 2.0)
        cfg.bounds["gamma_infil"] = (0.8, 2.0)
        cfg.fixed_params_by_model = {}
        cfg.hypothesis_tags = ["annual_generalization", "solar_split", "qint_split", "oa_unlocked", "ablation"]
        cfg.structure_flags = ["c6lag", "split_gain", "oa_unlocked", "annual_validation"]
        return cfg

    def _make_b_control(self, cycle_index: int, order: int, seed: dict[str, Any]) -> base.ExperimentDefinition:
        bounds = {
            "Ci": (2.0e5, 1.5e6),
            "Cm": (1.0e7, 1.0e8),
            "Rmi": (0.05, 1.00),
            "Rsm": (0.05, 1.00),
            "q0": (-60.0, 40.0),
        }
        return base.ExperimentDefinition(
            cycle_index=cycle_index,
            name=f"cycle{cycle_index:02d}_annual_b_control",
            model="B_6state",
            phase="control",
            family="annual_b6_control",
            purpose="Annual control benchmark for B_6state.",
            lane="annual_control_b",
            intent="control",
            matrix_order=order,
            bounds=bounds,
            n_starts=10,
            maxiter_stage1=140,
            maxiter_stage2=180,
            warm_start_seed_params=self._seed_params(seed),
            hypothesis_tags=["annual_generalization", "control", "benchmark_b"],
            structure_flags=["b_control", "annual_validation"],
            structure_id="annual_b6_control",
            objective_weights=deepcopy(ANNUAL_SCORE_WEIGHTS),
            source_history_ids=[str(seed.get("config_name", ""))],
            explanation="Annual control benchmark to check whether C still clearly wins.",
            source_config=str(seed.get("config_name", "")),
        )

    def _make_rescue(self, cycle_index: int, order: int, seed: dict[str, Any], rescue: str) -> base.ExperimentDefinition:
        cfg = self._make_annual_zoom(cycle_index, order, seed, 7, "zoom")
        cfg.phase = "structural"
        cfg.intent = "rescue"
        cfg.n_starts = 16
        cfg.n_starts_override = 16
        tag_map = {
            "solar_shift": ("annual_rescue_solar_shift", "Annual solar timing rescue.", {"solar_input_shift_steps": -12}),
            "sensor_lag": ("annual_rescue_sensor_lag", "Annual sensor lag rescue.", {"sensor_lag_steps": 1}),
            "qint_shift": ("annual_rescue_qint_shift", "Annual internal-gain timing rescue.", {"qint_input_shift_steps": -12}),
            "hvac_lag": ("annual_rescue_hvac_lag", "Annual HVAC lag rescue.", {"hvac_lag_h": 0.25}),
        }
        family, purpose, extra = tag_map[rescue]
        cfg.name = f"cycle{cycle_index:02d}_{family}"
        cfg.family = family
        cfg.purpose = purpose
        cfg.hypothesis_tags = ["annual_generalization", "rescue", rescue, "solar_split", "qint_split", "oa_locked"]
        cfg.structure_flags = ["c6lag", "split_gain", "oa_locked", rescue, "annual_validation"]
        for key, value in extra.items():
            setattr(cfg, key, value)
        return cfg


class AnnualDeduplicator:
    def __init__(self):
        self.existing = read_csv_safe(EXPERIMENT_REGISTRY_CSV)

    def evaluate(self, exps: list[base.ExperimentDefinition]) -> tuple[list[base.ExperimentDefinition], list[dict[str, Any]]]:
        accepted: list[base.ExperimentDefinition] = []
        rejected: list[dict[str, Any]] = []
        seen = self._seen_signatures_with_real_results()
        for exp in exps:
            sig = exp.signature_id()
            if sig in seen:
                rejected.append(
                    {
                        "cycle_index": exp.cycle_index,
                        "name": exp.name,
                        "model": exp.model,
                        "signature_id": sig,
                        "rejection_reason": "duplicate_signature",
                    }
                )
                continue
            exp.novelty_score = 1.0
            accepted.append(exp)
            seen.add(sig)
        return accepted, rejected

    def _seen_signatures_with_real_results(self) -> set[str]:
        if len(self.existing) == 0:
            return set()
        seen: set[str] = set()
        for _, row in self.existing.iterrows():
            sig = str(row.get("signature_id", "")).strip()
            if not sig:
                continue
            model = str(row.get("model", "")).strip()
            name = str(row.get("name", "")).strip()
            if not model or not name:
                continue
            result_csv = DIRS["runs"] / f"{RESULT_FILE_PREFIX}__{name}__{model}.csv"
            stage1_csv = DIRS["runs"] / f"{RESULT_FILE_PREFIX}__{name}__{model}_stage1.csv"
            if result_csv.exists() or stage1_csv.exists():
                seen.add(sig)
        return seen


class AnnualEvaluator:
    def __init__(self, logger: logging.Logger):
        self.logger = logger

    def enrich(self, master_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        if len(master_df) == 0:
            return pd.DataFrame(), pd.DataFrame()
        final_rows = master_df[is_final_row(master_df)].copy()
        if len(final_rows) == 0:
            return pd.DataFrame(), pd.DataFrame()
        if "rmse_test" in final_rows.columns:
            final_rows["rmse_test"] = pd.to_numeric(final_rows["rmse_test"], errors="coerce")
            final_rows = final_rows[final_rows["rmse_test"].notna()].copy()
            final_rows = final_rows[final_rows["rmse_test"] < 1e8].copy()
        if len(final_rows) == 0:
            return pd.DataFrame(), pd.DataFrame()

        existing = read_csv_safe(ANNUAL_CANDIDATE_REGISTRY_CSV)
        cache = {}
        if len(existing) and "annual_eval_key" in existing.columns:
            for _, row in existing.iterrows():
                if str(row.get("annual_eval_status", "")) == "success" and str(row.get("annual_eval_version", "")) == EVAL_VERSION:
                    cache[str(row["annual_eval_key"])] = row.to_dict()

        rows = []
        seasonal_rows = []
        for _, row in final_rows.iterrows():
            key = self._eval_key(row)
            merged = row.to_dict()
            if key in cache:
                cached = cache[key]
                for col, value in cached.items():
                    if col not in merged or pd.isna(merged.get(col)):
                        merged[col] = value
                rows.append(merged)
                continue
            evaluated, seasonal_df = self._evaluate_row(row)
            merged.update(evaluated)
            rows.append(merged)
            if len(seasonal_df):
                seasonal_frame = seasonal_df.copy()
                seasonal_frame.insert(0, "annual_eval_key", key)
                seasonal_frame.insert(1, "config_name", row.get("config_name", ""))
                seasonal_frame.insert(2, "model", row.get("model", ""))
                seasonal_rows.append(seasonal_frame)

        return pd.DataFrame(rows), (pd.concat(seasonal_rows, ignore_index=True) if seasonal_rows else pd.DataFrame())

    def _eval_key(self, row: pd.Series) -> str:
        payload = {
            "config_name": row.get("config_name", ""),
            "model": row.get("model", ""),
            "start": row.get("start", np.nan),
            "timestamp": row.get("timestamp", ""),
        }
        return base.hashlib.sha1(json_dumps(payload).encode("utf-8")).hexdigest()[:16]

    def _evaluate_row(self, row: pd.Series) -> tuple[dict[str, Any], pd.DataFrame]:
        out = {
            "annual_eval_key": self._eval_key(row),
            "annual_eval_status": "success",
            "annual_eval_version": EVAL_VERSION,
            "annual_eval_timestamp": utc_now_iso(),
            "annual_source_csv": str(ANNUAL_DATA_CSV),
        }
        seasonal_df = pd.DataFrame()
        try:
            replay = helper.replay_candidate(
                row=row,
                label="annual_eval",
                window_days_list=WINDOW_DAYS,
                window_mode="anchored_from_end",
                annual_data_csv=ANNUAL_DATA_CSV,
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
                    "full_rows_available": replay.full_rows_available,
                    "full_days_available": replay.full_days_available,
                    "true_365d_available": replay.dataset_info.get("true_365d_available", False),
                }
            )
            for _, wr in replay.window_metrics.iterrows():
                days = int(wr["window_days_requested"])
                out[f"rmse_window_{days}d"] = wr["rmse"]
                out[f"mae_window_{days}d"] = wr["mae"]
                out[f"bias_window_{days}d"] = wr["bias"]
                out[f"abs_corr_qsolar_window_{days}d"] = wr["abs_corr_qsolar"]
                out[f"abs_corr_qint_window_{days}d"] = wr["abs_corr_qint"]
                out[f"abs_corr_ta_window_{days}d"] = wr["abs_corr_ta"]
                out[f"abs_corr_qhc_window_{days}d"] = wr["abs_corr_qhc"]
                out[f"daily_amp_ratio_mean_window_{days}d"] = wr["daily_amp_ratio_mean"]
                out[f"daily_amp_bias_mean_window_{days}d"] = wr["daily_amp_bias_mean"]
                out[f"daytime_var_ratio_window_{days}d"] = wr["daytime_var_ratio"]
                out[f"true_{days}d_available"] = wr["true_window_available"]

            seasonal_df = replay.seasonal_metrics.copy()
            for _, sr in seasonal_df.iterrows():
                season = str(sr["season"])
                out[f"{season}_rmse"] = sr.get("rmse", np.nan)
                out[f"{season}_mae"] = sr.get("mae", np.nan)
                out[f"{season}_bias"] = sr.get("bias", np.nan)
                out[f"{season}_abs_corr_qsolar"] = sr.get("abs_corr_qsolar", np.nan)
                out[f"{season}_daily_amp_ratio_mean"] = sr.get("daily_amp_ratio_mean", np.nan)
                out[f"{season}_daytime_var_ratio"] = sr.get("daytime_var_ratio", np.nan)

            frame = helper._series_frame(replay)
            rolling_rmse = helper._rolling_rmse(frame.index, frame["Ti_measured"].to_numpy(), frame["Ti_model"].to_numpy(), window_days=30)
            rolling_daily = helper._rolling_daily_metrics(helper._daily_amp_dataframe(replay, frame, helper.get_adapter().ns), window_days=30)
            out["rolling_30d_window_count"] = int(len(rolling_rmse))
            out["rolling_30d_rmse_max"] = safe_float(rolling_rmse["rmse"].max() if len(rolling_rmse) else np.nan)
            out["rolling_30d_rmse_p95"] = safe_float(rolling_rmse["rmse"].quantile(0.95) if len(rolling_rmse) else np.nan)
            out["rolling_30d_amp_ratio_max"] = safe_float(rolling_daily["rolling_amp_ratio"].max() if len(rolling_daily) else np.nan)
            out["rolling_30d_amp_ratio_p95"] = safe_float(rolling_daily["rolling_amp_ratio"].quantile(0.95) if len(rolling_daily) else np.nan)
        except Exception as exc:
            out["annual_eval_status"] = "replay_failed"
            out["annual_eval_error"] = f"{type(exc).__name__}: {exc}"
            self.logger.exception("Annual replay failed for config=%s model=%s", row.get("config_name", ""), row.get("model", ""))
        return out, seasonal_df


class AnnualResultCollector:
    def __init__(self, runner: base.ExperimentRunner, evaluator: AnnualEvaluator, ranker: AnnualRanker):
        self.runner = runner
        self.evaluator = evaluator
        self.ranker = ranker

    def collect(self) -> dict[str, pd.DataFrame]:
        master = self.runner.rebuild_master_summary()
        write_df(ANNUAL_MASTER_SUMMARY_CSV, master)
        enriched, seasonal = self.evaluator.enrich(master)
        if len(enriched):
            enriched = enriched.copy()
            if "rmse_test" in enriched.columns:
                enriched["rmse_test"] = pd.to_numeric(enriched["rmse_test"], errors="coerce")
                enriched = enriched[enriched["rmse_test"].notna()].copy()
                enriched = enriched[enriched["rmse_test"] < 1e8].copy()
        ranked = self.ranker.rank(enriched)
        write_df(ANNUAL_CANDIDATE_REGISTRY_CSV, ranked["final_rows"])
        write_df(ANNUAL_SCORE_CSV, ranked["weighted"])
        write_df(ANNUAL_PARETO_CSV, ranked["pareto"])
        write_df(ANNUAL_SEASONAL_METRICS_CSV, seasonal)
        if len(ranked["weighted"]):
            write_df(ANNUAL_BEST_RUN_REPORT_CSV, pd.DataFrame([ranked["weighted"].iloc[0].to_dict()]))
        else:
            write_df(ANNUAL_BEST_RUN_REPORT_CSV, pd.DataFrame())
        return ranked


class AnnualReportWriter:
    def write_cycle_summary(self, cycle_index: int, ranked: dict[str, pd.DataFrame], accepted: list[base.ExperimentDefinition], rejected: list[dict[str, Any]]) -> pd.DataFrame:
        existing = read_csv_safe(ANNUAL_CYCLE_SUMMARY_CSV)
        weighted = ranked.get("weighted", pd.DataFrame())
        best = weighted.iloc[0].to_dict() if len(weighted) else {}
        row = {
            "cycle_index": cycle_index,
            "timestamp": utc_now_iso(),
            "n_configs_run": len(accepted),
            "n_configs_rejected_as_duplicate": len(rejected),
            "best_config_name": best.get("config_name", ""),
            "best_model": best.get("model", ""),
            "best_rmse_test": safe_float(best.get("rmse_test", np.nan)),
            "best_rmse_14d": safe_float(best.get("rmse_window_14d", np.nan)),
            "best_rmse_30d": safe_float(best.get("rmse_window_30d", np.nan)),
            "best_rmse_90d": safe_float(best.get("rmse_window_90d", np.nan)),
            "best_rmse_365d": safe_float(best.get("rmse_window_365d", np.nan)),
            "best_rmse_full_replay": safe_float(best.get("rmse_full_replay", np.nan)),
            "best_annual_score": safe_float(best.get("annual_score", np.nan)),
            "best_abs_corr_qsolar_full_replay": safe_float(best.get("abs_corr_qsolar_full_replay", np.nan)),
            "best_day_amp_ratio_mean_full_replay": safe_float(best.get("daily_amp_ratio_mean_full_replay", np.nan)),
        }
        df = pd.concat([existing, pd.DataFrame([row])], ignore_index=True) if len(existing) else pd.DataFrame([row])
        df = df.drop_duplicates(subset=["cycle_index"], keep="last")
        write_df(ANNUAL_CYCLE_SUMMARY_CSV, df)
        return df

    def write_attainability(self, ranked: dict[str, pd.DataFrame]) -> dict[str, Any]:
        weighted = ranked.get("weighted", pd.DataFrame())
        if len(weighted) == 0:
            payload = {"classification": "clearly_improvable", "reason": "No completed annual runs."}
        else:
            best = weighted.iloc[0]
            met = self._meets_all_targets(best)
            payload = {
                "generated_at": utc_now_iso(),
                "classification": "target_achieved" if met else "still_not_globally_under_target",
                "best_config_name": best.get("config_name", ""),
                "rmse_14d": safe_float(best.get("rmse_window_14d")),
                "rmse_30d": safe_float(best.get("rmse_window_30d")),
                "rmse_90d": safe_float(best.get("rmse_window_90d")),
                "rmse_365d": safe_float(best.get("rmse_window_365d")),
                "rmse_full_replay": safe_float(best.get("rmse_full_replay")),
            }
        write_df(ANNUAL_ATTAINABILITY_REPORT_CSV, pd.DataFrame([payload]))
        lines = [
            "# Annual Attainability Report",
            "",
            f"- Generated at: {payload.get('generated_at', utc_now_iso())}",
            f"- Classification: {payload.get('classification', '')}",
            f"- Best config: {payload.get('best_config_name', '')}",
            f"- RMSE 14d: {payload.get('rmse_14d', np.nan)}",
            f"- RMSE 30d: {payload.get('rmse_30d', np.nan)}",
            f"- RMSE 90d: {payload.get('rmse_90d', np.nan)}",
            f"- RMSE 365d: {payload.get('rmse_365d', np.nan)}",
            f"- RMSE full replay: {payload.get('rmse_full_replay', np.nan)}",
        ]
        ANNUAL_ATTAINABILITY_REPORT_MD.write_text("\n".join(lines) + "\n")
        return payload

    def _meets_all_targets(self, row: pd.Series | dict[str, Any]) -> bool:
        getter = row.get
        required = [
            safe_float(getter("rmse_window_14d", np.nan)),
            safe_float(getter("rmse_window_30d", np.nan)),
            safe_float(getter("rmse_window_90d", np.nan)),
            safe_float(getter("rmse_window_365d", np.nan)),
            safe_float(getter("rmse_full_replay", np.nan)),
        ]
        return all(np.isfinite(v) and v < DEFAULT_TARGET_RMSE for v in required)


class AnnualGeneralizationLoop:
    def __init__(self, args: argparse.Namespace):
        ensure_output_dirs()
        patch_base_paths()
        self.args = args
        self.logger = setup_logging()
        self.state_store = StateStore()
        self.objective = AnnualObjectiveDesigner()
        self.ranker = AnnualRanker(self.objective)
        self.seed_loader = AnnualSeedLoader()
        self.seeds = self.seed_loader.load()
        self.generator = AnnualConfigGenerator(self.seeds, self.objective)
        self.runner = base.ExperimentRunner(
            logger=self.logger,
            maxiter_stage1=140,
            maxiter_stage2=180,
            n_starts=12,
        )
        self.evaluator = AnnualEvaluator(self.logger)
        self.collector = AnnualResultCollector(self.runner, self.evaluator, self.ranker)
        self.reports = AnnualReportWriter()

    def run(self) -> None:
        self._log_annual_data_sanity()
        if self.args.history_only:
            ranked = self.collector.collect()
            self.reports.write_attainability(ranked)
            return

        state = self.state_store.load_loop_state()
        current_ranked = self.collector.collect()
        if self._target_met(current_ranked):
            self._terminate("target_already_met", current_ranked)
            return

        start_cycle = self._resolve_start_cycle(state, current_ranked)
        for cycle_index in range(start_cycle, int(self.args.max_cycles)):
            configs = self.generator.generate(cycle_index, self.args.phase, current_ranked)
            dedup = AnnualDeduplicator()
            accepted, rejected = dedup.evaluate(configs)
            self._write_experiment_matrix(cycle_index, configs)
            self._append_experiment_registry(configs, rejected)
            self.state_store.save_run_queue([exp.to_config_row() for exp in accepted])
            self.logger.info("Cycle %d accepted configs: %s", cycle_index, [exp.name for exp in accepted])
            if not accepted:
                current_ranked = self.collector.collect()
                cycle_summary = self.reports.write_cycle_summary(cycle_index, current_ranked, accepted, rejected)
                if self._diminishing_returns(cycle_summary):
                    self._terminate("diminishing_returns", current_ranked)
                    return
                continue
            if self.args.dry_run:
                current_ranked = self.collector.collect()
                self.reports.write_cycle_summary(cycle_index, current_ranked, accepted, rejected)
                continue

            state["current_cycle"] = cycle_index
            state["status"] = "running"
            self.state_store.save_loop_state(state)
            self._run_cycle(cycle_index, accepted)
            current_ranked = self.collector.collect()
            cycle_summary = self.reports.write_cycle_summary(cycle_index, current_ranked, accepted, rejected)
            self.state_store.save_current_best(self._best_row(current_ranked))
            attainability = self.reports.write_attainability(current_ranked)
            if self._target_met(current_ranked):
                self._terminate("target_met_all_horizons", current_ranked)
                return
            if self._diminishing_returns(cycle_summary):
                self._terminate("diminishing_returns", current_ranked)
                return

        self._terminate("max_cycles_reached", current_ranked)

    def _run_cycle(self, cycle_index: int, accepted: list[base.ExperimentDefinition]) -> None:
        for exp in accepted:
            cfg = exp.to_runner_cfg()
            self.runner.run_single_config(cfg, config_idx=int(exp.matrix_order + 1000 * cycle_index))
            partial_ranked = self.collector.collect()
            self.state_store.save_current_best(self._best_row(partial_ranked))

    def _write_experiment_matrix(self, cycle_index: int, configs: list[base.ExperimentDefinition]) -> None:
        df = pd.DataFrame([exp.to_config_row() for exp in configs])
        path = DIRS["configs"] / f"annual_experiment_matrix_cycle_{cycle_index:02d}.csv"
        write_df(path, df)

    def _append_experiment_registry(self, configs: list[base.ExperimentDefinition], rejected: list[dict[str, Any]]) -> None:
        existing = read_csv_safe(EXPERIMENT_REGISTRY_CSV)
        rows = []
        for exp in configs:
            row = exp.to_config_row()
            row["status"] = "planned"
            rows.append(row)
        for row in rejected:
            rejected_row = deepcopy(row)
            rejected_row["enabled"] = False
            rejected_row["status"] = "rejected_duplicate"
            rows.append(rejected_row)
        df = pd.concat([existing, pd.DataFrame(rows)], ignore_index=True) if len(existing) else pd.DataFrame(rows)
        if len(df):
            subset = [c for c in ["cycle_index", "name", "model", "signature_id"] if c in df.columns]
            df = df.drop_duplicates(subset=subset, keep="last")
        write_df(EXPERIMENT_REGISTRY_CSV, df)

    def _resolve_start_cycle(self, state: dict[str, Any], current_ranked: dict[str, pd.DataFrame]) -> int:
        if not self.args.resume:
            return 0
        cycle_summary = read_csv_safe(ANNUAL_CYCLE_SUMMARY_CSV)
        weighted = current_ranked.get("weighted", pd.DataFrame())
        if len(cycle_summary) == 0 and len(weighted) == 0:
            return 0
        if len(cycle_summary):
            cycle_summary = cycle_summary.copy()
            cycle_summary["n_configs_run"] = pd.to_numeric(cycle_summary.get("n_configs_run", np.nan), errors="coerce")
            completed = cycle_summary[cycle_summary["n_configs_run"].fillna(0) > 0].copy()
            if len(completed):
                return int(completed["cycle_index"].max()) + 1
            if len(weighted) == 0:
                return 0
        return int(state.get("current_cycle", 0))

    def _target_met(self, ranked: dict[str, pd.DataFrame]) -> bool:
        weighted = ranked.get("weighted", pd.DataFrame())
        if len(weighted) == 0:
            return False
        return self.reports._meets_all_targets(weighted.iloc[0])

    def _diminishing_returns(self, cycle_summary_df: pd.DataFrame) -> bool:
        if len(cycle_summary_df) < 3:
            return False
        recent = cycle_summary_df.sort_values("cycle_index").tail(3)
        vals = pd.to_numeric(recent["best_annual_score"], errors="coerce").to_numpy(dtype=float)
        if np.any(~np.isfinite(vals)):
            return False
        return float(np.abs(np.diff(vals)).sum()) < 0.01

    def _best_row(self, ranked: dict[str, pd.DataFrame]) -> dict[str, Any]:
        weighted = ranked.get("weighted", pd.DataFrame())
        return weighted.iloc[0].to_dict() if len(weighted) else {}

    def _terminate(self, reason: str, ranked: dict[str, pd.DataFrame]) -> None:
        best = self._best_row(ranked)
        state = self.state_store.load_loop_state()
        state["status"] = "terminated"
        state["termination_reason"] = reason
        state["target_met"] = bool(self._target_met(ranked))
        self.state_store.save_loop_state(state)
        self.state_store.save_current_best(best)
        self.logger.info("Termination reason: %s", reason)
        self.logger.info("Did all RMSE windows fall below %.3f? %s", DEFAULT_TARGET_RMSE, self._target_met(ranked))
        self.logger.info("Best annual candidate: %s | %s", best.get("config_name", ""), best.get("model", ""))
        self.logger.info(
            "Best achieved RMSEs: 14d=%.4f 30d=%.4f 90d=%.4f 365d=%.4f full=%.4f",
            safe_float(best.get("rmse_window_14d", np.nan)),
            safe_float(best.get("rmse_window_30d", np.nan)),
            safe_float(best.get("rmse_window_90d", np.nan)),
            safe_float(best.get("rmse_window_365d", np.nan)),
            safe_float(best.get("rmse_full_replay", np.nan)),
        )

    def _log_annual_data_sanity(self) -> None:
        info = annual_dataset_info()
        self.logger.info(
            "Annual data sanity: rows=%s start=%s end=%s dt_min=%s days=%.2f full_year=%s source=%s",
            info.get("rows_available"),
            info.get("start_timestamp"),
            info.get("end_timestamp"),
            info.get("dt_minutes"),
            safe_float(info.get("full_days_available", np.nan)),
            bool(info.get("true_365d_available", False)),
            info.get("annual_csv_path"),
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Annual generalization loop for building thermal grey-box models.")
    parser.add_argument("--target-rmse", type=float, default=DEFAULT_TARGET_RMSE)
    parser.add_argument("--max-cycles", type=int, default=DEFAULT_MAX_CYCLES)
    parser.add_argument("--max-parallel", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--phase", choices=["exploit", "structural", "full"], default="full")
    parser.add_argument("--history-only", action="store_true")
    parser.add_argument("--rebuild-history-index", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    loop = AnnualGeneralizationLoop(args)
    loop.run()


if __name__ == "__main__":
    main()
