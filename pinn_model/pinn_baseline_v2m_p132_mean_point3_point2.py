from __future__ import annotations

import copy
import json
import math
import os
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import mean_absolute_error
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

SCRIPT_DIR = Path(__file__).resolve().parent
TRAIN_DIR = SCRIPT_DIR.parent
RESULTS_DIR = SCRIPT_DIR / "results"
DEPENDENCY_DIR = SCRIPT_DIR / "dependencies"
POINT1_MODEL_DIR = SCRIPT_DIR / "archive_notes"
POINT2_DIR = DEPENDENCY_DIR
if str(DEPENDENCY_DIR) not in sys.path:
    sys.path.insert(0, str(DEPENDENCY_DIR))

from pinn_baseline_v2i_point2_raw_thickness import (
    BranchEncoder,
    apply_cleaner,
    apply_robust_minmax,
    extract_subject_key,
    find_dir_with_file,
    fit_cleaner,
    fit_robust_minmax,
    high_fatigue_row,
    parse_summary_metrics,
    phase_mae_rows,
    safe_r2,
    safe_spearman,
    set_global_seed,
)

warnings.filterwarnings("ignore")
matplotlib.rcParams.update({"font.size": 10, "figure.dpi": 150})

TARGET_COL = "p_label"
SUPPORT_REPS = 2
N_RUNS = 3
EPS = 1e-6

EMG_INPUTS = ["emg_rms_norm", "emg_mnf", "emg_mdf_mid"]
KIN_INPUTS = ["omega_mean_conc", "omega_mean_ecc", "dwell_frac_mid", "torque_slope_mid"]
THICK_INPUTS = ["log_res_peak_valley_norm"]
CONTEXT_INPUTS = ["nme_norm", "nme_norm_slope_w3", "delta_s_phase", "nme_mid_norm"]
INPUT_FEATURES = EMG_INPUTS + KIN_INPUTS + THICK_INPUTS + CONTEXT_INPUTS

COUPLED_DIR = find_dir_with_file(TRAIN_DIR, "pinn_input_dataset_v6.pkl")
POINT1_FEATURE_DIR = COUPLED_DIR / "point1_upgrade_grouped"
RAW_POINT2_DIR = COUPLED_DIR / "point2_upgrade_grouped"
LATE_DIR = find_dir_with_file(TRAIN_DIR, "late_fusion_official_v6_summary.txt")
DEFAULT_DATA_PATH = POINT1_FEATURE_DIR / "pinn_input_dataset_v6f_obs_targets.pkl"
DEFAULT_AUDIT_PATH = POINT1_FEATURE_DIR / "coupled_feature_audit_v6f_obs_targets.csv"
DEFAULT_POINT2_DATA_PATH = RAW_POINT2_DIR / "pinn_input_dataset_v6i_point2_raw_local_timing.pkl"
DATA_PATH = Path(os.environ["PINN_DATA_PATH"]) if os.environ.get("PINN_DATA_PATH") else DEFAULT_DATA_PATH
CURRENT_AUDIT_PATH = Path(os.environ["PINN_AUDIT_PATH"]) if os.environ.get("PINN_AUDIT_PATH") else DEFAULT_AUDIT_PATH
POINT2_DATA_PATH = Path(os.environ["PINN_P132_POINT2_DATA_PATH"]) if os.environ.get("PINN_P132_POINT2_DATA_PATH") else DEFAULT_POINT2_DATA_PATH
LATE_SUMMARY_PATH = LATE_DIR / "late_fusion_official_v6_summary.txt"
THICK_TARGET_COL = "log_res_activation_flex_diff_base_norm"
POINT3_COL = "point3_efficiency_obs_raw"
THICK_BASE_TARGET_COL = "res_baseline_edge_trial_norm"
THICK_ACTIVE_TARGET_COL = "res_mid_active_amp_trial_norm"
THICK_RISE_TARGET_COL = "res_rise_t50_conc_local_phase"
THICK_RISE_VALID_COL = "res_rise_t50_conc_local_valid"
THICK_TOTAL_TARGET_COL = "log_res_activation_flex_diff_base_norm"

F0 = 0.18
R0 = 0.018


def safe_logit(x: torch.Tensor) -> torch.Tensor:
    x = torch.clamp(x, min=EPS, max=1.0 - EPS)
    return torch.log(x) - torch.log1p(-x)

CONFIGS = {
    "p13_mean_point3_anchor_smooth": {
        "rank": 0.08,
        "boundary": 0.06,
        "dyn": 0.20,
        "tau_total": 0.15,
        "tau_conc": 0.06,
        "tau_ecc": 0.06,
        "thick": 0.08,
        "act": 0.04,
        "state": 0.12,
        "point3": 0.03,
        "prior": 0.02,
        "prior_sigma_f": 0.55,
        "prior_sigma_r": 0.45,
        "point3_a_floor": 0.10,
        "point3_obs_min": 0.25,
        "point3_obs_max": 1.25,
        "point3_obs_mode": "raw_mid",
        "point3_loss_beta": 0.08,
        "point3_stage_mode": "soft",
        "point3_stage_center": 0.45,
        "point3_stage_temp": 8.0,
        "point3_progress_center": 0.35,
        "point3_progress_temp": 8.0,
        "point3_progress_mix": 0.55,
        "point3_stage_floor": 0.15,
        "point3_use_mdf": False,
        "point3_mdf_lambda": 0.0,
        "point3_mdf_clip_low": 0.60,
        "point3_mdf_clip_high": 1.10,
    },
    "p13_mean_point3_anchor_smooth_mdf": {
        "rank": 0.08,
        "boundary": 0.06,
        "dyn": 0.20,
        "tau_total": 0.15,
        "tau_conc": 0.06,
        "tau_ecc": 0.06,
        "thick": 0.08,
        "act": 0.04,
        "state": 0.12,
        "point3": 0.03,
        "prior": 0.02,
        "prior_sigma_f": 0.55,
        "prior_sigma_r": 0.45,
        "point3_a_floor": 0.10,
        "point3_obs_min": 0.25,
        "point3_obs_max": 1.25,
        "point3_obs_mode": "raw_mid",
        "point3_loss_beta": 0.08,
        "point3_stage_mode": "soft",
        "point3_stage_center": 0.45,
        "point3_stage_temp": 8.0,
        "point3_progress_center": 0.35,
        "point3_progress_temp": 8.0,
        "point3_progress_mix": 0.55,
        "point3_stage_floor": 0.15,
        "point3_use_mdf": True,
        "point3_mdf_lambda": 0.30,
        "point3_mdf_clip_low": 0.60,
        "point3_mdf_clip_high": 1.10,
    },
    "p13_mean_point3_obsratio_late": {
        "rank": 0.08,
        "boundary": 0.06,
        "dyn": 0.20,
        "tau_total": 0.15,
        "tau_conc": 0.06,
        "tau_ecc": 0.06,
        "thick": 0.08,
        "act": 0.04,
        "state": 0.12,
        "point3": 0.02,
        "prior": 0.02,
        "prior_sigma_f": 0.55,
        "prior_sigma_r": 0.45,
        "point3_a_floor": 0.10,
        "point3_obs_min": 0.05,
        "point3_obs_max": 3.00,
        "point3_obs_mode": "anchor_ratio",
        "point3_loss_beta": 0.06,
        "point3_stage_mode": "soft",
        "point3_stage_center": 0.58,
        "point3_stage_temp": 10.0,
        "point3_progress_center": 0.58,
        "point3_progress_temp": 9.0,
        "point3_progress_mix": 0.60,
        "point3_stage_floor": 0.10,
        "point3_use_mdf": False,
        "point3_mdf_lambda": 0.0,
        "point3_mdf_clip_low": 0.60,
        "point3_mdf_clip_high": 1.10,
    },
    "p13_mean_point3_obsratio_balanced": {
        "rank": 0.08,
        "boundary": 0.06,
        "dyn": 0.20,
        "tau_total": 0.15,
        "tau_conc": 0.06,
        "tau_ecc": 0.06,
        "thick": 0.08,
        "act": 0.04,
        "state": 0.12,
        "point3": 0.015,
        "prior": 0.02,
        "prior_sigma_f": 0.55,
        "prior_sigma_r": 0.45,
        "point3_a_floor": 0.10,
        "point3_obs_min": 0.05,
        "point3_obs_max": 3.00,
        "point3_obs_mode": "anchor_ratio",
        "point3_loss_beta": 0.05,
        "point3_stage_mode": "soft",
        "point3_stage_center": 0.52,
        "point3_stage_temp": 9.0,
        "point3_progress_center": 0.50,
        "point3_progress_temp": 8.0,
        "point3_progress_mix": 0.50,
        "point3_stage_floor": 0.12,
        "point3_use_mdf": False,
        "point3_mdf_lambda": 0.0,
        "point3_mdf_clip_low": 0.60,
        "point3_mdf_clip_high": 1.10,
        "point3_residual_mode": "symmetric",
        "point3_upper_weight": 1.0,
        "point3_lower_weight": 1.0,
        "point3_focus_mode": "none",
        "point3_focus_center": 0.10,
        "point3_focus_temp": 10.0,
        "point3_focus_floor": 1.0,
    },
    "p13_mean_point3_obsratio_asym": {
        "rank": 0.08,
        "boundary": 0.06,
        "dyn": 0.20,
        "tau_total": 0.15,
        "tau_conc": 0.06,
        "tau_ecc": 0.06,
        "thick": 0.08,
        "act": 0.04,
        "state": 0.12,
        "point3": 0.015,
        "prior": 0.02,
        "prior_sigma_f": 0.55,
        "prior_sigma_r": 0.45,
        "point3_a_floor": 0.10,
        "point3_obs_min": 0.05,
        "point3_obs_max": 3.00,
        "point3_obs_mode": "anchor_ratio",
        "point3_loss_beta": 0.05,
        "point3_stage_mode": "soft",
        "point3_stage_center": 0.52,
        "point3_stage_temp": 9.0,
        "point3_progress_center": 0.50,
        "point3_progress_temp": 8.0,
        "point3_progress_mix": 0.50,
        "point3_stage_floor": 0.12,
        "point3_use_mdf": False,
        "point3_mdf_lambda": 0.0,
        "point3_mdf_clip_low": 0.60,
        "point3_mdf_clip_high": 1.10,
        "point3_residual_mode": "upper_heavy",
        "point3_upper_weight": 1.35,
        "point3_lower_weight": 1.0,
        "point3_focus_mode": "none",
        "point3_focus_center": 0.10,
        "point3_focus_temp": 10.0,
        "point3_focus_floor": 1.0,
    },
    "p13_mean_point3_obsratio_asym_focus": {
        "rank": 0.08,
        "boundary": 0.06,
        "dyn": 0.20,
        "tau_total": 0.15,
        "tau_conc": 0.06,
        "tau_ecc": 0.06,
        "thick": 0.08,
        "act": 0.04,
        "state": 0.12,
        "point3": 0.015,
        "prior": 0.02,
        "prior_sigma_f": 0.55,
        "prior_sigma_r": 0.45,
        "point3_a_floor": 0.10,
        "point3_obs_min": 0.05,
        "point3_obs_max": 3.00,
        "point3_obs_mode": "anchor_ratio",
        "point3_loss_beta": 0.05,
        "point3_stage_mode": "soft",
        "point3_stage_center": 0.52,
        "point3_stage_temp": 9.0,
        "point3_progress_center": 0.50,
        "point3_progress_temp": 8.0,
        "point3_progress_mix": 0.50,
        "point3_stage_floor": 0.12,
        "point3_use_mdf": False,
        "point3_mdf_lambda": 0.0,
        "point3_mdf_clip_low": 0.60,
        "point3_mdf_clip_high": 1.10,
        "point3_residual_mode": "upper_heavy",
        "point3_upper_weight": 1.35,
        "point3_lower_weight": 0.95,
        "point3_focus_mode": "decline_soft",
        "point3_focus_center": 0.14,
        "point3_focus_temp": 12.0,
        "point3_focus_floor": 0.45,
    },
    "p132_mean_point3_obsratio_asym_point2_decomp_uq": {
        "rank": 0.08,
        "boundary": 0.06,
        "dyn": 0.20,
        "tau_total": 0.15,
        "tau_conc": 0.06,
        "tau_ecc": 0.06,
        "thick": 0.00,
        "thick_base": 0.03,
        "thick_active": 0.05,
        "thick_total": 0.04,
        "thick_rise": 0.03,
        "act": 0.04,
        "state": 0.12,
        "point3": 0.015,
        "prior": 0.02,
        "prior_sigma_f": 0.55,
        "prior_sigma_r": 0.45,
        "point3_a_floor": 0.10,
        "point3_obs_min": 0.05,
        "point3_obs_max": 3.00,
        "point3_obs_mode": "anchor_ratio",
        "point3_loss_beta": 0.05,
        "point3_stage_mode": "soft",
        "point3_stage_center": 0.52,
        "point3_stage_temp": 9.0,
        "point3_progress_center": 0.50,
        "point3_progress_temp": 8.0,
        "point3_progress_mix": 0.50,
        "point3_stage_floor": 0.12,
        "point3_use_mdf": False,
        "point3_mdf_lambda": 0.0,
        "point3_mdf_clip_low": 0.60,
        "point3_mdf_clip_high": 1.10,
        "point3_residual_mode": "upper_heavy",
        "point3_upper_weight": 1.35,
        "point3_lower_weight": 1.0,
        "point3_focus_mode": "none",
        "point3_focus_center": 0.10,
        "point3_focus_temp": 10.0,
        "point3_focus_floor": 1.0,
        "point2_reliability_mode": "morph_gate",
        "point2_reliability_floor": 0.30,
        "point2_reliability_power": 1.0,
        "active_balance_mode": "uncertainty",
        "total_balance_mode": "uncertainty",
        "rise_balance_mode": "uncertainty",
        "rise_stage_mode": "soft",
        "rise_stage_center": 0.55,
        "rise_stage_temp": 10.0,
        "rise_progress_center": 0.55,
        "rise_progress_temp": 8.0,
        "rise_progress_mix": 0.35,
        "rise_stage_floor": 0.20,
        "rise_stage_combine": "mean",
        "rise_loss_type": "smooth_l1",
        "rise_loss_beta": 0.05,
        "thick_pred_obs_center": 0.26,
        "thick_pred_obs_temp": 8.0,
    },
    "p132_mean_point3_obsratio_asym_point2_active_rise_lite": {
        "rank": 0.08,
        "boundary": 0.06,
        "dyn": 0.20,
        "tau_total": 0.15,
        "tau_conc": 0.06,
        "tau_ecc": 0.06,
        "thick": 0.08,
        "thick_base": 0.00,
        "thick_active": 0.02,
        "thick_total": 0.00,
        "thick_rise": 0.02,
        "act": 0.04,
        "state": 0.12,
        "point3": 0.015,
        "prior": 0.02,
        "prior_sigma_f": 0.55,
        "prior_sigma_r": 0.45,
        "point3_a_floor": 0.10,
        "point3_obs_min": 0.05,
        "point3_obs_max": 3.00,
        "point3_obs_mode": "anchor_ratio",
        "point3_loss_beta": 0.05,
        "point3_stage_mode": "soft",
        "point3_stage_center": 0.52,
        "point3_stage_temp": 9.0,
        "point3_progress_center": 0.50,
        "point3_progress_temp": 8.0,
        "point3_progress_mix": 0.50,
        "point3_stage_floor": 0.12,
        "point3_use_mdf": False,
        "point3_mdf_lambda": 0.0,
        "point3_mdf_clip_low": 0.60,
        "point3_mdf_clip_high": 1.10,
        "point3_residual_mode": "upper_heavy",
        "point3_upper_weight": 1.35,
        "point3_lower_weight": 1.0,
        "point3_focus_mode": "none",
        "point3_focus_center": 0.10,
        "point3_focus_temp": 10.0,
        "point3_focus_floor": 1.0,
        "point2_reliability_mode": "morph_gate",
        "point2_reliability_floor": 0.40,
        "point2_reliability_power": 1.0,
        "active_balance_mode": "uncertainty",
        "total_balance_mode": "fixed",
        "rise_balance_mode": "uncertainty",
        "rise_stage_mode": "soft",
        "rise_stage_center": 0.55,
        "rise_stage_temp": 10.0,
        "rise_progress_center": 0.55,
        "rise_progress_temp": 8.0,
        "rise_progress_mix": 0.35,
        "rise_stage_floor": 0.20,
        "rise_stage_combine": "mean",
        "rise_loss_type": "smooth_l1",
        "rise_loss_beta": 0.05,
        "thick_pred_obs_center": 0.26,
        "thick_pred_obs_temp": 8.0,
    },
    "p132_mean_point3_obsratio_asym_point2_rise_only": {
        "rank": 0.08,
        "boundary": 0.06,
        "dyn": 0.20,
        "tau_total": 0.15,
        "tau_conc": 0.06,
        "tau_ecc": 0.06,
        "thick": 0.08,
        "thick_base": 0.00,
        "thick_active": 0.00,
        "thick_total": 0.00,
        "thick_rise": 0.03,
        "act": 0.04,
        "state": 0.12,
        "point3": 0.015,
        "prior": 0.02,
        "prior_sigma_f": 0.55,
        "prior_sigma_r": 0.45,
        "point3_a_floor": 0.10,
        "point3_obs_min": 0.05,
        "point3_obs_max": 3.00,
        "point3_obs_mode": "anchor_ratio",
        "point3_loss_beta": 0.05,
        "point3_stage_mode": "soft",
        "point3_stage_center": 0.52,
        "point3_stage_temp": 9.0,
        "point3_progress_center": 0.50,
        "point3_progress_temp": 8.0,
        "point3_progress_mix": 0.50,
        "point3_stage_floor": 0.12,
        "point3_use_mdf": False,
        "point3_mdf_lambda": 0.0,
        "point3_mdf_clip_low": 0.60,
        "point3_mdf_clip_high": 1.10,
        "point3_residual_mode": "upper_heavy",
        "point3_upper_weight": 1.35,
        "point3_lower_weight": 1.0,
        "point3_focus_mode": "none",
        "point3_focus_center": 0.10,
        "point3_focus_temp": 10.0,
        "point3_focus_floor": 1.0,
        "point2_reliability_mode": "morph_gate",
        "point2_reliability_floor": 0.45,
        "point2_reliability_power": 1.0,
        "active_balance_mode": "fixed",
        "total_balance_mode": "fixed",
        "rise_balance_mode": "uncertainty",
        "rise_stage_mode": "soft",
        "rise_stage_center": 0.55,
        "rise_stage_temp": 10.0,
        "rise_progress_center": 0.55,
        "rise_progress_temp": 8.0,
        "rise_progress_mix": 0.35,
        "rise_stage_floor": 0.20,
        "rise_stage_combine": "mean",
        "rise_loss_type": "smooth_l1",
        "rise_loss_beta": 0.05,
        "thick_pred_obs_center": 0.26,
        "thick_pred_obs_temp": 8.0,
    },
    "p132_mean_point3_obsratio_asym_point2_active_rise_lite_p3rel": {
        "rank": 0.08,
        "boundary": 0.06,
        "dyn": 0.20,
        "tau_total": 0.15,
        "tau_conc": 0.06,
        "tau_ecc": 0.06,
        "thick": 0.08,
        "thick_base": 0.00,
        "thick_active": 0.02,
        "thick_total": 0.00,
        "thick_rise": 0.02,
        "act": 0.04,
        "state": 0.12,
        "point3": 0.015,
        "prior": 0.02,
        "prior_sigma_f": 0.55,
        "prior_sigma_r": 0.45,
        "point3_a_floor": 0.10,
        "point3_obs_min": 0.05,
        "point3_obs_max": 3.00,
        "point3_obs_mode": "anchor_ratio",
        "point3_loss_beta": 0.05,
        "point3_stage_mode": "soft",
        "point3_stage_center": 0.52,
        "point3_stage_temp": 9.0,
        "point3_progress_center": 0.50,
        "point3_progress_temp": 8.0,
        "point3_progress_mix": 0.50,
        "point3_stage_floor": 0.12,
        "point3_use_mdf": False,
        "point3_mdf_lambda": 0.0,
        "point3_mdf_clip_low": 0.60,
        "point3_mdf_clip_high": 1.10,
        "point3_residual_mode": "upper_heavy",
        "point3_upper_weight": 1.35,
        "point3_lower_weight": 1.0,
        "point3_focus_mode": "none",
        "point3_focus_center": 0.10,
        "point3_focus_temp": 10.0,
        "point3_focus_floor": 1.0,
        "point3_reliability_mode": "morph_gate",
        "point3_reliability_floor": 0.30,
        "point3_reliability_power": 1.0,
        "point2_reliability_mode": "morph_gate",
        "point2_reliability_floor": 0.40,
        "point2_reliability_power": 1.0,
        "active_balance_mode": "uncertainty",
        "total_balance_mode": "fixed",
        "rise_balance_mode": "uncertainty",
        "rise_stage_mode": "soft",
        "rise_stage_center": 0.55,
        "rise_stage_temp": 10.0,
        "rise_progress_center": 0.55,
        "rise_progress_temp": 8.0,
        "rise_progress_mix": 0.35,
        "rise_stage_floor": 0.20,
        "rise_stage_combine": "mean",
        "rise_loss_type": "smooth_l1",
        "rise_loss_beta": 0.05,
        "thick_pred_obs_center": 0.26,
        "thick_pred_obs_temp": 8.0,
    },
    "p132_mean_point3_obsratio_asym_point2_contgate_p3rel": {
        "rank": 0.08,
        "boundary": 0.06,
        "dyn": 0.20,
        "tau_total": 0.15,
        "tau_conc": 0.06,
        "tau_ecc": 0.06,
        "thick": 0.08,
        "thick_base": 0.00,
        "thick_active": 0.02,
        "thick_total": 0.00,
        "thick_rise": 0.02,
        "act": 0.04,
        "state": 0.12,
        "point3": 0.015,
        "prior": 0.02,
        "prior_sigma_f": 0.55,
        "prior_sigma_r": 0.45,
        "point3_a_floor": 0.10,
        "point3_obs_min": 0.05,
        "point3_obs_max": 3.00,
        "point3_obs_mode": "anchor_ratio",
        "point3_loss_beta": 0.05,
        "point3_stage_mode": "soft",
        "point3_stage_center": 0.52,
        "point3_stage_temp": 9.0,
        "point3_progress_center": 0.50,
        "point3_progress_temp": 8.0,
        "point3_progress_mix": 0.50,
        "point3_stage_floor": 0.12,
        "point3_use_mdf": False,
        "point3_mdf_lambda": 0.0,
        "point3_mdf_clip_low": 0.60,
        "point3_mdf_clip_high": 1.10,
        "point3_residual_mode": "upper_heavy",
        "point3_upper_weight": 1.35,
        "point3_lower_weight": 1.0,
        "point3_focus_mode": "none",
        "point3_focus_center": 0.10,
        "point3_focus_temp": 10.0,
        "point3_focus_floor": 1.0,
        "point3_reliability_mode": "morph_gate",
        "point3_reliability_floor": 0.30,
        "point3_reliability_power": 1.0,
        "point2_reliability_mode": "morph_gate",
        "point2_reliability_floor": 0.40,
        "point2_reliability_power": 1.0,
        "active_balance_mode": "uncertainty",
        "total_balance_mode": "fixed",
        "rise_balance_mode": "uncertainty",
        "rise_stage_mode": "soft",
        "rise_stage_center": 0.55,
        "rise_stage_temp": 10.0,
        "rise_progress_center": 0.55,
        "rise_progress_temp": 8.0,
        "rise_progress_mix": 0.35,
        "rise_stage_floor": 0.20,
        "rise_stage_combine": "mean",
        "rise_loss_type": "smooth_l1",
        "rise_loss_beta": 0.05,
        "thick_pred_obs_center": 0.26,
        "thick_pred_obs_temp": 8.0,
        "thick_pred_gate_center": 0.68,
        "thick_pred_gate_temp": 8.0,
        "thick_pred_gate_mix": 0.58,
        "thick_pred_gate_floor": 0.06,
        "thick_path_floor": 0.12,
        "thick_pred_delta_scale": 0.55,
    },
    "p132_mean_point3_obsratio_asym_point2_contgate_p3rel_soft": {
        "rank": 0.08,
        "boundary": 0.06,
        "dyn": 0.20,
        "tau_total": 0.15,
        "tau_conc": 0.06,
        "tau_ecc": 0.06,
        "thick": 0.08,
        "thick_base": 0.00,
        "thick_active": 0.025,
        "thick_total": 0.00,
        "thick_rise": 0.02,
        "act": 0.04,
        "state": 0.12,
        "point3": 0.015,
        "prior": 0.02,
        "prior_sigma_f": 0.55,
        "prior_sigma_r": 0.45,
        "point3_a_floor": 0.10,
        "point3_obs_min": 0.05,
        "point3_obs_max": 3.00,
        "point3_obs_mode": "anchor_ratio",
        "point3_loss_beta": 0.05,
        "point3_stage_mode": "soft",
        "point3_stage_center": 0.52,
        "point3_stage_temp": 9.0,
        "point3_progress_center": 0.50,
        "point3_progress_temp": 8.0,
        "point3_progress_mix": 0.50,
        "point3_stage_floor": 0.12,
        "point3_use_mdf": False,
        "point3_mdf_lambda": 0.0,
        "point3_mdf_clip_low": 0.60,
        "point3_mdf_clip_high": 1.10,
        "point3_residual_mode": "upper_heavy",
        "point3_upper_weight": 1.35,
        "point3_lower_weight": 1.0,
        "point3_focus_mode": "none",
        "point3_focus_center": 0.10,
        "point3_focus_temp": 10.0,
        "point3_focus_floor": 1.0,
        "point3_reliability_mode": "morph_gate",
        "point3_reliability_floor": 0.35,
        "point3_reliability_power": 1.0,
        "point2_reliability_mode": "morph_gate",
        "point2_reliability_floor": 0.42,
        "point2_reliability_power": 1.0,
        "active_balance_mode": "uncertainty",
        "total_balance_mode": "fixed",
        "rise_balance_mode": "uncertainty",
        "rise_stage_mode": "soft",
        "rise_stage_center": 0.55,
        "rise_stage_temp": 10.0,
        "rise_progress_center": 0.55,
        "rise_progress_temp": 8.0,
        "rise_progress_mix": 0.35,
        "rise_stage_floor": 0.20,
        "rise_stage_combine": "mean",
        "rise_loss_type": "smooth_l1",
        "rise_loss_beta": 0.05,
        "thick_pred_obs_center": 0.25,
        "thick_pred_obs_temp": 7.0,
        "thick_pred_gate_center": 0.64,
        "thick_pred_gate_temp": 7.0,
        "thick_pred_gate_mix": 0.65,
        "thick_pred_gate_floor": 0.08,
        "thick_path_floor": 0.16,
        "thick_pred_delta_scale": 0.40,
    },
    "p132_mean_point3_obsratio_asym_point2_contgate_p3rel_morph": {
        "rank": 0.08,
        "boundary": 0.06,
        "dyn": 0.20,
        "tau_total": 0.15,
        "tau_conc": 0.06,
        "tau_ecc": 0.06,
        "thick": 0.08,
        "thick_base": 0.00,
        "thick_active": 0.025,
        "thick_total": 0.00,
        "thick_rise": 0.025,
        "act": 0.04,
        "state": 0.12,
        "point3": 0.015,
        "prior": 0.02,
        "prior_sigma_f": 0.55,
        "prior_sigma_r": 0.45,
        "point3_a_floor": 0.10,
        "point3_obs_min": 0.05,
        "point3_obs_max": 3.00,
        "point3_obs_mode": "anchor_ratio",
        "point3_loss_beta": 0.05,
        "point3_stage_mode": "soft",
        "point3_stage_center": 0.52,
        "point3_stage_temp": 9.0,
        "point3_progress_center": 0.50,
        "point3_progress_temp": 8.0,
        "point3_progress_mix": 0.50,
        "point3_stage_floor": 0.12,
        "point3_use_mdf": False,
        "point3_mdf_lambda": 0.0,
        "point3_mdf_clip_low": 0.60,
        "point3_mdf_clip_high": 1.10,
        "point3_residual_mode": "upper_heavy",
        "point3_upper_weight": 1.35,
        "point3_lower_weight": 1.0,
        "point3_focus_mode": "none",
        "point3_focus_center": 0.10,
        "point3_focus_temp": 10.0,
        "point3_focus_floor": 1.0,
        "point3_reliability_mode": "morph_gate",
        "point3_reliability_floor": 0.35,
        "point3_reliability_power": 1.0,
        "point2_reliability_mode": "morph_gate",
        "point2_reliability_floor": 0.45,
        "point2_reliability_power": 1.1,
        "active_balance_mode": "uncertainty",
        "total_balance_mode": "fixed",
        "rise_balance_mode": "uncertainty",
        "rise_stage_mode": "soft",
        "rise_stage_center": 0.54,
        "rise_stage_temp": 10.0,
        "rise_progress_center": 0.54,
        "rise_progress_temp": 8.0,
        "rise_progress_mix": 0.40,
        "rise_stage_floor": 0.22,
        "rise_stage_combine": "mean",
        "rise_loss_type": "smooth_l1",
        "rise_loss_beta": 0.05,
        "thick_pred_obs_center": 0.24,
        "thick_pred_obs_temp": 7.0,
        "thick_pred_gate_center": 0.62,
        "thick_pred_gate_temp": 7.0,
        "thick_pred_gate_mix": 0.72,
        "thick_pred_gate_floor": 0.10,
        "thick_path_floor": 0.18,
        "thick_pred_delta_scale": 0.35,
    },
    "p132_mean_point3_obsratio_asym_point2_resgate_p3rel": {
        "rank": 0.08,
        "boundary": 0.06,
        "dyn": 0.20,
        "tau_total": 0.15,
        "tau_conc": 0.06,
        "tau_ecc": 0.06,
        "thick": 0.08,
        "thick_base": 0.00,
        "thick_active": 0.02,
        "thick_total": 0.00,
        "thick_rise": 0.02,
        "act": 0.04,
        "state": 0.12,
        "point3": 0.015,
        "prior": 0.02,
        "prior_sigma_f": 0.55,
        "prior_sigma_r": 0.45,
        "point3_a_floor": 0.10,
        "point3_obs_min": 0.05,
        "point3_obs_max": 3.00,
        "point3_obs_mode": "anchor_ratio",
        "point3_loss_beta": 0.05,
        "point3_stage_mode": "soft",
        "point3_stage_center": 0.52,
        "point3_stage_temp": 9.0,
        "point3_progress_center": 0.50,
        "point3_progress_temp": 8.0,
        "point3_progress_mix": 0.50,
        "point3_stage_floor": 0.12,
        "point3_use_mdf": False,
        "point3_mdf_lambda": 0.0,
        "point3_mdf_clip_low": 0.60,
        "point3_mdf_clip_high": 1.10,
        "point3_residual_mode": "upper_heavy",
        "point3_upper_weight": 1.35,
        "point3_lower_weight": 1.0,
        "point3_focus_mode": "none",
        "point3_focus_center": 0.10,
        "point3_focus_temp": 10.0,
        "point3_focus_floor": 1.0,
        "point3_reliability_mode": "morph_gate",
        "point3_reliability_floor": 0.30,
        "point3_reliability_power": 1.0,
        "point2_reliability_mode": "morph_gate",
        "point2_reliability_floor": 0.40,
        "point2_reliability_power": 1.0,
        "active_balance_mode": "uncertainty",
        "total_balance_mode": "fixed",
        "rise_balance_mode": "uncertainty",
        "rise_stage_mode": "soft",
        "rise_stage_center": 0.55,
        "rise_stage_temp": 10.0,
        "rise_progress_center": 0.55,
        "rise_progress_temp": 8.0,
        "rise_progress_mix": 0.35,
        "rise_stage_floor": 0.20,
        "rise_stage_combine": "mean",
        "rise_loss_type": "smooth_l1",
        "rise_loss_beta": 0.05,
        "thick_pred_obs_center": 0.26,
        "thick_pred_obs_temp": 8.0,
        "thick_pred_gate_center": 0.66,
        "thick_pred_gate_temp": 8.0,
        "thick_pred_gate_mix": 0.60,
        "thick_pred_gate_floor": 0.06,
        "thick_pred_delta_scale": 0.28,
        "thick_gate_mode": "residual_only",
    },
    "p132_mean_point3_obsratio_asym_point2_resgate_p3rel_morph": {
        "rank": 0.08,
        "boundary": 0.06,
        "dyn": 0.20,
        "tau_total": 0.15,
        "tau_conc": 0.06,
        "tau_ecc": 0.06,
        "thick": 0.08,
        "thick_base": 0.00,
        "thick_active": 0.025,
        "thick_total": 0.00,
        "thick_rise": 0.025,
        "act": 0.04,
        "state": 0.12,
        "point3": 0.015,
        "prior": 0.02,
        "prior_sigma_f": 0.55,
        "prior_sigma_r": 0.45,
        "point3_a_floor": 0.10,
        "point3_obs_min": 0.05,
        "point3_obs_max": 3.00,
        "point3_obs_mode": "anchor_ratio",
        "point3_loss_beta": 0.05,
        "point3_stage_mode": "soft",
        "point3_stage_center": 0.52,
        "point3_stage_temp": 9.0,
        "point3_progress_center": 0.50,
        "point3_progress_temp": 8.0,
        "point3_progress_mix": 0.50,
        "point3_stage_floor": 0.12,
        "point3_use_mdf": False,
        "point3_mdf_lambda": 0.0,
        "point3_mdf_clip_low": 0.60,
        "point3_mdf_clip_high": 1.10,
        "point3_residual_mode": "upper_heavy",
        "point3_upper_weight": 1.35,
        "point3_lower_weight": 1.0,
        "point3_focus_mode": "none",
        "point3_focus_center": 0.10,
        "point3_focus_temp": 10.0,
        "point3_focus_floor": 1.0,
        "point3_reliability_mode": "morph_gate",
        "point3_reliability_floor": 0.35,
        "point3_reliability_power": 1.0,
        "point2_reliability_mode": "morph_gate",
        "point2_reliability_floor": 0.45,
        "point2_reliability_power": 1.1,
        "active_balance_mode": "uncertainty",
        "total_balance_mode": "fixed",
        "rise_balance_mode": "uncertainty",
        "rise_stage_mode": "soft",
        "rise_stage_center": 0.54,
        "rise_stage_temp": 10.0,
        "rise_progress_center": 0.54,
        "rise_progress_temp": 8.0,
        "rise_progress_mix": 0.40,
        "rise_stage_floor": 0.22,
        "rise_stage_combine": "mean",
        "rise_loss_type": "smooth_l1",
        "rise_loss_beta": 0.05,
        "thick_pred_obs_center": 0.24,
        "thick_pred_obs_temp": 7.0,
        "thick_pred_gate_center": 0.62,
        "thick_pred_gate_temp": 7.0,
        "thick_pred_gate_mix": 0.72,
        "thick_pred_gate_floor": 0.08,
        "thick_pred_delta_scale": 0.24,
        "thick_gate_mode": "residual_only",
    },
    "p132_mean_point3_obsratio_asym_point2_resgate_p3rel_lite": {
        "rank": 0.08,
        "boundary": 0.06,
        "dyn": 0.20,
        "tau_total": 0.15,
        "tau_conc": 0.06,
        "tau_ecc": 0.06,
        "thick": 0.08,
        "thick_base": 0.00,
        "thick_active": 0.02,
        "thick_total": 0.00,
        "thick_rise": 0.02,
        "act": 0.04,
        "state": 0.12,
        "point3": 0.015,
        "prior": 0.02,
        "prior_sigma_f": 0.55,
        "prior_sigma_r": 0.45,
        "point3_a_floor": 0.10,
        "point3_obs_min": 0.05,
        "point3_obs_max": 3.00,
        "point3_obs_mode": "anchor_ratio",
        "point3_loss_beta": 0.05,
        "point3_stage_mode": "soft",
        "point3_stage_center": 0.52,
        "point3_stage_temp": 9.0,
        "point3_progress_center": 0.50,
        "point3_progress_temp": 8.0,
        "point3_progress_mix": 0.50,
        "point3_stage_floor": 0.12,
        "point3_use_mdf": False,
        "point3_mdf_lambda": 0.0,
        "point3_mdf_clip_low": 0.60,
        "point3_mdf_clip_high": 1.10,
        "point3_residual_mode": "upper_heavy",
        "point3_upper_weight": 1.35,
        "point3_lower_weight": 1.0,
        "point3_focus_mode": "none",
        "point3_focus_center": 0.10,
        "point3_focus_temp": 10.0,
        "point3_focus_floor": 1.0,
        "point3_reliability_mode": "morph_gate",
        "point3_reliability_floor": 0.30,
        "point3_reliability_power": 1.0,
        "point2_reliability_mode": "morph_gate",
        "point2_reliability_floor": 0.40,
        "point2_reliability_power": 1.0,
        "active_balance_mode": "uncertainty",
        "total_balance_mode": "fixed",
        "rise_balance_mode": "uncertainty",
        "rise_stage_mode": "soft",
        "rise_stage_center": 0.55,
        "rise_stage_temp": 10.0,
        "rise_progress_center": 0.55,
        "rise_progress_temp": 8.0,
        "rise_progress_mix": 0.35,
        "rise_stage_floor": 0.20,
        "rise_stage_combine": "mean",
        "rise_loss_type": "smooth_l1",
        "rise_loss_beta": 0.05,
        "thick_pred_obs_center": 0.27,
        "thick_pred_obs_temp": 8.0,
        "thick_pred_gate_center": 0.68,
        "thick_pred_gate_temp": 8.0,
        "thick_pred_gate_mix": 0.55,
        "thick_pred_gate_floor": 0.04,
        "thick_pred_delta_scale": 0.16,
        "thick_gate_mode": "residual_only",
    },
    "p132_mean_point3_obsratio_asym_point2_confres_p3rel": {
        "rank": 0.08,
        "boundary": 0.06,
        "dyn": 0.20,
        "tau_total": 0.15,
        "tau_conc": 0.06,
        "tau_ecc": 0.06,
        "thick": 0.08,
        "thick_base": 0.00,
        "thick_active": 0.02,
        "thick_total": 0.00,
        "thick_rise": 0.02,
        "act": 0.04,
        "state": 0.12,
        "point3": 0.015,
        "prior": 0.02,
        "prior_sigma_f": 0.55,
        "prior_sigma_r": 0.45,
        "point3_a_floor": 0.10,
        "point3_obs_min": 0.05,
        "point3_obs_max": 3.00,
        "point3_obs_mode": "anchor_ratio",
        "point3_loss_beta": 0.05,
        "point3_stage_mode": "soft",
        "point3_stage_center": 0.52,
        "point3_stage_temp": 9.0,
        "point3_progress_center": 0.50,
        "point3_progress_temp": 8.0,
        "point3_progress_mix": 0.50,
        "point3_stage_floor": 0.12,
        "point3_use_mdf": False,
        "point3_mdf_lambda": 0.0,
        "point3_mdf_clip_low": 0.60,
        "point3_mdf_clip_high": 1.10,
        "point3_residual_mode": "upper_heavy",
        "point3_upper_weight": 1.35,
        "point3_lower_weight": 1.0,
        "point3_focus_mode": "none",
        "point3_focus_center": 0.10,
        "point3_focus_temp": 10.0,
        "point3_focus_floor": 1.0,
        "point3_reliability_mode": "confidence_gate",
        "point3_reliability_floor": 0.30,
        "point3_reliability_power": 1.0,
        "point2_reliability_mode": "confidence_gate",
        "point2_reliability_floor": 0.40,
        "point2_reliability_power": 1.0,
        "active_balance_mode": "uncertainty",
        "total_balance_mode": "fixed",
        "rise_balance_mode": "uncertainty",
        "rise_stage_mode": "soft",
        "rise_stage_center": 0.55,
        "rise_stage_temp": 10.0,
        "rise_progress_center": 0.55,
        "rise_progress_temp": 8.0,
        "rise_progress_mix": 0.35,
        "rise_stage_floor": 0.20,
        "rise_stage_combine": "mean",
        "rise_loss_type": "smooth_l1",
        "rise_loss_beta": 0.05,
        "thick_pred_obs_center": 0.26,
        "thick_pred_obs_temp": 8.0,
        "thick_pred_gate_center": 0.66,
        "thick_pred_gate_temp": 8.0,
        "thick_pred_gate_mix": 0.55,
        "thick_pred_gate_floor": 0.05,
        "thick_pred_delta_scale": 0.18,
        "thick_gate_mode": "residual_only",
        "thick_gate_signal_mode": "confidence",
        "thick_confidence_floor": 0.12,
        "thick_confidence_mix": 0.65,
        "thick_confidence_agree_temp": 4.0,
    },
    "p132_mean_point3_obsratio_asym_point2_confres_hybrid_p3rel": {
        "rank": 0.08,
        "boundary": 0.06,
        "dyn": 0.20,
        "tau_total": 0.15,
        "tau_conc": 0.06,
        "tau_ecc": 0.06,
        "thick": 0.08,
        "thick_base": 0.00,
        "thick_active": 0.02,
        "thick_total": 0.00,
        "thick_rise": 0.02,
        "act": 0.04,
        "state": 0.12,
        "point3": 0.015,
        "prior": 0.02,
        "prior_sigma_f": 0.55,
        "prior_sigma_r": 0.45,
        "point3_a_floor": 0.10,
        "point3_obs_min": 0.05,
        "point3_obs_max": 3.00,
        "point3_obs_mode": "anchor_ratio",
        "point3_loss_beta": 0.05,
        "point3_stage_mode": "soft",
        "point3_stage_center": 0.52,
        "point3_stage_temp": 9.0,
        "point3_progress_center": 0.50,
        "point3_progress_temp": 8.0,
        "point3_progress_mix": 0.50,
        "point3_stage_floor": 0.12,
        "point3_use_mdf": False,
        "point3_mdf_lambda": 0.0,
        "point3_mdf_clip_low": 0.60,
        "point3_mdf_clip_high": 1.10,
        "point3_residual_mode": "upper_heavy",
        "point3_upper_weight": 1.35,
        "point3_lower_weight": 1.0,
        "point3_focus_mode": "none",
        "point3_focus_center": 0.10,
        "point3_focus_temp": 10.0,
        "point3_focus_floor": 1.0,
        "point3_reliability_mode": "confidence_gate",
        "point3_reliability_floor": 0.30,
        "point3_reliability_power": 1.0,
        "point2_reliability_mode": "confidence_gate",
        "point2_reliability_floor": 0.40,
        "point2_reliability_power": 1.0,
        "active_balance_mode": "uncertainty",
        "total_balance_mode": "fixed",
        "rise_balance_mode": "uncertainty",
        "rise_stage_mode": "soft",
        "rise_stage_center": 0.55,
        "rise_stage_temp": 10.0,
        "rise_progress_center": 0.55,
        "rise_progress_temp": 8.0,
        "rise_progress_mix": 0.35,
        "rise_stage_floor": 0.20,
        "rise_stage_combine": "mean",
        "rise_loss_type": "smooth_l1",
        "rise_loss_beta": 0.05,
        "thick_pred_obs_center": 0.26,
        "thick_pred_obs_temp": 8.0,
        "thick_pred_gate_center": 0.66,
        "thick_pred_gate_temp": 8.0,
        "thick_pred_gate_mix": 0.55,
        "thick_pred_gate_floor": 0.05,
        "thick_pred_delta_scale": 0.16,
        "thick_gate_mode": "residual_only",
        "thick_gate_signal_mode": "hybrid",
        "thick_confidence_floor": 0.12,
        "thick_confidence_mix": 0.55,
        "thick_confidence_agree_temp": 4.0,
    },
    "p132_mean_point3_obsratio_asym_point2_confres_lite_p3rel": {
        "rank": 0.08,
        "boundary": 0.06,
        "dyn": 0.20,
        "tau_total": 0.15,
        "tau_conc": 0.06,
        "tau_ecc": 0.06,
        "thick": 0.08,
        "thick_base": 0.00,
        "thick_active": 0.02,
        "thick_total": 0.00,
        "thick_rise": 0.02,
        "act": 0.04,
        "state": 0.12,
        "point3": 0.015,
        "prior": 0.02,
        "prior_sigma_f": 0.55,
        "prior_sigma_r": 0.45,
        "point3_a_floor": 0.10,
        "point3_obs_min": 0.05,
        "point3_obs_max": 3.00,
        "point3_obs_mode": "anchor_ratio",
        "point3_loss_beta": 0.05,
        "point3_stage_mode": "soft",
        "point3_stage_center": 0.52,
        "point3_stage_temp": 9.0,
        "point3_progress_center": 0.50,
        "point3_progress_temp": 8.0,
        "point3_progress_mix": 0.50,
        "point3_stage_floor": 0.12,
        "point3_use_mdf": False,
        "point3_mdf_lambda": 0.0,
        "point3_mdf_clip_low": 0.60,
        "point3_mdf_clip_high": 1.10,
        "point3_residual_mode": "upper_heavy",
        "point3_upper_weight": 1.35,
        "point3_lower_weight": 1.0,
        "point3_focus_mode": "none",
        "point3_focus_center": 0.10,
        "point3_focus_temp": 10.0,
        "point3_focus_floor": 1.0,
        "point3_reliability_mode": "confidence_gate",
        "point3_reliability_floor": 0.30,
        "point3_reliability_power": 1.0,
        "point2_reliability_mode": "confidence_gate",
        "point2_reliability_floor": 0.42,
        "point2_reliability_power": 1.0,
        "active_balance_mode": "uncertainty",
        "total_balance_mode": "fixed",
        "rise_balance_mode": "uncertainty",
        "rise_stage_mode": "soft",
        "rise_stage_center": 0.55,
        "rise_stage_temp": 10.0,
        "rise_progress_center": 0.55,
        "rise_progress_temp": 8.0,
        "rise_progress_mix": 0.35,
        "rise_stage_floor": 0.20,
        "rise_stage_combine": "mean",
        "rise_loss_type": "smooth_l1",
        "rise_loss_beta": 0.05,
        "thick_pred_obs_center": 0.27,
        "thick_pred_obs_temp": 8.0,
        "thick_pred_gate_center": 0.68,
        "thick_pred_gate_temp": 8.0,
        "thick_pred_gate_mix": 0.50,
        "thick_pred_gate_floor": 0.04,
        "thick_pred_delta_scale": 0.12,
        "thick_gate_mode": "residual_only",
        "thick_gate_signal_mode": "confidence",
        "thick_confidence_floor": 0.10,
        "thick_confidence_mix": 0.70,
        "thick_confidence_agree_temp": 4.5,
    },
    "p132_mean_point3_obsratio_asym_point2_confassist_p3rel": {
        "rank": 0.08,
        "boundary": 0.06,
        "dyn": 0.20,
        "tau_total": 0.15,
        "tau_conc": 0.06,
        "tau_ecc": 0.06,
        "thick": 0.08,
        "thick_base": 0.00,
        "thick_active": 0.02,
        "thick_total": 0.00,
        "thick_rise": 0.02,
        "act": 0.04,
        "state": 0.12,
        "point3": 0.015,
        "prior": 0.02,
        "prior_sigma_f": 0.55,
        "prior_sigma_r": 0.45,
        "point3_a_floor": 0.10,
        "point3_obs_min": 0.05,
        "point3_obs_max": 3.00,
        "point3_obs_mode": "anchor_ratio",
        "point3_loss_beta": 0.05,
        "point3_stage_mode": "soft",
        "point3_stage_center": 0.52,
        "point3_stage_temp": 9.0,
        "point3_progress_center": 0.50,
        "point3_progress_temp": 8.0,
        "point3_progress_mix": 0.50,
        "point3_stage_floor": 0.12,
        "point3_use_mdf": False,
        "point3_mdf_lambda": 0.0,
        "point3_mdf_clip_low": 0.60,
        "point3_mdf_clip_high": 1.10,
        "point3_residual_mode": "upper_heavy",
        "point3_upper_weight": 1.35,
        "point3_lower_weight": 1.0,
        "point3_focus_mode": "none",
        "point3_focus_center": 0.10,
        "point3_focus_temp": 10.0,
        "point3_focus_floor": 1.0,
        "point3_reliability_mode": "morph_gate",
        "point3_reliability_floor": 0.30,
        "point3_reliability_power": 1.0,
        "point2_reliability_mode": "morph_gate",
        "point2_reliability_floor": 0.40,
        "point2_reliability_power": 1.0,
        "active_balance_mode": "uncertainty",
        "total_balance_mode": "fixed",
        "rise_balance_mode": "uncertainty",
        "rise_stage_mode": "soft",
        "rise_stage_center": 0.55,
        "rise_stage_temp": 10.0,
        "rise_progress_center": 0.55,
        "rise_progress_temp": 8.0,
        "rise_progress_mix": 0.35,
        "rise_stage_floor": 0.20,
        "rise_stage_combine": "mean",
        "rise_loss_type": "smooth_l1",
        "rise_loss_beta": 0.05,
        "thick_pred_obs_center": 0.26,
        "thick_pred_obs_temp": 8.0,
        "thick_pred_gate_center": 0.66,
        "thick_pred_gate_temp": 8.0,
        "thick_pred_gate_mix": 0.55,
        "thick_pred_gate_floor": 0.05,
        "thick_pred_delta_scale": 0.16,
        "thick_gate_mode": "residual_only",
        "thick_gate_signal_mode": "hybrid",
        "thick_confidence_floor": 0.10,
        "thick_confidence_mix": 0.25,
        "thick_confidence_agree_temp": 4.0,
    },
    "p132_mean_point3_obsratio_asym_point2_confassist_lite_p3rel": {
        "rank": 0.08,
        "boundary": 0.06,
        "dyn": 0.20,
        "tau_total": 0.15,
        "tau_conc": 0.06,
        "tau_ecc": 0.06,
        "thick": 0.08,
        "thick_base": 0.00,
        "thick_active": 0.02,
        "thick_total": 0.00,
        "thick_rise": 0.02,
        "act": 0.04,
        "state": 0.12,
        "point3": 0.015,
        "prior": 0.02,
        "prior_sigma_f": 0.55,
        "prior_sigma_r": 0.45,
        "point3_a_floor": 0.10,
        "point3_obs_min": 0.05,
        "point3_obs_max": 3.00,
        "point3_obs_mode": "anchor_ratio",
        "point3_loss_beta": 0.05,
        "point3_stage_mode": "soft",
        "point3_stage_center": 0.52,
        "point3_stage_temp": 9.0,
        "point3_progress_center": 0.50,
        "point3_progress_temp": 8.0,
        "point3_progress_mix": 0.50,
        "point3_stage_floor": 0.12,
        "point3_use_mdf": False,
        "point3_mdf_lambda": 0.0,
        "point3_mdf_clip_low": 0.60,
        "point3_mdf_clip_high": 1.10,
        "point3_residual_mode": "upper_heavy",
        "point3_upper_weight": 1.35,
        "point3_lower_weight": 1.0,
        "point3_focus_mode": "none",
        "point3_focus_center": 0.10,
        "point3_focus_temp": 10.0,
        "point3_focus_floor": 1.0,
        "point3_reliability_mode": "morph_gate",
        "point3_reliability_floor": 0.30,
        "point3_reliability_power": 1.0,
        "point2_reliability_mode": "morph_gate",
        "point2_reliability_floor": 0.40,
        "point2_reliability_power": 1.0,
        "active_balance_mode": "uncertainty",
        "total_balance_mode": "fixed",
        "rise_balance_mode": "uncertainty",
        "rise_stage_mode": "soft",
        "rise_stage_center": 0.55,
        "rise_stage_temp": 10.0,
        "rise_progress_center": 0.55,
        "rise_progress_temp": 8.0,
        "rise_progress_mix": 0.35,
        "rise_stage_floor": 0.20,
        "rise_stage_combine": "mean",
        "rise_loss_type": "smooth_l1",
        "rise_loss_beta": 0.05,
        "thick_pred_obs_center": 0.26,
        "thick_pred_obs_temp": 8.0,
        "thick_pred_gate_center": 0.68,
        "thick_pred_gate_temp": 8.0,
        "thick_pred_gate_mix": 0.50,
        "thick_pred_gate_floor": 0.04,
        "thick_pred_delta_scale": 0.12,
        "thick_gate_mode": "residual_only",
        "thick_gate_signal_mode": "hybrid",
        "thick_confidence_floor": 0.10,
        "thick_confidence_mix": 0.20,
        "thick_confidence_agree_temp": 4.0,
    },
    "p132_mean_point3_obsratio_asym_point2_dynmod_p3rel": {
        "rank": 0.08,
        "boundary": 0.06,
        "dyn": 0.20,
        "tau_total": 0.15,
        "tau_conc": 0.06,
        "tau_ecc": 0.06,
        "thick": 0.08,
        "thick_base": 0.00,
        "thick_active": 0.02,
        "thick_total": 0.00,
        "thick_rise": 0.02,
        "act": 0.04,
        "state": 0.12,
        "point3": 0.015,
        "prior": 0.02,
        "prior_sigma_f": 0.55,
        "prior_sigma_r": 0.45,
        "point3_a_floor": 0.10,
        "point3_obs_min": 0.05,
        "point3_obs_max": 3.00,
        "point3_obs_mode": "anchor_ratio",
        "point3_loss_beta": 0.05,
        "point3_stage_mode": "soft",
        "point3_stage_center": 0.52,
        "point3_stage_temp": 9.0,
        "point3_progress_center": 0.50,
        "point3_progress_temp": 8.0,
        "point3_progress_mix": 0.50,
        "point3_stage_floor": 0.12,
        "point3_use_mdf": False,
        "point3_mdf_lambda": 0.0,
        "point3_mdf_clip_low": 0.60,
        "point3_mdf_clip_high": 1.10,
        "point3_residual_mode": "upper_heavy",
        "point3_upper_weight": 1.35,
        "point3_lower_weight": 1.0,
        "point3_focus_mode": "none",
        "point3_focus_center": 0.10,
        "point3_focus_temp": 10.0,
        "point3_focus_floor": 1.0,
        "point3_reliability_mode": "morph_gate",
        "point3_reliability_floor": 0.30,
        "point3_reliability_power": 1.0,
        "point2_reliability_mode": "morph_gate",
        "point2_reliability_floor": 0.40,
        "point2_reliability_power": 1.0,
        "active_balance_mode": "uncertainty",
        "total_balance_mode": "fixed",
        "rise_balance_mode": "uncertainty",
        "rise_stage_mode": "soft",
        "rise_stage_center": 0.55,
        "rise_stage_temp": 10.0,
        "rise_progress_center": 0.55,
        "rise_progress_temp": 8.0,
        "rise_progress_mix": 0.35,
        "rise_stage_floor": 0.20,
        "rise_stage_combine": "mean",
        "rise_loss_type": "smooth_l1",
        "rise_loss_beta": 0.05,
        "thick_pred_obs_center": 0.26,
        "thick_pred_obs_temp": 8.0,
        "thick_dyn_mode": "drive",
        "thick_dyn_base_w": 0.35,
        "thick_dyn_active_w": 0.20,
        "thick_dyn_rise_w": 0.35,
        "thick_dyn_shift_w": 0.10,
        "thick_dyn_gate_mix": 0.35,
        "thick_dyn_gate_floor": 0.08,
        "thick_dyn_f_gain": 0.28,
        "thick_dyn_r_gain": 0.18,
        "thick_dyn_r_floor": 0.65,
    },
    "p132_mean_point3_obsratio_asym_point2_dynmod_lite_p3rel": {
        "rank": 0.08,
        "boundary": 0.06,
        "dyn": 0.20,
        "tau_total": 0.15,
        "tau_conc": 0.06,
        "tau_ecc": 0.06,
        "thick": 0.08,
        "thick_base": 0.00,
        "thick_active": 0.02,
        "thick_total": 0.00,
        "thick_rise": 0.02,
        "act": 0.04,
        "state": 0.12,
        "point3": 0.015,
        "prior": 0.02,
        "prior_sigma_f": 0.55,
        "prior_sigma_r": 0.45,
        "point3_a_floor": 0.10,
        "point3_obs_min": 0.05,
        "point3_obs_max": 3.00,
        "point3_obs_mode": "anchor_ratio",
        "point3_loss_beta": 0.05,
        "point3_stage_mode": "soft",
        "point3_stage_center": 0.52,
        "point3_stage_temp": 9.0,
        "point3_progress_center": 0.50,
        "point3_progress_temp": 8.0,
        "point3_progress_mix": 0.50,
        "point3_stage_floor": 0.12,
        "point3_use_mdf": False,
        "point3_mdf_lambda": 0.0,
        "point3_mdf_clip_low": 0.60,
        "point3_mdf_clip_high": 1.10,
        "point3_residual_mode": "upper_heavy",
        "point3_upper_weight": 1.35,
        "point3_lower_weight": 1.0,
        "point3_focus_mode": "none",
        "point3_focus_center": 0.10,
        "point3_focus_temp": 10.0,
        "point3_focus_floor": 1.0,
        "point3_reliability_mode": "morph_gate",
        "point3_reliability_floor": 0.30,
        "point3_reliability_power": 1.0,
        "point2_reliability_mode": "morph_gate",
        "point2_reliability_floor": 0.40,
        "point2_reliability_power": 1.0,
        "active_balance_mode": "uncertainty",
        "total_balance_mode": "fixed",
        "rise_balance_mode": "uncertainty",
        "rise_stage_mode": "soft",
        "rise_stage_center": 0.55,
        "rise_stage_temp": 10.0,
        "rise_progress_center": 0.55,
        "rise_progress_temp": 8.0,
        "rise_progress_mix": 0.35,
        "rise_stage_floor": 0.20,
        "rise_stage_combine": "mean",
        "rise_loss_type": "smooth_l1",
        "rise_loss_beta": 0.05,
        "thick_pred_obs_center": 0.26,
        "thick_pred_obs_temp": 8.0,
        "thick_dyn_mode": "drive",
        "thick_dyn_base_w": 0.35,
        "thick_dyn_active_w": 0.20,
        "thick_dyn_rise_w": 0.35,
        "thick_dyn_shift_w": 0.10,
        "thick_dyn_gate_mix": 0.25,
        "thick_dyn_gate_floor": 0.05,
        "thick_dyn_f_gain": 0.18,
        "thick_dyn_r_gain": 0.10,
        "thick_dyn_r_floor": 0.72,
    },
    "p132_mean_point3_obsratio_asym_point2_dynmod_shift_p3rel": {
        "rank": 0.08,
        "boundary": 0.06,
        "dyn": 0.20,
        "tau_total": 0.15,
        "tau_conc": 0.06,
        "tau_ecc": 0.06,
        "thick": 0.08,
        "thick_base": 0.00,
        "thick_active": 0.02,
        "thick_total": 0.00,
        "thick_rise": 0.02,
        "act": 0.04,
        "state": 0.12,
        "point3": 0.015,
        "prior": 0.02,
        "prior_sigma_f": 0.55,
        "prior_sigma_r": 0.45,
        "point3_a_floor": 0.10,
        "point3_obs_min": 0.05,
        "point3_obs_max": 3.00,
        "point3_obs_mode": "anchor_ratio",
        "point3_loss_beta": 0.05,
        "point3_stage_mode": "soft",
        "point3_stage_center": 0.52,
        "point3_stage_temp": 9.0,
        "point3_progress_center": 0.50,
        "point3_progress_temp": 8.0,
        "point3_progress_mix": 0.50,
        "point3_stage_floor": 0.12,
        "point3_use_mdf": False,
        "point3_mdf_lambda": 0.0,
        "point3_mdf_clip_low": 0.60,
        "point3_mdf_clip_high": 1.10,
        "point3_residual_mode": "upper_heavy",
        "point3_upper_weight": 1.35,
        "point3_lower_weight": 1.0,
        "point3_focus_mode": "none",
        "point3_focus_center": 0.10,
        "point3_focus_temp": 10.0,
        "point3_focus_floor": 1.0,
        "point3_reliability_mode": "morph_gate",
        "point3_reliability_floor": 0.30,
        "point3_reliability_power": 1.0,
        "point2_reliability_mode": "morph_gate",
        "point2_reliability_floor": 0.40,
        "point2_reliability_power": 1.0,
        "active_balance_mode": "uncertainty",
        "total_balance_mode": "fixed",
        "rise_balance_mode": "uncertainty",
        "rise_stage_mode": "soft",
        "rise_stage_center": 0.55,
        "rise_stage_temp": 10.0,
        "rise_progress_center": 0.55,
        "rise_progress_temp": 8.0,
        "rise_progress_mix": 0.35,
        "rise_stage_floor": 0.20,
        "rise_stage_combine": "mean",
        "rise_loss_type": "smooth_l1",
        "rise_loss_beta": 0.05,
        "thick_pred_obs_center": 0.26,
        "thick_pred_obs_temp": 8.0,
        "thick_dyn_mode": "drive",
        "thick_dyn_base_w": 0.25,
        "thick_dyn_active_w": 0.15,
        "thick_dyn_rise_w": 0.30,
        "thick_dyn_shift_w": 0.30,
        "thick_dyn_gate_mix": 0.45,
        "thick_dyn_gate_floor": 0.10,
        "thick_dyn_f_gain": 0.24,
        "thick_dyn_r_gain": 0.14,
        "thick_dyn_r_floor": 0.68,
    },
    "p132_mean_point3_obsratio_asym_point2_supportgen_p3rel": {
        "rank": 0.08,
        "boundary": 0.06,
        "dyn": 0.20,
        "tau_total": 0.15,
        "tau_conc": 0.06,
        "tau_ecc": 0.06,
        "thick": 0.08,
        "thick_base": 0.00,
        "thick_active": 0.02,
        "thick_total": 0.00,
        "thick_rise": 0.02,
        "act": 0.04,
        "state": 0.12,
        "point3": 0.015,
        "prior": 0.02,
        "prior_sigma_f": 0.55,
        "prior_sigma_r": 0.45,
        "point3_a_floor": 0.10,
        "point3_obs_min": 0.05,
        "point3_obs_max": 3.00,
        "point3_obs_mode": "anchor_ratio",
        "point3_loss_beta": 0.05,
        "point3_stage_mode": "soft",
        "point3_stage_center": 0.52,
        "point3_stage_temp": 9.0,
        "point3_progress_center": 0.50,
        "point3_progress_temp": 8.0,
        "point3_progress_mix": 0.50,
        "point3_stage_floor": 0.12,
        "point3_use_mdf": False,
        "point3_mdf_lambda": 0.0,
        "point3_mdf_clip_low": 0.60,
        "point3_mdf_clip_high": 1.10,
        "point3_residual_mode": "upper_heavy",
        "point3_upper_weight": 1.35,
        "point3_lower_weight": 1.0,
        "point3_focus_mode": "none",
        "point3_focus_center": 0.10,
        "point3_focus_temp": 10.0,
        "point3_focus_floor": 1.0,
        "point3_reliability_mode": "morph_gate",
        "point3_reliability_floor": 0.30,
        "point3_reliability_power": 1.0,
        "point2_reliability_mode": "morph_gate",
        "point2_reliability_floor": 0.40,
        "point2_reliability_power": 1.0,
        "active_balance_mode": "uncertainty",
        "total_balance_mode": "fixed",
        "rise_balance_mode": "uncertainty",
        "rise_stage_mode": "soft",
        "rise_stage_center": 0.55,
        "rise_stage_temp": 10.0,
        "rise_progress_center": 0.55,
        "rise_progress_temp": 8.0,
        "rise_progress_mix": 0.35,
        "rise_stage_floor": 0.20,
        "rise_stage_combine": "mean",
        "rise_loss_type": "smooth_l1",
        "rise_loss_beta": 0.05,
        "thick_pred_obs_center": 0.26,
        "thick_pred_obs_temp": 8.0,
        "support_condition_mode": "factorized",
        "support_film_scale": 0.12,
        "support_offset_scale": 0.24,
    },
    "p132_mean_point3_obsratio_asym_point2_supportgen_lite_p3rel": {
        "rank": 0.08,
        "boundary": 0.06,
        "dyn": 0.20,
        "tau_total": 0.15,
        "tau_conc": 0.06,
        "tau_ecc": 0.06,
        "thick": 0.08,
        "thick_base": 0.00,
        "thick_active": 0.02,
        "thick_total": 0.00,
        "thick_rise": 0.02,
        "act": 0.04,
        "state": 0.12,
        "point3": 0.015,
        "prior": 0.02,
        "prior_sigma_f": 0.55,
        "prior_sigma_r": 0.45,
        "point3_a_floor": 0.10,
        "point3_obs_min": 0.05,
        "point3_obs_max": 3.00,
        "point3_obs_mode": "anchor_ratio",
        "point3_loss_beta": 0.05,
        "point3_stage_mode": "soft",
        "point3_stage_center": 0.52,
        "point3_stage_temp": 9.0,
        "point3_progress_center": 0.50,
        "point3_progress_temp": 8.0,
        "point3_progress_mix": 0.50,
        "point3_stage_floor": 0.12,
        "point3_use_mdf": False,
        "point3_mdf_lambda": 0.0,
        "point3_mdf_clip_low": 0.60,
        "point3_mdf_clip_high": 1.10,
        "point3_residual_mode": "upper_heavy",
        "point3_upper_weight": 1.35,
        "point3_lower_weight": 1.0,
        "point3_focus_mode": "none",
        "point3_focus_center": 0.10,
        "point3_focus_temp": 10.0,
        "point3_focus_floor": 1.0,
        "point3_reliability_mode": "morph_gate",
        "point3_reliability_floor": 0.30,
        "point3_reliability_power": 1.0,
        "point2_reliability_mode": "morph_gate",
        "point2_reliability_floor": 0.40,
        "point2_reliability_power": 1.0,
        "active_balance_mode": "uncertainty",
        "total_balance_mode": "fixed",
        "rise_balance_mode": "uncertainty",
        "rise_stage_mode": "soft",
        "rise_stage_center": 0.55,
        "rise_stage_temp": 10.0,
        "rise_progress_center": 0.55,
        "rise_progress_temp": 8.0,
        "rise_progress_mix": 0.35,
        "rise_stage_floor": 0.20,
        "rise_stage_combine": "mean",
        "rise_loss_type": "smooth_l1",
        "rise_loss_beta": 0.05,
        "thick_pred_obs_center": 0.26,
        "thick_pred_obs_temp": 8.0,
        "support_condition_mode": "factorized",
        "support_film_scale": 0.10,
        "support_offset_scale": 0.20,
    },
    "p132_mean_point3_obsratio_asym_point2_supportgen_dyn_p3rel": {
        "rank": 0.08,
        "boundary": 0.06,
        "dyn": 0.20,
        "tau_total": 0.15,
        "tau_conc": 0.06,
        "tau_ecc": 0.06,
        "thick": 0.08,
        "thick_base": 0.00,
        "thick_active": 0.02,
        "thick_total": 0.00,
        "thick_rise": 0.02,
        "act": 0.04,
        "state": 0.12,
        "point3": 0.015,
        "prior": 0.02,
        "prior_sigma_f": 0.55,
        "prior_sigma_r": 0.45,
        "point3_a_floor": 0.10,
        "point3_obs_min": 0.05,
        "point3_obs_max": 3.00,
        "point3_obs_mode": "anchor_ratio",
        "point3_loss_beta": 0.05,
        "point3_stage_mode": "soft",
        "point3_stage_center": 0.52,
        "point3_stage_temp": 9.0,
        "point3_progress_center": 0.50,
        "point3_progress_temp": 8.0,
        "point3_progress_mix": 0.50,
        "point3_stage_floor": 0.12,
        "point3_use_mdf": False,
        "point3_mdf_lambda": 0.0,
        "point3_mdf_clip_low": 0.60,
        "point3_mdf_clip_high": 1.10,
        "point3_residual_mode": "upper_heavy",
        "point3_upper_weight": 1.35,
        "point3_lower_weight": 1.0,
        "point3_focus_mode": "none",
        "point3_focus_center": 0.10,
        "point3_focus_temp": 10.0,
        "point3_focus_floor": 1.0,
        "point3_reliability_mode": "morph_gate",
        "point3_reliability_floor": 0.30,
        "point3_reliability_power": 1.0,
        "point2_reliability_mode": "morph_gate",
        "point2_reliability_floor": 0.40,
        "point2_reliability_power": 1.0,
        "active_balance_mode": "uncertainty",
        "total_balance_mode": "fixed",
        "rise_balance_mode": "uncertainty",
        "rise_stage_mode": "soft",
        "rise_stage_center": 0.55,
        "rise_stage_temp": 10.0,
        "rise_progress_center": 0.55,
        "rise_progress_temp": 8.0,
        "rise_progress_mix": 0.35,
        "rise_stage_floor": 0.20,
        "rise_stage_combine": "mean",
        "rise_loss_type": "smooth_l1",
        "rise_loss_beta": 0.05,
        "thick_pred_obs_center": 0.26,
        "thick_pred_obs_temp": 8.0,
        "support_condition_mode": "factorized_dynamic_heavy",
        "support_film_scale": 0.12,
        "support_offset_scale": 0.26,
    },
    "p132_mean_point3_obsratio_asym_point2_supportgen_dyn_actcouple_p3rel": {
        "rank": 0.08,
        "boundary": 0.06,
        "dyn": 0.20,
        "tau_total": 0.15,
        "tau_conc": 0.06,
        "tau_ecc": 0.06,
        "thick": 0.08,
        "thick_base": 0.00,
        "thick_active": 0.02,
        "thick_total": 0.00,
        "thick_rise": 0.02,
        "act": 0.04,
        "state": 0.12,
        "point3": 0.015,
        "prior": 0.02,
        "prior_sigma_f": 0.55,
        "prior_sigma_r": 0.45,
        "point3_a_floor": 0.10,
        "point3_obs_min": 0.05,
        "point3_obs_max": 3.00,
        "point3_obs_mode": "anchor_ratio",
        "point3_loss_beta": 0.05,
        "point3_stage_mode": "soft",
        "point3_stage_center": 0.52,
        "point3_stage_temp": 9.0,
        "point3_progress_center": 0.50,
        "point3_progress_temp": 8.0,
        "point3_progress_mix": 0.50,
        "point3_stage_floor": 0.12,
        "point3_use_mdf": False,
        "point3_mdf_lambda": 0.0,
        "point3_mdf_clip_low": 0.60,
        "point3_mdf_clip_high": 1.10,
        "point3_residual_mode": "upper_heavy",
        "point3_upper_weight": 1.35,
        "point3_lower_weight": 1.0,
        "point3_focus_mode": "none",
        "point3_focus_center": 0.10,
        "point3_focus_temp": 10.0,
        "point3_focus_floor": 1.0,
        "point3_reliability_mode": "morph_gate",
        "point3_reliability_floor": 0.30,
        "point3_reliability_power": 1.0,
        "point2_reliability_mode": "morph_gate",
        "point2_reliability_floor": 0.40,
        "point2_reliability_power": 1.0,
        "active_balance_mode": "uncertainty",
        "total_balance_mode": "fixed",
        "rise_balance_mode": "uncertainty",
        "rise_stage_mode": "soft",
        "rise_stage_center": 0.55,
        "rise_stage_temp": 10.0,
        "rise_progress_center": 0.55,
        "rise_progress_temp": 8.0,
        "rise_progress_mix": 0.35,
        "rise_stage_floor": 0.20,
        "rise_stage_combine": "mean",
        "rise_loss_type": "smooth_l1",
        "rise_loss_beta": 0.05,
        "thick_pred_obs_center": 0.26,
        "thick_pred_obs_temp": 8.0,
        "support_condition_mode": "factorized_dynamic_heavy",
        "support_film_scale": 0.12,
        "support_offset_scale": 0.26,
        "thick_force_mode": "activation_coupling",
        "thick_force_base_w": 0.35,
        "thick_force_active_w": 0.25,
        "thick_force_rise_w": 0.25,
        "thick_force_shift_w": 0.15,
        "thick_force_gate_mix": 0.40,
        "thick_force_gate_floor": 0.08,
        "thick_force_drive_gain": 0.18,
        "thick_force_couple_loss": 0.28,
        "thick_force_couple_floor": 0.70,
        "thick_force_comp_gain": 0.14,
        "thick_force_point3_mode": "drive",
    },
    "p132_mean_point3_obsratio_asym_point2_supportgen_dyn_actcouple_lite_p3rel": {
        "rank": 0.08,
        "boundary": 0.06,
        "dyn": 0.20,
        "tau_total": 0.15,
        "tau_conc": 0.06,
        "tau_ecc": 0.06,
        "thick": 0.08,
        "thick_base": 0.00,
        "thick_active": 0.02,
        "thick_total": 0.00,
        "thick_rise": 0.02,
        "act": 0.04,
        "state": 0.12,
        "point3": 0.015,
        "prior": 0.02,
        "prior_sigma_f": 0.55,
        "prior_sigma_r": 0.45,
        "point3_a_floor": 0.10,
        "point3_obs_min": 0.05,
        "point3_obs_max": 3.00,
        "point3_obs_mode": "anchor_ratio",
        "point3_loss_beta": 0.05,
        "point3_stage_mode": "soft",
        "point3_stage_center": 0.52,
        "point3_stage_temp": 9.0,
        "point3_progress_center": 0.50,
        "point3_progress_temp": 8.0,
        "point3_progress_mix": 0.50,
        "point3_stage_floor": 0.12,
        "point3_use_mdf": False,
        "point3_mdf_lambda": 0.0,
        "point3_mdf_clip_low": 0.60,
        "point3_mdf_clip_high": 1.10,
        "point3_residual_mode": "upper_heavy",
        "point3_upper_weight": 1.35,
        "point3_lower_weight": 1.0,
        "point3_focus_mode": "none",
        "point3_focus_center": 0.10,
        "point3_focus_temp": 10.0,
        "point3_focus_floor": 1.0,
        "point3_reliability_mode": "morph_gate",
        "point3_reliability_floor": 0.30,
        "point3_reliability_power": 1.0,
        "point2_reliability_mode": "morph_gate",
        "point2_reliability_floor": 0.40,
        "point2_reliability_power": 1.0,
        "active_balance_mode": "uncertainty",
        "total_balance_mode": "fixed",
        "rise_balance_mode": "uncertainty",
        "rise_stage_mode": "soft",
        "rise_stage_center": 0.55,
        "rise_stage_temp": 10.0,
        "rise_progress_center": 0.55,
        "rise_progress_temp": 8.0,
        "rise_progress_mix": 0.35,
        "rise_stage_floor": 0.20,
        "rise_stage_combine": "mean",
        "rise_loss_type": "smooth_l1",
        "rise_loss_beta": 0.05,
        "thick_pred_obs_center": 0.26,
        "thick_pred_obs_temp": 8.0,
        "support_condition_mode": "factorized_dynamic_heavy",
        "support_film_scale": 0.12,
        "support_offset_scale": 0.26,
        "thick_force_mode": "activation_coupling",
        "thick_force_base_w": 0.35,
        "thick_force_active_w": 0.25,
        "thick_force_rise_w": 0.25,
        "thick_force_shift_w": 0.15,
        "thick_force_gate_mix": 0.30,
        "thick_force_gate_floor": 0.05,
        "thick_force_drive_gain": 0.12,
        "thick_force_couple_loss": 0.18,
        "thick_force_couple_floor": 0.78,
        "thick_force_comp_gain": 0.08,
        "thick_force_point3_mode": "drive",
    },
    "p132_mean_point3_obsratio_asym_point2_supportgen_dyn_actcouple_lite_p3rel_tune_support": {
        "rank": 0.08,
        "boundary": 0.06,
        "dyn": 0.20,
        "tau_total": 0.15,
        "tau_conc": 0.06,
        "tau_ecc": 0.06,
        "thick": 0.08,
        "thick_base": 0.00,
        "thick_active": 0.02,
        "thick_total": 0.00,
        "thick_rise": 0.02,
        "act": 0.04,
        "state": 0.12,
        "point3": 0.015,
        "prior": 0.02,
        "prior_sigma_f": 0.50,
        "prior_sigma_r": 0.45,
        "point3_a_floor": 0.10,
        "point3_obs_min": 0.05,
        "point3_obs_max": 3.00,
        "point3_obs_mode": "anchor_ratio",
        "point3_loss_beta": 0.05,
        "point3_stage_mode": "soft",
        "point3_stage_center": 0.52,
        "point3_stage_temp": 9.0,
        "point3_progress_center": 0.50,
        "point3_progress_temp": 8.0,
        "point3_progress_mix": 0.50,
        "point3_stage_floor": 0.12,
        "point3_use_mdf": False,
        "point3_mdf_lambda": 0.0,
        "point3_mdf_clip_low": 0.60,
        "point3_mdf_clip_high": 1.10,
        "point3_residual_mode": "upper_heavy",
        "point3_upper_weight": 1.35,
        "point3_lower_weight": 1.0,
        "point3_focus_mode": "none",
        "point3_focus_center": 0.10,
        "point3_focus_temp": 10.0,
        "point3_focus_floor": 1.0,
        "point3_reliability_mode": "morph_gate",
        "point3_reliability_floor": 0.30,
        "point3_reliability_power": 1.0,
        "point2_reliability_mode": "morph_gate",
        "point2_reliability_floor": 0.40,
        "point2_reliability_power": 1.0,
        "active_balance_mode": "uncertainty",
        "total_balance_mode": "fixed",
        "rise_balance_mode": "uncertainty",
        "rise_stage_mode": "soft",
        "rise_stage_center": 0.55,
        "rise_stage_temp": 10.0,
        "rise_progress_center": 0.55,
        "rise_progress_temp": 8.0,
        "rise_progress_mix": 0.35,
        "rise_stage_floor": 0.20,
        "rise_stage_combine": "mean",
        "rise_loss_type": "smooth_l1",
        "rise_loss_beta": 0.05,
        "thick_pred_obs_center": 0.26,
        "thick_pred_obs_temp": 8.0,
        "support_condition_mode": "factorized_dynamic_heavy",
        "support_film_scale": 0.14,
        "support_offset_scale": 0.30,
        "thick_force_mode": "activation_coupling",
        "thick_force_base_w": 0.35,
        "thick_force_active_w": 0.25,
        "thick_force_rise_w": 0.25,
        "thick_force_shift_w": 0.15,
        "thick_force_gate_mix": 0.30,
        "thick_force_gate_floor": 0.05,
        "thick_force_drive_gain": 0.12,
        "thick_force_couple_loss": 0.18,
        "thick_force_couple_floor": 0.78,
        "thick_force_comp_gain": 0.08,
        "thick_force_point3_mode": "drive",
    },
    "p132_mean_point3_obsratio_asym_point2_supportgen_dyn_actcouple_lite_p3rel_tune_force": {
        "rank": 0.08,
        "boundary": 0.06,
        "dyn": 0.20,
        "tau_total": 0.15,
        "tau_conc": 0.06,
        "tau_ecc": 0.06,
        "thick": 0.08,
        "thick_base": 0.00,
        "thick_active": 0.02,
        "thick_total": 0.00,
        "thick_rise": 0.02,
        "act": 0.04,
        "state": 0.12,
        "point3": 0.015,
        "prior": 0.02,
        "prior_sigma_f": 0.55,
        "prior_sigma_r": 0.45,
        "point3_a_floor": 0.10,
        "point3_obs_min": 0.05,
        "point3_obs_max": 3.00,
        "point3_obs_mode": "anchor_ratio",
        "point3_loss_beta": 0.05,
        "point3_stage_mode": "soft",
        "point3_stage_center": 0.52,
        "point3_stage_temp": 9.0,
        "point3_progress_center": 0.50,
        "point3_progress_temp": 8.0,
        "point3_progress_mix": 0.50,
        "point3_stage_floor": 0.12,
        "point3_use_mdf": False,
        "point3_mdf_lambda": 0.0,
        "point3_mdf_clip_low": 0.60,
        "point3_mdf_clip_high": 1.10,
        "point3_residual_mode": "upper_heavy",
        "point3_upper_weight": 1.35,
        "point3_lower_weight": 1.0,
        "point3_focus_mode": "none",
        "point3_focus_center": 0.10,
        "point3_focus_temp": 10.0,
        "point3_focus_floor": 1.0,
        "point3_reliability_mode": "morph_gate",
        "point3_reliability_floor": 0.30,
        "point3_reliability_power": 1.0,
        "point2_reliability_mode": "morph_gate",
        "point2_reliability_floor": 0.40,
        "point2_reliability_power": 1.0,
        "active_balance_mode": "uncertainty",
        "total_balance_mode": "fixed",
        "rise_balance_mode": "uncertainty",
        "rise_stage_mode": "soft",
        "rise_stage_center": 0.55,
        "rise_stage_temp": 10.0,
        "rise_progress_center": 0.55,
        "rise_progress_temp": 8.0,
        "rise_progress_mix": 0.35,
        "rise_stage_floor": 0.20,
        "rise_stage_combine": "mean",
        "rise_loss_type": "smooth_l1",
        "rise_loss_beta": 0.05,
        "thick_pred_obs_center": 0.26,
        "thick_pred_obs_temp": 8.0,
        "support_condition_mode": "factorized_dynamic_heavy",
        "support_film_scale": 0.12,
        "support_offset_scale": 0.26,
        "thick_force_mode": "activation_coupling",
        "thick_force_base_w": 0.35,
        "thick_force_active_w": 0.25,
        "thick_force_rise_w": 0.25,
        "thick_force_shift_w": 0.15,
        "thick_force_gate_mix": 0.34,
        "thick_force_gate_floor": 0.06,
        "thick_force_drive_gain": 0.14,
        "thick_force_couple_loss": 0.16,
        "thick_force_couple_floor": 0.80,
        "thick_force_comp_gain": 0.10,
        "thick_force_point3_mode": "drive",
    },
    "p132_mean_point3_obsratio_asym_point2_supportgen_dyn_actcouple_lite_p3rel_selectiveconstraint": {
        "rank": 0.08,
        "boundary": 0.06,
        "dyn": 0.20,
        "tau_total": 0.15,
        "tau_conc": 0.06,
        "tau_ecc": 0.06,
        "thick": 0.08,
        "thick_base": 0.00,
        "thick_active": 0.018,
        "thick_total": 0.00,
        "thick_rise": 0.018,
        "act": 0.04,
        "state": 0.12,
        "point3": 0.01275,
        "prior": 0.02,
        "prior_sigma_f": 0.55,
        "prior_sigma_r": 0.45,
        "point3_a_floor": 0.10,
        "point3_obs_min": 0.05,
        "point3_obs_max": 3.00,
        "point3_obs_mode": "anchor_ratio",
        "point3_loss_beta": 0.05,
        "point3_stage_mode": "soft",
        "point3_stage_center": 0.52,
        "point3_stage_temp": 9.0,
        "point3_progress_center": 0.50,
        "point3_progress_temp": 8.0,
        "point3_progress_mix": 0.50,
        "point3_stage_floor": 0.12,
        "point3_use_mdf": False,
        "point3_mdf_lambda": 0.0,
        "point3_mdf_clip_low": 0.60,
        "point3_mdf_clip_high": 1.10,
        "point3_residual_mode": "upper_heavy",
        "point3_upper_weight": 1.35,
        "point3_lower_weight": 1.0,
        "point3_focus_mode": "none",
        "point3_focus_center": 0.10,
        "point3_focus_temp": 10.0,
        "point3_focus_floor": 1.0,
        "point3_reliability_mode": "morph_gate",
        "point3_reliability_floor": 0.25,
        "point3_reliability_power": 1.1,
        "point2_reliability_mode": "morph_gate",
        "point2_reliability_floor": 0.35,
        "point2_reliability_power": 1.1,
        "active_balance_mode": "uncertainty",
        "total_balance_mode": "fixed",
        "rise_balance_mode": "uncertainty",
        "rise_stage_mode": "soft",
        "rise_stage_center": 0.55,
        "rise_stage_temp": 10.0,
        "rise_progress_center": 0.55,
        "rise_progress_temp": 8.0,
        "rise_progress_mix": 0.35,
        "rise_stage_floor": 0.20,
        "rise_stage_combine": "mean",
        "rise_loss_type": "smooth_l1",
        "rise_loss_beta": 0.05,
        "thick_pred_obs_center": 0.26,
        "thick_pred_obs_temp": 8.0,
        "support_condition_mode": "factorized_dynamic_heavy",
        "support_film_scale": 0.12,
        "support_offset_scale": 0.26,
        "thick_force_mode": "activation_coupling",
        "thick_force_base_w": 0.35,
        "thick_force_active_w": 0.25,
        "thick_force_rise_w": 0.25,
        "thick_force_shift_w": 0.15,
        "thick_force_gate_mix": 0.30,
        "thick_force_gate_floor": 0.05,
        "thick_force_drive_gain": 0.12,
        "thick_force_couple_loss": 0.18,
        "thick_force_couple_floor": 0.78,
        "thick_force_comp_gain": 0.08,
        "thick_force_point3_mode": "drive",
    },
    "p132_mean_point3_obsratio_asym_point2_supportgen_dyn_actcouple_lite_p3rel_supportref": {
        "rank": 0.08,
        "boundary": 0.06,
        "dyn": 0.20,
        "tau_total": 0.15,
        "tau_conc": 0.06,
        "tau_ecc": 0.06,
        "thick": 0.08,
        "thick_base": 0.00,
        "thick_active": 0.02,
        "thick_total": 0.00,
        "thick_rise": 0.02,
        "act": 0.04,
        "state": 0.12,
        "point3": 0.015,
        "prior": 0.02,
        "prior_sigma_f": 0.55,
        "prior_sigma_r": 0.45,
        "point3_a_floor": 0.10,
        "point3_obs_min": 0.05,
        "point3_obs_max": 3.00,
        "point3_obs_mode": "anchor_ratio",
        "point3_loss_beta": 0.05,
        "point3_stage_mode": "soft",
        "point3_stage_center": 0.52,
        "point3_stage_temp": 9.0,
        "point3_progress_center": 0.50,
        "point3_progress_temp": 8.0,
        "point3_progress_mix": 0.50,
        "point3_stage_floor": 0.12,
        "point3_use_mdf": False,
        "point3_mdf_lambda": 0.0,
        "point3_mdf_clip_low": 0.60,
        "point3_mdf_clip_high": 1.10,
        "point3_residual_mode": "upper_heavy",
        "point3_upper_weight": 1.35,
        "point3_lower_weight": 1.0,
        "point3_focus_mode": "none",
        "point3_focus_center": 0.10,
        "point3_focus_temp": 10.0,
        "point3_focus_floor": 1.0,
        "point3_reliability_mode": "morph_gate",
        "point3_reliability_floor": 0.30,
        "point3_reliability_power": 1.0,
        "point2_reliability_mode": "morph_gate",
        "point2_reliability_floor": 0.40,
        "point2_reliability_power": 1.0,
        "active_balance_mode": "uncertainty",
        "total_balance_mode": "fixed",
        "rise_balance_mode": "uncertainty",
        "rise_stage_mode": "soft",
        "rise_stage_center": 0.55,
        "rise_stage_temp": 10.0,
        "rise_progress_center": 0.55,
        "rise_progress_temp": 8.0,
        "rise_progress_mix": 0.35,
        "rise_stage_floor": 0.20,
        "rise_stage_combine": "mean",
        "rise_loss_type": "smooth_l1",
        "rise_loss_beta": 0.05,
        "thick_pred_obs_center": 0.26,
        "thick_pred_obs_temp": 8.0,
        "support_condition_mode": "factorized_dynamic_heavy",
        "support_film_scale": 0.12,
        "support_offset_scale": 0.26,
        "point2_support_reference_mode": "zscore_clip",
        "point2_support_reference_scope": "branch",
        "point2_support_clip": 2.5,
        "point2_support_scale_floor": 0.05,
        "point2_support_shift_scale_floor": 0.05,
        "thick_force_mode": "activation_coupling",
        "thick_force_base_w": 0.35,
        "thick_force_active_w": 0.25,
        "thick_force_rise_w": 0.25,
        "thick_force_shift_w": 0.15,
        "thick_force_gate_mix": 0.30,
        "thick_force_gate_floor": 0.05,
        "thick_force_drive_gain": 0.12,
        "thick_force_couple_loss": 0.18,
        "thick_force_couple_floor": 0.78,
        "thick_force_comp_gain": 0.08,
        "thick_force_point3_mode": "drive",
    },
    "p132_mean_point3_obsratio_asym_point2_supportgen_dyn_actcouple_lite_p3rel_supportref_auxonly": {
        "rank": 0.08,
        "boundary": 0.06,
        "dyn": 0.20,
        "tau_total": 0.15,
        "tau_conc": 0.06,
        "tau_ecc": 0.06,
        "thick": 0.08,
        "thick_base": 0.00,
        "thick_active": 0.02,
        "thick_total": 0.00,
        "thick_rise": 0.02,
        "act": 0.04,
        "state": 0.12,
        "point3": 0.015,
        "prior": 0.02,
        "prior_sigma_f": 0.55,
        "prior_sigma_r": 0.45,
        "point3_a_floor": 0.10,
        "point3_obs_min": 0.05,
        "point3_obs_max": 3.00,
        "point3_obs_mode": "anchor_ratio",
        "point3_loss_beta": 0.05,
        "point3_stage_mode": "soft",
        "point3_stage_center": 0.52,
        "point3_stage_temp": 9.0,
        "point3_progress_center": 0.50,
        "point3_progress_temp": 8.0,
        "point3_progress_mix": 0.50,
        "point3_stage_floor": 0.12,
        "point3_use_mdf": False,
        "point3_mdf_lambda": 0.0,
        "point3_mdf_clip_low": 0.60,
        "point3_mdf_clip_high": 1.10,
        "point3_residual_mode": "upper_heavy",
        "point3_upper_weight": 1.35,
        "point3_lower_weight": 1.0,
        "point3_focus_mode": "none",
        "point3_focus_center": 0.10,
        "point3_focus_temp": 10.0,
        "point3_focus_floor": 1.0,
        "point3_reliability_mode": "morph_gate",
        "point3_reliability_floor": 0.30,
        "point3_reliability_power": 1.0,
        "point2_reliability_mode": "morph_gate",
        "point2_reliability_floor": 0.40,
        "point2_reliability_power": 1.0,
        "active_balance_mode": "uncertainty",
        "total_balance_mode": "fixed",
        "rise_balance_mode": "uncertainty",
        "rise_stage_mode": "soft",
        "rise_stage_center": 0.55,
        "rise_stage_temp": 10.0,
        "rise_progress_center": 0.55,
        "rise_progress_temp": 8.0,
        "rise_progress_mix": 0.35,
        "rise_stage_floor": 0.20,
        "rise_stage_combine": "mean",
        "rise_loss_type": "smooth_l1",
        "rise_loss_beta": 0.05,
        "thick_pred_obs_center": 0.26,
        "thick_pred_obs_temp": 8.0,
        "support_condition_mode": "factorized_dynamic_heavy",
        "support_film_scale": 0.12,
        "support_offset_scale": 0.26,
        "point2_support_reference_mode": "zscore_clip",
        "point2_support_reference_scope": "auxonly",
        "point2_support_clip": 2.5,
        "point2_support_scale_floor": 0.05,
        "point2_support_shift_scale_floor": 0.05,
        "thick_force_mode": "activation_coupling",
        "thick_force_base_w": 0.35,
        "thick_force_active_w": 0.25,
        "thick_force_rise_w": 0.25,
        "thick_force_shift_w": 0.15,
        "thick_force_gate_mix": 0.30,
        "thick_force_gate_floor": 0.05,
        "thick_force_drive_gain": 0.12,
        "thick_force_couple_loss": 0.18,
        "thick_force_couple_floor": 0.78,
        "thick_force_comp_gain": 0.08,
        "thick_force_point3_mode": "drive",
    },
    "p132_mean_point3_obsratio_asym_point2_supportgen_dyn_actcouple_lite_p3rel_phasefatigue": {
        "rank": 0.08,
        "boundary": 0.06,
        "dyn": 0.20,
        "tau_total": 0.15,
        "tau_conc": 0.06,
        "tau_ecc": 0.06,
        "thick": 0.08,
        "thick_base": 0.00,
        "thick_active": 0.02,
        "thick_total": 0.00,
        "thick_rise": 0.02,
        "act": 0.04,
        "state": 0.12,
        "point3": 0.015,
        "prior": 0.02,
        "prior_sigma_f": 0.55,
        "prior_sigma_r": 0.45,
        "point3_a_floor": 0.10,
        "point3_obs_min": 0.05,
        "point3_obs_max": 3.00,
        "point3_obs_mode": "anchor_ratio",
        "point3_loss_beta": 0.05,
        "point3_stage_mode": "soft",
        "point3_stage_center": 0.52,
        "point3_stage_temp": 9.0,
        "point3_progress_center": 0.50,
        "point3_progress_temp": 8.0,
        "point3_progress_mix": 0.50,
        "point3_stage_floor": 0.12,
        "point3_use_mdf": False,
        "point3_mdf_lambda": 0.0,
        "point3_mdf_clip_low": 0.60,
        "point3_mdf_clip_high": 1.10,
        "point3_residual_mode": "upper_heavy",
        "point3_upper_weight": 1.35,
        "point3_lower_weight": 1.0,
        "point3_focus_mode": "none",
        "point3_focus_center": 0.10,
        "point3_focus_temp": 10.0,
        "point3_focus_floor": 1.0,
        "point3_reliability_mode": "morph_gate",
        "point3_reliability_floor": 0.30,
        "point3_reliability_power": 1.0,
        "point2_reliability_mode": "morph_gate",
        "point2_reliability_floor": 0.40,
        "point2_reliability_power": 1.0,
        "active_balance_mode": "uncertainty",
        "total_balance_mode": "fixed",
        "rise_balance_mode": "uncertainty",
        "rise_stage_mode": "soft",
        "rise_stage_center": 0.55,
        "rise_stage_temp": 10.0,
        "rise_progress_center": 0.55,
        "rise_progress_temp": 8.0,
        "rise_progress_mix": 0.35,
        "rise_stage_floor": 0.20,
        "rise_stage_combine": "mean",
        "rise_loss_type": "smooth_l1",
        "rise_loss_beta": 0.05,
        "thick_pred_obs_center": 0.26,
        "thick_pred_obs_temp": 8.0,
        "support_condition_mode": "factorized_dynamic_heavy",
        "support_film_scale": 0.12,
        "support_offset_scale": 0.26,
        "thick_force_mode": "activation_coupling",
        "thick_force_base_w": 0.35,
        "thick_force_active_w": 0.25,
        "thick_force_rise_w": 0.25,
        "thick_force_shift_w": 0.15,
        "thick_force_gate_mix": 0.30,
        "thick_force_gate_floor": 0.05,
        "thick_force_drive_gain": 0.12,
        "thick_force_couple_loss": 0.18,
        "thick_force_couple_floor": 0.78,
        "thick_force_comp_gain": 0.08,
        "thick_force_point3_mode": "drive",
        "phase_state_mode": "shared_residual",
        "phase_state_scale": 0.16,
        "phase_state_gate_floor": 0.06,
        "phase_state_vel_mix": 0.45,
        "phase_state": 0.012,
    },
    "p132_mean_point3_obsratio_asym_point2_supportgen_dyn_actcouple_lite_p3rel_phasefatigue_asymprior": {
        "rank": 0.08,
        "boundary": 0.06,
        "dyn": 0.20,
        "tau_total": 0.15,
        "tau_conc": 0.06,
        "tau_ecc": 0.06,
        "thick": 0.08,
        "thick_base": 0.00,
        "thick_active": 0.02,
        "thick_total": 0.00,
        "thick_rise": 0.02,
        "act": 0.04,
        "state": 0.12,
        "point3": 0.015,
        "prior": 0.02,
        "prior_sigma_f": 0.55,
        "prior_sigma_r": 0.45,
        "point3_a_floor": 0.10,
        "point3_obs_min": 0.05,
        "point3_obs_max": 3.00,
        "point3_obs_mode": "anchor_ratio",
        "point3_loss_beta": 0.05,
        "point3_stage_mode": "soft",
        "point3_stage_center": 0.52,
        "point3_stage_temp": 9.0,
        "point3_progress_center": 0.50,
        "point3_progress_temp": 8.0,
        "point3_progress_mix": 0.50,
        "point3_stage_floor": 0.12,
        "point3_use_mdf": False,
        "point3_mdf_lambda": 0.0,
        "point3_mdf_clip_low": 0.60,
        "point3_mdf_clip_high": 1.10,
        "point3_residual_mode": "upper_heavy",
        "point3_upper_weight": 1.35,
        "point3_lower_weight": 1.0,
        "point3_focus_mode": "none",
        "point3_focus_center": 0.10,
        "point3_focus_temp": 10.0,
        "point3_focus_floor": 1.0,
        "point3_reliability_mode": "morph_gate",
        "point3_reliability_floor": 0.30,
        "point3_reliability_power": 1.0,
        "point2_reliability_mode": "morph_gate",
        "point2_reliability_floor": 0.40,
        "point2_reliability_power": 1.0,
        "active_balance_mode": "uncertainty",
        "total_balance_mode": "fixed",
        "rise_balance_mode": "uncertainty",
        "rise_stage_mode": "soft",
        "rise_stage_center": 0.55,
        "rise_stage_temp": 10.0,
        "rise_progress_center": 0.55,
        "rise_progress_temp": 8.0,
        "rise_progress_mix": 0.35,
        "rise_stage_floor": 0.20,
        "rise_stage_combine": "mean",
        "rise_loss_type": "smooth_l1",
        "rise_loss_beta": 0.05,
        "thick_pred_obs_center": 0.26,
        "thick_pred_obs_temp": 8.0,
        "support_condition_mode": "factorized_dynamic_heavy",
        "support_film_scale": 0.12,
        "support_offset_scale": 0.26,
        "thick_force_mode": "activation_coupling",
        "thick_force_base_w": 0.35,
        "thick_force_active_w": 0.25,
        "thick_force_rise_w": 0.25,
        "thick_force_shift_w": 0.15,
        "thick_force_gate_mix": 0.30,
        "thick_force_gate_floor": 0.05,
        "thick_force_drive_gain": 0.12,
        "thick_force_couple_loss": 0.18,
        "thick_force_couple_floor": 0.78,
        "thick_force_comp_gain": 0.08,
        "thick_force_point3_mode": "drive",
        "phase_state_mode": "shared_asym_prior",
        "phase_state_scale": 0.10,
        "phase_state_gate_floor": 0.04,
        "phase_state_vel_mix": 0.40,
        "phase_state_ecc_relief": 0.55,
        "phase_state": 0.015,
    },
    "p132_mean_point3_obsratio_asym_point2_supportgen_dyn_actcouple_lite_p3rel_fixedr": {
        "rank": 0.08,
        "boundary": 0.06,
        "dyn": 0.20,
        "tau_total": 0.15,
        "tau_conc": 0.06,
        "tau_ecc": 0.06,
        "thick": 0.08,
        "thick_base": 0.00,
        "thick_active": 0.02,
        "thick_total": 0.00,
        "thick_rise": 0.02,
        "act": 0.04,
        "state": 0.12,
        "point3": 0.015,
        "prior": 0.02,
        "prior_sigma_f": 0.45,
        "prior_sigma_r": 0.45,
        "point3_a_floor": 0.10,
        "point3_obs_min": 0.05,
        "point3_obs_max": 3.00,
        "point3_obs_mode": "anchor_ratio",
        "point3_loss_beta": 0.05,
        "point3_stage_mode": "soft",
        "point3_stage_center": 0.52,
        "point3_stage_temp": 9.0,
        "point3_progress_center": 0.50,
        "point3_progress_temp": 8.0,
        "point3_progress_mix": 0.50,
        "point3_stage_floor": 0.12,
        "point3_use_mdf": False,
        "point3_mdf_lambda": 0.0,
        "point3_mdf_clip_low": 0.60,
        "point3_mdf_clip_high": 1.10,
        "point3_residual_mode": "upper_heavy",
        "point3_upper_weight": 1.35,
        "point3_lower_weight": 1.0,
        "point3_focus_mode": "none",
        "point3_focus_center": 0.10,
        "point3_focus_temp": 10.0,
        "point3_focus_floor": 1.0,
        "point3_reliability_mode": "morph_gate",
        "point3_reliability_floor": 0.30,
        "point3_reliability_power": 1.0,
        "point2_reliability_mode": "morph_gate",
        "point2_reliability_floor": 0.40,
        "point2_reliability_power": 1.0,
        "active_balance_mode": "uncertainty",
        "total_balance_mode": "fixed",
        "rise_balance_mode": "uncertainty",
        "rise_stage_mode": "soft",
        "rise_stage_center": 0.55,
        "rise_stage_temp": 10.0,
        "rise_progress_center": 0.55,
        "rise_progress_temp": 8.0,
        "rise_progress_mix": 0.35,
        "rise_stage_floor": 0.20,
        "rise_stage_combine": "mean",
        "rise_loss_type": "smooth_l1",
        "rise_loss_beta": 0.05,
        "thick_pred_obs_center": 0.26,
        "thick_pred_obs_temp": 8.0,
        "support_condition_mode": "factorized_dynamic_heavy",
        "support_film_scale": 0.12,
        "support_offset_scale": 0.26,
        "thick_force_mode": "activation_coupling",
        "thick_force_base_w": 0.35,
        "thick_force_active_w": 0.25,
        "thick_force_rise_w": 0.25,
        "thick_force_shift_w": 0.15,
        "thick_force_gate_mix": 0.30,
        "thick_force_gate_floor": 0.05,
        "thick_force_drive_gain": 0.12,
        "thick_force_couple_loss": 0.18,
        "thick_force_couple_floor": 0.78,
        "thick_force_comp_gain": 0.08,
        "thick_force_point3_mode": "drive",
        "freeze_r_rate": True,
    },
    "p132_mean_point3_obsratio_asym_point2_supportgen_dyn_actcouple_lite_p3rel_thicklv": {
        "rank": 0.08,
        "boundary": 0.06,
        "dyn": 0.20,
        "tau_total": 0.15,
        "tau_conc": 0.06,
        "tau_ecc": 0.06,
        "thick": 0.08,
        "thick_base": 0.00,
        "thick_active": 0.02,
        "thick_total": 0.00,
        "thick_rise": 0.02,
        "act": 0.04,
        "state": 0.12,
        "point3": 0.015,
        "prior": 0.02,
        "prior_sigma_f": 0.55,
        "prior_sigma_r": 0.45,
        "point3_a_floor": 0.10,
        "point3_obs_min": 0.05,
        "point3_obs_max": 3.00,
        "point3_obs_mode": "anchor_ratio",
        "point3_loss_beta": 0.05,
        "point3_stage_mode": "soft",
        "point3_stage_center": 0.52,
        "point3_stage_temp": 9.0,
        "point3_progress_center": 0.50,
        "point3_progress_temp": 8.0,
        "point3_progress_mix": 0.50,
        "point3_stage_floor": 0.12,
        "point3_use_mdf": False,
        "point3_mdf_lambda": 0.0,
        "point3_mdf_clip_low": 0.60,
        "point3_mdf_clip_high": 1.10,
        "point3_residual_mode": "upper_heavy",
        "point3_upper_weight": 1.35,
        "point3_lower_weight": 1.0,
        "point3_focus_mode": "none",
        "point3_focus_center": 0.10,
        "point3_focus_temp": 10.0,
        "point3_focus_floor": 1.0,
        "point3_reliability_mode": "morph_gate",
        "point3_reliability_floor": 0.30,
        "point3_reliability_power": 1.0,
        "point2_reliability_mode": "morph_gate",
        "point2_reliability_floor": 0.40,
        "point2_reliability_power": 1.0,
        "active_balance_mode": "uncertainty",
        "total_balance_mode": "fixed",
        "rise_balance_mode": "uncertainty",
        "rise_stage_mode": "soft",
        "rise_stage_center": 0.55,
        "rise_stage_temp": 10.0,
        "rise_progress_center": 0.55,
        "rise_progress_temp": 8.0,
        "rise_progress_mix": 0.35,
        "rise_stage_floor": 0.20,
        "rise_stage_combine": "mean",
        "rise_loss_type": "smooth_l1",
        "rise_loss_beta": 0.05,
        "thick_pred_obs_center": 0.26,
        "thick_pred_obs_temp": 8.0,
        "support_condition_mode": "factorized_dynamic_heavy",
        "support_film_scale": 0.12,
        "support_offset_scale": 0.26,
        "thick_force_mode": "activation_coupling",
        "thick_force_base_w": 0.35,
        "thick_force_active_w": 0.25,
        "thick_force_rise_w": 0.25,
        "thick_force_shift_w": 0.15,
        "thick_force_gate_mix": 0.30,
        "thick_force_gate_floor": 0.05,
        "thick_force_drive_gain": 0.12,
        "thick_force_couple_loss": 0.18,
        "thick_force_couple_floor": 0.78,
        "thick_force_comp_gain": 0.08,
        "thick_force_point3_mode": "drive",
        "thick_lv_mode": "mid_speed_gate",
        "thick_lv_floor": 0.35,
        "thick_lv_speed_mix": 0.40,
    },
    "p132_mean_point3_obsratio_asym_point2_supportgen_dyn_actcouple_lite_p3rel_lossplus": {
        "rank": 0.08,
        "boundary": 0.06,
        "dyn": 0.20,
        "tau_total": 0.15,
        "tau_conc": 0.06,
        "tau_ecc": 0.06,
        "thick": 0.08,
        "thick_base": 0.00,
        "thick_active": 0.02,
        "thick_total": 0.00,
        "thick_rise": 0.02,
        "act": 0.04,
        "state": 0.12,
        "point3": 0.015,
        "prior": 0.02,
        "prior_sigma_f": 0.55,
        "prior_sigma_r": 0.45,
        "point3_a_floor": 0.10,
        "point3_obs_min": 0.05,
        "point3_obs_max": 3.00,
        "point3_obs_mode": "anchor_ratio",
        "point3_loss_beta": 0.05,
        "point3_stage_mode": "soft",
        "point3_stage_center": 0.52,
        "point3_stage_temp": 9.0,
        "point3_progress_center": 0.50,
        "point3_progress_temp": 8.0,
        "point3_progress_mix": 0.50,
        "point3_stage_floor": 0.12,
        "point3_use_mdf": False,
        "point3_mdf_lambda": 0.0,
        "point3_mdf_clip_low": 0.60,
        "point3_mdf_clip_high": 1.10,
        "point3_residual_mode": "upper_heavy",
        "point3_upper_weight": 1.35,
        "point3_lower_weight": 1.0,
        "point3_focus_mode": "none",
        "point3_focus_center": 0.10,
        "point3_focus_temp": 10.0,
        "point3_focus_floor": 1.0,
        "point3_reliability_mode": "morph_gate",
        "point3_reliability_floor": 0.30,
        "point3_reliability_power": 1.0,
        "point2_reliability_mode": "morph_gate",
        "point2_reliability_floor": 0.40,
        "point2_reliability_power": 1.0,
        "active_balance_mode": "uncertainty",
        "total_balance_mode": "fixed",
        "rise_balance_mode": "uncertainty",
        "rise_stage_mode": "soft",
        "rise_stage_center": 0.55,
        "rise_stage_temp": 10.0,
        "rise_progress_center": 0.55,
        "rise_progress_temp": 8.0,
        "rise_progress_mix": 0.35,
        "rise_stage_floor": 0.20,
        "rise_stage_combine": "mean",
        "rise_loss_type": "smooth_l1",
        "rise_loss_beta": 0.05,
        "thick_pred_obs_center": 0.26,
        "thick_pred_obs_temp": 8.0,
        "support_condition_mode": "factorized_dynamic_heavy",
        "support_film_scale": 0.12,
        "support_offset_scale": 0.26,
        "thick_force_mode": "activation_coupling",
        "thick_force_base_w": 0.35,
        "thick_force_active_w": 0.25,
        "thick_force_rise_w": 0.25,
        "thick_force_shift_w": 0.15,
        "thick_force_gate_mix": 0.30,
        "thick_force_gate_floor": 0.05,
        "thick_force_drive_gain": 0.12,
        "thick_force_couple_loss": 0.18,
        "thick_force_couple_floor": 0.78,
        "thick_force_comp_gain": 0.08,
        "thick_force_point3_mode": "drive",
        "main_reg_mode": "tail_weighted",
        "main_loss_beta": 0.05,
        "main_tail_center": 0.72,
        "main_tail_temp": 10.0,
        "main_tail_gain": 0.50,
        "pair_rank": 0.02,
        "pair_rank_gap": 0.05,
        "pair_rank_temp": 8.0,
        "pair_rank_max_pairs": 0,
        "dyn_phase_mode": "dynamic_share",
        "dyn_phase_floor": 0.85,
        "dyn_phase_gain": 0.30,
        "dyn_phase_power": 1.0,
    },
    "p132_mean_point3_obsratio_asym_point2_supportgen_dyn_actcouple_lite_p3rel_lossplus_light": {
        "rank": 0.08,
        "boundary": 0.06,
        "dyn": 0.20,
        "tau_total": 0.15,
        "tau_conc": 0.06,
        "tau_ecc": 0.06,
        "thick": 0.08,
        "thick_base": 0.00,
        "thick_active": 0.02,
        "thick_total": 0.00,
        "thick_rise": 0.02,
        "act": 0.04,
        "state": 0.12,
        "point3": 0.015,
        "prior": 0.02,
        "prior_sigma_f": 0.55,
        "prior_sigma_r": 0.45,
        "point3_a_floor": 0.10,
        "point3_obs_min": 0.05,
        "point3_obs_max": 3.00,
        "point3_obs_mode": "anchor_ratio",
        "point3_loss_beta": 0.05,
        "point3_stage_mode": "soft",
        "point3_stage_center": 0.52,
        "point3_stage_temp": 9.0,
        "point3_progress_center": 0.50,
        "point3_progress_temp": 8.0,
        "point3_progress_mix": 0.50,
        "point3_stage_floor": 0.12,
        "point3_use_mdf": False,
        "point3_mdf_lambda": 0.0,
        "point3_mdf_clip_low": 0.60,
        "point3_mdf_clip_high": 1.10,
        "point3_residual_mode": "upper_heavy",
        "point3_upper_weight": 1.35,
        "point3_lower_weight": 1.0,
        "point3_focus_mode": "none",
        "point3_focus_center": 0.10,
        "point3_focus_temp": 10.0,
        "point3_focus_floor": 1.0,
        "point3_reliability_mode": "morph_gate",
        "point3_reliability_floor": 0.30,
        "point3_reliability_power": 1.0,
        "point2_reliability_mode": "morph_gate",
        "point2_reliability_floor": 0.40,
        "point2_reliability_power": 1.0,
        "active_balance_mode": "uncertainty",
        "total_balance_mode": "fixed",
        "rise_balance_mode": "uncertainty",
        "rise_stage_mode": "soft",
        "rise_stage_center": 0.55,
        "rise_stage_temp": 10.0,
        "rise_progress_center": 0.55,
        "rise_progress_temp": 8.0,
        "rise_progress_mix": 0.35,
        "rise_stage_floor": 0.20,
        "rise_stage_combine": "mean",
        "rise_loss_type": "smooth_l1",
        "rise_loss_beta": 0.05,
        "thick_pred_obs_center": 0.26,
        "thick_pred_obs_temp": 8.0,
        "support_condition_mode": "factorized_dynamic_heavy",
        "support_film_scale": 0.12,
        "support_offset_scale": 0.26,
        "thick_force_mode": "activation_coupling",
        "thick_force_base_w": 0.35,
        "thick_force_active_w": 0.25,
        "thick_force_rise_w": 0.25,
        "thick_force_shift_w": 0.15,
        "thick_force_gate_mix": 0.30,
        "thick_force_gate_floor": 0.05,
        "thick_force_drive_gain": 0.12,
        "thick_force_couple_loss": 0.18,
        "thick_force_couple_floor": 0.78,
        "thick_force_comp_gain": 0.08,
        "thick_force_point3_mode": "drive",
        "main_reg_mode": "tail_weighted",
        "main_loss_beta": 0.05,
        "main_tail_center": 0.74,
        "main_tail_temp": 8.0,
        "main_tail_gain": 0.35,
        "pair_rank": 0.01,
        "pair_rank_gap": 0.06,
        "pair_rank_temp": 7.0,
        "pair_rank_max_pairs": 0,
        "dyn_phase_mode": "dynamic_share",
        "dyn_phase_floor": 0.92,
        "dyn_phase_gain": 0.15,
        "dyn_phase_power": 1.0,
    },
    "p132_mean_point3_obsratio_asym_point2_supportgen_dyn_actcouple_lite_p3rel_tailonly": {
        "rank": 0.08,
        "boundary": 0.06,
        "dyn": 0.20,
        "tau_total": 0.15,
        "tau_conc": 0.06,
        "tau_ecc": 0.06,
        "thick": 0.08,
        "thick_base": 0.00,
        "thick_active": 0.02,
        "thick_total": 0.00,
        "thick_rise": 0.02,
        "act": 0.04,
        "state": 0.12,
        "point3": 0.015,
        "prior": 0.02,
        "prior_sigma_f": 0.55,
        "prior_sigma_r": 0.45,
        "point3_a_floor": 0.10,
        "point3_obs_min": 0.05,
        "point3_obs_max": 3.00,
        "point3_obs_mode": "anchor_ratio",
        "point3_loss_beta": 0.05,
        "point3_stage_mode": "soft",
        "point3_stage_center": 0.52,
        "point3_stage_temp": 9.0,
        "point3_progress_center": 0.50,
        "point3_progress_temp": 8.0,
        "point3_progress_mix": 0.50,
        "point3_stage_floor": 0.12,
        "point3_use_mdf": False,
        "point3_mdf_lambda": 0.0,
        "point3_mdf_clip_low": 0.60,
        "point3_mdf_clip_high": 1.10,
        "point3_residual_mode": "upper_heavy",
        "point3_upper_weight": 1.35,
        "point3_lower_weight": 1.0,
        "point3_focus_mode": "none",
        "point3_focus_center": 0.10,
        "point3_focus_temp": 10.0,
        "point3_focus_floor": 1.0,
        "point3_reliability_mode": "morph_gate",
        "point3_reliability_floor": 0.30,
        "point3_reliability_power": 1.0,
        "point2_reliability_mode": "morph_gate",
        "point2_reliability_floor": 0.40,
        "point2_reliability_power": 1.0,
        "active_balance_mode": "uncertainty",
        "total_balance_mode": "fixed",
        "rise_balance_mode": "uncertainty",
        "rise_stage_mode": "soft",
        "rise_stage_center": 0.55,
        "rise_stage_temp": 10.0,
        "rise_progress_center": 0.55,
        "rise_progress_temp": 8.0,
        "rise_progress_mix": 0.35,
        "rise_stage_floor": 0.20,
        "rise_stage_combine": "mean",
        "rise_loss_type": "smooth_l1",
        "rise_loss_beta": 0.05,
        "thick_pred_obs_center": 0.26,
        "thick_pred_obs_temp": 8.0,
        "support_condition_mode": "factorized_dynamic_heavy",
        "support_film_scale": 0.12,
        "support_offset_scale": 0.26,
        "thick_force_mode": "activation_coupling",
        "thick_force_base_w": 0.35,
        "thick_force_active_w": 0.25,
        "thick_force_rise_w": 0.25,
        "thick_force_shift_w": 0.15,
        "thick_force_gate_mix": 0.30,
        "thick_force_gate_floor": 0.05,
        "thick_force_drive_gain": 0.12,
        "thick_force_couple_loss": 0.18,
        "thick_force_couple_floor": 0.78,
        "thick_force_comp_gain": 0.08,
        "thick_force_point3_mode": "drive",
        "main_reg_mode": "tail_weighted",
        "main_loss_beta": 0.05,
        "main_tail_center": 0.74,
        "main_tail_temp": 8.0,
        "main_tail_gain": 0.35,
        "pair_rank": 0.0,
        "pair_rank_gap": 0.06,
        "pair_rank_temp": 7.0,
        "pair_rank_max_pairs": 0,
        "dyn_phase_mode": "none",
        "dyn_phase_floor": 1.0,
        "dyn_phase_gain": 0.0,
        "dyn_phase_power": 1.0,
    },
    "p132_mean_point3_obsratio_asym_point2_supportgen_dyn_forceonly_p3rel": {
        "rank": 0.08,
        "boundary": 0.06,
        "dyn": 0.20,
        "tau_total": 0.15,
        "tau_conc": 0.06,
        "tau_ecc": 0.06,
        "thick": 0.08,
        "thick_base": 0.00,
        "thick_active": 0.02,
        "thick_total": 0.00,
        "thick_rise": 0.02,
        "act": 0.04,
        "state": 0.12,
        "point3": 0.015,
        "prior": 0.02,
        "prior_sigma_f": 0.55,
        "prior_sigma_r": 0.45,
        "point3_a_floor": 0.10,
        "point3_obs_min": 0.05,
        "point3_obs_max": 3.00,
        "point3_obs_mode": "anchor_ratio",
        "point3_loss_beta": 0.05,
        "point3_stage_mode": "soft",
        "point3_stage_center": 0.52,
        "point3_stage_temp": 9.0,
        "point3_progress_center": 0.50,
        "point3_progress_temp": 8.0,
        "point3_progress_mix": 0.50,
        "point3_stage_floor": 0.12,
        "point3_use_mdf": False,
        "point3_mdf_lambda": 0.0,
        "point3_mdf_clip_low": 0.60,
        "point3_mdf_clip_high": 1.10,
        "point3_residual_mode": "upper_heavy",
        "point3_upper_weight": 1.35,
        "point3_lower_weight": 1.0,
        "point3_focus_mode": "none",
        "point3_focus_center": 0.10,
        "point3_focus_temp": 10.0,
        "point3_focus_floor": 1.0,
        "point3_reliability_mode": "morph_gate",
        "point3_reliability_floor": 0.30,
        "point3_reliability_power": 1.0,
        "point2_reliability_mode": "morph_gate",
        "point2_reliability_floor": 0.40,
        "point2_reliability_power": 1.0,
        "active_balance_mode": "uncertainty",
        "total_balance_mode": "fixed",
        "rise_balance_mode": "uncertainty",
        "rise_stage_mode": "soft",
        "rise_stage_center": 0.55,
        "rise_stage_temp": 10.0,
        "rise_progress_center": 0.55,
        "rise_progress_temp": 8.0,
        "rise_progress_mix": 0.35,
        "rise_stage_floor": 0.20,
        "rise_stage_combine": "mean",
        "rise_loss_type": "smooth_l1",
        "rise_loss_beta": 0.05,
        "thick_pred_obs_center": 0.26,
        "thick_pred_obs_temp": 8.0,
        "support_condition_mode": "factorized_dynamic_heavy",
        "support_film_scale": 0.12,
        "support_offset_scale": 0.26,
        "thick_force_mode": "force_only",
        "thick_force_base_w": 0.40,
        "thick_force_active_w": 0.20,
        "thick_force_rise_w": 0.25,
        "thick_force_shift_w": 0.15,
        "thick_force_gate_mix": 0.45,
        "thick_force_gate_floor": 0.10,
        "thick_force_drive_gain": 0.00,
        "thick_force_couple_loss": 0.24,
        "thick_force_couple_floor": 0.74,
        "thick_force_comp_gain": 0.00,
        "thick_force_point3_mode": "base",
    },
}
OBS_TARGETS = {
    "rms": {
        "tau_total": "tension_rms_norm",
        "tau_conc": "tension_rms_conc",
        "tau_ecc": "tension_rms_ecc",
    },
    "meanabs": {
        "tau_total": "tension_meanabs_total",
        "tau_conc": "tension_meanabs_conc",
        "tau_ecc": "tension_meanabs_ecc",
    },
    "worknorm": {
        "tau_total": "tension_worknorm_total",
        "tau_conc": "tension_worknorm_conc",
        "tau_ecc": "tension_worknorm_ecc",
    },
}
PHASE_FRAC_COLS = ["phase_frac_conc", "phase_frac_mid", "phase_frac_ecc"]

CONFIG_NAME = os.environ.get("PINN_V2M_P132_CONFIG", "p132_mean_point3_obsratio_asym_point2_decomp_uq").strip() or "p132_mean_point3_obsratio_asym_point2_decomp_uq"
OBS_NAME = os.environ.get("PINN_V2M_P132_TARGET", "meanabs").strip() or "meanabs"
if CONFIG_NAME not in CONFIGS:
    raise RuntimeError(f"Unknown P132 config '{CONFIG_NAME}'. Available: {sorted(CONFIGS)}")
LOSS_WEIGHTS = CONFIGS[CONFIG_NAME]
if OBS_NAME not in OBS_TARGETS:
    raise RuntimeError(f"Unknown observation target: {OBS_NAME}")
TAU_TOTAL_TARGET_COL = OBS_TARGETS[OBS_NAME]["tau_total"]
CONC_PROXY_COL = OBS_TARGETS[OBS_NAME]["tau_conc"]
ECC_PROXY_COL = OBS_TARGETS[OBS_NAME]["tau_ecc"]
OUTPUT_STEM = f"pinn_baseline_v2m_{CONFIG_NAME}"


def safe_trial_baseline(values: np.ndarray, n_ref: int = 2) -> float:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return 1.0
    ref = arr[: min(n_ref, arr.size)]
    med = float(np.median(ref))
    if not np.isfinite(med) or abs(med) <= EPS:
        med = float(np.median(arr))
    return med if np.isfinite(med) and abs(med) > EPS else 1.0


def causal_median(values: np.ndarray, width: int = 3) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    out = np.full(arr.shape, np.nan, dtype=np.float64)
    for idx in range(arr.size):
        lo = max(0, idx - width + 1)
        window = arr[lo : idx + 1]
        window = window[np.isfinite(window)]
        if window.size:
            out[idx] = float(np.median(window))
    return out


def build_point3_observation(df: pd.DataFrame) -> pd.Series:
    out = np.full(len(df), np.nan, dtype=np.float64)
    obs_mode = str(LOSS_WEIGHTS.get("point3_obs_mode", "raw_mid"))
    obs_min = float(LOSS_WEIGHTS.get("point3_obs_min", 0.25))
    obs_max = float(LOSS_WEIGHTS.get("point3_obs_max", 1.25))
    for _, sub in df.groupby("trial_id", sort=False):
        sub = sub.sort_values("rep_index")
        nme_mid = np.clip(sub["nme_mid_norm"].to_numpy(dtype=np.float64), EPS, None)
        if obs_mode == "anchor_ratio":
            ref = safe_trial_baseline(nme_mid, n_ref=SUPPORT_REPS)
            obs = nme_mid / max(ref, EPS)
        else:
            obs = nme_mid
        obs = np.clip(obs, obs_min, obs_max)
        if bool(LOSS_WEIGHTS.get("point3_use_mdf", False)):
            ref = safe_trial_baseline(sub["emg_mdf_mid"].to_numpy(dtype=np.float64), n_ref=SUPPORT_REPS)
            mdf_ratio = np.clip(
                sub["emg_mdf_mid"].to_numpy(dtype=np.float64) / max(ref, EPS),
                float(LOSS_WEIGHTS.get("point3_mdf_clip_low", 0.60)),
                float(LOSS_WEIGHTS.get("point3_mdf_clip_high", 1.10)),
            )
            mdf_ratio = causal_median(mdf_ratio, width=3)
            obs = obs * np.power(np.clip(mdf_ratio, EPS, None), float(LOSS_WEIGHTS.get("point3_mdf_lambda", 0.30)))
        out[sub.index.to_numpy()] = np.clip(
            obs,
            obs_min,
            obs_max,
        )
    return pd.Series(out, index=df.index, name=POINT3_COL)


@dataclass
class TrialSample:
    trial_id: str
    subject: str
    x: np.ndarray
    support_x: np.ndarray
    support_mask: np.ndarray
    y: np.ndarray
    rep_index: np.ndarray
    tau_total_target: np.ndarray
    tau_conc_target: np.ndarray
    tau_ecc_target: np.ndarray
    thick_base_target: np.ndarray
    thick_active_target: np.ndarray
    thick_active_valid: np.ndarray
    thick_active_weight: np.ndarray
    thick_rise_target: np.ndarray
    thick_rise_valid: np.ndarray
    thick_total_target: np.ndarray
    point3_target: np.ndarray
    phase_fracs: np.ndarray


class TrialSequenceDataset(Dataset):
    def __init__(self, trials: list[TrialSample]) -> None:
        self.trials = trials

    def __len__(self) -> int:
        return len(self.trials)

    def __getitem__(self, idx: int) -> dict[str, object]:
        item = self.trials[idx]
        return {
            "trial_id": item.trial_id,
            "subject": item.subject,
            "x": item.x.astype(np.float32),
            "support_x": item.support_x.astype(np.float32),
            "support_mask": item.support_mask.astype(np.float32),
            "y": item.y.astype(np.float32),
            "rep_index": item.rep_index.astype(np.int64),
            "tau_total_target": item.tau_total_target.astype(np.float32),
            "tau_conc_target": item.tau_conc_target.astype(np.float32),
            "tau_ecc_target": item.tau_ecc_target.astype(np.float32),
            "thick_base_target": item.thick_base_target.astype(np.float32),
            "thick_active_target": item.thick_active_target.astype(np.float32),
            "thick_active_valid": item.thick_active_valid.astype(np.float32),
            "thick_active_weight": item.thick_active_weight.astype(np.float32),
            "thick_rise_target": item.thick_rise_target.astype(np.float32),
            "thick_rise_valid": item.thick_rise_valid.astype(np.float32),
            "thick_total_target": item.thick_total_target.astype(np.float32),
            "point3_target": item.point3_target.astype(np.float32),
            "phase_fracs": item.phase_fracs.astype(np.float32),
        }


def collate_trial_batch(batch: list[dict[str, object]]) -> dict[str, object]:
    batch_size = len(batch)
    max_len = max(int(item["x"].shape[0]) for item in batch)
    feat_dim = int(batch[0]["x"].shape[1])
    x_pad = np.zeros((batch_size, max_len, feat_dim), dtype=np.float32)
    y_pad = np.zeros((batch_size, max_len), dtype=np.float32)
    rep_pad = np.full((batch_size, max_len), -1, dtype=np.int64)
    tau_total_pad = np.zeros((batch_size, max_len), dtype=np.float32)
    tau_conc_pad = np.zeros((batch_size, max_len), dtype=np.float32)
    tau_ecc_pad = np.zeros((batch_size, max_len), dtype=np.float32)
    thick_base_pad = np.zeros((batch_size, max_len), dtype=np.float32)
    thick_active_pad = np.zeros((batch_size, max_len), dtype=np.float32)
    thick_active_valid_pad = np.zeros((batch_size, max_len), dtype=np.float32)
    thick_active_weight_pad = np.zeros((batch_size, max_len), dtype=np.float32)
    thick_rise_pad = np.zeros((batch_size, max_len), dtype=np.float32)
    thick_rise_valid_pad = np.zeros((batch_size, max_len), dtype=np.float32)
    thick_total_pad = np.zeros((batch_size, max_len), dtype=np.float32)
    point3_pad = np.zeros((batch_size, max_len), dtype=np.float32)
    phase_pad = np.zeros((batch_size, max_len, 3), dtype=np.float32)
    mask = np.zeros((batch_size, max_len), dtype=bool)
    support_x = np.zeros((batch_size, SUPPORT_REPS, feat_dim), dtype=np.float32)
    support_mask = np.zeros((batch_size, SUPPORT_REPS), dtype=np.float32)
    trial_ids, subjects = [], []
    for bi, item in enumerate(batch):
        seq_len = int(item["x"].shape[0])
        x_pad[bi, :seq_len] = item["x"]
        y_pad[bi, :seq_len] = item["y"]
        rep_pad[bi, :seq_len] = item["rep_index"]
        tau_total_pad[bi, :seq_len] = item["tau_total_target"]
        tau_conc_pad[bi, :seq_len] = item["tau_conc_target"]
        tau_ecc_pad[bi, :seq_len] = item["tau_ecc_target"]
        thick_base_pad[bi, :seq_len] = item["thick_base_target"]
        thick_active_pad[bi, :seq_len] = item["thick_active_target"]
        thick_active_valid_pad[bi, :seq_len] = item["thick_active_valid"]
        thick_active_weight_pad[bi, :seq_len] = item["thick_active_weight"]
        thick_rise_pad[bi, :seq_len] = item["thick_rise_target"]
        thick_rise_valid_pad[bi, :seq_len] = item["thick_rise_valid"]
        thick_total_pad[bi, :seq_len] = item["thick_total_target"]
        point3_pad[bi, :seq_len] = item["point3_target"]
        phase_pad[bi, :seq_len] = item["phase_fracs"]
        mask[bi, :seq_len] = True
        support_x[bi] = item["support_x"]
        support_mask[bi] = item["support_mask"]
        trial_ids.append(str(item["trial_id"]))
        subjects.append(str(item["subject"]))
    return {
        "trial_ids": trial_ids,
        "subjects": subjects,
        "x": torch.tensor(x_pad, dtype=torch.float32),
        "support_x": torch.tensor(support_x, dtype=torch.float32),
        "support_mask": torch.tensor(support_mask, dtype=torch.float32),
        "y": torch.tensor(y_pad, dtype=torch.float32),
        "rep_index": torch.tensor(rep_pad, dtype=torch.long),
        "tau_total_target": torch.tensor(tau_total_pad, dtype=torch.float32),
        "tau_conc_target": torch.tensor(tau_conc_pad, dtype=torch.float32),
        "tau_ecc_target": torch.tensor(tau_ecc_pad, dtype=torch.float32),
        "thick_base_target": torch.tensor(thick_base_pad, dtype=torch.float32),
        "thick_active_target": torch.tensor(thick_active_pad, dtype=torch.float32),
        "thick_active_valid": torch.tensor(thick_active_valid_pad, dtype=torch.float32),
        "thick_active_weight": torch.tensor(thick_active_weight_pad, dtype=torch.float32),
        "thick_rise_target": torch.tensor(thick_rise_pad, dtype=torch.float32),
        "thick_rise_valid": torch.tensor(thick_rise_valid_pad, dtype=torch.float32),
        "thick_total_target": torch.tensor(thick_total_pad, dtype=torch.float32),
        "point3_target": torch.tensor(point3_pad, dtype=torch.float32),
        "phase_fracs": torch.tensor(phase_pad, dtype=torch.float32),
        "mask": torch.tensor(mask, dtype=torch.bool),
    }


def split_inputs(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    e_end = len(EMG_INPUTS)
    k_end = e_end + len(KIN_INPUTS)
    t_end = k_end + len(THICK_INPUTS)
    return x[..., :e_end], x[..., e_end:k_end], x[..., k_end:t_end], x[..., t_end:]


def build_support_descriptors(
    support_x: torch.Tensor,
    support_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    support_w = support_mask.unsqueeze(-1)
    denom = torch.clamp(support_w.sum(dim=1), min=1.0)
    support_mean = (support_x * support_w).sum(dim=1) / denom
    count = torch.clamp(support_mask.sum(dim=1, keepdim=True), min=1.0)
    support_count = count / float(max(SUPPORT_REPS, 1))

    first = support_x[:, 0, :]
    if support_x.shape[1] >= 2:
        second = support_x[:, 1, :]
        has_second = (support_mask[:, 1:2] > 0.5).to(support_x.dtype)
        support_delta = has_second * (second - first)
    else:
        support_delta = torch.zeros_like(first)

    emg_mean, kin_mean, thick_mean, context_mean = split_inputs(support_mean)
    emg_delta, kin_delta, thick_delta, context_delta = split_inputs(support_delta)
    modal_mean = torch.cat(
        [
            emg_mean.mean(dim=-1, keepdim=True),
            kin_mean.mean(dim=-1, keepdim=True),
            thick_mean.mean(dim=-1, keepdim=True),
            context_mean.mean(dim=-1, keepdim=True),
        ],
        dim=-1,
    )
    modal_delta = torch.cat(
        [
            emg_delta.mean(dim=-1, keepdim=True),
            kin_delta.mean(dim=-1, keepdim=True),
            thick_delta.mean(dim=-1, keepdim=True),
            context_delta.mean(dim=-1, keepdim=True),
        ],
        dim=-1,
    )
    static_desc = torch.cat([support_mean, modal_mean, support_count], dim=-1)
    dynamic_desc = torch.cat([support_delta, support_delta.abs(), modal_delta, support_count], dim=-1)
    return static_desc, dynamic_desc


class SupportConditioner(nn.Module):
    def __init__(self, in_dim: int, ctx_dim: int, shared_dim: int) -> None:
        super().__init__()
        self.mode = str(LOSS_WEIGHTS.get("support_condition_mode", "legacy"))
        self.film_scale = float(LOSS_WEIGHTS.get("support_film_scale", 0.10))
        self.offset_scale = float(LOSS_WEIGHTS.get("support_offset_scale", 0.20))
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, 24),
            nn.LayerNorm(24),
            nn.GELU(),
            nn.Dropout(0.05),
            nn.Linear(24, ctx_dim),
            nn.GELU(),
        )
        if self.mode == "legacy":
            self.film_gamma = nn.Linear(ctx_dim, shared_dim)
            self.film_beta = nn.Linear(ctx_dim, shared_dim)
            self.static_head = nn.Linear(ctx_dim, 2)
            self.dynamic_head = nn.Linear(ctx_dim, 4)
        else:
            feat_dim = len(INPUT_FEATURES)
            static_desc_dim = feat_dim + 5
            dynamic_desc_dim = feat_dim * 2 + 5
            self.static_encoder = nn.Sequential(
                nn.Linear(static_desc_dim, 24),
                nn.LayerNorm(24),
                nn.GELU(),
                nn.Dropout(0.04),
                nn.Linear(24, ctx_dim),
                nn.GELU(),
            )
            self.dynamic_encoder = nn.Sequential(
                nn.Linear(dynamic_desc_dim, 28),
                nn.LayerNorm(28),
                nn.GELU(),
                nn.Dropout(0.04),
                nn.Linear(28, ctx_dim),
                nn.GELU(),
            )
            self.ctx_fuse = nn.Sequential(
                nn.Linear(ctx_dim * 3, ctx_dim * 2),
                nn.LayerNorm(ctx_dim * 2),
                nn.GELU(),
                nn.Dropout(0.05),
                nn.Linear(ctx_dim * 2, ctx_dim),
                nn.GELU(),
            )
            self.film_gamma = nn.Linear(ctx_dim, shared_dim)
            self.film_beta = nn.Linear(ctx_dim, shared_dim)
            self.static_head = nn.Linear(ctx_dim * 2, 2)
            self.dynamic_head = nn.Linear(ctx_dim * 2, 4)

    def forward(
        self,
        support_x: torch.Tensor,
        support_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        flat_x = support_x.reshape(support_x.shape[0], -1)
        flat_mask = support_mask.reshape(support_mask.shape[0], -1)
        cond_in = torch.cat([flat_x, flat_mask], dim=-1)
        ctx_base = self.encoder(cond_in)
        if self.mode == "legacy":
            ctx = ctx_base
            static_ctx = ctx_base
            dynamic_ctx = ctx_base
        else:
            static_desc, dynamic_desc = build_support_descriptors(support_x, support_mask)
            static_ctx = self.static_encoder(static_desc)
            dynamic_ctx = self.dynamic_encoder(dynamic_desc)
            if self.mode == "factorized_dynamic_heavy":
                dyn_ctx_weight = 1.20
            else:
                dyn_ctx_weight = 1.0
            ctx = self.ctx_fuse(torch.cat([ctx_base, static_ctx, dyn_ctx_weight * dynamic_ctx], dim=-1))
        gamma = 1.0 + self.film_scale * torch.tanh(self.film_gamma(ctx))
        beta = self.film_scale * torch.tanh(self.film_beta(ctx))
        static_offsets = self.offset_scale * torch.tanh(self.static_head(torch.cat([ctx, static_ctx], dim=-1) if self.mode != "legacy" else ctx))
        dynamic_offsets = self.offset_scale * torch.tanh(self.dynamic_head(torch.cat([ctx, dynamic_ctx], dim=-1) if self.mode != "legacy" else ctx))
        return ctx, gamma, beta, static_offsets, dynamic_offsets


class PhysicsAlignedPINNv2c(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.enc_emg = BranchEncoder(len(EMG_INPUTS), hidden_dim=8, out_dim=4, dropout=0.10)
        self.enc_kin = BranchEncoder(len(KIN_INPUTS), hidden_dim=10, out_dim=6, dropout=0.10)
        self.enc_thick = BranchEncoder(len(THICK_INPUTS), hidden_dim=4, out_dim=2, dropout=0.05)
        self.enc_context = BranchEncoder(len(CONTEXT_INPUTS), hidden_dim=10, out_dim=4, dropout=0.10)

        shared_dim = 16
        ctx_dim = 12
        core_dim = 4 + 6 + 4
        self.conditioner = SupportConditioner(
            in_dim=SUPPORT_REPS * len(INPUT_FEATURES) + SUPPORT_REPS,
            ctx_dim=ctx_dim,
            shared_dim=shared_dim,
        )

        self.shared_core_in = nn.Sequential(
            nn.Linear(core_dim, shared_dim),
            nn.LayerNorm(shared_dim),
            nn.GELU(),
            nn.Dropout(0.10),
        )
        self.shared_core = nn.Sequential(
            nn.Linear(shared_dim, shared_dim),
            nn.LayerNorm(shared_dim),
            nn.GELU(),
            nn.Dropout(0.12),
        )
        self.shared = nn.Sequential(
            nn.Linear(shared_dim, shared_dim),
            nn.LayerNorm(shared_dim),
            nn.GELU(),
            nn.Dropout(0.12),
        )
        self.p_head = nn.Sequential(nn.Linear(shared_dim, 1), nn.Sigmoid())
        self.p_core_head = nn.Sequential(nn.Linear(shared_dim, 1), nn.Sigmoid())
        self.f_head = nn.Sequential(nn.Linear(shared_dim, 1), nn.Sigmoid())
        self.a_emg_head = nn.Sequential(nn.Linear(4, 1), nn.Sigmoid())
        self.a_thick_head = nn.Sequential(nn.Linear(2, 1), nn.Sigmoid())
        self.mix_head = nn.Sequential(nn.Linear(2, 1), nn.Sigmoid())

        mech_dim = shared_dim + 4 + ctx_dim
        thick_dim_legacy = 2 + ctx_dim
        thick_dim = 2 + 6 + 4
        self.v_conc_head = nn.Sequential(nn.Linear(mech_dim, 1), nn.Sigmoid())
        self.v_ecc_head = nn.Sequential(nn.Linear(mech_dim, 1), nn.Sigmoid())
        self.swell_head_legacy = nn.Sequential(nn.Linear(thick_dim_legacy, 1), nn.Sigmoid())
        self.thick_amp_head_legacy = nn.Sequential(nn.Linear(thick_dim_legacy, 1), nn.Sigmoid())
        self.rise_gate_head_legacy = nn.Sequential(nn.Linear(thick_dim_legacy, 1), nn.Sigmoid())
        self.swell_head = nn.Sequential(nn.Linear(thick_dim, 1), nn.Sigmoid())
        self.thick_amp_head = nn.Sequential(nn.Linear(thick_dim, 1), nn.Sigmoid())
        self.rise_gate_head = nn.Sequential(nn.Linear(thick_dim, 1), nn.Sigmoid())
        self.thick_delta_head = nn.Sequential(
            nn.Linear(thick_dim + ctx_dim, 8),
            nn.GELU(),
            nn.Linear(8, 1),
            nn.Tanh(),
        )
        self.thick_confidence_head = nn.Sequential(
            nn.Linear(6, 8),
            nn.GELU(),
            nn.Linear(8, 1),
            nn.Sigmoid(),
        )
        self.phase_state_head = nn.Sequential(
            nn.Linear(29, 12),
            nn.LayerNorm(12),
            nn.GELU(),
            nn.Dropout(0.06),
            nn.Linear(12, 2),
            nn.Tanh(),
        )

        self.log_f_offset = nn.Parameter(torch.tensor(0.0))
        self.log_r_offset = nn.Parameter(torch.tensor(0.0))
        self.log_beta_conc = nn.Parameter(torch.tensor(-0.5))
        self.log_beta_ecc = nn.Parameter(torch.tensor(-0.8))
        self.log_k_tau_base = nn.Parameter(torch.tensor(0.0))
        self.log_k_ecc_gap = nn.Parameter(torch.tensor(-2.2))
        self.log_k_thick = nn.Parameter(torch.tensor(-0.1))
        self.log_k_rise = nn.Parameter(torch.tensor(-0.4))
        self.log_k_swell = nn.Parameter(torch.tensor(-1.2))
        init_active_log = float(-math.log(max(float(LOSS_WEIGHTS.get("thick_active", 0.05)), EPS)))
        init_total_log = float(-math.log(max(float(LOSS_WEIGHTS.get("thick_total", 0.04)), EPS)))
        init_rise_log = float(-math.log(max(float(LOSS_WEIGHTS.get("thick_rise", 0.03)), EPS)))
        self.log_active_balance = nn.Parameter(torch.tensor(init_active_log, dtype=torch.float32))
        self.log_total_balance = nn.Parameter(torch.tensor(init_total_log, dtype=torch.float32))
        self.log_rise_balance = nn.Parameter(torch.tensor(init_rise_log, dtype=torch.float32))
        self.log_gamma_thick = nn.Parameter(torch.tensor(-1.2))

    def physics_params(self, static_offsets: torch.Tensor, dynamic_offsets: torch.Tensor) -> dict[str, torch.Tensor]:
        d_kc, d_ke = static_offsets.unbind(dim=-1)
        d_f, d_r, d_bc, d_be = dynamic_offsets.unbind(dim=-1)
        f_rate = F0 * torch.exp(self.log_f_offset + d_f)
        if bool(LOSS_WEIGHTS.get("freeze_r_rate", False)):
            r_rate = torch.full_like(f_rate, R0)
        else:
            r_rate = R0 * torch.exp(self.log_r_offset + d_r)
        beta_conc = nn.functional.softplus(self.log_beta_conc + d_bc) + EPS
        beta_ecc = nn.functional.softplus(self.log_beta_ecc + d_be) + EPS
        k_tau_conc = nn.functional.softplus(self.log_k_tau_base + d_kc) + EPS
        ecc_gap = nn.functional.softplus(self.log_k_ecc_gap + d_ke) + 0.02
        k_tau_ecc = k_tau_conc * (1.0 + ecc_gap)
        return {
            "f_rate": f_rate,
            "r_rate": r_rate,
            "beta_conc": beta_conc,
            "beta_ecc": beta_ecc,
            "k_tau_conc": k_tau_conc,
            "k_tau_ecc": k_tau_ecc,
        }

    def forward(
        self,
        x: torch.Tensor,
        support_x: torch.Tensor,
        support_mask: torch.Tensor,
        phase_fracs: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        x_emg, x_kin, x_thick, x_context = split_inputs(x)
        _, _, support_thick, _ = split_inputs(support_x)
        shape = x_emg.shape[:-1]
        z_emg = self.enc_emg(x_emg.reshape(-1, x_emg.shape[-1])).reshape(*shape, -1)
        z_kin = self.enc_kin(x_kin.reshape(-1, x_kin.shape[-1])).reshape(*shape, -1)
        z_thick = self.enc_thick(x_thick.reshape(-1, x_thick.shape[-1])).reshape(*shape, -1)
        z_context = self.enc_context(x_context.reshape(-1, x_context.shape[-1])).reshape(*shape, -1)

        support_feat_w = support_mask.unsqueeze(-1)
        support_feat_denom = torch.clamp(support_feat_w.sum(dim=1), min=1.0)
        support_thick_ref_vec = (support_thick * support_feat_w).sum(dim=1) / support_feat_denom
        point2_support_mode = str(LOSS_WEIGHTS.get("point2_support_reference_mode", "none"))
        if point2_support_mode != "none":
            support_centered = support_thick - support_thick_ref_vec[:, None, :]
            support_feat_var = (support_centered.square() * support_feat_w).sum(dim=1) / support_feat_denom
            support_feat_scale = torch.sqrt(torch.clamp(support_feat_var, min=EPS))
            support_feat_scale = torch.clamp(
                support_feat_scale,
                min=float(LOSS_WEIGHTS.get("point2_support_scale_floor", 0.05)),
            )
            x_thick_point2 = x_thick - support_thick_ref_vec[:, None, :]
            if point2_support_mode == "zscore_clip":
                clip_val = float(LOSS_WEIGHTS.get("point2_support_clip", 3.0))
                x_thick_point2 = torch.clamp(
                    x_thick_point2 / support_feat_scale[:, None, :],
                    min=-clip_val,
                    max=clip_val,
                )
            elif point2_support_mode == "center_clip":
                clip_val = float(LOSS_WEIGHTS.get("point2_support_clip", 1.5))
                x_thick_point2 = torch.clamp(x_thick_point2, min=-clip_val, max=clip_val)
            z_thick_point2 = self.enc_thick(x_thick_point2.reshape(-1, x_thick_point2.shape[-1])).reshape(*shape, -1)
            point2_support_scope = str(LOSS_WEIGHTS.get("point2_support_reference_scope", "branch"))
            if point2_support_scope == "auxonly":
                z_thick_gate = z_thick
            else:
                z_thick_gate = z_thick_point2
            support_shift_scale = torch.clamp(
                support_feat_scale.mean(dim=-1, keepdim=True),
                min=float(LOSS_WEIGHTS.get("point2_support_shift_scale_floor", 0.05)),
            )
        else:
            z_thick_point2 = z_thick
            z_thick_gate = z_thick
            support_feat_scale = torch.ones_like(support_thick_ref_vec)
            support_shift_scale = torch.ones((x_thick.shape[0], 1), device=x_thick.device, dtype=x_thick.dtype)

        h = torch.cat([z_emg, z_kin, z_thick, z_context], dim=-1)
        h = self.shared(h.reshape(-1, h.shape[-1])).reshape(*shape, -1)

        ctx, film_gamma, film_beta, static_offsets, dynamic_offsets = self.conditioner(support_x, support_mask)
        h = h * film_gamma[:, None, :] + film_beta[:, None, :]
        core_feat = torch.cat([z_emg, z_kin, z_context], dim=-1)
        h_core = self.shared_core_in(core_feat.reshape(-1, core_feat.shape[-1])).reshape(*shape, -1)
        h_core = h_core * film_gamma[:, None, :] + film_beta[:, None, :]
        h_core = self.shared_core(h_core.reshape(-1, h_core.shape[-1])).reshape(*shape, -1)

        p_full_hat = self.p_head(h).squeeze(-1)
        p_core_hat = self.p_core_head(h_core).squeeze(-1)
        f_hat = self.f_head(h).squeeze(-1)
        a_emg = self.a_emg_head(z_emg).squeeze(-1)
        a_thick = self.a_thick_head(z_thick).squeeze(-1)
        a_mix = self.mix_head(torch.stack([a_emg, a_thick], dim=-1)).squeeze(-1)

        ctx_seq = ctx[:, None, :].expand(-1, h.shape[1], -1)
        mech_feat = torch.cat([h, z_context, ctx_seq], dim=-1)
        v_conc = self.v_conc_head(mech_feat).squeeze(-1)
        v_ecc = self.v_ecc_head(mech_feat).squeeze(-1)

        params = self.physics_params(static_offsets, dynamic_offsets)
        f_rate = params["f_rate"][:, None]
        r_rate = params["r_rate"][:, None]
        beta_conc = params["beta_conc"][:, None]
        beta_ecc = params["beta_ecc"][:, None]
        k_tau_conc = params["k_tau_conc"][:, None]
        k_tau_ecc = params["k_tau_ecc"][:, None]
        capacity = 1.0 - f_hat

        gate_mode = str(LOSS_WEIGHTS.get("thick_gate_mode", "legacy"))
        if gate_mode == "legacy":
            thick_feat = torch.cat([z_thick_gate, ctx_seq], dim=-1)
            swell_gate = self.swell_head_legacy(thick_feat).squeeze(-1)
            thick_amp = self.thick_amp_head_legacy(thick_feat).squeeze(-1)
            rise_gate = self.rise_gate_head_legacy(thick_feat).squeeze(-1)
        else:
            thick_feat = torch.cat([z_thick_gate, z_kin, z_context], dim=-1)
            swell_gate = self.swell_head(thick_feat).squeeze(-1)
            thick_amp = self.thick_amp_head(thick_feat).squeeze(-1)
            rise_gate = self.rise_gate_head(thick_feat).squeeze(-1)
        k_thick = nn.functional.softplus(self.log_k_thick) + EPS
        k_rise = nn.functional.softplus(self.log_k_rise) + EPS
        k_swell = nn.functional.softplus(self.log_k_swell) + EPS
        gamma_thick = torch.sigmoid(self.log_gamma_thick)
        thick_lv_mode = str(LOSS_WEIGHTS.get("thick_lv_mode", "none"))
        if thick_lv_mode == "mid_speed_gate":
            speed_quiet = torch.clamp(1.0 - 0.5 * (v_conc + v_ecc), min=0.0, max=1.0)
            lv_signal = (1.0 - float(LOSS_WEIGHTS.get("thick_lv_speed_mix", 0.40))) * phase_fracs[..., 1] + float(
                LOSS_WEIGHTS.get("thick_lv_speed_mix", 0.40)
            ) * speed_quiet
            thick_lv_gate = float(LOSS_WEIGHTS.get("thick_lv_floor", 0.35)) + (
                1.0 - float(LOSS_WEIGHTS.get("thick_lv_floor", 0.35))
            ) * torch.clamp(lv_signal, min=0.0, max=1.0)
        else:
            thick_lv_gate = torch.ones_like(f_hat)
        precision_drive = a_thick * torch.clamp(1.0 - gamma_thick * f_hat, min=0.0) * thick_lv_gate
        thick_base_raw = k_swell * swell_gate * f_hat
        thick_active_raw = k_thick * thick_amp * precision_drive
        thick_raw = thick_base_raw + thick_active_raw
        thick_base_hat = thick_base_raw / (1.0 + thick_base_raw)
        thick_active_hat = thick_active_raw / (1.0 + thick_active_raw)
        thick_hat = thick_raw / (1.0 + thick_raw)
        thick_rise_raw = k_rise * rise_gate * torch.clamp(1.0 - precision_drive, min=0.0)
        thick_rise_hat = thick_rise_raw / (1.0 + thick_rise_raw)
        thick_aux_feat = torch.cat([z_thick_point2, z_kin, z_context, ctx_seq], dim=-1)
        thick_delta = self.thick_delta_head(thick_aux_feat).squeeze(-1)
        morph_signal = 0.5 * (thick_active_hat + thick_rise_hat).detach()
        thick_morph_gate = torch.sigmoid(
            float(LOSS_WEIGHTS.get("thick_pred_obs_temp", 8.0))
            * (morph_signal - float(LOSS_WEIGHTS.get("thick_pred_obs_center", 0.26)))
        )
        support_w = torch.clamp(support_mask.sum(dim=1, keepdim=True), min=1.0)
        support_thick_ref = (support_thick.mean(dim=-1) * support_mask).sum(dim=1, keepdim=True) / support_w
        thick_support_shift_raw = x_thick.mean(dim=-1) - support_thick_ref
        if point2_support_mode != "none":
            thick_support_shift = torch.relu(thick_support_shift_raw / support_shift_scale)
        else:
            thick_support_shift = torch.relu(thick_support_shift_raw)
        agree_temp = float(LOSS_WEIGHTS.get("thick_confidence_agree_temp", 4.0))
        thick_agreement = torch.sigmoid(-agree_temp * torch.abs(a_thick - a_emg) + 2.0)
        thick_conf_in = torch.stack(
            [
                torch.clamp(morph_signal, 0.0, 1.0),
                torch.clamp(thick_support_shift, 0.0, 3.0) / 3.0,
                torch.clamp(thick_agreement, 0.0, 1.0),
                torch.clamp(thick_active_raw / (1.0 + thick_active_raw), 0.0, 1.0),
                torch.clamp(thick_rise_hat, 0.0, 1.0),
                torch.clamp(p_full_hat.detach(), 0.0, 1.0),
            ],
            dim=-1,
        )
        thick_confidence_raw = self.thick_confidence_head(thick_conf_in).squeeze(-1)
        thick_conf_floor = float(LOSS_WEIGHTS.get("thick_confidence_floor", 0.10))
        thick_confidence = thick_conf_floor + (1.0 - thick_conf_floor) * thick_confidence_raw
        shift_norm = torch.clamp(thick_support_shift, min=0.0)
        shift_norm = shift_norm / (1.0 + shift_norm)
        force_mode = str(LOSS_WEIGHTS.get("thick_force_mode", "none"))
        if force_mode != "none":
            force_drive_raw = (
                float(LOSS_WEIGHTS.get("thick_force_base_w", 0.35)) * thick_base_hat
                + float(LOSS_WEIGHTS.get("thick_force_active_w", 0.25)) * thick_active_hat
                + float(LOSS_WEIGHTS.get("thick_force_rise_w", 0.25)) * thick_rise_hat
                + float(LOSS_WEIGHTS.get("thick_force_shift_w", 0.15)) * shift_norm
            )
            force_gate_mix = float(LOSS_WEIGHTS.get("thick_force_gate_mix", 0.40))
            force_gate_floor = float(LOSS_WEIGHTS.get("thick_force_gate_floor", 0.08))
            thick_force_gate = force_gate_floor + (1.0 - force_gate_floor) * (
                (1.0 - force_gate_mix) * torch.clamp(force_drive_raw, 0.0, 1.0) + force_gate_mix * thick_morph_gate
            )
            thick_force_drive = torch.clamp(force_drive_raw, 0.0, 1.0) * thick_force_gate
            drive_gain = float(LOSS_WEIGHTS.get("thick_force_drive_gain", 0.0))
            comp_gain = float(LOSS_WEIGHTS.get("thick_force_comp_gain", 0.0))
            if force_mode == "activation_coupling":
                a_drive_eff = torch.clamp(
                    a_mix + drive_gain * thick_force_drive * (1.0 - a_mix) + comp_gain * thick_active_hat * (1.0 - a_mix),
                    min=0.0,
                    max=1.0,
                )
            else:
                a_drive_eff = a_mix
            couple_floor = float(LOSS_WEIGHTS.get("thick_force_couple_floor", 0.70))
            couple_loss = float(LOSS_WEIGHTS.get("thick_force_couple_loss", 0.24))
            force_couple_eff = torch.clamp(1.0 - couple_loss * thick_force_drive, min=couple_floor, max=1.0)
            a_force_eff = torch.clamp(a_drive_eff * force_couple_eff, min=0.0, max=1.0)
        else:
            thick_force_drive = torch.zeros_like(thick_hat)
            thick_force_gate = torch.ones_like(thick_hat)
            a_drive_eff = a_mix
            force_couple_eff = torch.ones_like(thick_hat)
            a_force_eff = a_mix
        dyn_mode = str(LOSS_WEIGHTS.get("thick_dyn_mode", "none"))
        if dyn_mode == "drive":
            drive_raw = (
                float(LOSS_WEIGHTS.get("thick_dyn_base_w", 0.35)) * thick_base_hat
                + float(LOSS_WEIGHTS.get("thick_dyn_active_w", 0.20)) * thick_active_hat
                + float(LOSS_WEIGHTS.get("thick_dyn_rise_w", 0.35)) * thick_rise_hat
                + float(LOSS_WEIGHTS.get("thick_dyn_shift_w", 0.10)) * shift_norm
            )
            gate_mix_dyn = float(LOSS_WEIGHTS.get("thick_dyn_gate_mix", 0.35))
            gate_floor_dyn = float(LOSS_WEIGHTS.get("thick_dyn_gate_floor", 0.08))
            dyn_gate = gate_floor_dyn + (1.0 - gate_floor_dyn) * (
                (1.0 - gate_mix_dyn) * torch.clamp(drive_raw, 0.0, 1.0) + gate_mix_dyn * thick_morph_gate
            )
            thick_dyn_drive = torch.clamp(drive_raw, 0.0, 1.0) * dyn_gate
            f_rate_eff = f_rate * (1.0 + float(LOSS_WEIGHTS.get("thick_dyn_f_gain", 0.0)) * thick_dyn_drive)
            r_mult = 1.0 - float(LOSS_WEIGHTS.get("thick_dyn_r_gain", 0.0)) * thick_dyn_drive
            r_rate_eff = r_rate * torch.clamp(r_mult, min=float(LOSS_WEIGHTS.get("thick_dyn_r_floor", 0.65)))
        else:
            thick_dyn_drive = torch.zeros_like(thick_hat)
            f_rate_eff = f_rate
            r_rate_eff = r_rate
        phase_state_mode = str(LOSS_WEIGHTS.get("phase_state_mode", "none"))
        if phase_state_mode in {"shared_residual", "shared_asym_prior"}:
            phase_dynamic_share = torch.clamp(phase_fracs[..., 0] + phase_fracs[..., 2], min=0.0, max=1.0)
            vel_asym = torch.clamp(torch.abs(v_conc - v_ecc), min=0.0, max=1.0)
            vel_mix = float(LOSS_WEIGHTS.get("phase_state_vel_mix", 0.45))
            phase_state_gate = float(LOSS_WEIGHTS.get("phase_state_gate_floor", 0.06)) + (
                1.0 - float(LOSS_WEIGHTS.get("phase_state_gate_floor", 0.06))
            ) * ((1.0 - vel_mix) * phase_dynamic_share + vel_mix * vel_asym)
            phase_state_feat = torch.cat(
                [
                    z_kin,
                    z_context,
                    ctx_seq,
                    phase_fracs,
                    torch.stack([f_hat, a_force_eff, thick_force_drive, thick_dyn_drive], dim=-1),
                ],
                dim=-1,
            )
            phase_state_raw = self.phase_state_head(phase_state_feat).reshape(*shape, 2)
            phase_state_scale = float(LOSS_WEIGHTS.get("phase_state_scale", 0.16)) * phase_state_gate
            if phase_state_mode == "shared_asym_prior":
                asym_drive = torch.relu(phase_state_raw[..., 0])
                ecc_relief = float(LOSS_WEIGHTS.get("phase_state_ecc_relief", 0.55))
                f_conc_eff = torch.clamp(
                    f_hat + phase_state_scale * asym_drive * torch.clamp(1.0 - f_hat, min=0.0),
                    min=0.0,
                    max=1.0,
                )
                f_ecc_eff = torch.clamp(
                    f_hat - ecc_relief * phase_state_scale * asym_drive * torch.clamp(f_hat, min=0.0),
                    min=0.0,
                    max=1.0,
                )
            else:
                f_conc_eff = torch.clamp(
                    f_hat + phase_state_scale * phase_state_raw[..., 0] * torch.clamp(1.0 - f_hat, min=0.0),
                    min=0.0,
                    max=1.0,
                )
                f_ecc_eff = torch.clamp(
                    f_hat + phase_state_scale * phase_state_raw[..., 1] * torch.clamp(1.0 - f_hat, min=0.0),
                    min=0.0,
                    max=1.0,
                )
        else:
            phase_state_gate = torch.zeros_like(f_hat)
            phase_state_raw = torch.zeros(*shape, 2, device=f_hat.device, dtype=f_hat.dtype)
            f_conc_eff = f_hat
            f_ecc_eff = f_hat
        capacity_conc = torch.clamp(1.0 - f_conc_eff, min=0.0)
        capacity_ecc = torch.clamp(1.0 - f_ecc_eff, min=0.0)
        tau_conc_raw = k_tau_conc * a_force_eff * torch.exp(-beta_conc * v_conc) * capacity_conc
        tau_ecc_raw = k_tau_ecc * a_force_eff * torch.exp(-beta_ecc * v_ecc) * capacity_ecc
        tau_conc_hat = tau_conc_raw / (1.0 + tau_conc_raw)
        tau_ecc_hat = tau_ecc_raw / (1.0 + tau_ecc_raw)
        phase_frac_conc = phase_fracs[..., 0]
        phase_frac_mid = phase_fracs[..., 1]
        phase_frac_ecc = phase_fracs[..., 2]
        w_conc = phase_frac_conc + 0.5 * phase_frac_mid
        w_ecc = phase_frac_ecc + 0.5 * phase_frac_mid
        tau_total_hat = w_conc * tau_conc_hat + w_ecc * tau_ecc_hat
        progress_gate = torch.sigmoid(
            float(LOSS_WEIGHTS.get("thick_pred_gate_temp", 8.0))
            * (p_full_hat.detach() - float(LOSS_WEIGHTS.get("thick_pred_gate_center", 0.68)))
        )
        gate_signal_mode = str(LOSS_WEIGHTS.get("thick_gate_signal_mode", "morph"))
        if gate_signal_mode == "confidence":
            gate_signal = thick_confidence
        elif gate_signal_mode == "hybrid":
            conf_mix = float(LOSS_WEIGHTS.get("thick_confidence_mix", 0.55))
            gate_signal = (1.0 - conf_mix) * thick_morph_gate + conf_mix * thick_confidence
        else:
            gate_signal = thick_morph_gate
        gate_mix = float(LOSS_WEIGHTS.get("thick_pred_gate_mix", 0.58))
        gate_floor = float(LOSS_WEIGHTS.get("thick_pred_gate_floor", 0.06))
        thick_pred_gate = gate_floor + (1.0 - gate_floor) * (
            (1.0 - gate_mix) * progress_gate + gate_mix * gate_signal
        )
        if gate_mode == "legacy":
            thick_path_gate = torch.ones_like(thick_pred_gate)
            p_base_hat = p_full_hat
            p_hat = p_full_hat
        elif gate_mode == "residual_only":
            thick_path_gate = torch.ones_like(thick_pred_gate)
            p_base_hat = p_full_hat
            delta_scale = float(LOSS_WEIGHTS.get("thick_pred_delta_scale", 0.55))
            p_hat = torch.sigmoid(safe_logit(p_base_hat) + delta_scale * thick_pred_gate * thick_delta)
        else:
            path_floor = float(LOSS_WEIGHTS.get("thick_path_floor", 0.12))
            thick_path_gate = path_floor + (1.0 - path_floor) * thick_pred_gate
            p_blend_logit = (1.0 - thick_path_gate) * safe_logit(p_core_hat) + thick_path_gate * safe_logit(p_full_hat)
            p_base_hat = torch.sigmoid(p_blend_logit)
            delta_scale = float(LOSS_WEIGHTS.get("thick_pred_delta_scale", 0.55))
            p_hat = torch.sigmoid(safe_logit(p_base_hat) + delta_scale * thick_pred_gate * thick_delta)

        return {
            "p_hat": p_hat,
            "p_base_hat": p_base_hat,
            "p_full_hat": p_full_hat,
            "p_core_hat": p_core_hat,
            "f_hat": f_hat,
            "a_emg": a_emg,
            "a_thick": a_thick,
            "a_mix": a_mix,
            "a_drive_eff": a_drive_eff,
            "a_force_eff": a_force_eff,
            "a_point3_eff": a_drive_eff,
            "force_couple_eff": force_couple_eff,
            "f_conc_eff": f_conc_eff,
            "f_ecc_eff": f_ecc_eff,
            "phase_state_gate": phase_state_gate,
            "phase_state_raw": phase_state_raw,
            "tau_total_hat": tau_total_hat,
            "tau_conc_hat": tau_conc_hat,
            "tau_ecc_hat": tau_ecc_hat,
            "thick_hat": thick_hat,
            "thick_base_hat": thick_base_hat,
            "thick_active_hat": thick_active_hat,
            "thick_rise_hat": thick_rise_hat,
            "thick_pred_gate": thick_pred_gate,
            "thick_morph_gate": thick_morph_gate,
            "thick_support_shift": thick_support_shift,
            "thick_agreement": thick_agreement,
            "thick_confidence": thick_confidence,
            "thick_lv_gate": thick_lv_gate,
            "thick_force_drive": thick_force_drive,
            "thick_force_gate": thick_force_gate,
            "thick_dyn_drive": thick_dyn_drive,
            "thick_path_gate": thick_path_gate,
            "thick_delta": thick_delta,
            "static_offsets": static_offsets,
            "dynamic_offsets": dynamic_offsets,
            "f_rate": f_rate.squeeze(-1),
            "r_rate": r_rate.squeeze(-1),
            "f_rate_eff": f_rate_eff.squeeze(-1),
            "r_rate_eff": r_rate_eff.squeeze(-1),
            "beta_conc": beta_conc.squeeze(-1),
            "beta_ecc": beta_ecc.squeeze(-1),
            "k_tau_conc": k_tau_conc.squeeze(-1),
            "k_tau_ecc": k_tau_ecc.squeeze(-1),
        }


def build_trials_from_df(df: pd.DataFrame) -> list[TrialSample]:
    trials = []
    for trial_id, sub in df.groupby("trial_id", sort=False):
        sub = sub.sort_values("rep_index")
        support_x = np.zeros((SUPPORT_REPS, len(INPUT_FEATURES)), dtype=np.float64)
        support_mask = np.zeros(SUPPORT_REPS, dtype=np.float64)
        support_rows = sub[INPUT_FEATURES].to_numpy(dtype=np.float64)[:SUPPORT_REPS]
        n_support = support_rows.shape[0]
        support_x[:n_support] = support_rows
        support_mask[:n_support] = 1.0
        trials.append(
            TrialSample(
                trial_id=str(trial_id),
                subject=str(sub["subj_key"].iloc[0]),
                x=sub[INPUT_FEATURES].to_numpy(dtype=np.float64),
                support_x=support_x,
                support_mask=support_mask,
                y=sub[TARGET_COL].to_numpy(dtype=np.float64),
                rep_index=sub["rep_index"].to_numpy(dtype=np.int64),
                tau_total_target=sub["tau_total_target_scaled"].to_numpy(dtype=np.float64),
                tau_conc_target=sub["tau_conc_target_scaled"].to_numpy(dtype=np.float64),
                tau_ecc_target=sub["tau_ecc_target_scaled"].to_numpy(dtype=np.float64),
                thick_base_target=sub["thick_base_target_scaled"].to_numpy(dtype=np.float64),
                thick_active_target=sub["thick_active_target_scaled"].to_numpy(dtype=np.float64),
                thick_active_valid=sub["thick_active_valid"].to_numpy(dtype=np.float64),
                thick_active_weight=sub["thick_active_weight"].to_numpy(dtype=np.float64),
                thick_rise_target=sub["thick_rise_target_scaled"].to_numpy(dtype=np.float64),
                thick_rise_valid=sub["thick_rise_valid"].to_numpy(dtype=np.float64),
                thick_total_target=sub["thick_total_target_scaled"].to_numpy(dtype=np.float64),
                point3_target=sub["point3_target"].to_numpy(dtype=np.float64),
                phase_fracs=sub[PHASE_FRAC_COLS].to_numpy(dtype=np.float64),
            )
        )
    return trials


def choose_validation_subject(train_subjects: list[str], fold_idx: int, run_idx: int) -> str:
    if len(train_subjects) < 2:
        raise RuntimeError("Need at least two training subjects for subject-level validation")
    pos = (fold_idx - 1 + run_idx) % len(train_subjects)
    return train_subjects[pos]


def compute_trial_losses(
    model: PhysicsAlignedPINNv2c,
    outputs: dict[str, torch.Tensor],
    y_true: torch.Tensor,
    tau_total_target: torch.Tensor,
    tau_conc_target: torch.Tensor,
    tau_ecc_target: torch.Tensor,
    thick_base_target: torch.Tensor,
    thick_active_target: torch.Tensor,
    thick_active_valid: torch.Tensor,
    thick_active_weight: torch.Tensor,
    thick_rise_target: torch.Tensor,
    thick_rise_valid: torch.Tensor,
    thick_total_target: torch.Tensor,
    point3_target: torch.Tensor,
    phase_fracs: torch.Tensor,
    mask: torch.Tensor,
    margin: float = 0.01,
) -> dict[str, torch.Tensor]:
    p_hat = outputs["p_hat"]
    f_hat = outputs["f_hat"]
    a_emg = outputs["a_emg"]
    a_thick = outputs["a_thick"]
    a_mix = outputs["a_mix"]

    reg = compute_main_regression_loss(p_hat, y_true, mask)
    loss_tau_total = nn.functional.mse_loss(outputs["tau_total_hat"][mask], tau_total_target[mask])
    loss_tau_conc = nn.functional.mse_loss(outputs["tau_conc_hat"][mask], tau_conc_target[mask])
    loss_tau_ecc = nn.functional.mse_loss(outputs["tau_ecc_hat"][mask], tau_ecc_target[mask])
    point2_reliability = build_point2_reliability_weight(outputs, mask)
    loss_thick_base = nn.functional.mse_loss(outputs["thick_base_hat"][mask], thick_base_target[mask])
    active_mask = mask & (thick_active_valid > 0.5)
    if active_mask.any():
        active_w = torch.clamp(thick_active_weight[active_mask] * point2_reliability[active_mask], min=EPS)
        active_sq = (outputs["thick_active_hat"][active_mask] - thick_active_target[active_mask]).square()
        loss_thick_active = torch.sum(active_w * active_sq) / torch.sum(active_w)
    else:
        loss_thick_active = torch.zeros((), device=f_hat.device)
    rise_mask = mask & (thick_rise_valid > 0.5)
    if rise_mask.any():
        rise_stage_weight = build_rise_stage_weight(p_hat, mask) * point2_reliability
        rise_w = torch.clamp(rise_stage_weight[rise_mask], min=EPS)
        rise_point = nn.functional.smooth_l1_loss(
            outputs["thick_rise_hat"][rise_mask],
            thick_rise_target[rise_mask],
            beta=float(LOSS_WEIGHTS.get("rise_loss_beta", 0.05)),
            reduction="none",
        )
        loss_thick_rise = torch.sum(rise_w * rise_point) / torch.sum(rise_w)
    else:
        loss_thick_rise = torch.zeros((), device=f_hat.device)
    total_w = torch.clamp(point2_reliability[mask], min=EPS)
    total_sq = (outputs["thick_hat"][mask] - thick_total_target[mask]).square()
    loss_thick_total = torch.sum(total_w * total_sq) / torch.sum(total_w)
    loss_act = nn.functional.mse_loss(a_emg[mask], a_thick[mask])
    loss_state = nn.functional.mse_loss(f_hat[mask], p_hat[mask].detach())
    loss_point3 = compute_point3_loss(outputs, point3_target, mask)
    loss_phase_state = compute_phase_state_loss(outputs, mask)

    adj_mask = mask[:, 1:] & mask[:, :-1]
    rank = torch.relu(p_hat[:, :-1] - p_hat[:, 1:] + margin)
    loss_rank = rank[adj_mask].mean() if adj_mask.any() else torch.zeros((), device=f_hat.device)
    loss_pair_rank = compute_pairwise_rank_loss(p_hat, y_true, mask)

    lengths = mask.sum(dim=1)
    batch_idx = torch.arange(mask.shape[0], device=mask.device)
    first_idx = torch.zeros_like(lengths)
    last_idx = lengths - 1
    loss_boundary = (
        torch.mean(p_hat[batch_idx, first_idx].square())
        + torch.mean((p_hat[batch_idx, last_idx] - 1.0).square())
        + 0.5 * torch.mean(f_hat[batch_idx, first_idx].square())
        + 0.5 * torch.mean((f_hat[batch_idx, last_idx] - 1.0).square())
    )

    if adj_mask.any():
        f_now = f_hat[:, :-1]
        f_next = f_hat[:, 1:]
        a_now = outputs.get("a_drive_eff", a_mix)[:, :-1]
        f_rate_dyn = outputs.get("f_rate_eff", outputs["f_rate"])
        r_rate_dyn = outputs.get("r_rate_eff", outputs["r_rate"])
        if f_rate_dyn.dim() == 1:
            f_rate_dyn = f_rate_dyn[:, None]
        if r_rate_dyn.dim() == 1:
            r_rate_dyn = r_rate_dyn[:, None]
        if f_rate_dyn.shape[1] == 1:
            f_rate_dyn = f_rate_dyn.expand(-1, a_now.shape[1])
        elif f_rate_dyn.shape[1] != a_now.shape[1]:
            f_rate_dyn = f_rate_dyn[:, : a_now.shape[1]]
        if r_rate_dyn.shape[1] == 1:
            r_rate_dyn = r_rate_dyn.expand(-1, a_now.shape[1])
        elif r_rate_dyn.shape[1] != a_now.shape[1]:
            r_rate_dyn = r_rate_dyn[:, : a_now.shape[1]]
        rhs = f_rate_dyn * a_now * (1.0 - f_now) - r_rate_dyn * f_now
        dyn_res = (f_next - f_now) - rhs
        dyn_weight = build_dyn_phase_weight(phase_fracs, mask)
        dyn_w = torch.clamp(dyn_weight[adj_mask], min=EPS)
        loss_dyn = torch.sum(dyn_w * dyn_res[adj_mask].square()) / torch.sum(dyn_w)
    else:
        loss_dyn = torch.zeros((), device=f_hat.device)

    prior_sigma_f = LOSS_WEIGHTS["prior_sigma_f"]
    prior_sigma_r = LOSS_WEIGHTS["prior_sigma_r"]
    base_prior = (model.log_f_offset / prior_sigma_f).square()
    if not bool(LOSS_WEIGHTS.get("freeze_r_rate", False)):
        base_prior = base_prior + (model.log_r_offset / prior_sigma_r).square()
    base_prior = (
        base_prior
        + 0.25 * model.log_k_ecc_gap.square()
        + 0.10 * model.log_k_rise.square()
        + 0.15 * model.log_gamma_thick.square()
    )
    cond_prior = outputs["static_offsets"].square().mean() + outputs["dynamic_offsets"].square().mean()
    loss_prior = base_prior + cond_prior

    total = (
        reg
        + LOSS_WEIGHTS["rank"] * loss_rank
        + LOSS_WEIGHTS["boundary"] * loss_boundary
        + LOSS_WEIGHTS["dyn"] * loss_dyn
        + LOSS_WEIGHTS.get("pair_rank", 0.0) * loss_pair_rank
        + LOSS_WEIGHTS["tau_total"] * loss_tau_total
        + LOSS_WEIGHTS["tau_conc"] * loss_tau_conc
        + LOSS_WEIGHTS["tau_ecc"] * loss_tau_ecc
        + LOSS_WEIGHTS["thick"] * loss_thick_total
        + LOSS_WEIGHTS.get("thick_base", 0.0) * loss_thick_base
        + build_point2_total_term(model, loss_thick_active, "thick_active", "active")
        + build_point2_total_term(model, loss_thick_total, "thick_total", "total")
        + build_rise_total_term(model, loss_thick_rise)
        + LOSS_WEIGHTS["act"] * loss_act
        + LOSS_WEIGHTS["state"] * loss_state
        + LOSS_WEIGHTS["point3"] * loss_point3
        + LOSS_WEIGHTS.get("phase_state", 0.0) * loss_phase_state
        + LOSS_WEIGHTS["prior"] * loss_prior
    )
    return {"total": total}


def compute_main_regression_loss(p_hat: torch.Tensor, y_true: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    beta = float(LOSS_WEIGHTS.get("main_loss_beta", 0.05))
    point_loss = nn.functional.smooth_l1_loss(p_hat, y_true, beta=beta, reduction="none")
    mode = str(LOSS_WEIGHTS.get("main_reg_mode", "plain"))
    if mode == "plain":
        return point_loss[mask].mean()
    if mode != "tail_weighted":
        raise RuntimeError(f"Unknown main_reg_mode: {mode}")

    center = float(LOSS_WEIGHTS.get("main_tail_center", 0.72))
    temp = float(LOSS_WEIGHTS.get("main_tail_temp", 10.0))
    gain = float(LOSS_WEIGHTS.get("main_tail_gain", 0.50))
    weight = 1.0 + gain * torch.sigmoid(temp * (y_true.detach() - center))
    valid_weight = torch.clamp(weight[mask], min=EPS)
    return torch.sum(valid_weight * point_loss[mask]) / torch.sum(valid_weight)


def compute_pairwise_rank_loss(p_hat: torch.Tensor, y_true: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    base_weight = float(LOSS_WEIGHTS.get("pair_rank", 0.0))
    if base_weight <= EPS:
        return torch.zeros((), device=p_hat.device)

    gap = float(LOSS_WEIGHTS.get("pair_rank_gap", 0.05))
    temp = float(LOSS_WEIGHTS.get("pair_rank_temp", 8.0))
    max_pairs = int(LOSS_WEIGHTS.get("pair_rank_max_pairs", 0))
    losses = []
    for bi in range(mask.shape[0]):
        valid_idx = torch.nonzero(mask[bi], as_tuple=False).squeeze(-1)
        if valid_idx.numel() < 2:
            continue
        yv = y_true[bi, valid_idx]
        pv = p_hat[bi, valid_idx]
        diff_true = yv.unsqueeze(1) - yv.unsqueeze(0)
        pair_mask = torch.triu(torch.ones_like(diff_true, dtype=torch.bool), diagonal=1) & (diff_true.abs() >= gap)
        if not pair_mask.any():
            continue
        pred_diff = pv.unsqueeze(1) - pv.unsqueeze(0)
        signed_margin = torch.sign(diff_true) * pred_diff
        pair_loss = nn.functional.softplus(-temp * signed_margin) / max(temp, EPS)
        selected = pair_loss[pair_mask]
        if max_pairs > 0 and selected.numel() > max_pairs:
            selected = selected[:max_pairs]
        losses.append(selected.mean())
    if not losses:
        return torch.zeros((), device=p_hat.device)
    return torch.stack(losses).mean()


def compute_phase_state_loss(outputs: dict[str, torch.Tensor], mask: torch.Tensor) -> torch.Tensor:
    if float(LOSS_WEIGHTS.get("phase_state", 0.0)) <= EPS:
        return torch.zeros((), device=mask.device)
    f_hat = outputs["f_hat"]
    f_conc_eff = outputs.get("f_conc_eff", f_hat)
    f_ecc_eff = outputs.get("f_ecc_eff", f_hat)
    gate = torch.clamp(outputs.get("phase_state_gate", torch.ones_like(f_hat)).detach(), min=EPS)
    shared_target = f_hat.detach()
    mean_phase = 0.5 * (f_conc_eff + f_ecc_eff)
    anchor_loss = (mean_phase - shared_target).square()
    spread_loss = 0.5 * ((f_conc_eff - shared_target).square() + (f_ecc_eff - shared_target).square())
    total_point = anchor_loss + 0.5 * spread_loss
    valid_w = gate[mask]
    return torch.sum(valid_w * total_point[mask]) / torch.sum(valid_w)


def build_rise_stage_weight(p_hat: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mode = str(LOSS_WEIGHTS.get("rise_stage_mode", "all"))
    base = torch.ones_like(p_hat)
    if mode == "all":
        return torch.where(mask, base, torch.zeros_like(base))

    progress = build_trial_progress(mask)
    p_center = float(LOSS_WEIGHTS.get("rise_stage_center", 0.55))
    p_temp = float(LOSS_WEIGHTS.get("rise_stage_temp", 10.0))
    progress_center = float(LOSS_WEIGHTS.get("rise_progress_center", 0.55))
    progress_temp = float(LOSS_WEIGHTS.get("rise_progress_temp", 8.0))
    progress_mix = float(LOSS_WEIGHTS.get("rise_progress_mix", 0.35))
    stage_floor = float(LOSS_WEIGHTS.get("rise_stage_floor", 0.20))
    combine = str(LOSS_WEIGHTS.get("rise_stage_combine", "mean"))

    w_p = torch.sigmoid(p_temp * (p_hat.detach() - p_center))
    w_progress = torch.sigmoid(progress_temp * (progress - progress_center))
    if combine == "product":
        w = w_p * w_progress
    else:
        w = (1.0 - progress_mix) * w_p + progress_mix * w_progress
    w = stage_floor + (1.0 - stage_floor) * w
    return torch.where(mask, w, torch.zeros_like(w))


def build_rise_total_term(model: PhysicsAlignedPINNv2c, loss_thick_rise: torch.Tensor) -> torch.Tensor:
    balance_mode = str(LOSS_WEIGHTS.get("rise_balance_mode", "fixed"))
    base_weight = float(LOSS_WEIGHTS.get("thick_rise", 0.0))
    if base_weight <= EPS:
        return torch.zeros((), device=loss_thick_rise.device)
    if balance_mode != "uncertainty":
        return loss_thick_rise * base_weight
    log_balance = torch.clamp(model.log_rise_balance, min=-4.0, max=4.0)
    return torch.exp(-log_balance) * loss_thick_rise + log_balance


def build_point2_total_term(
    model: PhysicsAlignedPINNv2c,
    loss_value: torch.Tensor,
    weight_key: str,
    balance_name: str,
) -> torch.Tensor:
    balance_mode = str(LOSS_WEIGHTS.get(f"{balance_name}_balance_mode", "fixed"))
    base_weight = float(LOSS_WEIGHTS.get(weight_key, 0.0))
    if base_weight <= EPS:
        return torch.zeros((), device=loss_value.device)
    if balance_mode != "uncertainty":
        return loss_value * base_weight
    log_attr = f"log_{balance_name}_balance"
    log_balance = torch.clamp(getattr(model, log_attr), min=-4.0, max=4.0)
    return torch.exp(-log_balance) * loss_value + log_balance


def build_point2_reliability_weight(outputs: dict[str, torch.Tensor], mask: torch.Tensor) -> torch.Tensor:
    mode = str(LOSS_WEIGHTS.get("point2_reliability_mode", "none"))
    floor = float(LOSS_WEIGHTS.get("point2_reliability_floor", 1.0))
    power = float(LOSS_WEIGHTS.get("point2_reliability_power", 1.0))
    if mode == "none":
        return torch.where(mask, torch.ones_like(mask, dtype=torch.float32), torch.zeros_like(mask, dtype=torch.float32))
    if mode == "confidence_gate":
        base = outputs.get("thick_confidence", torch.ones_like(mask, dtype=torch.float32))
    else:
        base = outputs.get("thick_morph_gate", torch.ones_like(mask, dtype=torch.float32))
    base = torch.clamp(base.detach(), min=0.0, max=1.0)
    if abs(power - 1.0) > 1e-6:
        base = torch.pow(torch.clamp(base, min=EPS), power)
    weight = floor + (1.0 - floor) * base
    return torch.where(mask, weight, torch.zeros_like(weight))


def build_trial_progress(mask: torch.Tensor) -> torch.Tensor:
    seq_len = mask.shape[1]
    if seq_len <= 1:
        return torch.zeros_like(mask, dtype=torch.float32)
    idx = torch.arange(seq_len, device=mask.device, dtype=torch.float32).unsqueeze(0).expand(mask.shape[0], -1)
    lengths = mask.sum(dim=1, keepdim=True).to(torch.float32)
    denom = torch.clamp(lengths - 1.0, min=1.0)
    progress = idx / denom
    return torch.where(mask, progress.clamp(0.0, 1.0), torch.zeros_like(progress))


def build_dyn_phase_weight(phase_fracs: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mode = str(LOSS_WEIGHTS.get("dyn_phase_mode", "none"))
    step_mask = mask[:, 1:] & mask[:, :-1]
    if mode == "none":
        return torch.where(step_mask, torch.ones_like(step_mask, dtype=torch.float32), torch.zeros_like(step_mask, dtype=torch.float32))

    phase_now = phase_fracs[:, :-1, :]
    phase_next = phase_fracs[:, 1:, :]
    phase_mean = 0.5 * (phase_now + phase_next)
    dynamic_share = torch.clamp(phase_mean[..., 0] + phase_mean[..., 2], min=0.0, max=1.0)
    power = float(LOSS_WEIGHTS.get("dyn_phase_power", 1.0))
    if abs(power - 1.0) > 1e-6:
        dynamic_share = torch.pow(torch.clamp(dynamic_share, min=EPS), power)
    floor = float(LOSS_WEIGHTS.get("dyn_phase_floor", 1.0))
    gain = float(LOSS_WEIGHTS.get("dyn_phase_gain", 0.0))
    weight = floor + gain * dynamic_share
    return torch.where(step_mask, weight, torch.zeros_like(weight))


def build_anchor_skip_mask(mask: torch.Tensor, n_anchor: int = SUPPORT_REPS) -> torch.Tensor:
    if n_anchor <= 0:
        return mask
    valid_order = torch.cumsum(mask.to(torch.int64), dim=1)
    return mask & (valid_order > n_anchor)


def build_anchor_log_ratio(
    values: torch.Tensor,
    mask: torch.Tensor,
    n_anchor: int = SUPPORT_REPS,
    detach_anchor: bool = True,
) -> torch.Tensor:
    safe_values = torch.clamp(values, min=EPS)
    log_values = torch.log(safe_values)
    valid_order = torch.cumsum(mask.to(torch.int64), dim=1)
    anchor_mask = mask & (valid_order <= n_anchor)
    anchor_count = torch.clamp(anchor_mask.sum(dim=1, keepdim=True).to(torch.float32), min=1.0)
    anchor_log = (log_values * anchor_mask.to(log_values.dtype)).sum(dim=1, keepdim=True) / anchor_count
    if detach_anchor:
        anchor_log = anchor_log.detach()
    log_ratio = log_values - anchor_log
    return torch.where(mask, log_ratio, torch.zeros_like(log_ratio))


def build_point3_stage_weight(p_hat: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mode = str(LOSS_WEIGHTS.get("point3_stage_mode", "all"))
    base = torch.ones_like(p_hat)
    if mode == "all":
        return torch.where(mask, base, torch.zeros_like(base))

    progress = build_trial_progress(mask)
    p_center = float(LOSS_WEIGHTS.get("point3_stage_center", 0.45))
    p_temp = float(LOSS_WEIGHTS.get("point3_stage_temp", 8.0))
    progress_center = float(LOSS_WEIGHTS.get("point3_progress_center", 0.35))
    progress_temp = float(LOSS_WEIGHTS.get("point3_progress_temp", 8.0))
    progress_mix = float(LOSS_WEIGHTS.get("point3_progress_mix", 0.55))
    stage_floor = float(LOSS_WEIGHTS.get("point3_stage_floor", 0.15))

    w_p = torch.sigmoid(p_temp * (p_hat.detach() - p_center))
    w_progress = torch.sigmoid(progress_temp * (progress - progress_center))
    w = (1.0 - progress_mix) * w_p + progress_mix * w_progress
    w = stage_floor + (1.0 - stage_floor) * w
    return torch.where(mask, w, torch.zeros_like(w))


def build_point3_reliability_weight(outputs: dict[str, torch.Tensor], mask: torch.Tensor) -> torch.Tensor:
    mode = str(LOSS_WEIGHTS.get("point3_reliability_mode", "none"))
    if mode == "none":
        return torch.where(mask, torch.ones_like(mask, dtype=torch.float32), torch.zeros_like(mask, dtype=torch.float32))
    floor = float(LOSS_WEIGHTS.get("point3_reliability_floor", 1.0))
    power = float(LOSS_WEIGHTS.get("point3_reliability_power", 1.0))
    if mode == "morph_gate":
        base = outputs.get("thick_morph_gate", torch.ones_like(mask, dtype=torch.float32))
    elif mode == "confidence_gate":
        base = outputs.get("thick_confidence", torch.ones_like(mask, dtype=torch.float32))
    else:
        base = torch.ones_like(mask, dtype=torch.float32)
    base = torch.clamp(base.detach(), min=0.0, max=1.0)
    if abs(power - 1.0) > 1e-6:
        base = torch.pow(torch.clamp(base, min=EPS), power)
    weight = floor + (1.0 - floor) * base
    return torch.where(mask, weight, torch.zeros_like(weight))


def compute_point3_loss(
    outputs: dict[str, torch.Tensor],
    point3_target: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    valid_mask = build_anchor_skip_mask(mask, n_anchor=SUPPORT_REPS)
    if not bool(valid_mask.any()):
        return torch.zeros((), device=mask.device)

    a_floor = float(LOSS_WEIGHTS.get("point3_a_floor", 0.10))
    obs_min = float(LOSS_WEIGHTS.get("point3_obs_min", 0.25))
    obs_max = float(LOSS_WEIGHTS.get("point3_obs_max", 1.25))
    beta = float(LOSS_WEIGHTS.get("point3_loss_beta", 0.08))

    a_src = outputs.get("a_point3_eff", outputs["a_mix"])
    a_safe = a_floor + (1.0 - a_floor) * torch.clamp(a_src, 0.0, 1.0)
    q_pred = torch.clamp(outputs["tau_total_hat"], min=EPS) / torch.clamp(a_safe, min=EPS)
    point3_pred = build_anchor_log_ratio(q_pred, mask, n_anchor=SUPPORT_REPS, detach_anchor=True)
    point3_obs = torch.log(torch.clamp(point3_target, min=obs_min, max=obs_max))

    stage_weight = build_point3_stage_weight(outputs["p_hat"], mask)
    reliability_weight = build_point3_reliability_weight(outputs, mask)
    residual = point3_pred - point3_obs
    loss_point = nn.functional.smooth_l1_loss(point3_pred, point3_obs, reduction="none", beta=beta)

    residual_mode = str(LOSS_WEIGHTS.get("point3_residual_mode", "symmetric"))
    upper_weight = float(LOSS_WEIGHTS.get("point3_upper_weight", 1.0))
    lower_weight = float(LOSS_WEIGHTS.get("point3_lower_weight", 1.0))
    if residual_mode == "upper_heavy":
        residual_weight = torch.where(residual > 0.0, torch.full_like(residual, upper_weight), torch.full_like(residual, lower_weight))
    else:
        residual_weight = torch.ones_like(residual)

    focus_mode = str(LOSS_WEIGHTS.get("point3_focus_mode", "none"))
    if focus_mode == "decline_soft":
        decline = torch.clamp(-point3_obs, min=0.0)
        focus_center = float(LOSS_WEIGHTS.get("point3_focus_center", 0.14))
        focus_temp = float(LOSS_WEIGHTS.get("point3_focus_temp", 12.0))
        focus_floor = float(LOSS_WEIGHTS.get("point3_focus_floor", 0.45))
        focus_weight = focus_floor + (1.0 - focus_floor) * torch.sigmoid(focus_temp * (decline - focus_center))
    else:
        focus_weight = torch.ones_like(point3_obs)

    full_weight = stage_weight * reliability_weight * residual_weight * focus_weight
    weight = torch.clamp(full_weight[valid_mask], min=EPS)
    return torch.sum(weight * loss_point[valid_mask]) / torch.sum(weight)


@dataclass
class FoldArtifacts:
    pred: np.ndarray
    true: np.ndarray
    trial_ids: list[str]
    rep_index: np.ndarray
    val_subject: str
    best_epoch: int
    best_val_mae: float
    mean_f_rate: float
    mean_r_rate: float
    mean_beta_conc: float
    mean_beta_ecc: float
    mean_k_tau_conc: float
    mean_k_tau_ecc: float


def trial_predictions(model: PhysicsAlignedPINNv2c, loader: DataLoader, device: torch.device):
    preds, trues, trial_ids, rep_idxs = [], [], [], []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            out = model(
                batch["x"].to(device),
                batch["support_x"].to(device),
                batch["support_mask"].to(device),
                batch["phase_fracs"].to(device),
            )["p_hat"].cpu()
            y = batch["y"].cpu()
            rep = batch["rep_index"].cpu()
            m = batch["mask"].cpu()
            for bi, trial_id in enumerate(batch["trial_ids"]):
                valid = m[bi].numpy().astype(bool)
                preds.extend(out[bi, valid].numpy().tolist())
                trues.extend(y[bi, valid].numpy().tolist())
                rep_idxs.extend(rep[bi, valid].numpy().tolist())
                trial_ids.extend([trial_id] * int(valid.sum()))
    return np.asarray(preds), np.asarray(trues), trial_ids, np.asarray(rep_idxs, dtype=np.int64)


def summarize_loader_params(model: PhysicsAlignedPINNv2c, loader: DataLoader, device: torch.device) -> dict[str, float]:
    rows = []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            out = model(
                batch["x"].to(device),
                batch["support_x"].to(device),
                batch["support_mask"].to(device),
                batch["phase_fracs"].to(device),
            )
            rows.append(
                [
                    float(out["f_rate"].mean().cpu().item()),
                    float(out["r_rate"].mean().cpu().item()),
                    float(out.get("f_rate_eff", out["f_rate"]).mean().cpu().item()),
                    float(out.get("r_rate_eff", out["r_rate"]).mean().cpu().item()),
                    float(out["beta_conc"].mean().cpu().item()),
                    float(out["beta_ecc"].mean().cpu().item()),
                    float(out["k_tau_conc"].mean().cpu().item()),
                    float(out["k_tau_ecc"].mean().cpu().item()),
                ]
            )
    arr = np.asarray(rows, dtype=np.float64)
    return {
        "f_rate": float(arr[:, 0].mean()) if arr.size else np.nan,
        "r_rate": float(arr[:, 1].mean()) if arr.size else np.nan,
        "f_rate_eff": float(arr[:, 2].mean()) if arr.size else np.nan,
        "r_rate_eff": float(arr[:, 3].mean()) if arr.size else np.nan,
        "beta_conc": float(arr[:, 4].mean()) if arr.size else np.nan,
        "beta_ecc": float(arr[:, 5].mean()) if arr.size else np.nan,
        "k_tau_conc": float(arr[:, 6].mean()) if arr.size else np.nan,
        "k_tau_ecc": float(arr[:, 7].mean()) if arr.size else np.nan,
    }


def transform_targets(df_fit: pd.DataFrame, df_other: pd.DataFrame):
    tau_low, tau_high = fit_robust_minmax(df_fit[TAU_TOTAL_TARGET_COL].to_numpy(dtype=np.float64))
    conc_low, conc_high = fit_robust_minmax(df_fit[CONC_PROXY_COL].to_numpy(dtype=np.float64))
    ecc_low, ecc_high = fit_robust_minmax(df_fit[ECC_PROXY_COL].to_numpy(dtype=np.float64))
    thick_base_low, thick_base_high = fit_robust_minmax(df_fit[THICK_BASE_TARGET_COL].to_numpy(dtype=np.float64))
    thick_active_low, thick_active_high = fit_robust_minmax(df_fit[THICK_ACTIVE_TARGET_COL].to_numpy(dtype=np.float64))
    thick_rise_low, thick_rise_high = fit_robust_minmax(df_fit[THICK_RISE_TARGET_COL].to_numpy(dtype=np.float64))
    thick_total_low, thick_total_high = fit_robust_minmax(df_fit[THICK_TOTAL_TARGET_COL].to_numpy(dtype=np.float64))

    def apply(df_in: pd.DataFrame) -> pd.DataFrame:
        df_out = df_in.copy()
        df_out["tau_total_target_scaled"] = apply_robust_minmax(df_in[TAU_TOTAL_TARGET_COL].to_numpy(dtype=np.float64), tau_low, tau_high)
        df_out["tau_conc_target_scaled"] = apply_robust_minmax(df_in[CONC_PROXY_COL].to_numpy(dtype=np.float64), conc_low, conc_high)
        df_out["tau_ecc_target_scaled"] = apply_robust_minmax(df_in[ECC_PROXY_COL].to_numpy(dtype=np.float64), ecc_low, ecc_high)
        df_out["thick_base_target_scaled"] = apply_robust_minmax(df_in[THICK_BASE_TARGET_COL].to_numpy(dtype=np.float64), thick_base_low, thick_base_high)
        df_out["thick_active_target_scaled"] = apply_robust_minmax(df_in[THICK_ACTIVE_TARGET_COL].to_numpy(dtype=np.float64), thick_active_low, thick_active_high)
        df_out["thick_rise_target_scaled"] = apply_robust_minmax(df_in[THICK_RISE_TARGET_COL].to_numpy(dtype=np.float64), thick_rise_low, thick_rise_high)
        df_out["thick_total_target_scaled"] = apply_robust_minmax(df_in[THICK_TOTAL_TARGET_COL].to_numpy(dtype=np.float64), thick_total_low, thick_total_high)
        df_out["point3_target"] = np.clip(
            df_in[POINT3_COL].to_numpy(dtype=np.float64),
            float(LOSS_WEIGHTS.get("point3_obs_min", 0.25)),
            float(LOSS_WEIGHTS.get("point3_obs_max", 1.25)),
        )
        return df_out

    return apply(df_fit), apply(df_other)


def train_one_fold(
    df_train: pd.DataFrame,
    df_test: pd.DataFrame,
    fold_idx: int,
    run_idx: int,
    device: torch.device,
    max_epochs: int = 260,
    batch_size: int = 8,
    lr: float = 1e-3,
    weight_decay: float = 1e-3,
    patience: int = 32,
) -> FoldArtifacts:
    train_subjects = sorted(df_train["subj_key"].astype(str).unique().tolist())
    val_subject = choose_validation_subject(train_subjects, fold_idx=fold_idx, run_idx=run_idx)
    df_fit = df_train[df_train["subj_key"].astype(str) != val_subject].copy()
    df_val = df_train[df_train["subj_key"].astype(str) == val_subject].copy()
    if df_fit.empty or df_val.empty:
        raise RuntimeError(f"Invalid train/val split for fold {fold_idx}, run {run_idx}, val={val_subject}")

    x_fit = df_fit[INPUT_FEATURES].to_numpy(dtype=np.float64)
    medians, lows, highs = fit_cleaner(x_fit)

    def transform_inputs(df_in: pd.DataFrame, fit_scalers=None):
        df_out = df_in.copy()
        df_out.loc[:, INPUT_FEATURES] = apply_cleaner(df_in[INPUT_FEATURES].to_numpy(dtype=np.float64), medians, lows, highs)
        if fit_scalers is None:
            scaler_emg = StandardScaler().fit(df_out[EMG_INPUTS])
            scaler_kin = StandardScaler().fit(df_out[KIN_INPUTS])
            scaler_thick = StandardScaler().fit(df_out[THICK_INPUTS])
            scaler_context = StandardScaler().fit(df_out[CONTEXT_INPUTS])
        else:
            scaler_emg, scaler_kin, scaler_thick, scaler_context = fit_scalers
        df_out.loc[:, EMG_INPUTS] = scaler_emg.transform(df_out[EMG_INPUTS])
        df_out.loc[:, KIN_INPUTS] = scaler_kin.transform(df_out[KIN_INPUTS])
        df_out.loc[:, THICK_INPUTS] = scaler_thick.transform(df_out[THICK_INPUTS])
        df_out.loc[:, CONTEXT_INPUTS] = scaler_context.transform(df_out[CONTEXT_INPUTS])
        return df_out, (scaler_emg, scaler_kin, scaler_thick, scaler_context)

    df_fit_norm, scalers = transform_inputs(df_fit)
    df_val_norm, _ = transform_inputs(df_val, scalers)
    df_test_norm, _ = transform_inputs(df_test, scalers)
    df_fit_ready, df_val_ready = transform_targets(df_fit_norm, df_val_norm)
    _, df_test_ready = transform_targets(df_fit_norm, df_test_norm)

    train_loader = DataLoader(TrialSequenceDataset(build_trials_from_df(df_fit_ready)), batch_size=batch_size, shuffle=True, collate_fn=collate_trial_batch)
    val_loader = DataLoader(TrialSequenceDataset(build_trials_from_df(df_val_ready)), batch_size=batch_size, shuffle=False, collate_fn=collate_trial_batch)
    test_loader = DataLoader(TrialSequenceDataset(build_trials_from_df(df_test_ready)), batch_size=batch_size, shuffle=False, collate_fn=collate_trial_batch)

    model = PhysicsAlignedPINNv2c().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    best_state, best_val_mae, best_epoch, wait = None, math.inf, 0, 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        for batch in train_loader:
            outputs = model(
                batch["x"].to(device),
                batch["support_x"].to(device),
                batch["support_mask"].to(device),
                batch["phase_fracs"].to(device),
            )
            losses = compute_trial_losses(
                model,
                outputs,
                batch["y"].to(device),
                batch["tau_total_target"].to(device),
                batch["tau_conc_target"].to(device),
                batch["tau_ecc_target"].to(device),
                batch["thick_base_target"].to(device),
                batch["thick_active_target"].to(device),
                batch["thick_active_valid"].to(device),
                batch["thick_active_weight"].to(device),
                batch["thick_rise_target"].to(device),
                batch["thick_rise_valid"].to(device),
                batch["thick_total_target"].to(device),
                batch["point3_target"].to(device),
                batch["phase_fracs"].to(device),
                batch["mask"].to(device),
            )
            optimizer.zero_grad()
            losses["total"].backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

        val_pred, val_true, _, _ = trial_predictions(model, val_loader, device)
        val_mae = mean_absolute_error(val_true, np.clip(val_pred, 0.0, 1.0))
        if val_mae < best_val_mae - 1e-6:
            best_val_mae = float(val_mae)
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    if best_state is None:
        raise RuntimeError(f"No best checkpoint found for fold {fold_idx}, run {run_idx}")

    model.load_state_dict(best_state)
    pred_test, true_test, trial_ids, rep_idx = trial_predictions(model, test_loader, device)
    params = summarize_loader_params(model, test_loader, device)
    return FoldArtifacts(
        pred=np.clip(pred_test, 0.0, 1.0),
        true=true_test,
        trial_ids=trial_ids,
        rep_index=rep_idx,
        val_subject=val_subject,
        best_epoch=best_epoch,
        best_val_mae=best_val_mae,
        mean_f_rate=params.get("f_rate_eff", params["f_rate"]),
        mean_r_rate=params.get("r_rate_eff", params["r_rate"]),
        mean_beta_conc=params["beta_conc"],
        mean_beta_ecc=params["beta_ecc"],
        mean_k_tau_conc=params["k_tau_conc"],
        mean_k_tau_ecc=params["k_tau_ecc"],
    )


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = pd.read_pickle(DATA_PATH).copy()
    df_point2 = pd.read_pickle(POINT2_DATA_PATH).copy()
    merge_keys = ["subject_id", "trial_id", "rep_index"]
    point2_extra_cols = [
        THICK_BASE_TARGET_COL,
        THICK_ACTIVE_TARGET_COL,
        THICK_RISE_TARGET_COL,
        THICK_RISE_VALID_COL,
    ]
    missing_point2 = [c for c in [*merge_keys, *point2_extra_cols] if c not in df_point2.columns]
    if missing_point2:
        raise RuntimeError(f"Point-2 dataset missing required columns: {missing_point2}")
    df = df.merge(
        df_point2[merge_keys + point2_extra_cols].drop_duplicates(merge_keys),
        on=merge_keys,
        how="left",
        suffixes=("", "_p2"),
    )
    if df[point2_extra_cols].isna().any().any():
        missing_rows = int(df[point2_extra_cols].isna().any(axis=1).sum())
        raise RuntimeError(f"Point-2 merge introduced missing targets for {missing_rows} rows")
    required_cols = [
        *EMG_INPUTS,
        *KIN_INPUTS,
        *CONTEXT_INPUTS,
        *PHASE_FRAC_COLS,
        "res_peak_valley_norm",
        TAU_TOTAL_TARGET_COL,
        CONC_PROXY_COL,
        ECC_PROXY_COL,
        "res_activation_flex_diff_base_norm",
        THICK_BASE_TARGET_COL,
        THICK_ACTIVE_TARGET_COL,
        THICK_RISE_TARGET_COL,
        THICK_RISE_VALID_COL,
        TARGET_COL,
        "subject_id",
        "trial_id",
        "rep_index",
    ]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise RuntimeError(f"Dataset missing required columns: {missing}")

    df["log_res_peak_valley_norm"] = np.log1p(np.clip(df["res_peak_valley_norm"].to_numpy(dtype=np.float64), 0.0, None))
    df["log_res_activation_flex_diff_base_norm"] = np.log1p(np.clip(df["res_activation_flex_diff_base_norm"].to_numpy(dtype=np.float64), 0.0, None))
    df["thick_active_valid"] = 1.0
    df["thick_active_weight"] = 1.0
    df["thick_rise_valid"] = df[THICK_RISE_VALID_COL].astype(np.float64)
    if bool(LOSS_WEIGHTS.get("point3_use_mdf", False)) and "emg_mdf_mid" not in df.columns:
        raise RuntimeError("Dataset missing required column 'emg_mdf_mid' for MDF-augmented Point 3")
    df[POINT3_COL] = build_point3_observation(df)
    df["subj_key"] = extract_subject_key(df["subject_id"]).astype(str)
    subjects = sorted(df["subj_key"].unique().tolist())

    print("=" * 72)
    print(f"  PINN Baseline v2m P132 [{OBS_NAME} | {CONFIG_NAME}]")
    print("=" * 72)
    print(f"[DATA] {DATA_PATH}")
    print(f"[DATA] point2={POINT2_DATA_PATH}")
    print(f"[SHAPE] samples={len(df)} input_features={len(INPUT_FEATURES)} subjects={len(subjects)}")
    fold_rows, pred_rows, all_true, all_pred = [], [], [], []

    for fold_idx, subj in enumerate(subjects, start=1):
        df_train = df.loc[df["subj_key"] != subj].copy()
        df_test = df.loc[df["subj_key"] == subj].copy()
        preds_runs, val_subjects = [], []
        run_epochs, run_val_maes = [], []
        run_f, run_r, run_bc, run_be, run_kc, run_ke = [], [], [], [], [], []
        for run_idx in range(N_RUNS):
            set_global_seed(20260415 + fold_idx * 10 + run_idx)
            artifacts = train_one_fold(df_train, df_test, fold_idx, run_idx, device)
            preds_runs.append(artifacts.pred)
            val_subjects.append(artifacts.val_subject)
            run_epochs.append(artifacts.best_epoch)
            run_val_maes.append(artifacts.best_val_mae)
            run_f.append(artifacts.mean_f_rate)
            run_r.append(artifacts.mean_r_rate)
            run_bc.append(artifacts.mean_beta_conc)
            run_be.append(artifacts.mean_beta_ecc)
            run_kc.append(artifacts.mean_k_tau_conc)
            run_ke.append(artifacts.mean_k_tau_ecc)

        pred_avg = np.clip(np.mean(np.vstack(preds_runs), axis=0), 0.0, 1.0)
        true = artifacts.true
        mae = mean_absolute_error(true, pred_avg)
        r2 = safe_r2(true, pred_avg)
        rho = safe_spearman(true, pred_avg)
        fold_rows.append({"fold": fold_idx, "subject": str(subj), "n_samples": int(true.size), "n_trials": int(df_test['trial_id'].nunique()), "MAE": float(mae), "R2": r2, "Spearman_rho": rho, "avg_best_epoch": float(np.mean(run_epochs)), "avg_best_val_mae": float(np.mean(run_val_maes)), "val_subjects": "|".join(val_subjects), "mean_F": float(np.mean(run_f)), "mean_R": float(np.mean(run_r)), "mean_beta_conc": float(np.mean(run_bc)), "mean_beta_ecc": float(np.mean(run_be)), "mean_k_tau_conc": float(np.mean(run_kc)), "mean_k_tau_ecc": float(np.mean(run_ke))})
        df_test_sorted = df_test.sort_values(["trial_id", "rep_index"]).reset_index(drop=True)
        for i, (_, row) in enumerate(df_test_sorted.iterrows()):
            pred_rows.append({"fold": fold_idx, "subject": str(subj), "trial_id": str(row["trial_id"]), "rep_index": int(row["rep_index"]), "y_true": float(true[i]), "y_pred": float(pred_avg[i])})
        all_true.extend(true.tolist())
        all_pred.extend(pred_avg.tolist())
        print(f"[FOLD {fold_idx:02d}/{len(subjects):02d}] subj={subj} n={len(true):3d} MAE={mae:.4f} R2={r2:.4f} rho={rho:.4f} F={np.mean(run_f):.5f} R={np.mean(run_r):.5f}")

    y_true_all = np.asarray(all_true, dtype=np.float64)
    y_pred_all = np.asarray(all_pred, dtype=np.float64)
    global_mae = mean_absolute_error(y_true_all, y_pred_all)
    global_r2 = safe_r2(y_true_all, y_pred_all)
    global_rho = safe_spearman(y_true_all, y_pred_all)
    folds_df = pd.DataFrame(fold_rows)
    preds_df = pd.DataFrame(pred_rows)
    phase_df = pd.DataFrame(phase_mae_rows(y_true_all, y_pred_all))
    tail_df = pd.DataFrame([high_fatigue_row(y_true_all, y_pred_all, threshold=0.80)])
    audit_src = CURRENT_AUDIT_PATH if CURRENT_AUDIT_PATH.exists() else AUDIT_PATH
    audit_df = pd.read_csv(audit_src)
    audit_selected = audit_df[audit_df["feature"].isin(INPUT_FEATURES)].copy()

    folds_path = SCRIPT_DIR / f"{OUTPUT_STEM}_loso_fold_metrics.csv"
    preds_path = SCRIPT_DIR / f"{OUTPUT_STEM}_loso_predictions.csv"
    phase_path = SCRIPT_DIR / f"{OUTPUT_STEM}_phase_metrics.csv"
    tail_path = SCRIPT_DIR / f"{OUTPUT_STEM}_tail_metrics.csv"
    audit_path = SCRIPT_DIR / f"{OUTPUT_STEM}_selected_feature_audit.csv"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = RESULTS_DIR / f"{OUTPUT_STEM}_summary.txt"
    fig_path = RESULTS_DIR / f"{OUTPUT_STEM}_results.png"
    config_path = SCRIPT_DIR / f"{OUTPUT_STEM}_config.json"
    folds_df.to_csv(folds_path, index=False, encoding="utf-8-sig")
    preds_df.to_csv(preds_path, index=False, encoding="utf-8-sig")
    phase_df.to_csv(phase_path, index=False, encoding="utf-8-sig")
    tail_df.to_csv(tail_path, index=False, encoding="utf-8-sig")
    audit_selected.to_csv(audit_path, index=False, encoding="utf-8-sig")
    config_path.write_text(
        json.dumps(
            {
                "data_path": str(DATA_PATH),
                "point2_data_path": str(POINT2_DATA_PATH),
                "audit_path": str(audit_src),
                "observation_target": OBS_NAME,
                "input_features": INPUT_FEATURES,
                "phase_fraction_cols": PHASE_FRAC_COLS,
                "support_reps": SUPPORT_REPS,
                "tau_total_target_col": TAU_TOTAL_TARGET_COL,
                "tau_conc_target_col": CONC_PROXY_COL,
                "tau_ecc_target_col": ECC_PROXY_COL,
                "thick_base_target_col": THICK_BASE_TARGET_COL,
                "thick_active_target_col": THICK_ACTIVE_TARGET_COL,
                "thick_rise_target_col": THICK_RISE_TARGET_COL,
                "thick_rise_valid_col": THICK_RISE_VALID_COL,
                "thick_total_target_col": THICK_TOTAL_TARGET_COL,
                "point3_observation_col": POINT3_COL,
                "loss_weights": LOSS_WEIGHTS,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    late_metrics = parse_summary_metrics(LATE_SUMMARY_PATH) if LATE_SUMMARY_PATH.exists() else {}
    p1_metrics = parse_summary_metrics(POINT1_MODEL_DIR / "pinn_baseline_v2f_meanabs_obs_compare_summary.txt") if (POINT1_MODEL_DIR / "pinn_baseline_v2f_meanabs_obs_compare_summary.txt").exists() else {}
    p12_metrics = parse_summary_metrics(SCRIPT_DIR.parent / "p12_mean_point2" / "pinn_baseline_v2k_p12_continuous_gate_main_uncertainty_summary.txt") if (SCRIPT_DIR.parent / "p12_mean_point2" / "pinn_baseline_v2k_p12_continuous_gate_main_uncertainty_summary.txt").exists() else {}
    p13_metrics = parse_summary_metrics(SCRIPT_DIR.parent / "p13_mean_point3" / "pinn_baseline_v2j_p13_mean_point3_obsratio_asym_summary.txt") if (SCRIPT_DIR.parent / "p13_mean_point3" / "pinn_baseline_v2j_p13_mean_point3_obsratio_asym_summary.txt").exists() else {}
    p123_metrics = parse_summary_metrics(SCRIPT_DIR.parent / "p123_mean_point2_point3" / "pinn_baseline_v2k_p123_continuous_gate_main_uncertainty_point3_obsratio_asym_relgate_summary.txt") if (SCRIPT_DIR.parent / "p123_mean_point2_point3" / "pinn_baseline_v2k_p123_continuous_gate_main_uncertainty_point3_obsratio_asym_relgate_summary.txt").exists() else {}
    lines = [
        "=" * 72,
        f"PINN Baseline v2m P132 [{OBS_NAME} | {CONFIG_NAME}]",
        "=" * 72,
        f"DATA={DATA_PATH}",
        f"POINT2_DATA={POINT2_DATA_PATH}",
        f"SAMPLES={len(df)}",
        f"INPUT_FEATURES={len(INPUT_FEATURES)}",
        f"SUPPORT_REPS={SUPPORT_REPS}",
        f"SUBJECTS={len(subjects)}",
        f"POINT3_OBS={POINT3_COL}",
        f"GLOBAL_MAE={global_mae:.6f}",
        f"GLOBAL_R2={global_r2:.6f}",
        f"GLOBAL_SPEARMAN={global_rho:.6f}",
        f"HIGH_FATIGUE_MAE_P>=0.80={tail_df.iloc[0]['MAE']:.6f}",
    ]
    if late_metrics:
        lines += ["", "Vs Late Fusion v6 baseline:", f"  delta_MAE={global_mae - late_metrics.get('GLOBAL_MAE', np.nan):+.6f}", f"  delta_R2={global_r2 - late_metrics.get('GLOBAL_R2', np.nan):+.6f}", f"  delta_SPEARMAN={global_rho - late_metrics.get('GLOBAL_SPEARMAN', np.nan):+.6f}"]
    if p1_metrics:
        lines += ["", "Vs P1 mean best:", f"  delta_MAE={global_mae - p1_metrics.get('GLOBAL_MAE', np.nan):+.6f}", f"  delta_R2={global_r2 - p1_metrics.get('GLOBAL_R2', np.nan):+.6f}", f"  delta_SPEARMAN={global_rho - p1_metrics.get('GLOBAL_SPEARMAN', np.nan):+.6f}"]
    if p12_metrics:
        lines += ["", "Vs P12 best:", f"  delta_MAE={global_mae - p12_metrics.get('GLOBAL_MAE', np.nan):+.6f}", f"  delta_R2={global_r2 - p12_metrics.get('GLOBAL_R2', np.nan):+.6f}", f"  delta_SPEARMAN={global_rho - p12_metrics.get('GLOBAL_SPEARMAN', np.nan):+.6f}"]
    if p13_metrics:
        lines += ["", "Vs P13 best:", f"  delta_MAE={global_mae - p13_metrics.get('GLOBAL_MAE', np.nan):+.6f}", f"  delta_R2={global_r2 - p13_metrics.get('GLOBAL_R2', np.nan):+.6f}", f"  delta_SPEARMAN={global_rho - p13_metrics.get('GLOBAL_SPEARMAN', np.nan):+.6f}"]
    if p123_metrics:
        lines += ["", "Vs P123 relgate:", f"  delta_MAE={global_mae - p123_metrics.get('GLOBAL_MAE', np.nan):+.6f}", f"  delta_R2={global_r2 - p123_metrics.get('GLOBAL_R2', np.nan):+.6f}", f"  delta_SPEARMAN={global_rho - p123_metrics.get('GLOBAL_SPEARMAN', np.nan):+.6f}"]
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    axes[0, 0].scatter(y_true_all, y_pred_all, s=14, alpha=0.45, c="steelblue", edgecolors="none")
    axes[0, 0].plot([0, 1], [0, 1], "r--", lw=1.2)
    axes[0, 0].set_xlabel("True p_label")
    axes[0, 0].set_ylabel("Predicted p_label")
    axes[0, 0].set_title(f"LOSO Scatter\nMAE={global_mae:.4f}  R2={global_r2:.4f}  rho={global_rho:.4f}", fontweight="bold")
    axes[0, 1].bar(folds_df["subject"].astype(str), folds_df["MAE"], color="#4c78a8", alpha=0.85)
    axes[0, 1].axhline(global_mae, color="crimson", linestyle="--", linewidth=1.2)
    axes[1, 0].bar(phase_df["phase"], phase_df["MAE"], color=["#72b7b2", "#f58518", "#e45756"])
    axes[1, 1].bar(["P>=0.80"], [tail_df.iloc[0]["MAE"]], color="#b279a2", alpha=0.85)
    fig.tight_layout()
    fig.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)

    print("=" * 72)
    print("  Summary")
    print("=" * 72)
    print(f"GLOBAL_MAE={global_mae:.6f}")
    print(f"GLOBAL_R2={global_r2:.6f}")
    print(f"GLOBAL_SPEARMAN={global_rho:.6f}")
    print(f"HIGH_FATIGUE_MAE_P>=0.80={tail_df.iloc[0]['MAE']:.6f}")
    print(f"[OUT] {summary_path}")
    print(f"[OUT] {fig_path}")


if __name__ == "__main__":
    main()
