"""
PINN baseline v2i for teacher point-2 raw-thickness validation.

Core equations
--------------
f_{t+1} - f_t = F * a_t * (1 - f_t) - R * f_t
tau_t ~= k_tau * a_t * phi_v_t * (1 - f_t),  phi_v_t = exp(-beta * v_t)
thick_base_t ~= swelling(f_t)
thick_active_t ~= active_thick(a_t, kin_t) * decay(f_t)
"""

from __future__ import annotations

import copy
import json
import math
import os
import random
import re
import warnings
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy import stats as sp_stats
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

warnings.filterwarnings("ignore")
matplotlib.rcParams.update({"font.size": 10, "figure.dpi": 150})


SCRIPT_DIR = Path(__file__).resolve().parent
PINN_DIR = SCRIPT_DIR.parent
TRAIN_DIR = PINN_DIR.parent
RESULTS_DIR = PINN_DIR / "results"
TARGET_COL = "p_label"
N_RUNS = 3
EPS = 1e-6


def find_dir_with_file(parent: Path, filename: str) -> Path:
    matches = [p for p in parent.iterdir() if p.is_dir() and (p / filename).exists()]
    if not matches:
        raise FileNotFoundError(f"Could not find a subdirectory under {parent} containing {filename}")
    if len(matches) > 1:
        raise RuntimeError(f"Expected one directory containing {filename}, found {len(matches)}")
    return matches[0]


COUPLED_DIR = find_dir_with_file(TRAIN_DIR, "pinn_input_dataset_v6.pkl")
RAW_POINT2_DIR = COUPLED_DIR / "point2_upgrade_grouped"
LATE_DIR = find_dir_with_file(TRAIN_DIR, "late_fusion_official_v6_summary.txt")
DATA_PATH = Path(
    os.environ.get(
        "PINN_V2I_DATA_PATH",
        str(RAW_POINT2_DIR / "pinn_input_dataset_v6h_point2_raw.pkl"),
    )
)
AUDIT_PATH = Path(
    os.environ.get(
        "PINN_V2I_AUDIT_PATH",
        str(RAW_POINT2_DIR / "point2_raw_feature_audit.csv"),
    )
)
LATE_SUMMARY_PATH = LATE_DIR / "late_fusion_official_v6_summary.txt"


EMG_INPUTS = ["emg_rms_norm", "emg_mnf", "emg_mdf_mid"]
KIN_INPUTS = ["omega_mean_conc", "dwell_frac_mid", "torque_slope_mid"]
THICKNESS_FEATURE_SETS = {
    "proxy_only": [
        "log_res_peak_valley_norm",
    ],
    "raw_core": [
        "res_baseline_edge_trial_norm",
        "res_mid_active_amp_trial_norm",
        "res_rise_t50_conc_phase",
        "res_rise_t50_conc_valid",
    ],
    "hybrid_core": [
        "log_res_peak_valley_norm",
        "res_baseline_edge_trial_norm",
        "res_mid_active_amp_trial_norm",
        "res_rise_t50_conc_phase",
        "res_rise_t50_conc_valid",
    ],
    "raw_timing": [
        "res_rise_t50_conc_phase",
        "res_rise_t50_conc_valid",
        "res_relax_t50_ecc_phase",
        "res_relax_t50_ecc_valid",
    ],
    "hybrid_timing": [
        "log_res_peak_valley_norm",
        "res_rise_t50_conc_phase",
        "res_rise_t50_conc_valid",
        "res_relax_t50_ecc_phase",
        "res_relax_t50_ecc_valid",
    ],
    "raw_timing_local": [
        "res_rise_t50_conc_local_phase",
        "res_rise_t50_conc_local_valid",
        "res_relax_t50_ecc_local_phase",
        "res_relax_t50_ecc_local_valid",
    ],
    "hybrid_timing_local": [
        "log_res_peak_valley_norm",
        "res_rise_t50_conc_local_phase",
        "res_rise_t50_conc_local_valid",
        "res_relax_t50_ecc_local_phase",
        "res_relax_t50_ecc_local_valid",
    ],
}
FEATURE_SET_NAME = os.environ.get("PINN_V2I_FEATURE_SET", "raw_core").strip() or "raw_core"
if FEATURE_SET_NAME not in THICKNESS_FEATURE_SETS:
    raise RuntimeError(f"Unknown feature set '{FEATURE_SET_NAME}'. Available: {sorted(THICKNESS_FEATURE_SETS)}")
THICK_INPUTS = THICKNESS_FEATURE_SETS[FEATURE_SET_NAME]
CONTEXT_INPUTS = ["nme_norm", "nme_norm_slope_w3", "delta_s_phase", "nme_mid_norm"]
INPUT_FEATURES = EMG_INPUTS + KIN_INPUTS + THICK_INPUTS + CONTEXT_INPUTS

TAU_TARGET_COL = "tension_rms_norm"
THICK_BASE_TARGET_COL = os.environ.get("PINN_V2I_THICK_BASE_TARGET", "res_baseline_edge_trial_norm").strip() or "res_baseline_edge_trial_norm"
THICK_ACTIVE_TARGET_COL = os.environ.get(
    "PINN_V2I_THICK_ACTIVE_TARGET",
    "res_mid_active_amp_trial_norm",
).strip() or "res_mid_active_amp_trial_norm"
THICK_ACTIVE_VALID_COL = os.environ.get("PINN_V2I_THICK_ACTIVE_VALID", "").strip()
THICK_ACTIVE_WEIGHT_COL = os.environ.get("PINN_V2I_THICK_ACTIVE_WEIGHT", "").strip()
THICK_ACTIVE_AUX_TARGET_COL = os.environ.get("PINN_V2I_THICK_ACTIVE_AUX_TARGET", "").strip()
THICK_ACTIVE_AUX_VALID_COL = os.environ.get("PINN_V2I_THICK_ACTIVE_AUX_VALID", "").strip()
THICK_ACTIVE_AUX_WEIGHT_COL = os.environ.get("PINN_V2I_THICK_ACTIVE_AUX_WEIGHT", "").strip()
THICK_ACTIVE_AUX_LOSS_WEIGHT = float(os.environ.get("PINN_V2I_THICK_ACTIVE_AUX_LOSS_WEIGHT", "0.0"))
THICK_RISE_TARGET_COL = os.environ.get("PINN_V2I_THICK_RISE_TARGET", "").strip()
THICK_RISE_VALID_COL = os.environ.get("PINN_V2I_THICK_RISE_VALID", "").strip()
if (not THICK_RISE_VALID_COL) and THICK_RISE_TARGET_COL.endswith("_phase"):
    THICK_RISE_VALID_COL = THICK_RISE_TARGET_COL[: -len("_phase")] + "_valid"
THICK_TOTAL_TARGET_COL = os.environ.get(
    "PINN_V2I_THICK_TOTAL_TARGET",
    "log_res_activation_flex_diff_base_norm",
).strip() or "log_res_activation_flex_diff_base_norm"
THICK_RISE_WEIGHT = float(os.environ.get("PINN_V2I_THICK_RISE_WEIGHT", "0.0"))
RISE_MODES = {
    "inverse_precision": "rise is driven by reduced activation precision",
    "precision": "rise is driven by activation precision itself",
    "learned_blend": "rise uses a learned blend of precision and inverse-precision",
}
RISE_MODE = os.environ.get("PINN_V2I_RISE_MODE", "inverse_precision").strip() or "inverse_precision"
if RISE_MODE not in RISE_MODES:
    raise RuntimeError(f"Unknown rise mode '{RISE_MODE}'. Available: {sorted(RISE_MODES)}")

# Effective discrete per-repetition rates for round-level supervision.
# They preserve the fatigue/recovery ratio idea while avoiding a unit mismatch
# between second-based literature rates and normalized rep-order labels.
F0 = 0.18
R0 = 0.018

CONFIGS = {
    "point2_raw_balanced": {
        "rank": 0.08,
        "boundary": 0.06,
        "dyn": 0.20,
        "tau": 0.15,
        "thick_base": 0.08,
        "thick_active": 0.12,
        "thick_total": 0.00,
        "act": 0.03,
        "state": 0.12,
        "prior": 0.02,
        "prior_sigma_f": 0.60,
        "prior_sigma_r": 0.50,
    },
    "point2_raw_thick_heavy": {
        "rank": 0.08,
        "boundary": 0.08,
        "dyn": 0.35,
        "tau": 0.20,
        "thick_base": 0.10,
        "thick_active": 0.18,
        "thick_total": 0.00,
        "act": 0.02,
        "state": 0.10,
        "prior": 0.04,
        "prior_sigma_f": 0.45,
        "prior_sigma_r": 0.35,
    },
    "point2_raw_anchor_balanced": {
        "rank": 0.08,
        "boundary": 0.06,
        "dyn": 0.20,
        "tau": 0.15,
        "thick_base": 0.07,
        "thick_active": 0.10,
        "thick_total": 0.06,
        "act": 0.03,
        "state": 0.12,
        "prior": 0.02,
        "prior_sigma_f": 0.60,
        "prior_sigma_r": 0.50,
    },
    "point2_raw_active_rise_focus": {
        "rank": 0.08,
        "boundary": 0.06,
        "dyn": 0.20,
        "tau": 0.15,
        "thick_base": 0.00,
        "thick_active": 0.10,
        "thick_total": 0.00,
        "act": 0.03,
        "state": 0.12,
        "prior": 0.02,
        "prior_sigma_f": 0.60,
        "prior_sigma_r": 0.50,
    },
    "point2_raw_active_dominant": {
        "rank": 0.08,
        "boundary": 0.06,
        "dyn": 0.20,
        "tau": 0.15,
        "thick_base": 0.03,
        "thick_active": 0.10,
        "thick_total": 0.02,
        "act": 0.03,
        "state": 0.12,
        "prior": 0.02,
        "prior_sigma_f": 0.60,
        "prior_sigma_r": 0.50,
    },
}

CONFIG_NAME = os.environ.get("PINN_V2I_CONFIG", "point2_raw_balanced").strip() or "point2_raw_balanced"
if CONFIG_NAME not in CONFIGS:
    raise RuntimeError(f"Unknown config '{CONFIG_NAME}'. Available: {sorted(CONFIGS)}")
LOSS_WEIGHTS = CONFIGS[CONFIG_NAME]
THICKNESS_MODES = {
    "a_thick_drive": "active thickness is driven by thickness branch itself",
    "emg_drive": "active thickness is driven by EMG activation and thickness gate",
    "mix_drive": "active thickness is driven by fused EMG-thickness activation",
}
THICKNESS_MODE = os.environ.get("PINN_V2I_THICKNESS_MODE", "emg_drive").strip() or "emg_drive"
if THICKNESS_MODE not in THICKNESS_MODES:
    raise RuntimeError(f"Unknown thickness mode '{THICKNESS_MODE}'. Available: {sorted(THICKNESS_MODES)}")
ACTIVE_TARGET_TAGS = {
    "res_mid_active_amp_trial_norm": "active_amp",
    "res_mid_active_per_torque_mid_norm": "active_per_torque",
    "res_mid_active_anchor_conditioned_norm": "active_anchor_conditioned",
    "res_mid_active_anchor_conditioned_log_norm": "active_anchor_log",
}
ACTIVE_TARGET_TAG = ACTIVE_TARGET_TAGS.get(
    THICK_ACTIVE_TARGET_COL,
    re.sub(r"[^0-9a-zA-Z]+", "_", THICK_ACTIVE_TARGET_COL).strip("_") or "active_custom",
)
AUX_ACTIVE_TARGET_TAG = (
    ACTIVE_TARGET_TAGS.get(
        THICK_ACTIVE_AUX_TARGET_COL,
        re.sub(r"[^0-9a-zA-Z]+", "_", THICK_ACTIVE_AUX_TARGET_COL).strip("_") or "active_aux",
    )
    if THICK_ACTIVE_AUX_TARGET_COL
    else ""
)
RISE_TARGET_TAG = (
    re.sub(r"[^0-9a-zA-Z]+", "_", THICK_RISE_TARGET_COL).strip("_")
    if THICK_RISE_TARGET_COL
    else ""
)
ACTIVE_VALID_TAG = (
    re.sub(r"[^0-9a-zA-Z]+", "_", THICK_ACTIVE_VALID_COL).strip("_")
    if THICK_ACTIVE_VALID_COL
    else ""
)
ACTIVE_WEIGHT_TAG = (
    re.sub(r"[^0-9a-zA-Z]+", "_", THICK_ACTIVE_WEIGHT_COL).strip("_")
    if THICK_ACTIVE_WEIGHT_COL
    else ""
)
AUX_ACTIVE_VALID_TAG = (
    re.sub(r"[^0-9a-zA-Z]+", "_", THICK_ACTIVE_AUX_VALID_COL).strip("_")
    if THICK_ACTIVE_AUX_VALID_COL
    else ""
)
AUX_ACTIVE_WEIGHT_TAG = (
    re.sub(r"[^0-9a-zA-Z]+", "_", THICK_ACTIVE_AUX_WEIGHT_COL).strip("_")
    if THICK_ACTIVE_AUX_WEIGHT_COL
    else ""
)
if FEATURE_SET_NAME == "raw_core":
    OUTPUT_STEM = f"pinn_baseline_v2i_{THICKNESS_MODE}_{ACTIVE_TARGET_TAG}_{CONFIG_NAME}"
else:
    OUTPUT_STEM = f"pinn_baseline_v2i_{FEATURE_SET_NAME}_{THICKNESS_MODE}_{ACTIVE_TARGET_TAG}_{CONFIG_NAME}"
if ACTIVE_VALID_TAG or ACTIVE_WEIGHT_TAG:
    active_sup_bits = []
    if ACTIVE_VALID_TAG:
        active_sup_bits.append(f"aval_{ACTIVE_VALID_TAG}")
    if ACTIVE_WEIGHT_TAG:
        active_sup_bits.append(f"aw_{ACTIVE_WEIGHT_TAG}")
    OUTPUT_STEM = f"{OUTPUT_STEM}_{'_'.join(active_sup_bits)}"
if THICK_ACTIVE_AUX_TARGET_COL and THICK_ACTIVE_AUX_LOSS_WEIGHT > 0.0:
    aux_sup_bits = [f"aux_{AUX_ACTIVE_TARGET_TAG}", f"w{str(THICK_ACTIVE_AUX_LOSS_WEIGHT).replace('.', 'p')}"]
    if AUX_ACTIVE_VALID_TAG:
        aux_sup_bits.append(f"aval_{AUX_ACTIVE_VALID_TAG}")
    if AUX_ACTIVE_WEIGHT_TAG:
        aux_sup_bits.append(f"aw_{AUX_ACTIVE_WEIGHT_TAG}")
    OUTPUT_STEM = f"{OUTPUT_STEM}_{'_'.join(aux_sup_bits)}"
if THICK_RISE_TARGET_COL and THICK_RISE_WEIGHT > 0.0:
    OUTPUT_STEM = f"{OUTPUT_STEM}_{RISE_TARGET_TAG}_w{str(THICK_RISE_WEIGHT).replace('.', 'p')}"
if THICK_RISE_TARGET_COL:
    OUTPUT_STEM = f"{OUTPUT_STEM}_{RISE_MODE}"


def extract_subject_key(series: pd.Series) -> pd.Series:
    subj_str = series.astype(str).str.strip()
    return subj_str.str.extract(r"^(\d)", expand=False).fillna(subj_str)


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def safe_spearman(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    rho, _ = sp_stats.spearmanr(y_true, y_pred)
    return float(rho) if np.isfinite(rho) else np.nan


def safe_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if np.unique(y_true).size < 2:
        return np.nan
    return float(r2_score(y_true, y_pred))


def fit_cleaner(x_train: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_features = x_train.shape[1]
    medians = np.zeros(n_features, dtype=np.float64)
    lows = np.zeros(n_features, dtype=np.float64)
    highs = np.zeros(n_features, dtype=np.float64)

    for ci in range(n_features):
        col = x_train[:, ci]
        finite = np.isfinite(col)
        if not finite.any():
            medians[ci] = 0.0
            lows[ci] = -1.0
            highs[ci] = 1.0
            continue

        valid = col[finite]
        medians[ci] = float(np.median(valid))
        lows[ci] = float(np.percentile(valid, 1))
        highs[ci] = float(np.percentile(valid, 99))
        if not np.isfinite(lows[ci]) or not np.isfinite(highs[ci]) or highs[ci] < lows[ci]:
            lows[ci] = medians[ci]
            highs[ci] = medians[ci]

    return medians, lows, highs


def apply_cleaner(
    x: np.ndarray,
    medians: np.ndarray,
    lows: np.ndarray,
    highs: np.ndarray,
) -> np.ndarray:
    cleaned = np.asarray(x, dtype=np.float64).copy()
    for ci in range(cleaned.shape[1]):
        col = cleaned[:, ci]
        finite = np.isfinite(col)
        if not finite.all():
            col[~finite] = medians[ci]
        col[:] = np.clip(col, lows[ci], highs[ci])
        cleaned[:, ci] = col
    return cleaned


def fit_robust_minmax(values: np.ndarray, q_low: float = 1.0, q_high: float = 99.0) -> tuple[float, float]:
    vals = np.asarray(values, dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return 0.0, 1.0
    low = float(np.percentile(vals, q_low))
    high = float(np.percentile(vals, q_high))
    if (not np.isfinite(low)) or (not np.isfinite(high)) or high <= low:
        med = float(np.median(vals))
        return med - 1.0, med + 1.0
    return low, high


def apply_robust_minmax(values: np.ndarray, low: float, high: float) -> np.ndarray:
    vals = np.asarray(values, dtype=np.float64).copy()
    vals[~np.isfinite(vals)] = low
    vals = np.clip(vals, low, high)
    return (vals - low) / max(high - low, EPS)


def split_inputs(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    e_end = len(EMG_INPUTS)
    k_end = e_end + len(KIN_INPUTS)
    t_end = k_end + len(THICK_INPUTS)
    x_emg = x[..., :e_end]
    x_kin = x[..., e_end:k_end]
    x_thick = x[..., k_end:t_end]
    x_context = x[..., t_end:]
    return x_emg, x_kin, x_thick, x_context


@dataclass
class TrialSample:
    trial_id: str
    subject: str
    x: np.ndarray
    y: np.ndarray
    rep_index: np.ndarray
    tau_target: np.ndarray
    thick_base_target: np.ndarray
    thick_active_target: np.ndarray
    thick_active_valid: np.ndarray
    thick_active_weight: np.ndarray
    thick_active_aux_target: np.ndarray
    thick_active_aux_valid: np.ndarray
    thick_active_aux_weight: np.ndarray
    thick_rise_target: np.ndarray
    thick_rise_valid: np.ndarray
    thick_total_target: np.ndarray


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
            "y": item.y.astype(np.float32),
            "rep_index": item.rep_index.astype(np.int64),
            "tau_target": item.tau_target.astype(np.float32),
            "thick_base_target": item.thick_base_target.astype(np.float32),
            "thick_active_target": item.thick_active_target.astype(np.float32),
            "thick_active_valid": item.thick_active_valid.astype(np.float32),
            "thick_active_weight": item.thick_active_weight.astype(np.float32),
            "thick_active_aux_target": item.thick_active_aux_target.astype(np.float32),
            "thick_active_aux_valid": item.thick_active_aux_valid.astype(np.float32),
            "thick_active_aux_weight": item.thick_active_aux_weight.astype(np.float32),
            "thick_rise_target": item.thick_rise_target.astype(np.float32),
            "thick_rise_valid": item.thick_rise_valid.astype(np.float32),
            "thick_total_target": item.thick_total_target.astype(np.float32),
        }


def collate_trial_batch(batch: list[dict[str, object]]) -> dict[str, object]:
    batch_size = len(batch)
    max_len = max(int(item["x"].shape[0]) for item in batch)
    feat_dim = int(batch[0]["x"].shape[1])

    x_pad = np.zeros((batch_size, max_len, feat_dim), dtype=np.float32)
    y_pad = np.zeros((batch_size, max_len), dtype=np.float32)
    rep_pad = np.full((batch_size, max_len), -1, dtype=np.int64)
    tau_pad = np.zeros((batch_size, max_len), dtype=np.float32)
    thick_base_pad = np.zeros((batch_size, max_len), dtype=np.float32)
    thick_active_pad = np.zeros((batch_size, max_len), dtype=np.float32)
    thick_active_valid_pad = np.ones((batch_size, max_len), dtype=np.float32)
    thick_active_weight_pad = np.ones((batch_size, max_len), dtype=np.float32)
    thick_active_aux_pad = np.zeros((batch_size, max_len), dtype=np.float32)
    thick_active_aux_valid_pad = np.zeros((batch_size, max_len), dtype=np.float32)
    thick_active_aux_weight_pad = np.zeros((batch_size, max_len), dtype=np.float32)
    thick_rise_pad = np.zeros((batch_size, max_len), dtype=np.float32)
    thick_rise_valid_pad = np.ones((batch_size, max_len), dtype=np.float32)
    thick_total_pad = np.zeros((batch_size, max_len), dtype=np.float32)
    mask = np.zeros((batch_size, max_len), dtype=bool)

    trial_ids = []
    subjects = []
    for bi, item in enumerate(batch):
        seq_len = int(item["x"].shape[0])
        x_pad[bi, :seq_len] = item["x"]
        y_pad[bi, :seq_len] = item["y"]
        rep_pad[bi, :seq_len] = item["rep_index"]
        tau_pad[bi, :seq_len] = item["tau_target"]
        thick_base_pad[bi, :seq_len] = item["thick_base_target"]
        thick_active_pad[bi, :seq_len] = item["thick_active_target"]
        thick_active_valid_pad[bi, :seq_len] = item["thick_active_valid"]
        thick_active_weight_pad[bi, :seq_len] = item["thick_active_weight"]
        thick_active_aux_pad[bi, :seq_len] = item["thick_active_aux_target"]
        thick_active_aux_valid_pad[bi, :seq_len] = item["thick_active_aux_valid"]
        thick_active_aux_weight_pad[bi, :seq_len] = item["thick_active_aux_weight"]
        thick_rise_pad[bi, :seq_len] = item["thick_rise_target"]
        thick_rise_valid_pad[bi, :seq_len] = item["thick_rise_valid"]
        thick_total_pad[bi, :seq_len] = item["thick_total_target"]
        mask[bi, :seq_len] = True
        trial_ids.append(str(item["trial_id"]))
        subjects.append(str(item["subject"]))

    return {
        "trial_ids": trial_ids,
        "subjects": subjects,
        "x": torch.tensor(x_pad, dtype=torch.float32),
        "y": torch.tensor(y_pad, dtype=torch.float32),
        "rep_index": torch.tensor(rep_pad, dtype=torch.long),
        "tau_target": torch.tensor(tau_pad, dtype=torch.float32),
        "thick_base_target": torch.tensor(thick_base_pad, dtype=torch.float32),
        "thick_active_target": torch.tensor(thick_active_pad, dtype=torch.float32),
        "thick_active_valid": torch.tensor(thick_active_valid_pad, dtype=torch.float32),
        "thick_active_weight": torch.tensor(thick_active_weight_pad, dtype=torch.float32),
        "thick_active_aux_target": torch.tensor(thick_active_aux_pad, dtype=torch.float32),
        "thick_active_aux_valid": torch.tensor(thick_active_aux_valid_pad, dtype=torch.float32),
        "thick_active_aux_weight": torch.tensor(thick_active_aux_weight_pad, dtype=torch.float32),
        "thick_rise_target": torch.tensor(thick_rise_pad, dtype=torch.float32),
        "thick_rise_valid": torch.tensor(thick_rise_valid_pad, dtype=torch.float32),
        "thick_total_target": torch.tensor(thick_total_pad, dtype=torch.float32),
        "mask": torch.tensor(mask, dtype=torch.bool),
    }


class BranchEncoder(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class PhysicsAlignedPINN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.enc_emg = BranchEncoder(len(EMG_INPUTS), hidden_dim=8, out_dim=4, dropout=0.10)
        self.enc_kin = BranchEncoder(len(KIN_INPUTS), hidden_dim=8, out_dim=4, dropout=0.10)
        self.enc_thick = BranchEncoder(len(THICK_INPUTS), hidden_dim=4, out_dim=2, dropout=0.05)
        self.enc_context = BranchEncoder(len(CONTEXT_INPUTS), hidden_dim=10, out_dim=4, dropout=0.10)

        self.shared = nn.Sequential(
            nn.Linear(14, 14),
            nn.LayerNorm(14),
            nn.GELU(),
            nn.Dropout(0.12),
        )

        self.p_head = nn.Sequential(nn.Linear(14, 1), nn.Sigmoid())
        self.f_head = nn.Sequential(nn.Linear(14, 1), nn.Sigmoid())
        self.a_emg_head = nn.Sequential(nn.Linear(4, 1), nn.Sigmoid())
        self.a_thick_head = nn.Sequential(nn.Linear(2, 1), nn.Sigmoid())
        self.v_head = nn.Sequential(nn.Linear(4, 1), nn.Sigmoid())
        self.mix_head = nn.Sequential(nn.Linear(2, 1), nn.Sigmoid())
        thick_dim = 2 + 4 + 4
        self.swell_head = nn.Sequential(nn.Linear(thick_dim, 1), nn.Sigmoid())
        self.thick_amp_head = nn.Sequential(nn.Linear(thick_dim, 1), nn.Sigmoid())
        self.rise_gate_head = nn.Sequential(nn.Linear(thick_dim, 1), nn.Sigmoid())

        self.log_f_offset = nn.Parameter(torch.tensor(0.0))
        self.log_r_offset = nn.Parameter(torch.tensor(0.0))
        self.log_beta = nn.Parameter(torch.tensor(-0.5))
        self.log_k_tau = nn.Parameter(torch.tensor(0.0))
        self.log_k_thick = nn.Parameter(torch.tensor(-0.2))
        self.log_k_rise = nn.Parameter(torch.tensor(-0.4))
        self.log_k_swell = nn.Parameter(torch.tensor(-1.1))
        self.log_gamma_thick = nn.Parameter(torch.tensor(-1.0))
        self.logit_rise_blend = nn.Parameter(torch.tensor(1.0))

    def physics_params(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        f_rate = F0 * torch.exp(self.log_f_offset)
        r_rate = R0 * torch.exp(self.log_r_offset)
        beta = nn.functional.softplus(self.log_beta) + EPS
        k_tau = nn.functional.softplus(self.log_k_tau) + EPS
        k_thick = nn.functional.softplus(self.log_k_thick) + EPS
        k_rise = nn.functional.softplus(self.log_k_rise) + EPS
        k_swell = nn.functional.softplus(self.log_k_swell) + EPS
        gamma_thick = torch.sigmoid(self.log_gamma_thick)
        return f_rate, r_rate, beta, k_tau, k_thick, k_rise, k_swell, gamma_thick

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        x_emg, x_kin, x_thick, x_context = split_inputs(x)
        shape = x_emg.shape[:-1]

        z_emg = self.enc_emg(x_emg.reshape(-1, x_emg.shape[-1])).reshape(*shape, -1)
        z_kin = self.enc_kin(x_kin.reshape(-1, x_kin.shape[-1])).reshape(*shape, -1)
        z_thick = self.enc_thick(x_thick.reshape(-1, x_thick.shape[-1])).reshape(*shape, -1)
        z_context = self.enc_context(x_context.reshape(-1, x_context.shape[-1])).reshape(*shape, -1)

        h = torch.cat([z_emg, z_kin, z_thick, z_context], dim=-1)
        h = self.shared(h.reshape(-1, h.shape[-1])).reshape(*shape, -1)

        p_hat = self.p_head(h).squeeze(-1)
        f_hat = self.f_head(h).squeeze(-1)
        a_emg = self.a_emg_head(z_emg).squeeze(-1)
        a_thick = self.a_thick_head(z_thick).squeeze(-1)
        v_hat = self.v_head(z_kin).squeeze(-1)
        a_mix = self.mix_head(torch.stack([a_emg, a_thick], dim=-1)).squeeze(-1)

        capacity = 1.0 - f_hat
        _, _, beta, k_tau, k_thick, k_rise, k_swell, gamma_thick = self.physics_params()
        vel_factor = torch.exp(-beta * v_hat)
        tau_raw = k_tau * a_mix * vel_factor * capacity
        tau_hat = tau_raw / (1.0 + tau_raw)

        thick_feat = torch.cat([z_thick, z_kin, z_context], dim=-1)
        swell_gate = self.swell_head(thick_feat).squeeze(-1)
        thick_amp = self.thick_amp_head(thick_feat).squeeze(-1)
        if THICKNESS_MODE == "a_thick_drive":
            active_drive = a_thick
        elif THICKNESS_MODE == "mix_drive":
            active_drive = a_mix
        else:
            active_drive = a_emg
        thick_fatigue_decay = torch.clamp(1.0 - gamma_thick * f_hat, min=0.0)
        precision_drive = active_drive * thick_fatigue_decay
        thick_base_raw = k_swell * swell_gate * f_hat
        thick_active_raw = k_thick * thick_amp * precision_drive
        thick_raw = thick_base_raw + thick_active_raw
        thick_hat = thick_raw / (1.0 + thick_raw)
        rise_gate = self.rise_gate_head(thick_feat).squeeze(-1)
        inverse_precision = torch.clamp(1.0 - precision_drive, min=0.0)
        if RISE_MODE == "precision":
            rise_drive = precision_drive
            rise_blend = None
        elif RISE_MODE == "learned_blend":
            rise_blend = torch.sigmoid(self.logit_rise_blend)
            rise_drive = rise_blend * inverse_precision + (1.0 - rise_blend) * precision_drive
        else:
            rise_drive = inverse_precision
            rise_blend = None
        thick_rise_raw = k_rise * rise_gate * rise_drive
        thick_rise_hat = thick_rise_raw / (1.0 + thick_rise_raw)

        return {
            "p_hat": p_hat,
            "f_hat": f_hat,
            "a_emg": a_emg,
            "a_thick": a_thick,
            "a_mix": a_mix,
            "v_hat": v_hat,
            "tau_hat": tau_hat,
            "thick_hat": thick_hat,
            "thick_base_hat": thick_base_raw / (1.0 + thick_base_raw),
            "thick_active_hat": thick_active_raw / (1.0 + thick_active_raw),
            "thick_rise_hat": thick_rise_hat,
            "swell_gate": swell_gate,
            "thick_amp": thick_amp,
            "rise_gate": rise_gate,
            "rise_drive": rise_drive,
            "rise_blend": rise_blend,
            "precision_drive": precision_drive,
        }


def parse_summary_metrics(path: Path) -> dict[str, float]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    metrics = {}
    for key in ["GLOBAL_MAE", "GLOBAL_R2", "GLOBAL_SPEARMAN"]:
        match = re.search(rf"{key}=([0-9.\-]+)", text)
        if match:
            metrics[key] = float(match.group(1))
    return metrics


def build_trials_from_df(df: pd.DataFrame) -> list[TrialSample]:
    trials = []
    for trial_id, sub in df.groupby("trial_id", sort=False):
        sub = sub.sort_values("rep_index")
        trials.append(
            TrialSample(
                trial_id=str(trial_id),
                subject=str(sub["subj_key"].iloc[0]),
                x=sub[INPUT_FEATURES].to_numpy(dtype=np.float64),
                y=sub[TARGET_COL].to_numpy(dtype=np.float64),
                rep_index=sub["rep_index"].to_numpy(dtype=np.int64),
                tau_target=sub["tau_target_scaled"].to_numpy(dtype=np.float64),
                thick_base_target=sub["thick_base_target_scaled"].to_numpy(dtype=np.float64),
                thick_active_target=sub["thick_active_target_scaled"].to_numpy(dtype=np.float64),
                thick_active_valid=sub["thick_active_valid"].to_numpy(dtype=np.float64),
                thick_active_weight=sub["thick_active_weight"].to_numpy(dtype=np.float64),
                thick_active_aux_target=sub["thick_active_aux_target_scaled"].to_numpy(dtype=np.float64),
                thick_active_aux_valid=sub["thick_active_aux_valid"].to_numpy(dtype=np.float64),
                thick_active_aux_weight=sub["thick_active_aux_weight"].to_numpy(dtype=np.float64),
                thick_rise_target=sub["thick_rise_target_scaled"].to_numpy(dtype=np.float64),
                thick_rise_valid=sub["thick_rise_valid"].to_numpy(dtype=np.float64),
                thick_total_target=sub["thick_total_target_scaled"].to_numpy(dtype=np.float64),
            )
        )
    return trials


def choose_validation_subject(train_subjects: list[str], fold_idx: int, run_idx: int) -> str:
    if len(train_subjects) < 2:
        raise RuntimeError("Need at least two training subjects for subject-level validation")
    pos = (fold_idx - 1 + run_idx) % len(train_subjects)
    return train_subjects[pos]


def compute_trial_losses(
    model: PhysicsAlignedPINN,
    outputs: dict[str, torch.Tensor],
    y_true: torch.Tensor,
    tau_target: torch.Tensor,
    thick_base_target: torch.Tensor,
    thick_active_target: torch.Tensor,
    thick_active_valid: torch.Tensor,
    thick_active_weight: torch.Tensor,
    thick_active_aux_target: torch.Tensor,
    thick_active_aux_valid: torch.Tensor,
    thick_active_aux_weight: torch.Tensor,
    thick_rise_target: torch.Tensor,
    thick_rise_valid: torch.Tensor,
    thick_total_target: torch.Tensor,
    mask: torch.Tensor,
    margin: float = 0.01,
) -> dict[str, torch.Tensor]:
    p_hat = outputs["p_hat"]
    f_hat = outputs["f_hat"]
    a_emg = outputs["a_emg"]
    a_thick = outputs["a_thick"]
    a_mix = outputs["a_mix"]
    tau_hat = outputs["tau_hat"]

    reg = nn.functional.smooth_l1_loss(p_hat[mask], y_true[mask], beta=0.05)
    loss_tau = nn.functional.mse_loss(tau_hat[mask], tau_target[mask])
    loss_thick_base = nn.functional.mse_loss(outputs["thick_base_hat"][mask], thick_base_target[mask])
    active_mask = mask & (thick_active_valid > 0.5)
    if active_mask.any():
        active_w = torch.clamp(thick_active_weight[active_mask], min=EPS)
        active_sq = (outputs["thick_active_hat"][active_mask] - thick_active_target[active_mask]).square()
        loss_thick_active = torch.sum(active_w * active_sq) / torch.sum(active_w)
    else:
        loss_thick_active = torch.zeros((), device=tau_hat.device)
    if THICK_ACTIVE_AUX_TARGET_COL and THICK_ACTIVE_AUX_LOSS_WEIGHT > 0.0:
        active_aux_mask = mask & (thick_active_aux_valid > 0.5)
        if active_aux_mask.any():
            active_aux_w = torch.clamp(thick_active_aux_weight[active_aux_mask], min=EPS)
            active_aux_sq = (
                outputs["thick_active_hat"][active_aux_mask] - thick_active_aux_target[active_aux_mask]
            ).square()
            loss_thick_active_aux = torch.sum(active_aux_w * active_aux_sq) / torch.sum(active_aux_w)
        else:
            loss_thick_active_aux = torch.zeros((), device=tau_hat.device)
    else:
        loss_thick_active_aux = torch.zeros((), device=tau_hat.device)
    if THICK_RISE_TARGET_COL and THICK_RISE_WEIGHT > 0.0:
        rise_mask = mask & (thick_rise_valid > 0.5)
        if rise_mask.any():
            loss_thick_rise = nn.functional.mse_loss(outputs["thick_rise_hat"][rise_mask], thick_rise_target[rise_mask])
        else:
            loss_thick_rise = torch.zeros((), device=tau_hat.device)
    else:
        loss_thick_rise = torch.zeros((), device=tau_hat.device)
    loss_thick_total = nn.functional.mse_loss(outputs["thick_hat"][mask], thick_total_target[mask])
    loss_act = nn.functional.mse_loss(a_emg[mask], a_thick[mask])
    loss_state = nn.functional.mse_loss(f_hat[mask], p_hat[mask].detach())

    adj_mask = mask[:, 1:] & mask[:, :-1]
    rank = torch.relu(p_hat[:, :-1] - p_hat[:, 1:] + margin)
    loss_rank = rank[adj_mask].mean() if adj_mask.any() else torch.zeros((), device=f_hat.device)

    lengths = mask.sum(dim=1)
    batch_idx = torch.arange(mask.shape[0], device=mask.device)
    first_idx = torch.zeros_like(lengths)
    last_idx = lengths - 1
    first_p = p_hat[batch_idx, first_idx]
    last_p = p_hat[batch_idx, last_idx]
    first_f = f_hat[batch_idx, first_idx]
    last_f = f_hat[batch_idx, last_idx]
    loss_boundary = (
        torch.mean(first_p.square())
        + torch.mean((last_p - 1.0).square())
        + 0.5 * torch.mean(first_f.square())
        + 0.5 * torch.mean((last_f - 1.0).square())
    )

    if adj_mask.any():
        f_now = f_hat[:, :-1]
        f_next = f_hat[:, 1:]
        a_now = a_mix[:, :-1]
        f_rate, r_rate, _, _, _, _, _, _ = model.physics_params()
        rhs = f_rate * a_now * (1.0 - f_now) - r_rate * f_now
        dyn_res = (f_next - f_now) - rhs
        loss_dyn = torch.mean(dyn_res[adj_mask].square())
    else:
        loss_dyn = torch.zeros((), device=f_hat.device)

    prior_sigma_f = LOSS_WEIGHTS["prior_sigma_f"]
    prior_sigma_r = LOSS_WEIGHTS["prior_sigma_r"]
    loss_prior = (
        (model.log_f_offset / prior_sigma_f).square()
        + (model.log_r_offset / prior_sigma_r).square()
        + 0.15 * model.log_k_thick.square()
        + 0.10 * model.log_k_rise.square()
        + 0.15 * model.log_k_swell.square()
        + 0.15 * model.log_gamma_thick.square()
    )
    if RISE_MODE == "learned_blend":
        loss_prior = loss_prior + 0.05 * model.logit_rise_blend.square()

    total = (
        reg
        + LOSS_WEIGHTS["rank"] * loss_rank
        + LOSS_WEIGHTS["boundary"] * loss_boundary
        + LOSS_WEIGHTS["dyn"] * loss_dyn
        + LOSS_WEIGHTS["tau"] * loss_tau
        + LOSS_WEIGHTS["thick_base"] * loss_thick_base
        + LOSS_WEIGHTS["thick_active"] * loss_thick_active
        + THICK_ACTIVE_AUX_LOSS_WEIGHT * loss_thick_active_aux
        + THICK_RISE_WEIGHT * loss_thick_rise
        + LOSS_WEIGHTS["thick_total"] * loss_thick_total
        + LOSS_WEIGHTS["act"] * loss_act
        + LOSS_WEIGHTS["state"] * loss_state
        + LOSS_WEIGHTS["prior"] * loss_prior
    )

    return {
        "total": total,
        "reg": reg.detach(),
        "rank": loss_rank.detach(),
        "boundary": loss_boundary.detach(),
        "dyn": loss_dyn.detach(),
        "tau": loss_tau.detach(),
        "thick_base": loss_thick_base.detach(),
        "thick_active": loss_thick_active.detach(),
        "thick_active_aux": loss_thick_active_aux.detach(),
        "thick_rise": loss_thick_rise.detach(),
        "thick_total": loss_thick_total.detach(),
        "act": loss_act.detach(),
        "state": loss_state.detach(),
        "prior": loss_prior.detach(),
    }


@dataclass
class FoldArtifacts:
    pred: np.ndarray
    true: np.ndarray
    trial_ids: list[str]
    rep_index: np.ndarray
    val_subject: str
    best_epoch: int
    best_val_mae: float
    learned_f_rate: float
    learned_r_rate: float


def trial_predictions(
    model: PhysicsAlignedPINN,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray]:
    preds = []
    trues = []
    trial_ids = []
    rep_idxs = []

    model.eval()
    with torch.no_grad():
        for batch in loader:
            x = batch["x"].to(device)
            mask = batch["mask"].to(device)
            out = model(x)["p_hat"].cpu()
            y = batch["y"].cpu()
            rep = batch["rep_index"].cpu()
            m = mask.cpu()
            for bi, trial_id in enumerate(batch["trial_ids"]):
                valid = m[bi].numpy().astype(bool)
                preds.extend(out[bi, valid].numpy().tolist())
                trues.extend(y[bi, valid].numpy().tolist())
                rep_idxs.extend(rep[bi, valid].numpy().tolist())
                trial_ids.extend([trial_id] * int(valid.sum()))

    return (
        np.asarray(preds, dtype=np.float64),
        np.asarray(trues, dtype=np.float64),
        trial_ids,
        np.asarray(rep_idxs, dtype=np.int64),
    )


def transform_targets(
    df_fit: pd.DataFrame,
    df_other: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    tau_low, tau_high = fit_robust_minmax(df_fit[TAU_TARGET_COL].to_numpy(dtype=np.float64))
    base_low, base_high = fit_robust_minmax(df_fit[THICK_BASE_TARGET_COL].to_numpy(dtype=np.float64))
    active_low, active_high = fit_robust_minmax(df_fit[THICK_ACTIVE_TARGET_COL].to_numpy(dtype=np.float64))
    if THICK_ACTIVE_AUX_TARGET_COL:
        active_aux_low, active_aux_high = fit_robust_minmax(
            df_fit[THICK_ACTIVE_AUX_TARGET_COL].to_numpy(dtype=np.float64)
        )
    else:
        active_aux_low, active_aux_high = 0.0, 1.0
    if THICK_RISE_TARGET_COL:
        rise_low, rise_high = fit_robust_minmax(df_fit[THICK_RISE_TARGET_COL].to_numpy(dtype=np.float64))
    else:
        rise_low, rise_high = 0.0, 1.0
    total_low, total_high = fit_robust_minmax(df_fit[THICK_TOTAL_TARGET_COL].to_numpy(dtype=np.float64))

    def apply(df_in: pd.DataFrame) -> pd.DataFrame:
        df_out = df_in.copy()
        df_out["tau_target_scaled"] = apply_robust_minmax(
            df_in[TAU_TARGET_COL].to_numpy(dtype=np.float64), tau_low, tau_high
        )
        df_out["thick_base_target_scaled"] = apply_robust_minmax(
            df_in[THICK_BASE_TARGET_COL].to_numpy(dtype=np.float64), base_low, base_high
        )
        df_out["thick_active_target_scaled"] = apply_robust_minmax(
            df_in[THICK_ACTIVE_TARGET_COL].to_numpy(dtype=np.float64), active_low, active_high
        )
        if THICK_ACTIVE_AUX_TARGET_COL:
            df_out["thick_active_aux_target_scaled"] = apply_robust_minmax(
                df_in[THICK_ACTIVE_AUX_TARGET_COL].to_numpy(dtype=np.float64), active_aux_low, active_aux_high
            )
        else:
            df_out["thick_active_aux_target_scaled"] = 0.0
        if THICK_RISE_TARGET_COL:
            df_out["thick_rise_target_scaled"] = apply_robust_minmax(
                df_in[THICK_RISE_TARGET_COL].to_numpy(dtype=np.float64), rise_low, rise_high
            )
        else:
            df_out["thick_rise_target_scaled"] = 0.0
        df_out["thick_total_target_scaled"] = apply_robust_minmax(
            df_in[THICK_TOTAL_TARGET_COL].to_numpy(dtype=np.float64), total_low, total_high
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

    def transform_inputs(
        df_in: pd.DataFrame,
        fit_scalers: tuple[StandardScaler, StandardScaler, StandardScaler, StandardScaler] | None = None,
    ):
        df_out = df_in.copy()
        for col in INPUT_FEATURES:
            df_out[col] = df_out[col].astype(np.float64)
        cleaned_inputs = apply_cleaner(df_in[INPUT_FEATURES].to_numpy(dtype=np.float64), medians, lows, highs)
        df_out.loc[:, INPUT_FEATURES] = pd.DataFrame(cleaned_inputs, index=df_out.index, columns=INPUT_FEATURES)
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

    df_fit_norm, scalers = transform_inputs(df_fit, None)
    df_val_norm, _ = transform_inputs(df_val, scalers)
    df_test_norm, _ = transform_inputs(df_test, scalers)

    df_fit_ready, df_val_ready = transform_targets(df_fit_norm, df_val_norm)
    _, df_test_ready = transform_targets(df_fit_norm, df_test_norm)

    train_trials = build_trials_from_df(df_fit_ready)
    val_trials = build_trials_from_df(df_val_ready)
    test_trials = build_trials_from_df(df_test_ready)

    train_loader = DataLoader(
        TrialSequenceDataset(train_trials),
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
        collate_fn=collate_trial_batch,
    )
    val_loader = DataLoader(
        TrialSequenceDataset(val_trials),
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        collate_fn=collate_trial_batch,
    )
    test_loader = DataLoader(
        TrialSequenceDataset(test_trials),
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        collate_fn=collate_trial_batch,
    )

    model = PhysicsAlignedPINN().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_state = None
    best_val_mae = math.inf
    best_epoch = 0
    wait = 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        for batch in train_loader:
            x = batch["x"].to(device)
            y = batch["y"].to(device)
            tau_target = batch["tau_target"].to(device)
            thick_base_target = batch["thick_base_target"].to(device)
            thick_active_target = batch["thick_active_target"].to(device)
            thick_active_valid = batch["thick_active_valid"].to(device)
            thick_active_weight = batch["thick_active_weight"].to(device)
            thick_active_aux_target = batch["thick_active_aux_target"].to(device)
            thick_active_aux_valid = batch["thick_active_aux_valid"].to(device)
            thick_active_aux_weight = batch["thick_active_aux_weight"].to(device)
            thick_rise_target = batch["thick_rise_target"].to(device)
            thick_rise_valid = batch["thick_rise_valid"].to(device)
            thick_total_target = batch["thick_total_target"].to(device)
            mask = batch["mask"].to(device)

            outputs = model(x)
            losses = compute_trial_losses(
                model,
                outputs,
                y,
                tau_target,
                thick_base_target,
                thick_active_target,
                thick_active_valid,
                thick_active_weight,
                thick_active_aux_target,
                thick_active_aux_valid,
                thick_active_aux_weight,
                thick_rise_target,
                thick_rise_valid,
                thick_total_target,
                mask,
            )

            optimizer.zero_grad()
            losses["total"].backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

        val_pred, val_true, _, _ = trial_predictions(model, val_loader, device)
        val_pred = np.clip(val_pred, 0.0, 1.0)
        val_mae = mean_absolute_error(val_true, val_pred)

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
    pred_test = np.clip(pred_test, 0.0, 1.0)
    learned_f_rate, learned_r_rate, _, _, _, _, _, _ = model.physics_params()

    return FoldArtifacts(
        pred=pred_test,
        true=true_test,
        trial_ids=trial_ids,
        rep_index=rep_idx,
        val_subject=val_subject,
        best_epoch=best_epoch,
        best_val_mae=best_val_mae,
        learned_f_rate=float(learned_f_rate.detach().cpu().item()),
        learned_r_rate=float(learned_r_rate.detach().cpu().item()),
    )


def phase_mae_rows(y_true: np.ndarray, y_pred: np.ndarray) -> list[dict[str, float | str | int]]:
    rows = []
    for label, lo, hi in [("Early", 0.0, 0.33), ("Mid", 0.33, 0.66), ("Late", 0.66, 1.01)]:
        mask = (y_true >= lo) & (y_true < hi)
        rows.append(
            {
                "phase": label,
                "n_samples": int(mask.sum()),
                "MAE": float(mean_absolute_error(y_true[mask], y_pred[mask])) if mask.any() else np.nan,
            }
        )
    return rows


def high_fatigue_row(y_true: np.ndarray, y_pred: np.ndarray, threshold: float = 0.80) -> dict[str, float | int]:
    mask = y_true >= threshold
    return {
        "threshold": threshold,
        "n_samples": int(mask.sum()),
        "MAE": float(mean_absolute_error(y_true[mask], y_pred[mask])) if mask.any() else np.nan,
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    df = pd.read_pickle(DATA_PATH).copy()
    if "res_peak_valley_norm" in df.columns:
        df["log_res_peak_valley_norm"] = np.log1p(np.clip(df["res_peak_valley_norm"].to_numpy(dtype=np.float64), 0.0, None))
    if "res_activation_flex_diff_base_norm" in df.columns:
        df["log_res_activation_flex_diff_base_norm"] = np.log1p(
            np.clip(df["res_activation_flex_diff_base_norm"].to_numpy(dtype=np.float64), 0.0, None)
        )
    required_cols = [
        *EMG_INPUTS,
        *KIN_INPUTS,
        *THICK_INPUTS,
        *CONTEXT_INPUTS,
        TAU_TARGET_COL,
        THICK_BASE_TARGET_COL,
        THICK_ACTIVE_TARGET_COL,
        THICK_TOTAL_TARGET_COL,
        TARGET_COL,
        "subject_id",
        "trial_id",
        "rep_index",
    ]
    if THICK_RISE_TARGET_COL:
        required_cols.append(THICK_RISE_TARGET_COL)
    if THICK_ACTIVE_VALID_COL:
        required_cols.append(THICK_ACTIVE_VALID_COL)
    if THICK_ACTIVE_WEIGHT_COL:
        required_cols.append(THICK_ACTIVE_WEIGHT_COL)
    if THICK_ACTIVE_AUX_TARGET_COL:
        required_cols.append(THICK_ACTIVE_AUX_TARGET_COL)
    if THICK_ACTIVE_AUX_VALID_COL:
        required_cols.append(THICK_ACTIVE_AUX_VALID_COL)
    if THICK_ACTIVE_AUX_WEIGHT_COL:
        required_cols.append(THICK_ACTIVE_AUX_WEIGHT_COL)
    if THICK_RISE_VALID_COL:
        required_cols.append(THICK_RISE_VALID_COL)
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise RuntimeError(f"Dataset missing required columns: {missing}")
    if THICK_ACTIVE_VALID_COL:
        df["thick_active_valid"] = df[THICK_ACTIVE_VALID_COL].astype(np.float64)
    else:
        df["thick_active_valid"] = 1.0
    if THICK_ACTIVE_WEIGHT_COL:
        weights = df[THICK_ACTIVE_WEIGHT_COL].astype(np.float64).to_numpy()
        weights = np.where(np.isfinite(weights), weights, 0.0)
        df["thick_active_weight"] = np.clip(weights, 0.0, None)
    else:
        df["thick_active_weight"] = 1.0
    if THICK_ACTIVE_AUX_VALID_COL:
        df["thick_active_aux_valid"] = df[THICK_ACTIVE_AUX_VALID_COL].astype(np.float64)
    elif THICK_ACTIVE_AUX_TARGET_COL:
        df["thick_active_aux_valid"] = 1.0
    else:
        df["thick_active_aux_valid"] = 0.0
    if THICK_ACTIVE_AUX_WEIGHT_COL:
        aux_weights = df[THICK_ACTIVE_AUX_WEIGHT_COL].astype(np.float64).to_numpy()
        aux_weights = np.where(np.isfinite(aux_weights), aux_weights, 0.0)
        df["thick_active_aux_weight"] = np.clip(aux_weights, 0.0, None)
    elif THICK_ACTIVE_AUX_TARGET_COL:
        df["thick_active_aux_weight"] = 1.0
    else:
        df["thick_active_aux_weight"] = 0.0
    if THICK_RISE_VALID_COL:
        df["thick_rise_valid"] = df[THICK_RISE_VALID_COL].astype(np.float64)
    else:
        df["thick_rise_valid"] = 1.0

    df["subj_key"] = extract_subject_key(df["subject_id"]).astype(str)
    subjects = sorted(df["subj_key"].unique().tolist())

    print("=" * 72)
    print(f"  PINN Baseline v2i [{CONFIG_NAME} | {THICKNESS_MODE}]")
    print("=" * 72)
    print(f"[DATA] {DATA_PATH}")
    print(f"[SHAPE] samples={len(df)} input_features={len(INPUT_FEATURES)} subjects={len(subjects)}")
    print(f"[EMG] {EMG_INPUTS}")
    print(f"[KIN] {KIN_INPUTS}")
    print(f"[FEATURE_SET] {FEATURE_SET_NAME}")
    print(f"[THICK] {THICK_INPUTS}")
    print(f"[CONTEXT] {CONTEXT_INPUTS}")
    print(
        f"[OBS] tau={TAU_TARGET_COL}, thick_base={THICK_BASE_TARGET_COL}, "
        f"thick_active={THICK_ACTIVE_TARGET_COL}, thick_rise={THICK_RISE_TARGET_COL or 'disabled'}, "
        f"thick_total={THICK_TOTAL_TARGET_COL}, "
        f"thickness_mode={THICKNESS_MODE} ({THICKNESS_MODES[THICKNESS_MODE]})"
    )
    if THICK_ACTIVE_VALID_COL or THICK_ACTIVE_WEIGHT_COL:
        active_valid_rate = float(np.mean(df["thick_active_valid"].to_numpy(dtype=np.float64) > 0.5))
        active_weight_mean = float(np.mean(df["thick_active_weight"].to_numpy(dtype=np.float64)))
        print(
            f"[ACTIVE_SUP] valid={THICK_ACTIVE_VALID_COL or 'implicit_ones'} "
            f"weight={THICK_ACTIVE_WEIGHT_COL or 'implicit_ones'} "
            f"valid_rate={active_valid_rate:.4f} mean_weight={active_weight_mean:.4f}"
        )
    if THICK_ACTIVE_AUX_TARGET_COL:
        aux_valid_rate = float(np.mean(df["thick_active_aux_valid"].to_numpy(dtype=np.float64) > 0.5))
        aux_weight_mean = float(np.mean(df["thick_active_aux_weight"].to_numpy(dtype=np.float64)))
        print(
            f"[ACTIVE_AUX] target={THICK_ACTIVE_AUX_TARGET_COL} "
            f"valid={THICK_ACTIVE_AUX_VALID_COL or 'implicit_ones'} "
            f"weight={THICK_ACTIVE_AUX_WEIGHT_COL or 'implicit_ones'} "
            f"lambda={THICK_ACTIVE_AUX_LOSS_WEIGHT:.4f} "
            f"valid_rate={aux_valid_rate:.4f} mean_weight={aux_weight_mean:.4f}"
        )
    if THICK_RISE_TARGET_COL:
        valid_rate = float(np.mean(df["thick_rise_valid"].to_numpy(dtype=np.float64) > 0.5))
        print(f"[RISE_VALID] col={THICK_RISE_VALID_COL or 'implicit_ones'} valid_rate={valid_rate:.4f}")
    print(f"[DEVICE] {device}")

    fold_rows = []
    pred_rows = []
    all_true = []
    all_pred = []

    for fold_idx, subj in enumerate(subjects, start=1):
        test_mask = df["subj_key"] == subj
        df_train = df.loc[~test_mask].copy()
        df_test = df.loc[test_mask].copy()
        if df_test.empty:
            continue

        preds_runs = []
        run_val_subjects = []
        run_epochs = []
        run_val_maes = []
        run_f_rates = []
        run_r_rates = []

        for run_idx in range(N_RUNS):
            seed = 20260412 + fold_idx * 10 + run_idx
            set_global_seed(seed)
            artifacts = train_one_fold(
                df_train=df_train,
                df_test=df_test,
                fold_idx=fold_idx,
                run_idx=run_idx,
                device=device,
            )
            preds_runs.append(artifacts.pred)
            run_val_subjects.append(artifacts.val_subject)
            run_epochs.append(artifacts.best_epoch)
            run_val_maes.append(artifacts.best_val_mae)
            run_f_rates.append(artifacts.learned_f_rate)
            run_r_rates.append(artifacts.learned_r_rate)

        pred_avg = np.mean(np.vstack(preds_runs), axis=0)
        pred_avg = np.clip(pred_avg, 0.0, 1.0)
        true = artifacts.true

        mae = mean_absolute_error(true, pred_avg)
        r2 = safe_r2(true, pred_avg)
        rho = safe_spearman(true, pred_avg)
        n_trials = int(df_test["trial_id"].nunique())

        fold_rows.append(
            {
                "fold": fold_idx,
                "subject": str(subj),
                "n_samples": int(true.size),
                "n_trials": n_trials,
                "MAE": float(mae),
                "R2": r2,
                "Spearman_rho": rho,
                "avg_best_epoch": float(np.mean(run_epochs)),
                "avg_best_val_mae": float(np.mean(run_val_maes)),
                "val_subjects": "|".join(run_val_subjects),
                "learned_F": float(np.mean(run_f_rates)),
                "learned_R": float(np.mean(run_r_rates)),
            }
        )

        df_test_sorted = df_test.sort_values(["trial_id", "rep_index"]).reset_index(drop=True)
        for i, (_, row) in enumerate(df_test_sorted.iterrows()):
            pred_rows.append(
                {
                    "fold": fold_idx,
                    "subject": str(subj),
                    "trial_id": str(row["trial_id"]),
                    "rep_index": int(row["rep_index"]),
                    "y_true": float(true[i]),
                    "y_pred": float(pred_avg[i]),
                }
            )

        all_true.extend(true.tolist())
        all_pred.extend(pred_avg.tolist())

        print(
            f"[FOLD {fold_idx:02d}/{len(subjects):02d}] subj={subj} "
            f"n={len(true):3d} trials={n_trials:2d} "
            f"MAE={mae:.4f} R2={r2:.4f} rho={rho:.4f} "
            f"F={np.mean(run_f_rates):.5f} R={np.mean(run_r_rates):.5f} "
            f"val={','.join(run_val_subjects)}"
        )

    y_true_all = np.asarray(all_true, dtype=np.float64)
    y_pred_all = np.asarray(all_pred, dtype=np.float64)
    global_mae = mean_absolute_error(y_true_all, y_pred_all)
    global_r2 = safe_r2(y_true_all, y_pred_all)
    global_rho = safe_spearman(y_true_all, y_pred_all)

    folds_df = pd.DataFrame(fold_rows)
    preds_df = pd.DataFrame(pred_rows)
    phase_df = pd.DataFrame(phase_mae_rows(y_true_all, y_pred_all))
    tail_row = high_fatigue_row(y_true_all, y_pred_all, threshold=0.80)
    tail_df = pd.DataFrame([tail_row])
    audit_df = pd.read_csv(AUDIT_PATH)
    audit_selected = audit_df[audit_df["feature"].isin(
        [
            *EMG_INPUTS,
            *KIN_INPUTS,
            *THICK_INPUTS,
            *CONTEXT_INPUTS,
            THICK_BASE_TARGET_COL,
            THICK_ACTIVE_TARGET_COL,
            *([THICK_ACTIVE_AUX_TARGET_COL] if THICK_ACTIVE_AUX_TARGET_COL else []),
            *([THICK_RISE_TARGET_COL] if THICK_RISE_TARGET_COL else []),
        ]
    )].copy()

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
                "input_features": INPUT_FEATURES,
                "context_features": CONTEXT_INPUTS,
                "feature_set": FEATURE_SET_NAME,
                "tau_target": TAU_TARGET_COL,
                "thick_base_target": THICK_BASE_TARGET_COL,
                "thick_active_target": THICK_ACTIVE_TARGET_COL,
                "thick_active_valid": THICK_ACTIVE_VALID_COL,
                "thick_active_weight": THICK_ACTIVE_WEIGHT_COL,
                "thick_active_aux_target": THICK_ACTIVE_AUX_TARGET_COL,
                "thick_active_aux_valid": THICK_ACTIVE_AUX_VALID_COL,
                "thick_active_aux_weight": THICK_ACTIVE_AUX_WEIGHT_COL,
                "thick_active_aux_loss_weight": THICK_ACTIVE_AUX_LOSS_WEIGHT,
                "thick_rise_target": THICK_RISE_TARGET_COL,
                "thick_rise_valid": THICK_RISE_VALID_COL,
                "thick_rise_weight": THICK_RISE_WEIGHT,
                "rise_mode": RISE_MODE,
                "thick_total_target": THICK_TOTAL_TARGET_COL,
                "thickness_mode": THICKNESS_MODE,
                "thickness_desc": THICKNESS_MODES[THICKNESS_MODE],
                "n_runs": N_RUNS,
                "outer_split": "leave-one-subject-out on subj_key",
                "inner_validation": "hold out one training subject for early stopping",
                "equations": {
                    "state": "f_next - f = F * a * (1 - f) - R * f",
                    "torque": "tau = sat(k_tau * a * exp(-beta * v) * (1 - f))",
                    "thickness_base": "thick_base = sat(k_swell * swell(f,kin,ctx) * f)",
                    "thickness_active": "thick_active = sat(k_thick * amp(kin,thick,ctx) * active_drive * max(1 - gamma*f, 0))",
                    "thickness_rise": f"thick_rise = sat(k_rise * rise_gate(kin,thick,ctx) * rise_drive[{RISE_MODE}])",
                },
                "loss_weights": LOSS_WEIGHTS,
                "priors": {"F0": F0, "R0": R0},
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    late_metrics = parse_summary_metrics(LATE_SUMMARY_PATH) if LATE_SUMMARY_PATH.exists() else {}
    v1_summary_path = PINN_DIR / "v1" / "pinn_baseline_v1_light_summary.txt"
    v1_metrics = parse_summary_metrics(v1_summary_path) if v1_summary_path.exists() else {}
    v2a_summary_path = SCRIPT_DIR / "pinn_baseline_v2a_balanced_summary.txt"
    v2a_metrics = parse_summary_metrics(v2a_summary_path) if v2a_summary_path.exists() else {}
    v2h_summary_path = SCRIPT_DIR / "pinn_baseline_v2h_a_thick_drive_point2_balanced_summary.txt"
    v2h_metrics = parse_summary_metrics(v2h_summary_path) if v2h_summary_path.exists() else {}

    lines = [
        "=" * 72,
        f"PINN Baseline v2i [{CONFIG_NAME} | {THICKNESS_MODE}]",
        "=" * 72,
        f"DATA={DATA_PATH}",
        f"SAMPLES={len(df)}",
        f"INPUT_FEATURES={len(INPUT_FEATURES)}",
        f"SUBJECTS={len(subjects)}",
        f"FEATURE_SET={FEATURE_SET_NAME}",
        f"THICKNESS_MODE={THICKNESS_MODE}",
        f"THICKNESS_DESC={THICKNESS_MODES[THICKNESS_MODE]}",
        f"GLOBAL_MAE={global_mae:.6f}",
        f"GLOBAL_R2={global_r2:.6f}",
        f"GLOBAL_SPEARMAN={global_rho:.6f}",
        f"HIGH_FATIGUE_MAE_P>=0.80={tail_row['MAE']:.6f}",
        f"AVG_LEARNED_F={folds_df['learned_F'].mean():.6f}",
        f"AVG_LEARNED_R={folds_df['learned_R'].mean():.6f}",
        "",
        "Input encoders:",
        f"  EMG={EMG_INPUTS}",
        f"  Kinematics={KIN_INPUTS}",
        f"  Thickness raw features={THICK_INPUTS}",
        f"  Context={CONTEXT_INPUTS}",
        "",
        "Observation targets:",
        f"  tau={TAU_TARGET_COL}",
        f"  thick_base={THICK_BASE_TARGET_COL}",
        f"  thick_active={THICK_ACTIVE_TARGET_COL}",
        f"  thick_active_valid={THICK_ACTIVE_VALID_COL or 'disabled'}",
        f"  thick_active_weight={THICK_ACTIVE_WEIGHT_COL or 'disabled'}",
        f"  thick_active_aux={THICK_ACTIVE_AUX_TARGET_COL or 'disabled'} (weight={THICK_ACTIVE_AUX_LOSS_WEIGHT:.4f})",
        f"  thick_active_aux_valid={THICK_ACTIVE_AUX_VALID_COL or 'disabled'}",
        f"  thick_active_aux_weight={THICK_ACTIVE_AUX_WEIGHT_COL or 'disabled'}",
        f"  thick_rise={THICK_RISE_TARGET_COL or 'disabled'} (weight={THICK_RISE_WEIGHT:.4f})",
        f"  rise_mode={RISE_MODE} ({RISE_MODES[RISE_MODE]})",
        f"  thick_total={THICK_TOTAL_TARGET_COL}",
        "",
        "Core equations:",
        "  f_next - f = F * a * (1 - f) - R * f",
        "  tau = sat(k_tau * a * exp(-beta * v) * (1 - f))",
        "  thick_base = sat(k_swell * swell * f)",
        "  thick_active = sat(k_thick * amp * active_drive * max(1 - gamma*f, 0))",
        f"  thick_rise = sat(k_rise * rise_gate * rise_drive[{RISE_MODE}])",
        "",
        "Phase MAE:",
    ]
    for _, row in phase_df.iterrows():
        lines.append(f"  {row['phase']}: n={int(row['n_samples'])} MAE={row['MAE']:.6f}")

    if v1_metrics:
        lines.extend(
            [
                "",
                "Vs PINN v1 light:",
                f"  delta_MAE={global_mae - v1_metrics.get('GLOBAL_MAE', np.nan):+.6f}",
                f"  delta_R2={global_r2 - v1_metrics.get('GLOBAL_R2', np.nan):+.6f}",
                f"  delta_SPEARMAN={global_rho - v1_metrics.get('GLOBAL_SPEARMAN', np.nan):+.6f}",
            ]
        )

    if late_metrics:
        lines.extend(
            [
                "",
                "Vs Late Fusion v6 baseline:",
                f"  delta_MAE={global_mae - late_metrics.get('GLOBAL_MAE', np.nan):+.6f}",
                f"  delta_R2={global_r2 - late_metrics.get('GLOBAL_R2', np.nan):+.6f}",
                f"  delta_SPEARMAN={global_rho - late_metrics.get('GLOBAL_SPEARMAN', np.nan):+.6f}",
            ]
        )
    if v2a_metrics:
        lines.extend(
            [
                "",
                "Vs PINN v2a balanced:",
                f"  delta_MAE={global_mae - v2a_metrics.get('GLOBAL_MAE', np.nan):+.6f}",
                f"  delta_R2={global_r2 - v2a_metrics.get('GLOBAL_R2', np.nan):+.6f}",
                f"  delta_SPEARMAN={global_rho - v2a_metrics.get('GLOBAL_SPEARMAN', np.nan):+.6f}",
            ]
        )
    if v2h_metrics:
        lines.extend(
            [
                "",
                "Vs PINN v2h a_thick_drive:",
                f"  delta_MAE={global_mae - v2h_metrics.get('GLOBAL_MAE', np.nan):+.6f}",
                f"  delta_R2={global_r2 - v2h_metrics.get('GLOBAL_R2', np.nan):+.6f}",
                f"  delta_SPEARMAN={global_rho - v2h_metrics.get('GLOBAL_SPEARMAN', np.nan):+.6f}",
            ]
        )

    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    axes[0, 0].scatter(y_true_all, y_pred_all, s=14, alpha=0.45, c="steelblue", edgecolors="none")
    axes[0, 0].plot([0, 1], [0, 1], "r--", lw=1.2)
    axes[0, 0].set_xlabel("True p_label")
    axes[0, 0].set_ylabel("Predicted p_label")
    axes[0, 0].set_title(
        f"LOSO Scatter\nMAE={global_mae:.4f}  R2={global_r2:.4f}  rho={global_rho:.4f}",
        fontweight="bold",
    )
    axes[0, 0].set_xlim(-0.05, 1.05)
    axes[0, 0].set_ylim(-0.05, 1.05)
    axes[0, 0].grid(True, alpha=0.2)

    axes[0, 1].bar(folds_df["subject"].astype(str), folds_df["MAE"], color="#4c78a8", alpha=0.85)
    axes[0, 1].axhline(global_mae, color="crimson", linestyle="--", linewidth=1.2, label="Global MAE")
    axes[0, 1].set_xlabel("Held-out subject")
    axes[0, 1].set_ylabel("MAE")
    axes[0, 1].set_title("Fold-wise MAE", fontweight="bold")
    axes[0, 1].legend(fontsize=8)
    axes[0, 1].grid(True, axis="y", alpha=0.2)

    axes[1, 0].bar(phase_df["phase"], phase_df["MAE"], color=["#72b7b2", "#f58518", "#e45756"])
    axes[1, 0].set_ylabel("MAE")
    axes[1, 0].set_title("Phase-wise MAE", fontweight="bold")
    axes[1, 0].grid(True, axis="y", alpha=0.2)
    for idx, row in phase_df.iterrows():
        axes[1, 0].text(idx, row["MAE"] + 0.005, f"n={int(row['n_samples'])}", ha="center", fontsize=8)

    axes[1, 1].bar(["P>=0.80"], [tail_row["MAE"]], color="#b279a2", alpha=0.85)
    axes[1, 1].set_ylabel("MAE")
    axes[1, 1].set_title(
        f"High-fatigue MAE\nn={int(tail_row['n_samples'])} threshold={tail_row['threshold']:.2f}",
        fontweight="bold",
    )
    axes[1, 1].grid(True, axis="y", alpha=0.2)

    fig.suptitle(f"PINN Baseline v2i [{CONFIG_NAME} | {THICKNESS_MODE}]", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)

    print("=" * 72)
    print("  Summary")
    print("=" * 72)
    print(f"GLOBAL_MAE={global_mae:.6f}")
    print(f"GLOBAL_R2={global_r2:.6f}")
    print(f"GLOBAL_SPEARMAN={global_rho:.6f}")
    print(f"HIGH_FATIGUE_MAE_P>=0.80={tail_row['MAE']:.6f}")
    print(f"[OUT] {summary_path}")
    print(f"[OUT] {fig_path}")


if __name__ == "__main__":
    main()
