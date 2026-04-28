"""
Late-fusion baseline on the official v6 coupled-feature dataset.

Design choices:
- Outer validation: leave-one-subject-out on the subject key used by the XGBoost baseline.
- Inner validation: hold out one training subject for early stopping to avoid within-subject leakage.
- Inputs: small, curated A/B/C branches chosen from the reviewed late-fusion research notes.
- Preprocessing: fit per-fold clipping and median filling on the training split only, then standardize.
- Outputs: fold metrics, predictions, summary text, and a compact result figure.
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
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings("ignore")
matplotlib.rcParams.update({"font.size": 10, "figure.dpi": 150})


SCRIPT_DIR = Path(__file__).resolve().parent
TRAIN_DIR = Path(os.environ.get("LATE_FUSION_TRAIN_DIR", str(SCRIPT_DIR.parent)))
TARGET_COL = "p_label"
N_RUNS = 3


def find_dir_with_file(parent: Path, filename: str) -> Path:
    matches = [p for p in parent.iterdir() if p.is_dir() and (p / filename).exists()]
    if not matches:
        raise FileNotFoundError(f"Could not find a subdirectory under {parent} containing {filename}")
    if len(matches) > 1:
        raise RuntimeError(f"Expected one directory containing {filename}, found {len(matches)}")
    return matches[0]


COUPLED_DIR = find_dir_with_file(TRAIN_DIR, "pinn_input_dataset_v6.pkl")
XGB_DIR = find_dir_with_file(TRAIN_DIR, "baseline_summary_v6.txt")
DATA_PATH = COUPLED_DIR / "pinn_input_dataset_v6.pkl"
AUDIT_PATH = COUPLED_DIR / "coupled_feature_audit_v6.csv"
XGB_SUMMARY_PATH = XGB_DIR / "baseline_summary_v6.txt"


BRANCH_CONFIGS = {
    "official_v6": {
        "A": ["emg_rms_norm", "emg_mnf", "emg_mdf_mid"],
        "B": ["tension_rms_norm", "res_peak_valley_norm", "dwell_frac_mid", "torque_slope_mid"],
        "C": [
            "nme_norm",
            "nme_norm_slope_w3",
            "delta_s_phase",
            "nme_mid_norm",
            "res_activation_flex_diff_base_norm",
        ],
    },
    "core_v6": {
        "A": ["emg_rms_norm", "emg_mnf", "emg_mdf_mid"],
        "B": ["tension_rms_norm", "omega_mean_conc", "dwell_frac_mid", "torque_slope_mid"],
        "C": [
            "nme_norm",
            "nme_norm_slope_w3",
            "delta_s_phase",
            "nme_mid_norm",
            "res_activation_flex_diff_base_norm",
        ],
    },
    "strict_core": {
        "A": ["emg_rms_norm", "emg_mdf_mid"],
        "B": ["tension_rms_norm", "omega_mean_conc", "dwell_frac_mid", "torque_cv_mid"],
        "C": [
            "nme_norm",
            "nme_norm_slope_w3",
            "delta_s_phase",
            "nme_mid_norm",
            "res_activation_flex_diff_base_norm",
        ],
    },
    "info_b": {
        "A": ["emg_rms_norm", "emg_mnf", "emg_mdf_mid"],
        "B": ["tension_rms_norm", "dwell_frac_mid", "torque_slope_mid", "peak_rfd_conc"],
        "C": [
            "nme_norm",
            "nme_norm_slope_w3",
            "delta_s_phase",
            "nme_mid_norm",
            "res_activation_flex_diff_base_norm",
        ],
    },
    "mech_balanced": {
        "A": ["emg_rms_norm", "emg_mnf", "emg_mdf_mid"],
        "B": ["tension_rms_norm", "res_peak_valley_norm", "dwell_frac_mid", "torque_slope_mid"],
        "C": [
            "nme_norm",
            "nme_norm_slope_w3",
            "delta_s_phase",
            "nme_mid_norm",
            "res_activation_flex_diff_base_norm",
        ],
    },
    "compact_mech": {
        "A": ["emg_rms_norm", "emg_mdf_mid"],
        "B": ["tension_rms_norm", "res_peak_valley_norm", "dwell_frac_mid", "torque_slope_mid"],
        "C": [
            "nme_norm",
            "nme_norm_slope_w3",
            "delta_s_phase",
            "nme_mid_norm",
            "res_activation_flex_diff_base_norm",
        ],
    },
}

CONFIG_NAME = os.environ.get("LATE_FUSION_CONFIG", "official_v6").strip() or "official_v6"
if CONFIG_NAME not in BRANCH_CONFIGS:
    raise RuntimeError(f"Unknown config '{CONFIG_NAME}'. Available: {sorted(BRANCH_CONFIGS)}")

BRANCH_A = BRANCH_CONFIGS[CONFIG_NAME]["A"]
BRANCH_B = BRANCH_CONFIGS[CONFIG_NAME]["B"]
BRANCH_C = BRANCH_CONFIGS[CONFIG_NAME]["C"]
ALL_FEATURES = BRANCH_A + BRANCH_B + BRANCH_C
OUTPUT_STEM = f"late_fusion_{CONFIG_NAME}"


@dataclass
class FoldArtifacts:
    pred: np.ndarray
    true: np.ndarray
    val_subject: str
    best_epoch: int
    best_val_mae: float


def extract_subject_key(series: pd.Series) -> pd.Series:
    subj_str = series.astype(str).str.strip()
    return subj_str.str.extract(r"^(\d)", expand=False).fillna(subj_str)


def safe_spearman(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    rho, _ = sp_stats.spearmanr(y_true, y_pred)
    return float(rho) if np.isfinite(rho) else np.nan


def safe_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if np.unique(y_true).size < 2:
        return np.nan
    return float(r2_score(y_true, y_pred))


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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
) -> tuple[np.ndarray, np.ndarray]:
    cleaned = np.asarray(x, dtype=np.float64).copy()
    clip_counts = np.zeros(cleaned.shape[1], dtype=int)

    for ci in range(cleaned.shape[1]):
        col = cleaned[:, ci]
        finite = np.isfinite(col)
        if not finite.all():
            col[~finite] = medians[ci]
        before = col.copy()
        col[:] = np.clip(col, lows[ci], highs[ci])
        clip_counts[ci] = int(np.sum(before != col))
        cleaned[:, ci] = col

    return cleaned, clip_counts


def split_by_branch(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    a_end = len(BRANCH_A)
    b_end = a_end + len(BRANCH_B)
    xa = x[:, :a_end]
    xb = x[:, a_end:b_end]
    xc = x[:, b_end:]
    return xa, xb, xc


class BranchEncoder(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 8, out_dim: int = 4, dropout: float = 0.15):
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


class LateFusionNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.enc_a = BranchEncoder(len(BRANCH_A), hidden_dim=8, out_dim=4, dropout=0.10)
        self.enc_b = BranchEncoder(len(BRANCH_B), hidden_dim=10, out_dim=4, dropout=0.12)
        self.enc_c = BranchEncoder(len(BRANCH_C), hidden_dim=12, out_dim=4, dropout=0.12)
        self.head = nn.Sequential(
            nn.Linear(12, 12),
            nn.LayerNorm(12),
            nn.GELU(),
            nn.Dropout(0.18),
            nn.Linear(12, 1),
            nn.Sigmoid(),
        )

    def forward(self, xa: torch.Tensor, xb: torch.Tensor, xc: torch.Tensor) -> torch.Tensor:
        z = torch.cat([self.enc_a(xa), self.enc_b(xb), self.enc_c(xc)], dim=1)
        return self.head(z).squeeze(-1)


def choose_validation_subject(train_subjects: list[str], fold_idx: int, run_idx: int) -> str:
    if len(train_subjects) < 2:
        raise RuntimeError("Need at least two training subjects for subject-level validation")
    pos = (fold_idx - 1 + run_idx) % len(train_subjects)
    return train_subjects[pos]


def make_branch_tensors(
    x: np.ndarray,
    y: np.ndarray,
    scaler_a: StandardScaler,
    scaler_b: StandardScaler,
    scaler_c: StandardScaler,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    xa, xb, xc = split_by_branch(x)
    xa_t = torch.tensor(scaler_a.transform(xa), dtype=torch.float32)
    xb_t = torch.tensor(scaler_b.transform(xb), dtype=torch.float32)
    xc_t = torch.tensor(scaler_c.transform(xc), dtype=torch.float32)
    y_t = torch.tensor(y, dtype=torch.float32)
    return xa_t, xb_t, xc_t, y_t


def train_one_fold(
    x_train: np.ndarray,
    y_train: np.ndarray,
    subj_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    train_subjects: list[str],
    fold_idx: int,
    run_idx: int,
    device: torch.device,
    max_epochs: int = 300,
    batch_size: int = 32,
    lr: float = 1e-3,
    weight_decay: float = 1e-3,
    patience: int = 30,
) -> FoldArtifacts:
    val_subject = choose_validation_subject(train_subjects, fold_idx=fold_idx, run_idx=run_idx)
    val_mask = subj_train == val_subject
    fit_mask = ~val_mask
    if not np.any(fit_mask) or not np.any(val_mask):
        raise RuntimeError(f"Invalid train/val split for fold {fold_idx}, run {run_idx}, val={val_subject}")

    x_fit, y_fit = x_train[fit_mask], y_train[fit_mask]
    x_val, y_val = x_train[val_mask], y_train[val_mask]

    medians, lows, highs = fit_cleaner(x_fit)
    x_fit_clean, _ = apply_cleaner(x_fit, medians, lows, highs)
    x_val_clean, _ = apply_cleaner(x_val, medians, lows, highs)
    x_test_clean, _ = apply_cleaner(x_test, medians, lows, highs)

    xa_fit, xb_fit, xc_fit = split_by_branch(x_fit_clean)
    scaler_a = StandardScaler().fit(xa_fit)
    scaler_b = StandardScaler().fit(xb_fit)
    scaler_c = StandardScaler().fit(xc_fit)

    xa_fit_t, xb_fit_t, xc_fit_t, y_fit_t = make_branch_tensors(x_fit_clean, y_fit, scaler_a, scaler_b, scaler_c)
    xa_val_t, xb_val_t, xc_val_t, y_val_t = make_branch_tensors(x_val_clean, y_val, scaler_a, scaler_b, scaler_c)
    xa_test_t, xb_test_t, xc_test_t, y_test_t = make_branch_tensors(x_test_clean, y_test, scaler_a, scaler_b, scaler_c)

    loader = DataLoader(
        TensorDataset(xa_fit_t, xb_fit_t, xc_fit_t, y_fit_t),
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
    )

    model = LateFusionNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.SmoothL1Loss(beta=0.05)

    best_state = None
    best_val_mae = math.inf
    best_epoch = 0
    wait = 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        for xa_batch, xb_batch, xc_batch, y_batch in loader:
            xa_batch = xa_batch.to(device)
            xb_batch = xb_batch.to(device)
            xc_batch = xc_batch.to(device)
            y_batch = y_batch.to(device)

            pred = model(xa_batch, xb_batch, xc_batch)
            loss = criterion(pred, y_batch)

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_pred = model(
                xa_val_t.to(device),
                xb_val_t.to(device),
                xc_val_t.to(device),
            ).cpu().numpy()
        val_mae = mean_absolute_error(y_val, np.clip(val_pred, 0.0, 1.0))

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
        raise RuntimeError(f"Training failed to produce a best checkpoint for fold {fold_idx}, run {run_idx}")

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        test_pred = model(
            xa_test_t.to(device),
            xb_test_t.to(device),
            xc_test_t.to(device),
        ).cpu().numpy()

    return FoldArtifacts(
        pred=np.clip(test_pred, 0.0, 1.0),
        true=y_test_t.numpy(),
        val_subject=val_subject,
        best_epoch=best_epoch,
        best_val_mae=best_val_mae,
    )


def parse_xgb_summary(path: Path) -> dict[str, float]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    metrics = {}
    for key in ["GLOBAL_MAE", "GLOBAL_R2", "GLOBAL_SPEARMAN"]:
        match = re.search(rf"{key}=([0-9.\-]+)", text)
        if match:
            metrics[key] = float(match.group(1))
    return metrics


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


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    df = pd.read_pickle(DATA_PATH).copy()
    required_cols = ALL_FEATURES + [TARGET_COL, "subject_id", "trial_id", "rep_index"]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise RuntimeError(f"Dataset missing required columns: {missing}")

    df["subj_key"] = extract_subject_key(df["subject_id"])
    subjects = sorted(df["subj_key"].astype(str).unique().tolist())
    if len(subjects) < 3:
        raise RuntimeError(f"Too few subjects for LOSO: {subjects}")

    x_all = df[ALL_FEATURES].to_numpy(dtype=np.float64)
    y_all = df[TARGET_COL].to_numpy(dtype=np.float64)
    subj_all = df["subj_key"].astype(str).to_numpy()

    print("=" * 72)
    print(f"  Late Fusion Baseline v6 [{CONFIG_NAME}]")
    print("=" * 72)
    print(f"[DATA] {DATA_PATH}")
    print(f"[AUDIT] {AUDIT_PATH}")
    print(f"[SHAPE] samples={len(df)} features={len(ALL_FEATURES)} subjects={len(subjects)}")
    print(f"[A] {BRANCH_A}")
    print(f"[B] {BRANCH_B}")
    print(f"[C] {BRANCH_C}")
    print(f"[DEVICE] {device}")

    fold_rows: list[dict[str, float | str | int]] = []
    pred_rows: list[dict[str, float | str | int]] = []
    phase_rows: list[dict[str, float | str | int]] = []

    all_true: list[float] = []
    all_pred: list[float] = []

    for fold_idx, subj in enumerate(subjects, start=1):
        test_mask = subj_all == subj
        train_mask = ~test_mask
        if not np.any(test_mask):
            continue

        x_train = x_all[train_mask]
        y_train = y_all[train_mask]
        subj_train = subj_all[train_mask]
        x_test = x_all[test_mask]
        y_test = y_all[test_mask]
        df_test = df.loc[test_mask].reset_index(drop=True)

        train_subjects = sorted(pd.unique(subj_train).tolist())
        run_preds = []
        run_val_subjects = []
        run_best_epochs = []
        run_best_val_maes = []

        for run_idx in range(N_RUNS):
            seed = 20260409 + fold_idx * 10 + run_idx
            set_global_seed(seed)
            artifacts = train_one_fold(
                x_train=x_train,
                y_train=y_train,
                subj_train=subj_train,
                x_test=x_test,
                y_test=y_test,
                train_subjects=train_subjects,
                fold_idx=fold_idx,
                run_idx=run_idx,
                device=device,
            )
            run_preds.append(artifacts.pred)
            run_val_subjects.append(artifacts.val_subject)
            run_best_epochs.append(artifacts.best_epoch)
            run_best_val_maes.append(artifacts.best_val_mae)

        pred_avg = np.mean(np.vstack(run_preds), axis=0)
        pred_avg = np.clip(pred_avg, 0.0, 1.0)

        mae = mean_absolute_error(y_test, pred_avg)
        r2 = safe_r2(y_test, pred_avg)
        rho = safe_spearman(y_test, pred_avg)
        n_trials = int(df_test["trial_id"].nunique())

        fold_rows.append(
            {
                "fold": fold_idx,
                "subject": str(subj),
                "n_samples": int(y_test.size),
                "n_trials": n_trials,
                "MAE": float(mae),
                "R2": r2,
                "Spearman_rho": rho,
                "avg_best_epoch": float(np.mean(run_best_epochs)),
                "avg_best_val_mae": float(np.mean(run_best_val_maes)),
                "val_subjects": "|".join(run_val_subjects),
            }
        )

        for local_idx, row in df_test.iterrows():
            pred_rows.append(
                {
                    "fold": fold_idx,
                    "subject": str(subj),
                    "trial_id": str(row["trial_id"]),
                    "rep_index": int(row["rep_index"]),
                    "y_true": float(y_test[local_idx]),
                    "y_pred": float(pred_avg[local_idx]),
                }
            )

        all_true.extend(y_test.tolist())
        all_pred.extend(pred_avg.tolist())

        print(
            f"[FOLD {fold_idx:02d}/{len(subjects):02d}] subj={subj} "
            f"n={len(y_test):3d} trials={n_trials:2d} "
            f"MAE={mae:.4f} R2={r2:.4f} rho={rho:.4f} "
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
    audit_df = pd.read_csv(AUDIT_PATH)
    audit_selected = audit_df[audit_df["feature"].isin(ALL_FEATURES)].copy()

    folds_path = SCRIPT_DIR / f"{OUTPUT_STEM}_loso_fold_metrics.csv"
    preds_path = SCRIPT_DIR / f"{OUTPUT_STEM}_loso_predictions.csv"
    phase_path = SCRIPT_DIR / f"{OUTPUT_STEM}_phase_metrics.csv"
    audit_path = SCRIPT_DIR / f"{OUTPUT_STEM}_selected_feature_audit.csv"
    summary_path = SCRIPT_DIR / f"{OUTPUT_STEM}_summary.txt"
    fig_path = SCRIPT_DIR / f"{OUTPUT_STEM}_results.png"
    config_path = SCRIPT_DIR / f"{OUTPUT_STEM}_config.json"

    folds_df.to_csv(folds_path, index=False, encoding="utf-8-sig")
    preds_df.to_csv(preds_path, index=False, encoding="utf-8-sig")
    phase_df.to_csv(phase_path, index=False, encoding="utf-8-sig")
    audit_selected.to_csv(audit_path, index=False, encoding="utf-8-sig")

    config_path.write_text(
        json.dumps(
            {
                "data_path": str(DATA_PATH),
                "branch_a": BRANCH_A,
                "branch_b": BRANCH_B,
                "branch_c": BRANCH_C,
                "n_runs": N_RUNS,
                "outer_split": "leave-one-subject-out on subj_key",
                "inner_validation": "hold out one training subject for early stopping",
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    xgb_metrics = parse_xgb_summary(XGB_SUMMARY_PATH) if XGB_SUMMARY_PATH.exists() else {}

    summary_lines = [
        "=" * 72,
        f"Late Fusion Baseline v6 [{CONFIG_NAME}]",
        "=" * 72,
        f"DATA={DATA_PATH}",
        f"SAMPLES={len(df)}",
        f"FEATURES={len(ALL_FEATURES)}",
        f"SUBJECTS={len(subjects)}",
        f"GLOBAL_MAE={global_mae:.6f}",
        f"GLOBAL_R2={global_r2:.6f}",
        f"GLOBAL_SPEARMAN={global_rho:.6f}",
        "",
        "Branch A:",
        f"  {BRANCH_A}",
        "Branch B:",
        f"  {BRANCH_B}",
        "Branch C:",
        f"  {BRANCH_C}",
        "",
        "Phase MAE:",
    ]
    for _, row in phase_df.iterrows():
        summary_lines.append(f"  {row['phase']}: n={int(row['n_samples'])} MAE={row['MAE']:.6f}")

    if xgb_metrics:
        summary_lines.extend(
            [
                "",
                "Vs XGBoost v6 baseline:",
                f"  delta_MAE={global_mae - xgb_metrics.get('GLOBAL_MAE', np.nan):+.6f}",
                f"  delta_R2={global_r2 - xgb_metrics.get('GLOBAL_R2', np.nan):+.6f}",
                f"  delta_SPEARMAN={global_rho - xgb_metrics.get('GLOBAL_SPEARMAN', np.nan):+.6f}",
            ]
        )

    summary_path.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    axes[0].scatter(y_true_all, y_pred_all, s=14, alpha=0.45, c="steelblue", edgecolors="none")
    axes[0].plot([0, 1], [0, 1], "r--", lw=1.2)
    axes[0].set_xlabel("True p_label")
    axes[0].set_ylabel("Predicted p_label")
    axes[0].set_title(
        f"LOSO Scatter\nMAE={global_mae:.4f}  R2={global_r2:.4f}  rho={global_rho:.4f}",
        fontweight="bold",
    )
    axes[0].set_xlim(-0.05, 1.05)
    axes[0].set_ylim(-0.05, 1.05)
    axes[0].grid(True, alpha=0.2)

    fold_plot = folds_df.copy()
    axes[1].bar(fold_plot["subject"].astype(str), fold_plot["MAE"], color="#4c78a8", alpha=0.85)
    axes[1].axhline(global_mae, color="crimson", linestyle="--", linewidth=1.2, label="Global MAE")
    axes[1].set_xlabel("Held-out subject")
    axes[1].set_ylabel("MAE")
    axes[1].set_title("Fold-wise MAE", fontweight="bold")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, axis="y", alpha=0.2)

    phase_plot = phase_df.copy()
    axes[2].bar(phase_plot["phase"], phase_plot["MAE"], color=["#72b7b2", "#f58518", "#e45756"])
    axes[2].set_ylabel("MAE")
    axes[2].set_title("Phase-wise MAE", fontweight="bold")
    axes[2].grid(True, axis="y", alpha=0.2)
    for idx, row in phase_plot.iterrows():
        axes[2].text(idx, row["MAE"] + 0.005, f"n={int(row['n_samples'])}", ha="center", fontsize=8)

    fig.suptitle(f"Late Fusion Baseline v6 [{CONFIG_NAME}]", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)

    print("=" * 72)
    print("  Summary")
    print("=" * 72)
    print(f"GLOBAL_MAE={global_mae:.6f}")
    print(f"GLOBAL_R2={global_r2:.6f}")
    print(f"GLOBAL_SPEARMAN={global_rho:.6f}")
    print(f"[OUT] {summary_path}")
    print(f"[OUT] {fig_path}")


if __name__ == "__main__":
    main()
