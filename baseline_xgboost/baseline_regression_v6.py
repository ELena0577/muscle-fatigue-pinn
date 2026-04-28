"""
Stage-1 baseline regression for the v6 coupled-feature dataset.

- Model: XGBoost regressor
- Validation: Leave-One-Subject-Out (LOSO)
- Target: p_label
- Outputs: fold metrics, predictions, mean feature importances, summary figure
"""

from __future__ import annotations

from pathlib import Path
import warnings

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy import stats as sp_stats
from sklearn.metrics import mean_absolute_error, r2_score

warnings.filterwarnings("ignore")
matplotlib.rcParams.update({"font.size": 10, "figure.dpi": 150})


SCRIPT_DIR = Path(__file__).resolve().parent
TRAIN_DIR = SCRIPT_DIR.parent
DATA_PATH = TRAIN_DIR / "跨模态耦合特征" / "pinn_input_dataset_v6.pkl"
TARGET_COL = "p_label"
TOP_K_IMPORTANCE = 15
RESULTS_DIR = SCRIPT_DIR / "results"

FEATURE_COLS = [
    "emg_rms",
    "emg_mav",
    "emg_zcr_hz",
    "emg_mdf",
    "res_peak_valley",
    "res_hysteresis",
    "delta_s_ms",
    "torque_rms",
    "torque_zcr",
    "tension_rms",
    "tension_mean",
    "power_rms",
    "mean_power",
    "energy",
    "emg_rms_norm",
    "emg_mav_norm",
    "tension_rms_norm",
    "res_peak_valley_norm",
    "mean_power_norm",
    "nme_norm",
    "res_drift_rate",
    "hyst_norm",
    "power_efficiency",
    "hyst_to_pv_ratio",
    "emg_mnf",
    "emg_mdf_mid",
    "omega_mean_conc",
    "dwell_frac_mid",
    "torque_cv_mid",
    "torque_slope_mid",
    "peak_rfd_conc",
    "torque_cv_ecc",
    "xcorr_peak_conc",
    "emg_to_torque_delay_conc_ms",
    "delta_s_phase",
    "nme_norm_slope_w3",
    "res_activation_flex_diff_base_norm",
    "nme_mid_norm",
    "xcorr_peak_conc_valid",
    "emg_to_torque_delay_conc_valid",
]


def find_dir_with_file(parent: Path, filename: str) -> Path:
    matches = [p for p in parent.iterdir() if p.is_dir() and (p / filename).exists()]
    if not matches:
        raise FileNotFoundError(f"Could not find a subdirectory under {parent} containing {filename}")
    if len(matches) > 1:
        raise RuntimeError(f"Expected one directory containing {filename}, found {len(matches)}")
    return matches[0]


DATA_DIR = find_dir_with_file(TRAIN_DIR, "pinn_input_dataset_v6.pkl")
DATA_PATH = DATA_DIR / "pinn_input_dataset_v6.pkl"


def extract_subject_key(series: pd.Series) -> pd.Series:
    subj_str = series.astype(str).str.strip()
    return subj_str.str.extract(r"^(\d)", expand=False).fillna(subj_str)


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


def apply_cleaner(x: np.ndarray, medians: np.ndarray, lows: np.ndarray, highs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    cleaned = np.asarray(x, dtype=np.float64).copy()
    n_features = cleaned.shape[1]
    clip_counts = np.zeros(n_features, dtype=int)

    for ci in range(n_features):
        col = cleaned[:, ci]
        finite = np.isfinite(col)
        if not finite.all():
            col[~finite] = medians[ci]
        before = col.copy()
        col[:] = np.clip(col, lows[ci], highs[ci])
        clip_counts[ci] = int(np.sum(before != col))
        cleaned[:, ci] = col
    return cleaned, clip_counts


def safe_spearman(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    rho, _ = sp_stats.spearmanr(y_true, y_pred)
    return float(rho) if np.isfinite(rho) else np.nan


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    df = pd.read_pickle(DATA_PATH).copy()
    missing = [c for c in FEATURE_COLS + [TARGET_COL, "subject_id", "trial_id"] if c not in df.columns]
    if missing:
        raise RuntimeError(f"Dataset missing required columns: {missing}")

    df["subj_key"] = extract_subject_key(df["subject_id"])
    subjects = sorted(df["subj_key"].unique().tolist())

    x_all = df[FEATURE_COLS].to_numpy(dtype=np.float64)
    y_all = df[TARGET_COL].to_numpy(dtype=np.float64)

    print("=" * 72)
    print("  Stage-1 Baseline: XGBoost LOSO Regression on v6 features")
    print("=" * 72)
    print(f"[DATA] {DATA_PATH}")
    print(f"[SHAPE] samples={len(df)} features={len(FEATURE_COLS)} subjects={len(subjects)}")

    fold_rows: list[dict[str, float | str | int]] = []
    pred_rows: list[dict[str, float | str | int]] = []
    importance_rows: list[dict[str, float | str]] = []
    total_clip_counts = np.zeros(len(FEATURE_COLS), dtype=int)

    all_y_true: list[float] = []
    all_y_pred: list[float] = []

    for fold_idx, subj in enumerate(subjects, start=1):
        test_mask = df["subj_key"] == subj
        train_mask = ~test_mask
        if not np.any(test_mask):
            continue

        x_train = x_all[train_mask]
        y_train = y_all[train_mask]
        x_test = x_all[test_mask]
        y_test = y_all[test_mask]

        medians, lows, highs = fit_cleaner(x_train)
        x_train_clean, train_clip = apply_cleaner(x_train, medians, lows, highs)
        x_test_clean, test_clip = apply_cleaner(x_test, medians, lows, highs)
        total_clip_counts += train_clip + test_clip

        model = xgb.XGBRegressor(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
            objective="reg:squarederror",
            eval_metric="mae",
            random_state=42,
            tree_method="hist",
            verbosity=0,
        )
        model.fit(x_train_clean, y_train)
        y_pred = np.clip(model.predict(x_test_clean), 0.0, 1.0)

        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        rho = safe_spearman(y_test, y_pred)
        n_trials = int(df.loc[test_mask, "trial_id"].nunique())

        fold_rows.append(
            {
                "fold": fold_idx,
                "subject": str(subj),
                "n_samples": int(y_test.size),
                "n_trials": n_trials,
                "MAE": float(mae),
                "R2": float(r2),
                "Spearman_rho": rho,
            }
        )

        for local_idx, row_idx in enumerate(np.flatnonzero(test_mask)):
            pred_rows.append(
                {
                    "fold": fold_idx,
                    "subject": str(subj),
                    "trial_id": str(df.iloc[row_idx]["trial_id"]),
                    "rep_index": int(df.iloc[row_idx]["rep_index"]),
                    "y_true": float(y_test[local_idx]),
                    "y_pred": float(y_pred[local_idx]),
                }
            )

        for feat_name, importance in zip(FEATURE_COLS, model.feature_importances_):
            importance_rows.append(
                {
                    "fold": fold_idx,
                    "subject": str(subj),
                    "feature": feat_name,
                    "importance": float(importance),
                }
            )

        all_y_true.extend(y_test.tolist())
        all_y_pred.extend(y_pred.tolist())

        print(
            f"[FOLD {fold_idx:02d}/{len(subjects):02d}] subj={subj} "
            f"n={len(y_test):3d} trials={n_trials:2d} "
            f"MAE={mae:.4f} R2={r2:.4f} rho={rho:.4f}"
        )

    y_true_all = np.asarray(all_y_true, dtype=np.float64)
    y_pred_all = np.asarray(all_y_pred, dtype=np.float64)
    global_mae = mean_absolute_error(y_true_all, y_pred_all)
    global_r2 = r2_score(y_true_all, y_pred_all)
    global_rho = safe_spearman(y_true_all, y_pred_all)

    folds_df = pd.DataFrame(fold_rows)
    preds_df = pd.DataFrame(pred_rows)
    importances_df = pd.DataFrame(importance_rows)
    mean_importance_df = (
        importances_df.groupby("feature", as_index=False)["importance"]
        .mean()
        .sort_values("importance", ascending=False)
    )
    clip_df = pd.DataFrame(
        {
            "feature": FEATURE_COLS,
            "clip_count_total": total_clip_counts,
        }
    ).sort_values("clip_count_total", ascending=False)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    folds_path = RESULTS_DIR / "baseline_loso_fold_metrics_v6.csv"
    preds_path = RESULTS_DIR / "baseline_loso_predictions_v6.csv"
    imp_path = RESULTS_DIR / "baseline_feature_importance_v6.csv"
    clip_path = RESULTS_DIR / "baseline_cleaning_clip_counts_v6.csv"
    summary_path = RESULTS_DIR / "baseline_summary_v6.txt"
    fig_path = RESULTS_DIR / "baseline_loso_results_v6.png"

    folds_df.to_csv(folds_path, index=False, encoding="utf-8-sig")
    preds_df.to_csv(preds_path, index=False, encoding="utf-8-sig")
    mean_importance_df.to_csv(imp_path, index=False, encoding="utf-8-sig")
    clip_df.to_csv(clip_path, index=False, encoding="utf-8-sig")

    print("\n" + "-" * 72)
    print("  LOSO Summary")
    print("-" * 72)
    print(f"[GLOBAL] MAE={global_mae:.4f} R2={global_r2:.4f} rho={global_rho:.4f}")
    for metric in ["MAE", "R2", "Spearman_rho"]:
        vals = folds_df[metric].to_numpy(dtype=np.float64)
        print(
            f"[{metric}] mean={np.mean(vals):.4f} std={np.std(vals):.4f} "
            f"min={np.min(vals):.4f} max={np.max(vals):.4f}"
        )

    print("\n" + "-" * 72)
    print("  Mean Feature Importance Top 15")
    print("-" * 72)
    top_imp = mean_importance_df.head(TOP_K_IMPORTANCE).reset_index(drop=True)
    for idx, row in top_imp.iterrows():
        print(f"{idx + 1:2d}. {row['feature']:<30} {row['importance']:.6f}")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    axes[0].scatter(y_true_all, y_pred_all, s=16, alpha=0.45, c="steelblue", edgecolors="none")
    axes[0].plot([0, 1], [0, 1], "r--", lw=1.5, label="Perfect")
    axes[0].set_xlabel("True p_label")
    axes[0].set_ylabel("Predicted p_label")
    axes[0].set_xlim(-0.05, 1.05)
    axes[0].set_ylim(-0.05, 1.05)
    axes[0].set_aspect("equal")
    axes[0].set_title(
        f"LOSO Prediction vs Truth\nMAE={global_mae:.4f}  R2={global_r2:.4f}  rho={global_rho:.4f}",
        fontsize=11,
        fontweight="bold",
    )
    axes[0].legend()
    axes[0].grid(True, alpha=0.2)

    residuals = y_pred_all - y_true_all
    axes[1].hist(residuals, bins=40, color="steelblue", edgecolor="white", alpha=0.85)
    axes[1].axvline(0.0, color="red", ls="--", lw=1.4)
    axes[1].axvline(np.mean(residuals), color="orange", lw=1.4, label=f"Mean bias={np.mean(residuals):.4f}")
    axes[1].set_xlabel("Residual (Pred - True)")
    axes[1].set_ylabel("Count")
    axes[1].set_title("Residual Distribution", fontsize=11, fontweight="bold")
    axes[1].legend()
    axes[1].grid(True, alpha=0.2)
    fig.tight_layout()
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)

    summary_lines = [
        "=" * 72,
        "Stage-1 Baseline: XGBoost LOSO Regression on v6 features",
        "=" * 72,
        f"DATA={DATA_PATH}",
        f"SAMPLES={len(df)}",
        f"FEATURES={len(FEATURE_COLS)}",
        f"SUBJECTS={len(subjects)}",
        f"GLOBAL_MAE={global_mae:.6f}",
        f"GLOBAL_R2={global_r2:.6f}",
        f"GLOBAL_SPEARMAN={global_rho:.6f}",
        "",
        "Top Mean Importances:",
    ]
    for idx, row in top_imp.iterrows():
        summary_lines.append(f"{idx + 1:02d}. {row['feature']}: {row['importance']:.6f}")
    summary_path.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

    print(f"\n[SAVE] {folds_path}")
    print(f"[SAVE] {preds_path}")
    print(f"[SAVE] {imp_path}")
    print(f"[SAVE] {clip_path}")
    print(f"[SAVE] {summary_path}")
    print(f"[SAVE] {fig_path}")


if __name__ == "__main__":
    main()
