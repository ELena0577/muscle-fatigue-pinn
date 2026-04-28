"""
Point-2 raw thickness feature upgrade with local phase timing on top of official v6.

Design goals
------------
1. Reuse the validated v6 raw rebuilding and phase segmentation pipeline.
2. Add only a small number of waveform-derived thickness features.
3. Keep the official v6 dataset untouched by writing into a separate folder.

Mechanism targets from teacher point-2
-------------------------------------
- Baseline thickness rises with fatigue.
- Under comparable output conditions, active thickness change becomes smaller.
- Thickness response becomes slower within a repetition.
- Timing should be measured within the local phase dynamic range, not against a global half-level.
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats as sp

warnings.filterwarnings("ignore")

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
matplotlib.rcParams.update({"font.size": 10, "figure.dpi": 150})


SCRIPT_DIR = Path(__file__).resolve().parent
FEATURE_DIR = SCRIPT_DIR.parent
if str(FEATURE_DIR) not in sys.path:
    sys.path.insert(0, str(FEATURE_DIR))

from coupled_features_v6 import (  # noqa: E402
    FS_ANGLE,
    PROJECT_ROOT,
    RAW_ROOT,
    EPS,
    ensure_parent,
    safe_median,
    safe_percentile,
    safe_divide,
    discover_trial_groups,
    BiomechanicsPreprocessor,
    ElbowMusculoskeletalModel,
    lowpass_signal,
    segment_rep_phases,
    add_validity_flag,
    sanitize_new_features,
    winsorize_columns,
)


OUT_PKL = SCRIPT_DIR / "pinn_input_dataset_v6i_point2_raw_local_timing.pkl"
OUT_AUDIT_CSV = SCRIPT_DIR / "point2_raw_local_timing_feature_audit.csv"
OUT_CORR_PNG = SCRIPT_DIR / "point2_raw_local_timing_feature_corr.png"
OUT_RANK_PNG = SCRIPT_DIR / "point2_raw_local_timing_feature_ranking.png"
OUT_TRAJ_PNG = SCRIPT_DIR / "point2_raw_local_timing_feature_trajectories.png"

V6_DATASET = FEATURE_DIR / "pinn_input_dataset_v6.pkl"

POINT2_FEATURES = [
    "res_baseline_edge_trial_norm",
    "res_mid_active_amp_trial_norm",
    "res_rise_t50_conc_local_phase",
    "res_relax_t50_ecc_local_phase",
    "res_rise_t50_conc_local_valid",
    "res_relax_t50_ecc_local_valid",
]


def robust_edge_baseline(values: np.ndarray, edge_frac: float = 0.15) -> float:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return np.nan
    edge_n = max(4, int(round(arr.size * edge_frac)))
    edge_n = min(edge_n, arr.size)
    edge_values = np.concatenate([arr[:edge_n], arr[-edge_n:]])
    return float(np.percentile(edge_values, 20))


def robust_mid_level(values: np.ndarray, mid_slice: slice) -> float:
    arr = np.asarray(values, dtype=float)
    mid_vals = arr[mid_slice]
    mid_vals = mid_vals[np.isfinite(mid_vals)]
    if mid_vals.size >= 4:
        return float(np.median(mid_vals))
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return np.nan
    return float(np.median(finite))


def add_point2_baseline_norm(df: pd.DataFrame, source_col: str, new_col: str, n_ref: int = 2) -> None:
    out = np.full(len(df), np.nan, dtype=float)
    for _, grp in df.groupby("trial_id", sort=False):
        grp = grp.sort_values("rep_index")
        vals = grp[source_col].to_numpy(dtype=float)
        idx = grp.index.to_numpy()
        finite = np.isfinite(vals)
        if finite.sum() == 0:
            continue
        ref_vals = vals[finite][: min(n_ref, finite.sum())]
        ref = safe_median(ref_vals, default=0.0)
        spread = safe_median(np.abs(vals[finite] - ref), default=np.nan)
        if not np.isfinite(spread) or spread <= EPS:
            p10 = safe_percentile(vals[finite], 10.0, default=np.nan)
            p90 = safe_percentile(vals[finite], 90.0, default=np.nan)
            spread = abs(float(p90 - p10)) if np.isfinite(p10) and np.isfinite(p90) else np.nan
        if not np.isfinite(spread) or spread <= EPS:
            spread = max(safe_median(np.abs(vals[finite]), default=1.0), 1.0)
        normed = (vals - ref) / max(spread, EPS)
        out[df.index.get_indexer(idx)] = normed
    df[new_col] = out


def add_point2_amplitude_norm(df: pd.DataFrame, source_col: str, new_col: str, n_ref: int = 2) -> None:
    out = np.full(len(df), np.nan, dtype=float)
    for _, grp in df.groupby("trial_id", sort=False):
        grp = grp.sort_values("rep_index")
        vals = grp[source_col].to_numpy(dtype=float)
        idx = grp.index.to_numpy()
        finite = np.isfinite(vals)
        if finite.sum() == 0:
            continue
        ref_vals = vals[finite][: min(n_ref, finite.sum())]
        ref = safe_median(ref_vals, default=np.nan)
        trial_scale = safe_percentile(np.abs(vals[finite]), 75.0, default=np.nan)
        denom = max(
            abs(ref) if np.isfinite(ref) else 0.0,
            0.35 * trial_scale if np.isfinite(trial_scale) else 0.0,
            EPS,
        )
        out[df.index.get_indexer(idx)] = vals / denom
    df[new_col] = out


def crossing_time_ms(values: np.ndarray, threshold: float, fs: float, direction: str) -> float:
    arr = np.asarray(values, dtype=float)
    if arr.size < 2 or not np.isfinite(arr).any() or not np.isfinite(threshold):
        return np.nan
    arr = arr.copy()
    valid = np.isfinite(arr)
    if valid.sum() < 2:
        return np.nan
    arr[~valid] = np.interp(np.flatnonzero(~valid), np.flatnonzero(valid), arr[valid])

    if direction == "up":
        meets = np.flatnonzero(arr >= threshold)
    elif direction == "down":
        meets = np.flatnonzero(arr <= threshold)
    else:
        raise RuntimeError(f"Unknown direction: {direction}")

    if meets.size == 0:
        return np.nan

    idx = int(meets[0])
    if idx <= 0:
        return 0.0

    y0 = float(arr[idx - 1])
    y1 = float(arr[idx])
    if not np.isfinite(y0) or not np.isfinite(y1) or abs(y1 - y0) <= EPS:
        return float(idx * 1000.0 / fs)

    frac = float((threshold - y0) / (y1 - y0))
    frac = float(np.clip(frac, 0.0, 1.0))
    return float(((idx - 1) + frac) * 1000.0 / fs)


def robust_phase_edge_level(values: np.ndarray, edge: str, edge_frac: float = 0.20, q: float = 50.0) -> float:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return np.nan
    edge_n = max(4, int(round(arr.size * edge_frac)))
    edge_n = min(edge_n, arr.size)
    if edge == "start":
        edge_vals = arr[:edge_n]
    elif edge == "end":
        edge_vals = arr[-edge_n:]
    else:
        raise RuntimeError(f"Unknown edge: {edge}")
    return float(np.percentile(edge_vals, q))


def local_half_crossing_time_ms(
    values: np.ndarray,
    start_level: float,
    end_level: float,
    fs: float,
    direction: str,
    frac: float = 0.5,
) -> float:
    if not np.isfinite(start_level) or not np.isfinite(end_level):
        return np.nan
    if direction == "up":
        if end_level <= start_level + EPS:
            return np.nan
        threshold = float(start_level + frac * (end_level - start_level))
    elif direction == "down":
        if start_level <= end_level + EPS:
            return np.nan
        threshold = float(end_level + frac * (start_level - end_level))
    else:
        raise RuntimeError(f"Unknown direction: {direction}")
    return crossing_time_ms(values, threshold, fs=fs, direction=direction)


def finite_max(*values: float) -> float:
    vals = [float(v) for v in values if np.isfinite(v)]
    return max(vals) if vals else np.nan


def finite_min(*values: float) -> float:
    vals = [float(v) for v in values if np.isfinite(v)]
    return min(vals) if vals else np.nan


def build_point2_raw_features() -> pd.DataFrame:
    print("\n" + "=" * 72)
    print("  Rebuilding point-2 raw thickness features with local phase timing")
    print("=" * 72)
    groups = discover_trial_groups(RAW_ROOT)
    print(f"[SCAN] valid raw trial groups: {len(groups)}")

    pp = BiomechanicsPreprocessor()
    model = ElbowMusculoskeletalModel(m_dumbbell=10.0, m_forearm=1.5)
    rows = []
    n_ok = 0
    n_err = 0

    for gi, group in enumerate(groups, start=1):
        tag = group["trial_id"]
        try:
            angle_raw = np.loadtxt(group["angle"])
            emg_raw = np.loadtxt(group["emg"])
            resis_raw = np.loadtxt(group["re"])
            time_resis = np.loadtxt(group["rt"])

            if len(resis_raw) < 100 or len(angle_raw) < 100:
                n_err += 1
                print(f"  [{gi:02d}/{len(groups)}] {tag}: too short, skipped")
                continue

            reps, _, _ = pp.process_single_trial(angle_raw, emg_raw, time_resis, resis_raw)
            if not reps:
                n_err += 1
                print(f"  [{gi:02d}/{len(groups)}] {tag}: no valid repetition")
                continue

            for ri, rep in enumerate(reps):
                angle_rep = np.asarray(rep["angle"], dtype=float)
                res_rep = np.asarray(rep["resistance"], dtype=float)
                if angle_rep.size < 16 or res_rep.size < 16:
                    continue

                _, torque_rep, _, omega_rep, _ = model.compute(angle_rep, fs=pp.fs_angle)
                torque_clean = lowpass_signal(torque_rep, fs=pp.fs_angle, cutoff_hz=5.0, order=4)
                omega_clean = lowpass_signal(omega_rep, fs=pp.fs_angle, cutoff_hz=5.0, order=2)
                phase = segment_rep_phases(angle_rep, torque_clean, omega_clean, fs=pp.fs_angle)
                conc_slice = phase["conc"]
                mid_slice = phase["mid"]
                ecc_slice = phase["ecc"]

                baseline = robust_edge_baseline(res_rep)
                mid_level = robust_mid_level(res_rep, mid_slice)
                active_amp = float(mid_level - baseline) if np.isfinite(mid_level) and np.isfinite(baseline) else np.nan
                if np.isfinite(active_amp):
                    active_amp = float(max(active_amp, 0.0))

                conc_vals = np.asarray(res_rep[conc_slice], dtype=float)
                ecc_vals = np.asarray(res_rep[ecc_slice], dtype=float)

                conc_start = robust_phase_edge_level(conc_vals, edge="start", edge_frac=0.20, q=50.0)
                conc_target = finite_max(
                    mid_level,
                    robust_phase_edge_level(conc_vals, edge="end", edge_frac=0.20, q=80.0),
                    safe_percentile(conc_vals[np.isfinite(conc_vals)], 90.0, default=np.nan),
                    np.nanmax(conc_vals) if np.isfinite(conc_vals).any() else np.nan,
                )
                rise_t50_local_ms = local_half_crossing_time_ms(
                    conc_vals,
                    start_level=conc_start,
                    end_level=conc_target,
                    fs=pp.fs_angle,
                    direction="up",
                    frac=0.5,
                )

                ecc_start = finite_max(
                    robust_phase_edge_level(ecc_vals, edge="start", edge_frac=0.20, q=50.0),
                    robust_phase_edge_level(ecc_vals, edge="start", edge_frac=0.20, q=80.0),
                    safe_percentile(ecc_vals[np.isfinite(ecc_vals)], 90.0, default=np.nan),
                    np.nanmax(ecc_vals) if np.isfinite(ecc_vals).any() else np.nan,
                )
                ecc_target = finite_min(
                    baseline,
                    robust_phase_edge_level(ecc_vals, edge="end", edge_frac=0.20, q=20.0),
                    safe_percentile(ecc_vals[np.isfinite(ecc_vals)], 10.0, default=np.nan),
                    np.nanmin(ecc_vals) if np.isfinite(ecc_vals).any() else np.nan,
                )
                relax_t50_local_ms = local_half_crossing_time_ms(
                    ecc_vals,
                    start_level=ecc_start,
                    end_level=ecc_target,
                    fs=pp.fs_angle,
                    direction="down",
                    frac=0.5,
                )

                conc_dur_ms = 1000.0 * max(conc_vals.size, 1) / pp.fs_angle
                ecc_dur_ms = 1000.0 * max(ecc_vals.size, 1) / pp.fs_angle

                rows.append(
                    {
                        "trial_id": tag,
                        "rep_index": ri,
                        "res_baseline_edge_raw": baseline,
                        "res_mid_level_raw": mid_level,
                        "res_mid_active_amp_raw": active_amp,
                        "res_rise_t50_conc_local_ms": rise_t50_local_ms,
                        "res_relax_t50_ecc_local_ms": relax_t50_local_ms,
                        "res_rise_t50_conc_local_phase": float(safe_divide(rise_t50_local_ms, conc_dur_ms)),
                        "res_relax_t50_ecc_local_phase": float(safe_divide(relax_t50_local_ms, ecc_dur_ms)),
                    }
                )

            n_ok += 1
            print(f"  [{gi:02d}/{len(groups)}] {tag}: {len(reps)} reps rebuilt")
        except Exception as exc:
            n_err += 1
            print(f"  [{gi:02d}/{len(groups)}] {tag}: ERROR -> {exc}")

    raw_df = pd.DataFrame(rows)
    print(f"\n[RAW] successful groups: {n_ok}, failed/skipped: {n_err}, reps: {len(raw_df)}")
    return raw_df


def clip_point2_raw_features(raw_df: pd.DataFrame) -> None:
    positive_cols = ["res_baseline_edge_raw", "res_mid_level_raw"]
    nonneg_cols = ["res_mid_active_amp_raw"]

    for col in positive_cols:
        values = raw_df[col].to_numpy(dtype=float, copy=True)
        invalid = ~np.isfinite(values) | (values <= 0.0)
        n_invalid = int(invalid.sum())
        values[invalid] = np.nan
        finite = np.isfinite(values)
        if finite.sum() == 0:
            continue
        p01, p99 = np.nanpercentile(values[finite], [1.0, 99.0])
        values[finite] = np.clip(values[finite], p01, p99)
        raw_df[col] = values
        print(f"[RAW-CLIP] {col}: invalid={n_invalid}, clip=[{p01:.4g}, {p99:.4g}]")

    for col in nonneg_cols:
        values = raw_df[col].to_numpy(dtype=float, copy=True)
        invalid = ~np.isfinite(values) | (values < 0.0)
        n_invalid = int(invalid.sum())
        values[invalid] = np.nan
        finite = np.isfinite(values)
        if finite.sum() == 0:
            continue
        p_hi = float(np.nanpercentile(values[finite], 97.5))
        values[finite] = np.clip(values[finite], 0.0, p_hi)
        raw_df[col] = values
        print(f"[RAW-CLIP] {col}: invalid={n_invalid}, clip=[0, {p_hi:.4g}]")


def load_v6_dataset() -> pd.DataFrame:
    if not V6_DATASET.exists():
        raise FileNotFoundError(f"Official v6 dataset not found: {V6_DATASET}")
    df = pd.read_pickle(V6_DATASET).copy()
    print(f"[LOAD] official v6 dataset: {V6_DATASET}")
    print(f"       shape = {df.shape}")
    return df


def merge_v6_with_point2(v6_df: pd.DataFrame, raw_df: pd.DataFrame) -> pd.DataFrame:
    key_cols = ["trial_id", "rep_index"]
    if raw_df.duplicated(key_cols).any():
        dup_count = int(raw_df.duplicated(key_cols).sum())
        raise RuntimeError(f"point2 raw dataframe has duplicate keys: {dup_count}")

    raw_tagged = raw_df.copy()
    raw_tagged["_point2_raw_present"] = 1
    merged = v6_df.merge(raw_tagged, on=key_cols, how="left", validate="one_to_one")
    missing_mask = merged["_point2_raw_present"].isna()
    missing_count = int(missing_mask.sum())
    print(f"[MERGE] point2 raw feature coverage: {len(merged) - missing_count}/{len(merged)}")
    if missing_count > 0:
        missed = merged.loc[missing_mask, key_cols].head(10)
        print("[MERGE] missing point2 raw keys (head):")
        print(missed.to_string(index=False))
        raise RuntimeError("Point2 raw thickness features failed to cover all rows.")
    merged = merged.drop(columns=["_point2_raw_present"])
    return merged


def build_audit_table(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    rows = []
    y = df["p_label"].to_numpy(dtype=float)
    for feat in features:
        x = df[feat].to_numpy(dtype=float)
        valid = np.isfinite(x) & np.isfinite(y)
        if valid.sum() >= 8:
            rho, p = sp.spearmanr(x[valid], y[valid])
        else:
            rho, p = np.nan, np.nan
        rows.append(
            {
                "feature": feat,
                "branch": "T",
                "spearman_rho": float(rho) if np.isfinite(rho) else np.nan,
                "abs_rho": abs(float(rho)) if np.isfinite(rho) else np.nan,
                "p_value": float(p) if np.isfinite(p) else np.nan,
                "missing_rate_pre_sanitize": float(df[feat].isna().mean()),
            }
        )
    return pd.DataFrame(rows).sort_values("abs_rho", ascending=False, na_position="last")


def plot_corr(df: pd.DataFrame, features: list[str]) -> None:
    corr = df[features].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(features)))
    ax.set_yticks(range(len(features)))
    ax.set_xticklabels(features, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(features, fontsize=8)
    for i in range(len(features)):
        for j in range(len(features)):
            value = corr.values[i, j]
            color = "white" if abs(value) > 0.6 else "black"
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=7, color=color)
    ax.set_title("Point-2 Raw Thickness Feature Correlation", fontsize=11, fontweight="bold")
    fig.colorbar(im, ax=ax, shrink=0.8).set_label("Spearman rho")
    fig.tight_layout()
    ensure_parent(OUT_CORR_PNG)
    fig.savefig(OUT_CORR_PNG, dpi=150)
    plt.close(fig)
    print(f"[SAVE] {OUT_CORR_PNG}")


def plot_ranking(audit_df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    vals = audit_df["abs_rho"].to_numpy(dtype=float)
    ax.barh(range(len(audit_df)), vals, color="#1565C0", edgecolor="white")
    ax.set_yticks(range(len(audit_df)))
    ax.set_yticklabels(audit_df["feature"], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("|Spearman rho| vs p_label")
    ax.set_title("Point-2 Raw Thickness Ranking", fontsize=11, fontweight="bold")
    for i, value in enumerate(vals):
        if np.isfinite(value):
            ax.text(value + 0.003, i, f"{value:.3f}", va="center", fontsize=8)
    ax.grid(True, axis="x", alpha=0.2)
    fig.tight_layout()
    ensure_parent(OUT_RANK_PNG)
    fig.savefig(OUT_RANK_PNG, dpi=150)
    plt.close(fig)
    print(f"[SAVE] {OUT_RANK_PNG}")


def plot_trajectories(df: pd.DataFrame) -> None:
    trial_ids = df.groupby("trial_id").size().sort_values(ascending=False).head(5).index.tolist()
    fig, axes = plt.subplots(1, 4, figsize=(22, 4.8))
    for trial_id in trial_ids:
        grp = df[df["trial_id"] == trial_id].sort_values("rep_index")
        axes[0].plot(grp["rep_index"], grp["res_baseline_edge_trial_norm"], "o-", ms=3, lw=1, alpha=0.8, label=trial_id)
        axes[1].plot(grp["rep_index"], grp["res_mid_active_amp_trial_norm"], "o-", ms=3, lw=1, alpha=0.8, label=trial_id)
        axes[2].plot(
            grp["rep_index"],
            grp["res_rise_t50_conc_local_phase"].where(grp["res_rise_t50_conc_local_valid"] > 0, np.nan),
            "o-",
            ms=3,
            lw=1,
            alpha=0.8,
            label=trial_id,
        )
        axes[3].plot(
            grp["rep_index"],
            grp["res_relax_t50_ecc_local_phase"].where(grp["res_relax_t50_ecc_local_valid"] > 0, np.nan),
            "o-",
            ms=3,
            lw=1,
            alpha=0.8,
            label=trial_id,
        )

    titles = [
        "Baseline Thickness Ratio",
        "Mid Active Thickness Ratio",
        "Local Rise T50 Phase (conc)",
        "Local Relax T50 Phase (ecc)",
    ]
    ylabels = [
        "trial-baseline norm",
        "trial-baseline norm",
        "phase fraction",
        "phase fraction",
    ]
    for ax, title, ylabel in zip(axes, titles, ylabels):
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xlabel("rep_index")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.2)
        ax.legend(fontsize=6, ncol=2)

    fig.tight_layout()
    ensure_parent(OUT_TRAJ_PNG)
    fig.savefig(OUT_TRAJ_PNG, dpi=150)
    plt.close(fig)
    print(f"[SAVE] {OUT_TRAJ_PNG}")


def main() -> None:
    print("=" * 72)
    print("  Point-2 raw thickness local-timing upgrade on top of v6")
    print("=" * 72)

    v6_df = load_v6_dataset()
    raw_df = build_point2_raw_features()
    clip_point2_raw_features(raw_df)
    df = merge_v6_with_point2(v6_df, raw_df)

    add_point2_baseline_norm(df, "res_baseline_edge_raw", "res_baseline_edge_trial_norm")
    add_point2_amplitude_norm(df, "res_mid_active_amp_raw", "res_mid_active_amp_trial_norm")
    add_validity_flag(df, ["res_rise_t50_conc_local_ms"], "res_rise_t50_conc_local_valid")
    add_validity_flag(df, ["res_relax_t50_ecc_local_ms"], "res_relax_t50_ecc_local_valid")

    audit_source_df = df.copy(deep=True)
    winsorize_columns(
        audit_source_df,
        [
            "res_baseline_edge_trial_norm",
            "res_mid_active_amp_trial_norm",
            "res_rise_t50_conc_local_phase",
            "res_relax_t50_ecc_local_phase",
        ],
        lower_q=1.0,
        upper_q=99.0,
    )

    sanitize_cols = [
        "res_baseline_edge_raw",
        "res_mid_active_amp_raw",
        "res_rise_t50_conc_local_ms",
        "res_relax_t50_ecc_local_ms",
        "res_baseline_edge_trial_norm",
        "res_mid_active_amp_trial_norm",
        "res_rise_t50_conc_local_phase",
        "res_relax_t50_ecc_local_phase",
    ]
    sanitize_new_features(df, sanitize_cols)
    winsorize_columns(
        df,
        [
            "res_baseline_edge_trial_norm",
            "res_mid_active_amp_trial_norm",
            "res_rise_t50_conc_local_phase",
            "res_relax_t50_ecc_local_phase",
        ],
        lower_q=1.0,
        upper_q=99.0,
    )

    audit_df = build_audit_table(audit_source_df, POINT2_FEATURES)
    ensure_parent(OUT_AUDIT_CSV)
    audit_df.to_csv(OUT_AUDIT_CSV, index=False, encoding="utf-8-sig")
    print(f"[SAVE] {OUT_AUDIT_CSV}")

    ensure_parent(OUT_PKL)
    df.to_pickle(OUT_PKL)
    print(f"[SAVE] {OUT_PKL}")
    print(f"       shape = {df.shape}")

    plot_corr(df, POINT2_FEATURES)
    plot_ranking(audit_df)
    plot_trajectories(df)

    print("\n" + "=" * 72)
    print("  Point-2 raw thickness local-timing summary")
    print("=" * 72)
    for feature in [
        "res_baseline_edge_trial_norm",
        "res_mid_active_amp_trial_norm",
        "res_rise_t50_conc_local_phase",
        "res_relax_t50_ecc_local_phase",
    ]:
        values = df[feature].to_numpy(dtype=float)
        print(
            f"  {feature:<30} min={np.min(values):>10.4f} "
            f"median={np.median(values):>10.4f} max={np.max(values):>10.4f}"
        )

    print("\n  Spearman audit:")
    for idx, (_, row) in enumerate(audit_df.iterrows(), start=1):
        print(
            f"  {idx:<2} {row['feature']:<30} "
            f"rho={row['spearman_rho']:+.4f}  "
            f"abs={row['abs_rho']:.4f}  "
            f"missing_pre={row['missing_rate_pre_sanitize']:.3f}"
        )


if __name__ == "__main__":
    main()
